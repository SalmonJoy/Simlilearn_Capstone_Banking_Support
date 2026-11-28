import json

import pytest
from langchain_core.runnables import RunnableLambda

from banking_support.database import TicketRepository
from banking_support.evaluation.runner import (
    EvaluationRunner, QualityScores, call_estimate, load_dataset, select_cases, summarize,
)
from banking_support.observability import TraceStore


@pytest.fixture
def evaluation_runner(tmp_path):
    cases = load_dataset()["cases"]
    labels = {case["message"]: case for case in cases}
    def classify(prompt):
        message = prompt.to_messages()[-1].content.split("User message:\n", 1)[1]
        case = labels[message]
        return {"category": case["category"], "sentiment": case["sentiment"],
                "is_ticket_query": case["category"] == "query" and case["kind"] != "unsupported"}
    store = TraceStore(tmp_path / "support.db")
    return EvaluationRunner(RunnableLambda(lambda _: "We're delighted to assist you."), store,
                            structured_model=RunnableLambda(classify))


def test_dataset_balance_and_call_estimates():
    cases = load_dataset()["cases"]
    assert len(cases) == len({case["id"] for case in cases}) == 24
    assert all(sum(case["category"] == category for case in cases) == 8
               for category in ("positive_feedback", "negative_feedback", "query"))
    assert call_estimate(select_cases()) == {"assistant_calls": 4, "judge_calls": 0, "total_before_retries": 4}
    assert call_estimate(cases, True)["total_before_retries"] == 56


def test_all_cases_pass_real_graph_and_database_with_reference_classifications(evaluation_runner):
    repository = TicketRepository(evaluation_runner.store.database_path)
    original = repository.create_ticket("existing", "Original", "Original complaint")
    report = evaluation_runner.run(select_cases(full=True))
    assert all(result["passed"] for result in report["results"])
    assert report["summary"]["classification_accuracy"] == 1
    assert report["summary"]["routing_success_rate"] == 1
    assert report["summary"]["factual_correctness"] == 1
    assert report["summary"]["judged_cases"] == 0
    assert report["summary"]["quality_averages"]["empathy"] is None
    assert repository.list_tickets() == [original]
    assert len(evaluation_runner.store.case_results(report["batch_id"])) == 24


def test_wrong_classification_and_route_do_not_pass(evaluation_runner):
    evaluation_runner.structured_model = RunnableLambda(lambda _: {
        "category": "query", "sentiment": "neutral", "is_ticket_query": False,
    })
    report = evaluation_runner.run([select_cases()[0]])
    assert report["summary"]["classification_accuracy"] == 0
    assert report["summary"]["routing_success_rate"] == 0
    assert not report["results"][0]["passed"]


def test_model_failure_is_in_denominator(evaluation_runner):
    def fail(_):
        raise RuntimeError("private provider data")
    evaluation_runner.structured_model = RunnableLambda(fail)
    report = evaluation_runner.run(select_cases())
    summary = report["summary"]
    assert summary["completed_cases"] == 3
    assert summary["classification_accuracy"] == 0
    assert summary["routing_success_rate"] == 0
    assert summary["confusion_matrix"]["query"]["unavailable"] == 1
    assert "private provider data" not in json.dumps(report)


class FakeJudge(RunnableLambda):
    def with_structured_output(self, schema, **_kwargs):
        assert schema is QualityScores
        return self


def test_optional_judge_scores_and_null_query_empathy(evaluation_runner):
    evaluation_runner.judge_model = FakeJudge(lambda _: {
        "relevance": 5, "empathy": 5, "clarity": 4, "evidence": "Concise and appropriate.",
    })
    evaluation_runner.judge_name = evaluation_runner.model_name
    report = evaluation_runner.run(select_cases())
    assert report["summary"]["judging_coverage"] == 1
    assert report["results"][-1]["judge"]["scores"]["empathy"] is None
    assert all(result["judge"]["same_model_judge"] for result in report["results"])


def test_judge_failure_is_unavailable_not_a_score(evaluation_runner):
    def fail(_):
        raise RuntimeError("private details")
    evaluation_runner.judge_model = FakeJudge(fail)
    report = evaluation_runner.run(select_cases())
    assert report["summary"]["judging_coverage"] == 0
    assert report["summary"]["quality_averages"]["clarity"] is None
    assert all(result["passed"] for result in report["results"])
    assert "private details" not in json.dumps(report)


def test_high_judge_scores_do_not_override_wrong_database_facts(evaluation_runner):
    case = dict(select_cases()[-1], expected_status="Unresolved")
    evaluation_runner.judge_model = FakeJudge(lambda _: {
        "relevance": 5, "empathy": None, "clarity": 5, "evidence": "Clear wording.",
    })
    result = evaluation_runner.run_case(case)
    assert result["judge"]["status"] == "scored"
    assert not result["passed"]
    assert not result["factual_correct"]


def test_interrupted_batch_keeps_cases_and_coverage(evaluation_runner):
    def interrupt(*_args):
        raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        evaluation_runner.run(select_cases(), progress=interrupt)
    batch = evaluation_runner.store.batches()[0]
    assert batch["status"] == "partial"
    assert batch["summary"]["coverage"] == pytest.approx(1 / 3)
    assert batch["summary"]["classification_accuracy"] == pytest.approx(1 / 3)
    assert len(evaluation_runner.store.case_results(batch["batch_id"])) == 1


def test_empty_summary_has_no_fake_quality_values():
    summary = summarize([], 3)
    assert summary["qa_score"] is None
    assert summary["coverage"] == 0
    assert summary["judged_cases"] == 0


def test_scenario_history_is_labelled_as_sandbox(evaluation_runner):
    result = evaluation_runner.run_case(select_cases()[1], source="scenario", session_id="test")
    assert result["sandbox"]
    run = evaluation_runner.store.get_run(result["result"]["run_id"])
    assert run["source"] == "scenario"
    assert run["session_id"] == "test"
    assert evaluation_runner.store.operational_metrics()["terminal_runs"] == 0
