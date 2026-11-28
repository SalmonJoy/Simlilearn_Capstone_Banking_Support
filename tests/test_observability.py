import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from banking_support.database import TicketRepository
from banking_support.graph import SupportAssistant
from banking_support.observability import ACTIVE_TRACE, RunContext, RunTrace, TraceStore
from banking_support.redaction import Redactor


@pytest.fixture
def store(tmp_path):
    return TraceStore(tmp_path / "support.db", secrets=("private-api-value",))


def make_assistant(store, category="negative_feedback", *, model=None):
    return SupportAssistant(
        TicketRepository(store.database_path),
        model if model is not None else RunnableLambda(lambda _: "We're happy we could help."),
        RunnableLambda(lambda _: {"category": category,
                                 "sentiment": "positive" if category == "positive_feedback" else "negative",
                                 "is_ticket_query": category == "query"}), trace_store=store,
    )


def test_redaction_masks_common_details_and_preserves_ticket_ids():
    redactor = Redactor("Priya", ("private-api-value",))
    result = redactor.clean({
        "customer_name": "Priya", "ticket_number": 650932,
        "prompt": "Priya email priya@example.com phone +91 98765 43210 account 123456 "
                  "card 4111 1111 1111 1111 ticket #650932 private-api-value sk-or-v1-abcdef",
        "api_key": "should not appear", "reasoning": "private reasoning",
    })
    text = json.dumps(result)
    for private in ("Priya", "priya@example.com", "98765", "123456", "4111", "private-api-value", "abcdef", "private reasoning"):
        assert private not in text
    assert result["ticket_number"] == 650932
    assert "#650932" in text


def test_additive_initialization_keeps_existing_ticket(tmp_path):
    repository = TicketRepository(tmp_path / "support.db")
    ticket = repository.create_ticket("old", "Synthetic", "Old complaint")
    TraceStore(repository.database_path)
    TraceStore(repository.database_path)
    assert repository.get_ticket(ticket.ticket_number) == ticket


def test_invocations_have_distinct_runs_and_shared_retry_request(store):
    assistant = make_assistant(store)
    first = assistant.handle_message("Card delayed", "Priya", request_id="same")
    second = assistant.handle_message("Card delayed", "Priya", request_id="same")
    assert first["run_id"] != second["run_id"]
    assert first["ticket_number"] == second["ticket_number"]
    assert first["database_actions"][0]["action"] == "created"
    assert second["database_actions"][0]["action"] == "reused"
    runs = store.list_runs("chat")
    assert len(runs) == 2 and {run["request_id"] for run in runs} == {"same"}
    assert all(run["outcome"] == "success" for run in runs)
    assert "Priya" not in json.dumps(runs)
    assert ACTIVE_TRACE.get() is None


def test_real_chat_callbacks_record_redacted_prompts_and_model_outputs(store):
    model = FakeListChatModel(responses=["Glad we could help Priya at priya@example.com."])
    result = make_assistant(store, "positive_feedback", model=model).handle_message(
        "Thanks! My email is priya@example.com", "Priya")
    events = store.events(result["run_id"])
    assert any(event["kind"] == "model_start" for event in events)
    assert any(event["kind"] == "model_end" for event in events)
    saved = json.dumps(events)
    assert "Priya" not in saved and "priya@example.com" not in saved
    assert "[EMAIL]" in saved


def test_callback_error_never_stores_provider_body_or_reasoning(store):
    trace = RunTrace(store, RunContext(), "", "test-model", "v1")
    trace.on_llm_error(RuntimeError("private-api-value secret error body"), run_id=uuid4())
    events = store.events(trace.run_id)
    assert events[0]["payload"]["error_type"] == "RuntimeError"
    assert "secret error body" not in json.dumps(events)


def test_template_fallback_is_degraded(store):
    def fail(_):
        raise RuntimeError("offline")
    result = make_assistant(store, "positive_feedback", model=RunnableLambda(fail)).handle_message("Thanks")
    assert result["degraded"]
    assert store.get_run(result["run_id"])["outcome"] == "degraded"
    metrics = store.operational_metrics()
    assert metrics["completion_rate"] == 1
    assert metrics["agents"]["Feedback Handler"]["degraded"] == 1


def test_history_retains_observed_status_after_later_update(store):
    repository = TicketRepository(store.database_path, audit_store=store)
    repository.load_sample_tickets()
    assistant = make_assistant(store, "query")
    result = assistant.handle_message("Status of ticket 650932?")
    repository.update_status(650932, "In Progress")
    assert store.get_run(result["run_id"])["payload"]["ticket_status"] == "Resolved"
    assert store.actions(result["run_id"])[0]["payload"]["status"] == "Resolved"
    assert any(action["action"] == "updated" and action["source"] == "dashboard"
               for action in store.actions())


def test_logging_failure_does_not_undo_ticket_or_duplicate_retry(store, monkeypatch):
    def fail(*_args, **_kwargs):
        raise sqlite3.OperationalError("private details")
    monkeypatch.setattr(store, "add_event", fail)
    monkeypatch.setattr(store, "finish_run", fail)
    assistant = make_assistant(store)
    result = assistant.handle_message("Card delayed", request_id="stable")
    assert result["telemetry_warning"]
    assert "error" not in result
    replay = assistant.handle_message("Card delayed", request_id="stable")
    assert replay["ticket_number"] == result["ticket_number"]
    assert len(TicketRepository(store.database_path).list_tickets()) == 1
    assert store.operational_metrics()["completion_rate"] is None
    assert store.list_runs()[0]["outcome"] == "unfinished"


def test_concurrent_run_contexts_do_not_leak(store):
    assistant = make_assistant(store)
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda index: assistant.handle_message(
            f"Card delayed {index}", context=RunContext(session_id=f"session-{index}")), range(2)))
    for result in results:
        actions = store.actions(result["run_id"])
        assert len(actions) == 1
        assert actions[0]["ticket_number"] == result["ticket_number"]


def test_feedback_upsert_and_review(store):
    result = make_assistant(store).handle_message("Card delayed")
    store.save_feedback(result["run_id"], "session", "unhelpful", "Priya: priya@example.com", customer_name="Priya")
    item = store.feedback(True)[0]
    assert "Priya" not in item["note"] and "priya@example.com" not in item["note"]
    store.mark_reviewed(item["feedback_id"])
    assert store.feedback(True) == []
    store.save_feedback(result["run_id"], "session", "helpful")
    assert len(store.feedback()) == 1
    assert store.feedback(True)[0]["rating"] == "helpful"
    with pytest.raises(ValueError):
        store.save_feedback("nonexistent", "session", "helpful")


def test_metrics_exclude_other_sources_and_count_failure(store):
    make_assistant(store).handle_message("Card delayed", context=RunContext(source="evaluation"))
    make_assistant(store).handle_message(" ")
    metrics = store.operational_metrics()
    assert metrics["terminal_runs"] == 1
    assert metrics["completion_rate"] == 0
