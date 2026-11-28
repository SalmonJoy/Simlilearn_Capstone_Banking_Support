"""Scenario testing, evaluation, persistent history, and feedback review views."""

import json
import sqlite3
from datetime import date
from dataclasses import replace
from uuid import uuid4

import pandas as pd
import streamlit as st

from banking_support.config import load_settings
from banking_support.evaluation.runner import EvaluationRunner, call_estimate, load_dataset, select_cases
from banking_support.llm import create_model
from banking_support.observability import TraceStore


def show_run(store: TraceStore, run_id: str) -> None:
    run = store.get_run(run_id)
    if not run:
        st.info("No saved trace is available for this response.")
        return
    result = run["payload"]
    st.caption(f"Run {run_id} · {run['source']} · {run['outcome']} · {run['started_at']} (UTC)")
    st.markdown("**Redacted customer message**")
    st.code(result.get("message", "Unavailable"), language=None)
    st.write(" → ".join(result.get("agent_path", [])) or "No agents executed")
    left, right = st.columns(2)
    left.json({key: result.get(key) for key in ("category", "sentiment", "ticket_number", "ticket_status")})
    right.write(result.get("response", "Execution did not finish."))
    with st.expander("Database interaction", expanded=True):
        actions = store.actions(run_id)
        if actions:
            st.json(actions)
        else:
            st.caption("No ticket operation occurred.")
    with st.expander("Redacted prompts, outputs, and timing"):
        st.caption(f"Configured model: {run['model']} · Prompt version: {run['prompt_version']}")
        for event in store.events(run_id):
            st.caption(f"{event['occurred_at']} · {event['agent']} · {event['kind']}")
            st.json(event["payload"])


def feedback_form(store: TraceStore, run_id: str, session_id: str, customer_name: str = "") -> None:
    with st.expander("Rate this response"):
        with st.form(f"feedback_{run_id}"):
            rating = st.radio("Was this helpful?", ["helpful", "unhelpful"], horizontal=True,
                              key=f"rating_{run_id}")
            note = st.text_area("Optional review note", max_chars=1000, key=f"note_{run_id}")
            if st.form_submit_button("Save feedback"):
                try:
                    store.save_feedback(run_id, session_id, rating, note, customer_name=customer_name)
                    st.success("Feedback saved for review.")
                except (sqlite3.Error, ValueError, OSError):
                    st.error("Feedback could not be saved. Please retry.")


def scenario_lab(store: TraceStore, model_factory) -> None:
    st.title("Scenario Lab")
    st.write("Exercise the real agents in an isolated SQLite sandbox. Support tickets stay unchanged.")
    dataset = load_dataset()["cases"]
    case_map = {case["id"]: case for case in dataset}
    choice = st.selectbox("Scenario", ["custom", *case_map],
                          format_func=lambda key: "Custom synthetic message" if key == "custom" else
                          f"{key} · {case_map[key]['message']}")
    if choice == "custom":
        message = st.text_area("Synthetic customer message", max_chars=4000)
        name = st.text_input("Synthetic customer name", max_chars=80)
        pending = st.checkbox("Agent previously requested a ticket number")
        case = {"id": f"custom-{uuid4()}", "message": message, "customer_name": name,
                "awaiting_ticket_number": pending, "category": "query", "kind": "custom"}
    else:
        case = case_map[choice]
        st.json({"expected_category": case["category"], "expected_sentiment": case["sentiment"],
                 "fixture_status": case.get("expected_status"),
                 "awaiting_ticket_number": case.get("awaiting_ticket_number", False)})
    if st.button("Run scenario", type="primary", disabled=not case["message"].strip()):
        try:
            with st.spinner("Running isolated scenario…"):
                result = EvaluationRunner(model_factory(), store).run_case(
                    case, source="scenario", session_id=st.session_state.session_id)
            st.session_state.scenario_result = result
        except Exception as exc:
            st.error(f"Scenario could not run ({type(exc).__name__}). Check model availability.")
    if result := st.session_state.get("scenario_result"):
        if result.get("labelled", True):
            st.metric("QA score", f"{result['qa_score']:.0%}")
            st.dataframe(result["checks"], hide_index=True, width="stretch")
        else:
            st.caption("Custom scenario: no ground-truth label or accuracy score.")
        if run_id := result.get("result", {}).get("run_id"):
            show_run(store, run_id)


def display_report(summary: dict, results: list[dict]) -> None:
    columns = st.columns(4)
    for column, label, key in zip(columns,
                                  ("Classification", "Routing", "Factual correctness", "Case coverage"),
                                  ("classification_accuracy", "routing_success_rate", "factual_correctness", "coverage")):
        value = summary.get(key)
        column.metric(label, f"{value:.0%}" if value is not None else "Unavailable")
    st.caption("Accuracy and routing use all planned labelled cases, including failures. "
               "QA scores are checklist results; LLM scores are subjective, separate assessments.")
    st.json({key: summary.get(key) for key in ("sentiment_accuracy", "qa_score", "case_pass_rate",
                                              "judging_coverage", "quality_averages")})
    st.subheader("Classification confusion matrix")
    matrix = pd.DataFrame.from_dict(summary.get("confusion_matrix", {}), orient="index")
    st.dataframe(matrix, width="stretch")
    st.caption("Rows: expected category. Columns: actual category; unavailable includes execution failures.")
    if results:
        by_id = {result["case_id"]: result for result in results}
        selected = st.selectbox("Inspect case", list(by_id))
        selected_result = by_id[selected]
        st.json(selected_result)


def evaluation_dashboard(store: TraceStore, model_factory) -> None:
    st.title("Evaluation")
    st.write("Measure classification, routing, database correctness, and response quality on labelled synthetic cases.")
    full = st.radio("Evaluation suite", ["Three sample cases", "Full suite (24 cases)"]) == "Full suite (24 cases)"
    judge_enabled = st.checkbox("Enable optional LLM judge", value=False)
    settings = load_settings()
    cases = select_cases(full)
    estimate = call_estimate(cases, judge_enabled)
    st.caption(f"Expected calls before retries: {estimate['assistant_calls']} assistant + "
               f"{estimate['judge_calls']} judge = {estimate['total_before_retries']}. "
               "Calls use the configured model's quota and pricing.")
    if judge_enabled:
        judge_name = settings.judge_model or settings.model
        st.caption(f"Judge model: {judge_name}. " +
                   ("Same-model judging is not independent evaluation." if judge_name == settings.model else
                    "Judge scores do not override deterministic QA failures."))
    if st.button("Run evaluation", type="primary"):
        bar = st.progress(0, text="Starting evaluation…")
        def progress(result, completed, total):
            bar.progress(completed / total, text=f"Completed {completed}/{total}: {result['case_id']}")
        try:
            model = model_factory()
            judge = create_model(replace(settings, model=settings.judge_model or settings.model)) if judge_enabled else None
            report = EvaluationRunner(model, store, judge_model=judge).run(
                cases, session_id=st.session_state.session_id, progress=progress)
            st.session_state.selected_batch = report["batch_id"]
            st.success("Evaluation completed. Results were saved.")
        except Exception as exc:
            st.error(f"Evaluation could not complete ({type(exc).__name__}). "
                     "Any saved cases remain available below.")
    st.divider()
    batches = store.batches()
    if not batches:
        st.info("No saved evaluations yet.")
        return
    by_id = {batch["batch_id"]: batch for batch in batches}
    default = st.session_state.get("selected_batch", batches[0]["batch_id"])
    selected = st.selectbox("Saved evaluation", list(by_id), index=list(by_id).index(default) if default in by_id else 0,
                            format_func=lambda key: f"{by_id[key]['created_at']} · {by_id[key]['model']} · {by_id[key]['status']}")
    batch = by_id[selected]
    results = store.case_results(selected)
    from banking_support.evaluation.runner import summarize
    summary = batch["summary"] or summarize(results, batch["planned_count"])
    st.caption(f"Dataset {batch['dataset_version']} · {len(results)}/{batch['planned_count']} cases saved · "
               f"Status: {batch['status']}. A running batch with no active execution is unfinished.")
    display_report(summary, results)
    st.download_button("Download JSON report", json.dumps({"batch": batch, "results": results}, indent=2),
                       file_name=f"evaluation-{selected}.json", mime="application/json")


def history_debug(store: TraceStore) -> None:
    st.title("History & Debug")
    st.caption("Persistent local history contains redacted data. Clear chat does not remove these records.")
    history_tab, actions_tab, feedback_tab = st.tabs(["Runs & metrics", "Ticket actions", "Feedback review"])
    with history_tab:
        source = st.selectbox("Run source", ["chat", "scenario", "evaluation", "all"])
        runs = store.list_runs(None if source == "all" else source)
        outcome = st.selectbox("Outcome", ["all", "success", "degraded", "failure", "unfinished"])
        agent = st.selectbox("Agent", ["all", "Classifier", "Feedback Handler", "Query Handler"])
        ticket_text = st.text_input("Ticket number filter", placeholder="650932")
        start = st.date_input("From date (UTC)", value=date(2020, 1, 1))
        end = st.date_input("Through date (UTC)", value=date(2100, 1, 1))
        runs = [run for run in runs if (outcome == "all" or run["outcome"] == outcome)
                and (agent == "all" or agent in run["payload"].get("agent_path", []))
                and (not ticket_text.strip() or str(run["ticket_number"]) == ticket_text.strip())
                and start.isoformat() <= run["started_at"][:10] <= end.isoformat()]
        terminal = [run for run in runs if run["outcome"] != "unfinished"]
        completed = sum(run["outcome"] in ("success", "degraded") for run in terminal)
        columns = st.columns(4)
        columns[0].metric("Filtered runs", len(runs))
        columns[1].metric("Completion rate", f"{completed / len(terminal):.0%}" if terminal else "Unavailable")
        columns[2].metric("Degraded", sum(run["outcome"] == "degraded" for run in runs))
        columns[3].metric("Failures", sum(run["outcome"] == "failure" for run in runs))
        st.caption("Completion = (success + degraded) / terminal runs. Unfinished runs are excluded. "
                   "These are operational metrics, not classification accuracy.")
        agent_counts = {}
        for run in runs:
            for event in store.events(run["run_id"]):
                if event["kind"] == "agent_end":
                    counts = agent_counts.setdefault(event["agent"], {"success": 0, "degraded": 0, "failure": 0})
                    counts[event["payload"]["outcome"]] += 1
        if agent_counts:
            st.subheader("Agent outcomes")
            table = [{"Agent": name, **counts,
                      "Failure rate": counts["failure"] / sum(counts.values()),
                      "Completion rate": (counts["success"] + counts["degraded"]) / sum(counts.values())}
                     for name, counts in agent_counts.items()]
            st.dataframe(table, hide_index=True, width="stretch")
            st.bar_chart(pd.DataFrame(agent_counts).T[["success", "degraded", "failure"]])
        if not runs:
            st.info("No matching runs.")
        else:
            st.dataframe([{key: run[key] for key in ("run_id", "started_at", "source", "outcome", "category", "ticket_number", "duration_ms")}
                          for run in runs], hide_index=True, width="stretch")
            selected = st.selectbox("Inspect run", [run["run_id"] for run in runs])
            show_run(store, selected)
    with actions_tab:
        st.caption("Committed ticket actions include dashboard updates and sandbox activity; source identifies each.")
        actions = store.actions()
        if actions:
            st.json(actions)
        else:
            st.info("No ticket actions saved yet.")
    with feedback_tab:
        unreviewed = st.checkbox("Only unreviewed feedback", value=True)
        items = store.feedback(unreviewed)
        if not items:
            st.info("No feedback awaiting review.")
        for item in items:
            with st.expander(f"{item['rating']} · Run {item['run_id']}"):
                st.write(item["note"] or "No note supplied.")
                st.caption("Reviewed" if item["reviewed"] else "Awaiting review")
                if st.button("Mark reviewed", key=f"review_{item['feedback_id']}"):
                    store.mark_reviewed(item["feedback_id"])
                    st.success("Marked reviewed. Use this feedback to inform a future prompt or test change.")
                show_run(store, item["run_id"])
