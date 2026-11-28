"""Local run history and best-effort tracing; ticket writes remain independent."""

import json
import logging
import sqlite3
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import perf_counter
from typing import Literal
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler

from banking_support.database_time import utc_now
from banking_support.redaction import Redactor

logger = logging.getLogger(__name__)
ACTIVE_TRACE: ContextVar["RunTrace | None"] = ContextVar("bankcare_trace", default=None)


@dataclass(frozen=True)
class RunContext:
    session_id: str = "local"
    source: Literal["chat", "scenario", "evaluation"] = "chat"
    batch_id: str | None = None
    case_id: str | None = None


class TraceStore:
    """Additive tables in the support database. All stored payloads are redacted."""

    def __init__(self, database_path: str | Path, secrets: tuple[str, ...] = ()):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.redactor = Redactor(secrets=secrets)
        with self.connection() as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS execution_runs (
                    run_id TEXT PRIMARY KEY, request_id TEXT NOT NULL,
                    session_id TEXT NOT NULL, source TEXT NOT NULL,
                    batch_id TEXT, case_id TEXT, model TEXT, prompt_version TEXT,
                    started_at TEXT NOT NULL, finished_at TEXT,
                    duration_ms REAL, outcome TEXT NOT NULL DEFAULT 'unfinished',
                    category TEXT, sentiment TEXT, ticket_number INTEGER,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS trace_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL, agent TEXT NOT NULL, kind TEXT NOT NULL,
                    occurred_at TEXT NOT NULL, payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS trace_run_idx ON trace_events(run_id);
                CREATE TABLE IF NOT EXISTS ticket_actions (
                    action_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT, source TEXT NOT NULL, ticket_number INTEGER,
                    action TEXT NOT NULL, occurred_at TEXT NOT NULL, payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS evaluation_batches (
                    batch_id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
                    finished_at TEXT, status TEXT NOT NULL,
                    dataset_version TEXT NOT NULL, model TEXT NOT NULL,
                    judge_model TEXT, planned_count INTEGER NOT NULL, summary TEXT
                );
                CREATE TABLE IF NOT EXISTS evaluation_cases (
                    batch_id TEXT NOT NULL, case_id TEXT NOT NULL,
                    result TEXT NOT NULL, PRIMARY KEY(batch_id, case_id)
                );
                CREATE TABLE IF NOT EXISTS response_feedback (
                    feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL, session_id TEXT NOT NULL,
                    rating TEXT NOT NULL CHECK(rating IN ('helpful', 'unhelpful')),
                    note TEXT NOT NULL, reviewed INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL, UNIQUE(run_id, session_id)
                );
            """)

    @contextmanager
    def connection(self):
        connection = sqlite3.connect(self.database_path, timeout=2)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def encode(self, payload) -> str:
        return json.dumps(self.redactor.clean(payload), ensure_ascii=False)

    def start_run(self, trace: "RunTrace", state: dict) -> None:
        with self.connection() as connection:
            connection.execute(
                """INSERT INTO execution_runs
                (run_id, request_id, session_id, source, batch_id, case_id, model,
                 prompt_version, started_at, payload) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (trace.run_id, state["request_id"], trace.context.session_id, trace.context.source,
                 trace.context.batch_id, trace.context.case_id, trace.model, trace.prompt_version,
                 utc_now(), self.encode(trace.redactor.clean(state))),
            )

    def finish_run(self, trace: "RunTrace", result: dict, outcome: str) -> None:
        with self.connection() as connection:
            connection.execute(
                """UPDATE execution_runs SET finished_at=?, duration_ms=?, outcome=?,
                category=?, sentiment=?, ticket_number=?, payload=? WHERE run_id=?""",
                (utc_now(), round((perf_counter() - trace.started) * 1000, 2), outcome,
                 result.get("category"), result.get("sentiment"), result.get("ticket_number"),
                 self.encode(trace.redactor.clean(result)), trace.run_id),
            )

    def add_event(self, run_id: str, agent: str, kind: str, payload: dict) -> None:
        with self.connection() as connection:
            connection.execute(
                "INSERT INTO trace_events(run_id, agent, kind, occurred_at, payload) VALUES (?, ?, ?, ?, ?)",
                (run_id, agent, kind, utc_now(), self.encode(payload)),
            )

    def add_ticket_action(self, action: str, ticket_number: int | None, *,
                          run_id: str | None = None, source: str = "dashboard", **details) -> None:
        with self.connection() as connection:
            connection.execute(
                """INSERT INTO ticket_actions
                (run_id, source, ticket_number, action, occurred_at, payload) VALUES (?, ?, ?, ?, ?, ?)""",
                (run_id, source, ticket_number, action, utc_now(), self.encode(details)),
            )

    @staticmethod
    def _decode(row, field="payload") -> dict:
        result = dict(row)
        if result.get(field):
            result[field] = json.loads(result[field])
        return result

    def list_runs(self, source: str | None = None) -> list[dict]:
        with self.connection() as connection:
            sql = "SELECT * FROM execution_runs"
            rows = connection.execute(sql + (" WHERE source=?" if source else "") +
                                      " ORDER BY started_at DESC", (source,) if source else ()).fetchall()
        return [self._decode(row) for row in rows]

    def get_run(self, run_id: str) -> dict | None:
        with self.connection() as connection:
            row = connection.execute("SELECT * FROM execution_runs WHERE run_id=?", (run_id,)).fetchone()
        return self._decode(row) if row else None

    def events(self, run_id: str) -> list[dict]:
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT * FROM trace_events WHERE run_id=? ORDER BY event_id", (run_id,)
            ).fetchall()
        return [self._decode(row) for row in rows]

    def actions(self, run_id: str | None = None) -> list[dict]:
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT * FROM ticket_actions" + (" WHERE run_id=?" if run_id else "") +
                " ORDER BY action_id DESC", (run_id,) if run_id else (),
            ).fetchall()
        return [self._decode(row) for row in rows]

    def operational_metrics(self, source: str = "chat") -> dict:
        runs = self.list_runs(source)
        counts = Counter(run["outcome"] for run in runs)
        terminal = sum(counts[key] for key in ("success", "degraded", "failure"))
        agent_counts = {}
        for run in runs:
            for event in self.events(run["run_id"]):
                if event["kind"] == "agent_end":
                    agent_counts.setdefault(event["agent"], Counter())[event["payload"]["outcome"]] += 1
        return {
            "counts": dict(counts), "terminal_runs": terminal,
            "completion_rate": (counts["success"] + counts["degraded"]) / terminal if terminal else None,
            "agents": {name: dict(count) for name, count in agent_counts.items()},
        }

    def create_batch(self, batch_id: str, dataset_version: str, model: str,
                     judge_model: str | None, planned_count: int) -> None:
        with self.connection() as connection:
            connection.execute(
                """INSERT INTO evaluation_batches
                (batch_id, created_at, status, dataset_version, model, judge_model, planned_count)
                VALUES (?, ?, 'running', ?, ?, ?, ?)""",
                (batch_id, utc_now(), dataset_version, model, judge_model, planned_count),
            )

    def save_case(self, batch_id: str, case_id: str, result: dict) -> None:
        with self.connection() as connection:
            connection.execute(
                "INSERT INTO evaluation_cases VALUES (?, ?, ?) ON CONFLICT DO UPDATE SET result=excluded.result",
                (batch_id, case_id, self.encode(result)),
            )

    def finish_batch(self, batch_id: str, status: str, summary: dict) -> None:
        with self.connection() as connection:
            connection.execute(
                "UPDATE evaluation_batches SET status=?, finished_at=?, summary=? WHERE batch_id=?",
                (status, utc_now(), self.encode(summary), batch_id),
            )

    def batches(self) -> list[dict]:
        with self.connection() as connection:
            rows = connection.execute("SELECT * FROM evaluation_batches ORDER BY created_at DESC").fetchall()
        return [self._decode(row, "summary") for row in rows]

    def case_results(self, batch_id: str) -> list[dict]:
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT result FROM evaluation_cases WHERE batch_id=? ORDER BY rowid", (batch_id,)
            ).fetchall()
        return [json.loads(row["result"]) for row in rows]

    def save_feedback(self, run_id: str, session_id: str, rating: str, note: str = "", *,
                      customer_name: str = "") -> None:
        if rating not in ("helpful", "unhelpful"):
            raise ValueError("Invalid feedback rating.")
        run = self.get_run(run_id)
        if run is None:
            raise ValueError("This response has no saved run.")
        with self.connection() as connection:
            connection.execute(
                """INSERT INTO response_feedback(run_id, session_id, rating, note, updated_at)
                VALUES (?, ?, ?, ?, ?) ON CONFLICT(run_id, session_id) DO UPDATE SET
                rating=excluded.rating, note=excluded.note, reviewed=0, updated_at=excluded.updated_at""",
                (run_id, session_id, rating,
                 Redactor(customer_name, self.redactor.secrets).text(note[:1000]), utc_now()),
            )

    def feedback(self, unreviewed_only: bool = False) -> list[dict]:
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT * FROM response_feedback" + (" WHERE reviewed=0" if unreviewed_only else "") +
                " ORDER BY updated_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def mark_reviewed(self, feedback_id: int) -> None:
        with self.connection() as connection:
            connection.execute("UPDATE response_feedback SET reviewed=1 WHERE feedback_id=?", (feedback_id,))


class RunTrace(BaseCallbackHandler):
    """One collector per invocation; callbacks never store provider exception text."""

    run_inline = True

    def __init__(self, store: TraceStore | None, context: RunContext, customer_name: str,
                 model: str, prompt_version: str):
        self.store, self.context = store, context
        self.model, self.prompt_version = model, prompt_version
        self.run_id = str(uuid4())
        self.redactor = Redactor(customer_name, store.redactor.secrets if store else ())
        self.started = perf_counter()
        self.agent = "Assistant"
        self.actions: list[dict] = []
        self.warning = False
        self.lock = RLock()

    def safe(self, function, *args, **kwargs):
        if self.store is None:
            return
        try:
            return function(*args, **kwargs)
        except Exception as exc:
            self.warning = True
            logger.warning("Telemetry write failed (%s)", type(exc).__name__)

    def event(self, kind: str, **details) -> None:
        if self.store:
            with self.lock:
                self.safe(self.store.add_event, self.run_id, self.agent, kind,
                          self.redactor.clean(details))

    def ticket_action(self, action: str, ticket_number: int | None, **details) -> None:
        record = {"action": action, "ticket_number": ticket_number, **details}
        self.actions.append(record)
        self.event("ticket_action", **record)
        if self.store:
            self.safe(self.store.add_ticket_action, action, ticket_number,
                      run_id=self.run_id, source=self.context.source,
                      **self.redactor.clean(details))

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self.event("model_start", model_attempt=str(run_id), messages=[[
            {"role": message.type, "content": message.content} for message in group
        ] for group in messages])

    def on_llm_start(self, serialized, prompts, *, run_id, **kwargs):
        self.event("model_start", model_attempt=str(run_id), prompts=prompts)

    def on_llm_end(self, response, *, run_id, **kwargs):
        outputs, reported_models, usage = [], [], []
        for group in response.generations:
            for generation in group:
                message = getattr(generation, "message", None)
                content = message.content if message is not None else generation.text
                if isinstance(content, list):
                    content = [block.get("text", "") for block in content
                               if isinstance(block, dict) and block.get("type") == "text"]
                outputs.append(content)
                if message is not None:
                    metadata = message.response_metadata
                    reported_models.append(metadata.get("model_name", metadata.get("model")))
                    usage.append(message.usage_metadata)
        self.event("model_end", model_attempt=str(run_id), outputs=outputs,
                   reported_models=reported_models, token_usage=usage)

    def on_llm_error(self, error, *, run_id, **kwargs):
        self.event("model_error", model_attempt=str(run_id), error_type=type(error).__name__,
                   http_status=getattr(error, "status_code", None))


def ticket_event(action: str, ticket_number: int | None, store: TraceStore | None = None,
                 **details) -> None:
    trace = ACTIVE_TRACE.get()
    if trace:
        trace.ticket_action(action, ticket_number, **details)
    elif store:
        try:
            store.add_ticket_action(action, ticket_number, **details)
        except Exception as exc:
            logger.warning("Ticket audit write failed (%s)", type(exc).__name__)


def traced_agent(name: str, agent):
    def invoke(state):
        trace = ACTIVE_TRACE.get()
        started = perf_counter()
        if trace:
            trace.agent = name
            trace.event("agent_start")
        try:
            result = agent(state)
        except Exception as exc:
            if trace:
                trace.event("agent_end", outcome="failure", error_type=type(exc).__name__,
                            duration_ms=round((perf_counter() - started) * 1000, 2))
            raise
        if trace:
            outcome = "failure" if result.get("error") else "degraded" if result.get("degraded") else "success"
            trace.event("agent_end", outcome=outcome,
                        duration_ms=round((perf_counter() - started) * 1000, 2),
                        output={key: value for key, value in result.items()
                                if key not in ("message", "customer_name")})
        return result
    return invoke
