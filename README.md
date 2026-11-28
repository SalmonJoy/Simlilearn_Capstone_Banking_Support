# BankCare — Banking Customer Support AI Agent

A modular capstone project built with **LangGraph**, **LangChain**, **Streamlit**,
**SQLite**, and **OpenRouter**. Three focused agents classify messages, respond to
feedback, create complaint tickets, and retrieve their latest status.

## Quick start on Windows

Use Python **3.11 or newer**. From the project directory in PowerShell:

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

If Python is not on PATH, supply the full path of your installed interpreter to
`uv venv --python`. The `.python-version` file selects Python 3.11 by default.

The app loads `.env` without overwriting it.
For a fresh checkout, copy `.env.example` to `.env` **only if `.env` is absent**
and replace the example key. Configure:

```dotenv
OPEN_ROUTER_API_KEY=your-key-here
OPENROUTER_MODEL=baidu/ernie-5.5-flash-preview:free
DATABASE_PATH=data/support.db
```

The standard `OPENROUTER_API_KEY` spelling also works and takes priority if both
keys are present. Existing process environment variables override `.env` values.
Relative database paths are resolved from the project directory.

Start the app:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Open **http://localhost:8501**. Activation of the virtual environment is optional.
If you do not use `uv`, the equivalent setup is `python -m venv .venv` followed by
`.venv\Scripts\python.exe -m pip install -r requirements.txt`.

## Try the complete flow

1. Open **Support Dashboard** and click **Load sample tickets**. Ticket `650932`
   starts as `Resolved`; ticket `784521` starts as `Unresolved`. Repeated loading
   preserves existing tickets and status updates. Sample data is never loaded
   automatically and will not replace a real complaint with a conflicting number.
2. Return to **Customer Chat**, optionally enter a name, and try the three examples:

| Message | Route | Result |
| --- | --- | --- |
| Thanks for sorting out my net banking login issue. | Classifier → Feedback Handler | Personalized, model-generated thank-you |
| My debit card replacement still hasn't arrived. | Classifier → Feedback Handler | New unique six-digit ticket, initially `Unresolved` |
| Could you check the status of ticket 650932? | Classifier → Query Handler | Your ticket #650932 is currently marked as: Resolved. |

3. In the dashboard, select the new complaint ticket, change **New status** to
   `In Progress` or `Resolved`, and click **Save status**.
4. Ask chat for that ticket's status. The response reads the updated database value.
5. Ask “What is my ticket status?” without a number, then reply with just the
   six-digit number. The chat remembers that it requested a ticket number.

Each reply has expandable classification, sentiment, and agent-path details.
**Clear chat** clears only the browser session conversation; database tickets persist.
The dashboard works without a configured model key.

## How the agents coordinate

```mermaid
flowchart TD
    Start([User message]) --> Classifier[Classifier Agent]
    Classifier -->|Positive or negative feedback| Feedback[Feedback Handler Agent]
    Classifier -->|Query| Query[Query Handler Agent]
    Classifier -->|Classification failure| Retry[Safe retry response]
    Feedback -->|Positive| ThankYou[LLM thank-you + customer name]
    Feedback -->|Negative| Create[Create Unresolved ticket in SQLite]
    Query -->|Existing ticket request| Lookup[Extract number + read SQLite]
    Query -->|Other message| Scope[Explain supported scope]
    ThankYou --> End([Response])
    Create --> End
    Lookup --> End
    Scope --> End
    Retry --> End
```

The implementation uses a compiled `StateGraph` with explicit conditional edges.
These are coordinated, specialized agents with bounded responsibilities, rather
than autonomous loops. SQL and status updates are ordinary application code;
the model is never allowed to execute SQL or invent ticket statuses.

- **Classifier Agent:** requests schema-validated JSON containing `category`,
  `sentiment`, and `is_ticket_query`. An explicit existing-ticket status question
  takes priority over sentiment. An unresolved complaint, including one phrased
  as a question, becomes negative feedback. Mixed praise and an unresolved
  complaint also becomes negative feedback.
- **Feedback Handler Agent:** adds the optional customer name to a warm thank-you
  and uses the model to generate a short acknowledgment. If generation fails, it
  uses the specified thank-you template. For complaints it first commits a ticket,
  then returns: “We apologize for the inconvenience. A new ticket #[number] has
  been generated, and our team will follow up shortly.”
- **Query Handler Agent:** handles standalone six-digit ticket numbers, asks for
  clarification if missing or ambiguous, and reports unknown tickets clearly.
  Status responses use: “Your ticket #[number] is currently marked as: [status].”
  Other messages receive an explanation of this demo's supported capabilities.

## Code map and interfaces

```text
app.py                         Streamlit chat and support dashboard
banking_support/
    config.py                  .env loading and application settings
    schemas.py                 Pydantic classifier schema and typed graph state
    llm.py                     Shared, configurable ChatOpenRouter model
    graph.py                   Graph construction and SupportAssistant interface
    database.py                SQLite repository and ticket record
    agents/
        classifier.py          Intent/sentiment classification
        feedback.py            Thank-you responses and complaint creation
        query.py               Ticket extraction and status retrieval
scripts/smoke_openrouter.py     Optional live test with disposable synthetic data
tests/                         Offline database, graph, configuration, and UI tests
requirements.in                Direct dependency versions
requirements.txt               Pinned direct and transitive runtime dependencies
requirements-dev.txt           Runtime dependencies plus pytest
data/support.db                Created automatically; excluded from version control
```

The UI-independent entry point is:

```python
from banking_support.config import load_settings
from banking_support.database import TicketRepository
from banking_support.graph import SupportAssistant
from banking_support.llm import create_model

settings = load_settings()
assistant = SupportAssistant(
    TicketRepository(settings.database_path), create_model(settings)
)
result = assistant.handle_message(
    "My debit card replacement still hasn't arrived.",
    customer_name="Aarav",
    request_id="unique-id-for-this-submission",  # optional; generated if absent
)
print(result["response"])
```

`handle_message(message, customer_name="", *, request_id=None,
awaiting_ticket_number=False)` returns the shared `AssistantState` with the response,
classification, sentiment, executed agent path, and any ticket information.
The UI carries only the explicit clarification flag between graph invocations;
old ticket numbers and errors do not leak into later requests. Conversation text
is stored in Streamlit session state, not in a LangGraph checkpoint or chat table.

`TicketRepository` exposes `create_ticket`, `get_ticket`, `list_tickets`,
`update_status`, and `load_sample_tickets`. Tests inject fake model runnables into
`SupportAssistant` while exercising the real graph and database.

## Database and reliability

`support_tickets` contains:

| Column | Purpose |
| --- | --- |
| `ticket_number` | Integer primary key, constrained to `100000–999999` |
| `request_id` | Unique submission identifier for safe retries |
| `customer_name` | Supplied name or `Guest` |
| `message` | Original complaint text |
| `status` | `Unresolved`, `In Progress`, or `Resolved` |
| `created_at`, `updated_at` | ISO timestamps in UTC |

Numbers are allocated in code and uniqueness is enforced by SQLite. Collisions
are retried with a bounded attempt count. Replaying the same request ID reuses
the stored ticket and preserves its current status. A genuinely new submission,
even with identical complaint text, creates a new ticket.

Connections are short-lived, writes are transactional, and queries are
parameterized. The chat's **Retry last message** action retains its request ID.
Failed classification cannot create a ticket. Failed ticket writes never claim
that a ticket was created. Model calls use a 30-second request timeout and one
transport retry; provider-dependent latency can exceed 30 seconds overall.
The 2,048-token response budget also accommodates internal reasoning from free
models. Classification allows one additional attempt for malformed JSON, within
the same two-attempt limit used for transport failures. Authentication failures
and rate limits are returned without automatic retry. User-facing errors and
application logs do not include provider error bodies or keys.

## Tests

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest -q
```

The offline suite covers graph branches, examples, input and schema validation,
unknown/missing/ambiguous numbers, current status lookups, database failures,
thank-you fallback, number collisions, concurrent retries, persistence, safe
sample loading, configuration aliases, and Streamlit rerun/update/retry behavior.
Offline graph tests verify routing with injected classifications; they do not
measure the accuracy of a live model.

To check the actual configured OpenRouter model using the three sample messages:

```powershell
.venv\Scripts\python.exe -m scripts.smoke_openrouter
```

This optional check makes live API calls using synthetic data in a temporary
database. It does not modify application tickets. Calls use the selected model's
pricing and quota; the default is a free model with rate limits.

To intentionally refresh pinned dependencies after changing `requirements.in`:

```powershell
uv pip compile requirements.in -o requirements.txt --python .venv\Scripts\python.exe
```

## Part 2: evaluation, logging, and debugging

The sidebar now also provides **Scenario Lab**, **Evaluation**, and **History & Debug**.
These work with the same local SQLite file; existing support tickets are preserved.

### Scenario Lab and evaluation

- **Scenario Lab:** select one of 24 labelled synthetic cases or enter a custom
  fictional message. Every run uses a disposable SQLite database with sample
  tickets. View the classification, response, executed agents, actual database
  interactions, and redacted model traces. Custom inputs have no accuracy score
  because they have no ground-truth label.
- **Evaluation:** run the three original examples or the balanced 24-case suite
  (eight praise, eight complaints, eight queries). Cases include mixed sentiment,
  complaint questions, all three ticket statuses, unknown/missing/multiple ticket
  numbers, a clarification follow-up, and an unsupported query.
- Enable the **optional LLM judge** only when needed. It scores relevance, empathy,
  and clarity from 1–5 with short evidence. Query empathy is not applicable. Set
  `OPENROUTER_JUDGE_MODEL` to choose another model; otherwise judging uses the
  assistant's model and is clearly labelled as same-model evaluation.

Live runs consume API quota. Before retries, the three-case suite uses four
assistant calls, or seven calls with judging. The full suite uses 32 assistant
calls, or 56 with judging. No judge calls are made during normal chat. Provider
errors or invalid judge output yield unavailable scores, never invented values.

Equivalent CLI commands, from the project root:

```powershell
.venv\Scripts\python.exe -m scripts.evaluate --output data/evaluations/quick.json
.venv\Scripts\python.exe -m scripts.evaluate --full --judge --output data/evaluations/full.json
```

The CLI stores redacted results locally and writes JSON to the requested file
(or stdout without `--output`). Exit status is 0 for passing deterministic QA,
1 for failed cases, and 2 for an execution/configuration error. A missing optional
judge score does not change deterministic pass/fail. Individual case results are
saved as they finish. Interrupted runs retain completed cases and show incomplete
coverage; an abrupt process exit can leave a batch labelled `running`.

### Scoring definitions

Each labelled case includes questions with expected values, observations, and
pass/fail verdicts. Checks cover classification, sentiment, expected routing,
personalization, the exact status response, and database effects.

| Metric | Definition |
| --- | --- |
| Classification/sentiment accuracy | Correct labels divided by all planned cases |
| Routing success | Expected agent path without execution error, divided by planned cases |
| Factual correctness | Cases passing applicable factual/database checks without execution errors, divided by planned cases |
| Case coverage | Saved terminal case results divided by planned cases, including failed executions |
| Case pass rate | Cases passing every deterministic QA check, divided by planned cases |
| QA score | Passed checklist questions divided by questions actually evaluated |
| Judging coverage | Cases with validated LLM scores divided by planned cases |

The confusion matrix includes an `unavailable` prediction column. Unattempted
cases in an interrupted run reduce accuracy/coverage; they are absent from the
matrix. Subjective judge averages exclude unavailable/not-applicable values and
cannot override factual QA failures. Saved reports record the dataset version,
model, prompt version (on each traced execution), and timestamps.

### Persistent history and feedback

**History & Debug** defaults to chat traffic, with source, date, outcome, agent,
and ticket filters. Inspect the redacted original message, response, validated
classification, rendered system/human prompts, model attempts, reported model and
token usage when supplied, agent timings, sanitized failures, and ticket actions.
Dashboard status changes are logged separately. Sandbox actions are explicitly
labelled `scenario` or `evaluation`; their ticket snapshots remain inspectable
after the sandbox database is discarded.

Operational completion is `(success + degraded) / terminal runs`. A template
fallback is `degraded`; an error is `failure`. Started runs without a saved finish
remain `unfinished` and are excluded from that denominator. Agent tables/chart
show success, degraded, and failure counts plus completion/failure rates. These
metrics do not measure classification accuracy on unlabelled chat traffic.

Rate any chat response as helpful/unhelpful and optionally add a note. In
**Feedback review**, inspect and mark feedback reviewed. One current rating is
stored per run/session; changing it returns it to the review queue. Feedback
informs later manual prompt/test revisions; it never automatically changes a
prompt or trains a model. Clearing chat preserves saved history, feedback, and
support tickets.

### Trace privacy and implementation

Tracing is local and uses additive `execution_runs`, `trace_events`, `ticket_actions`,
`evaluation_batches`, `evaluation_cases`, and `response_feedback` tables. Each
invocation has a unique run ID; retried submissions share the ticket request ID.
Telemetry failures do not undo committed tickets. Chat surfaces a warning if some
history could not be saved. Provider exception bodies and internal reasoning
content are excluded.

Redaction masks the supplied customer name, email addresses, common phone/card/
account patterns, credentials, and common PIN/password/OTP patterns before trace
persistence. Structured six-digit ticket IDs remain visible. This is best-effort
masking, not comprehensive PII detection: use synthetic data. Existing complaint
records in `support_tickets` retain their original text as before. History has no
automatic expiration or deletion UI. No external tracing service is enabled by
this feature.

Implementation modules: `banking_support/observability.py`, `redaction.py`,
`evaluation/runner.py`, versioned `evaluation/cases.json`, and `ui/llmops.py`.
`SupportAssistant` accepts an optional `trace_store`; `handle_message` accepts an
optional `RunContext` with session/source/batch/case identifiers. Existing call
signatures remain compatible; results additionally expose `run_id`,
`database_actions`, fallback information, and any `telemetry_warning`.

Run `python -m pytest -q` through the virtual environment for offline trace,
redaction, concurrency, additive schema, scoring, interruption, judge-failure,
sandbox-isolation, and UI tests. Injected classifications verify workflow and QA
behavior; they are not evidence of live model accuracy.

## Troubleshooting and demo boundaries

- **Python not found:** install Python 3.11 or supply its full interpreter path to `uv venv --python`.
- **Missing key:** set either supported key variable in `.env`, then restart Streamlit.
- **Model unavailable, rate limit, or structured-output error:** wait and retry, or
  set `OPENROUTER_MODEL` to an available model supporting JSON-schema structured
  output. Restart after configuration changes to refresh the cached model.
- **Ticket not found:** load samples explicitly for `650932`, or use the actual
  number generated for your complaint.
- **Database unavailable:** verify the database directory is writable and the file
  is not locked by another application. Back up the database before manual edits.

This is an unauthenticated **local capstone demo**, with a shared support dashboard
and ticket lookup by number. Run it with synthetic data. It does not connect to a
bank, authenticate customers, send notifications, or provide banking advice.
“Our team will follow up” is the requested demo response; actual follow-up is
represented by manually updating the ticket in the dashboard.

Names, complaints, and tickets persist in the local SQLite file. Customer messages
are sent to OpenRouter for classification and positive-response generation. The
default is `baidu/ernie-5.5-flash-preview:free`, verified with JSON-schema output
and reasoning disabled for this small classification task. The `openrouter/free`
router is also configurable, but live checks encountered models that consumed
their output budgets on reasoning without returning JSON. Other models keep
their own default reasoning settings. Wording, availability, and classification
accuracy can vary. No paid model fallback is configured. Secrets, virtual
environments, and the database are gitignored.

## Optional SQLite-to-PostgreSQL migration

`scripts/migrate_sqlite_to_postgres.py` copies the existing BankCare schema and
data into PostgreSQL for a future switch. **It does not change the running app's
backend:** `TicketRepository` and `TraceStore` still use SQLite. A PostgreSQL
repository/trace-store adapter is a separate implementation step before cutover;
setting `POSTGRES_DSN` alone does not switch the app.
The future adapter must qualify table names with the chosen schema (for example
`bankcare.support_tickets`) or explicitly configure its connection search path.

The migration covers all seven tables: tickets, execution runs, trace events,
ticket actions, evaluation batches/cases, and response feedback. IDs, request IDs,
relationships, Unicode text, timestamps, and serialized JSON are preserved.
PostgreSQL timestamps and JSON payload columns intentionally remain `TEXT` to
retain the current storage format. See the target DDL in
[`migrations/postgresql/001_initial.sql`](migrations/postgresql/001_initial.sql).

### Preflight and copy

1. Stop Streamlit and other writers for the final migration, back up the SQLite
   database using SQLite's backup facility, and create a PostgreSQL database.
   The script creates a **new schema**, defaulting to `bankcare`, inside that
   database; it does not create the database itself.
2. Inspect the source without connecting to PostgreSQL or installing its driver:

   ```powershell
   .venv\Scripts\python.exe -m scripts.migrate_sqlite_to_postgres --source data/support.db --dry-run
   ```

3. Install the optional driver:

   ```powershell
   uv pip install --python .venv\Scripts\python.exe -r requirements-postgres.txt
   ```

4. Privately add `POSTGRES_DSN` to `.env` or your process environment. Use a libpq
   connection string/URL for your actual database, including TLS settings where
   appropriate. Do not commit this value or pass a password on the command line.
5. Run the copy:

   ```powershell
   .venv\Scripts\python.exe -m scripts.migrate_sqlite_to_postgres --source data/support.db --schema bankcare
   ```

Omit `--source` to use the existing `DATABASE_PATH` setting. Explicit source paths
are relative to the current working directory. `--batch-size` defaults to 1,000
and accepts 1–10,000 rows. Output contains table counts and migration metadata,
never connection strings or customer rows.

### Guarantees and boundaries

- Opens SQLite read-only and reads all tables from one transaction snapshot.
  Later SQLite writes are not included; stopping writers avoids losing new
  changes during a future cutover.
- Refuses an existing target schema. There is no overwrite, truncate, upsert,
  or merge mode. After a successful migration, rerunning with the same schema
  fails; choose a new schema for an intentional new snapshot.
- Creates schema/tables and copies rows in one PostgreSQL transaction. Every
  batch is checked field by field, and final row counts are verified before
  committing. Ordinary failures roll back the new schema and all copied data.
  If the connection fails during commit, inspect the target before retrying
  because the commit outcome can be uncertain.
- Preserves original event/action/feedback IDs and advances identity sequences
  beyond SQLite's previous AUTOINCREMENT high-water marks, including deleted IDs.
- Supports early databases with only a subset of the seven known tables:
  missing tables are created empty and identified in the report. Rejects unknown
  tables, changed columns/primary keys, and null primary keys instead of silently
  dropping or guessing schema changes. Custom indexes/triggers are not copied.
- A dry run checks source structure/counts, not PostgreSQL connectivity or every
  target type/constraint. Data incompatible with PostgreSQL (for example NUL bytes
  in text) causes the copy to fail and roll back.

The original SQLite database remains the rollback source. This is a snapshot
migration, not ongoing replication. Once a future PostgreSQL application starts
accepting writes, those changes will need explicit reconciliation to roll back.

### Migration tests

The normal offline suite tests source preflight without requiring PostgreSQL.
Real migration tests are opt-in:

```powershell
# Point BANKCARE_TEST_POSTGRES_DSN at a disposable test PostgreSQL database.
.venv\Scripts\python.exe -m pytest -q tests/test_postgres_migration.py
```

Those tests create uniquely named schemas, verify they did not already exist,
and remove only their test schemas afterward. They verify complete copying,
Unicode/JSON preservation, identity sequences, existing-schema refusal, rollback,
and partial-source handling. Without the test DSN or optional driver, the live
tests are skipped. GitHub Actions also runs them against a disposable PostgreSQL
17 service; no production credentials or OpenRouter calls are involved.

## Contributing and GitHub setup

Read [AGENTS.md](AGENTS.md) for module conventions, testing, and contribution guidance.
GitHub Actions runs the offline suite on Python 3.11 for Ubuntu and Windows on
pushes and pull requests. No OpenRouter credentials are needed for CI. Live model
checks and evaluations are deliberately manual. A separate CI job tests the
optional PostgreSQL migration against a disposable database service.

To publish an existing local checkout, create an empty GitHub repository without
initializing a README, then substitute its URL below:

```powershell
git remote add origin https://github.com/YOUR_USERNAME/bankcare-langgraph.git
git push -u origin main
```

Check `git status` before pushing. `.env`, Streamlit secrets, local databases,
evaluation reports under `data/`, virtual environments, and the local course
brief are excluded. `.env.example` contains placeholders and is committed.

References: [LangGraph routing workflows](https://docs.langchain.com/oss/python/langgraph/workflows-agents),
[LangChain OpenRouter integration](https://docs.langchain.com/oss/python/integrations/chat/openrouter),
[OpenRouter Free Models Router](https://openrouter.ai/openrouter/free),
[OpenRouter reasoning controls](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens).
