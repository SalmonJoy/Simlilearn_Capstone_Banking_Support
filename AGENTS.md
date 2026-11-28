# Repository Guidelines

## Project Structure & Module Organization

- `app.py` provides the Streamlit customer chat and support dashboard.
- `banking_support/agents/` contains classifier, feedback, and query handlers. `graph.py` coordinates them; `schemas.py` defines validated output and shared state.
- Keep configuration in `config.py`, OpenRouter integration in `llm.py`, and SQLite operations in `database.py`.
- `tests/` contains offline tests; `scripts/smoke_openrouter.py` checks live integration.
- `banking_support/evaluation/` and `ui/` hold labelled cases, scoring, and LLMOps views. `observability.py` and `redaction.py` manage traces.
- `data/support.db` is generated locally and gitignored.

## Build, Test, and Development Commands

Run these PowerShell commands from the repository root using Python 3.11 or newer:

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements-dev.txt
.venv\Scripts\python.exe -m streamlit run app.py
.venv\Scripts\python.exe -m pytest -q
```

These create the environment, install dependencies, start the UI, and run tests. No build step is required.

After intentional dependency changes, regenerate pins:

```powershell
uv pip compile requirements.in -o requirements.txt --python .venv\Scripts\python.exe
```

Optional: `python -m scripts.smoke_openrouter` checks synthetic data; provider quotas/pricing apply.
`python -m scripts.evaluate` runs three live cases; `--full` runs 24 and `--judge` adds scoring.
`python -m scripts.migrate_sqlite_to_postgres --dry-run` checks migration readiness. Copying needs `requirements-postgres.txt` and `POSTGRES_DSN`; the app stays on SQLite. Run these commands through the virtual environment.

## Coding Style & Naming Conventions

Use four-space indentation, `snake_case` for modules/functions/variables, `PascalCase` for classes, and `UPPER_SNAKE_CASE` for constants. Follow existing imports, annotations, and docstrings. No formatter/linter is configured.

Keep UI logic separate from agents and persistence. Models classify messages and generate acknowledgments; application code allocates ticket numbers, executes parameterized SQL, and reports stored statuses. Preserve request-ID idempotency across retries.

## Testing Guidelines

Use pytest with `test_*.py` files and `test_*` functions. Inject fake model runnables and use temporary SQLite databases for offline tests. Exercise routing, persistence, collisions, retries, and failures; use Streamlit AppTest for UI changes. No numerical coverage threshold is configured. Run relevant tests before submitting.

## Commit & Pull Request Guidelines

Use imperative messages, e.g. `Fix ticket lookup clarification`. Follow the PR template with behavior changes, validation results, linked issues, and UI screenshots. CI tests Ubuntu/Windows; live API checks remain manual.

## Security & Configuration

Preserve existing `.env` files. Support both API-key spellings in `.env.example`; never commit credentials or customer data. Persist only redacted prompt traces; exclude keys, provider error bodies, and internal reasoning. Isolate scenario tickets, distinguish completion from labelled accuracy, and document scoring/configuration changes.
