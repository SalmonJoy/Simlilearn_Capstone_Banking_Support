"""SQLite preflight tests plus opt-in, real PostgreSQL migration tests."""

import os
import sqlite3
import sys
from uuid import uuid4

import pytest
from langchain_core.runnables import RunnableLambda

from banking_support.database import TicketRepository
from banking_support.graph import SupportAssistant
from banking_support.observability import TraceStore
from scripts.migrate_sqlite_to_postgres import (
    TABLES, MigrationError, inspect_source, main, migrate, source_snapshot,
)


@pytest.fixture
def migration_source(tmp_path):
    path = tmp_path / "source #1.db"
    repository = TicketRepository(path)
    store = TraceStore(path)
    assistant = SupportAssistant(repository, RunnableLambda(lambda _: "Thank you"),
                                 RunnableLambda(lambda _: {
                                     "category": "negative_feedback", "sentiment": "negative",
                                     "is_ticket_query": False,
                                 }), trace_store=store)
    result = assistant.handle_message("My card hasn't arrived. नमस्ते — '); DROP TABLE x; --", "Demo")
    store.save_feedback(result["run_id"], "session-1", "unhelpful", "Please review.")
    store.create_batch("batch-1", "1.0", "test-model", None, 2)
    store.save_case("batch-1", "case-A", {"nested": {"unicode": "नमस्ते"}, "null": None})
    store.save_case("batch-1", "case-a", {"value": "O'Reilly"})
    store.finish_batch("batch-1", "completed", {"coverage": 1.0})
    # Equivalent to previously allocating then deleting high IDs: migration
    # must preserve SQLite AUTOINCREMENT's high-water mark, not only MAX(id).
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE sqlite_sequence SET seq=1000")
    return path


def test_dry_run_covers_all_tables_without_postgres_driver(migration_source, monkeypatch):
    before = migration_source.read_bytes()
    monkeypatch.setitem(sys.modules, "psycopg", None)
    report = migrate(migration_source, dry_run=True)
    assert report["status"] == "preflight_passed"
    assert report["row_counts"]["support_tickets"] == 1
    assert report["row_counts"]["evaluation_cases"] == 2
    assert report["missing_source_tables"] == []
    assert report["sequence_high_watermarks"]["trace_events"] == 1000
    assert migration_source.read_bytes() == before


def test_read_only_source_and_missing_file(tmp_path, migration_source):
    missing = tmp_path / "missing.db"
    with pytest.raises(MigrationError, match="does not exist"):
        migrate(missing, dry_run=True)
    assert not missing.exists()
    with source_snapshot(migration_source) as connection:
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("DELETE FROM support_tickets")


def test_partial_source_creates_zero_counts_for_missing_tables(tmp_path):
    path = tmp_path / "tickets-only.db"
    TicketRepository(path).create_ticket("request", "Demo", "Card delayed")
    report = migrate(path, dry_run=True)
    assert report["present_tables"] == ["support_tickets"]
    assert len(report["missing_source_tables"]) == 6


def test_snapshot_stays_consistent_while_source_is_updated(migration_source):
    with source_snapshot(migration_source) as connection:
        original = inspect_source(connection)["row_counts"]["support_tickets"]
        TicketRepository(migration_source).create_ticket("later-request", "Demo", "Another issue")
        assert inspect_source(connection)["row_counts"]["support_tickets"] == original


def test_unknown_tables_and_changed_columns_are_rejected(migration_source):
    with sqlite3.connect(migration_source) as connection:
        connection.execute("CREATE TABLE custom_data(value TEXT)")
    with pytest.raises(MigrationError, match="unsupported tables"):
        migrate(migration_source, dry_run=True)
    with sqlite3.connect(migration_source) as connection:
        connection.execute("DROP TABLE custom_data")
        connection.execute("ALTER TABLE support_tickets ADD COLUMN extra TEXT")
    with pytest.raises(MigrationError, match="Source schema differs"):
        migrate(migration_source, dry_run=True)


def test_null_sqlite_text_primary_key_is_rejected(migration_source):
    with sqlite3.connect(migration_source) as connection:
        connection.execute("UPDATE execution_runs SET run_id=NULL")
    with pytest.raises(MigrationError, match="null primary key"):
        migrate(migration_source, dry_run=True)


@pytest.mark.parametrize("schema,batch_size", [
    ("public", 1000), ("pg_test", 1000), ("bad; DROP SCHEMA public", 1000),
    ("bankcare", 0), ("bankcare", 10001),
])
def test_invalid_options_are_rejected(migration_source, schema, batch_size):
    with pytest.raises(MigrationError):
        migrate(migration_source, dry_run=True, schema=schema, batch_size=batch_size)


def test_missing_dsn_has_actionable_error(migration_source):
    with pytest.raises(MigrationError, match="POSTGRES_DSN"):
        migrate(migration_source)


def test_cli_output_contains_counts_not_rows_or_credentials(migration_source, capsys):
    assert main(["--source", str(migration_source), "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "row_counts" in output
    assert "card hasn't" not in output and "नमस्ते" not in output


def test_cli_sanitizes_unexpected_errors(migration_source, monkeypatch, capsys):
    def fail(*_args, **_kwargs):
        raise RuntimeError("postgresql://user:private-password@host/db; private customer")
    monkeypatch.setattr("scripts.migrate_sqlite_to_postgres.migrate", fail)
    assert main(["--source", str(migration_source)]) == 1
    output = capsys.readouterr().out
    assert "private-password" not in output and "private customer" not in output
    assert "RuntimeError" in output


@pytest.fixture
def postgres_target():
    dsn = os.environ.get("BANKCARE_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("Set BANKCARE_TEST_POSTGRES_DSN to a disposable PostgreSQL instance.")
    psycopg = pytest.importorskip("psycopg")
    from psycopg import sql
    schema = "bankcare_test_" + uuid4().hex
    with psycopg.connect(dsn, autocommit=True) as connection:
        assert connection.execute("SELECT 1 FROM pg_namespace WHERE nspname=%s", (schema,)).fetchone() is None
    try:
        yield dsn, schema
    finally:
        # Only a verified-new, randomly named test schema may be removed.
        assert schema.startswith("bankcare_test_") and len(schema) == 46
        with psycopg.connect(dsn, autocommit=True) as connection:
            connection.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))


@pytest.mark.postgres
def test_real_postgres_copy_preserves_all_rows_constraints_and_sequences(migration_source, postgres_target):
    import psycopg
    from psycopg import sql
    dsn, schema = postgres_target
    before = migration_source.read_bytes()
    report = migrate(migration_source, dsn, schema=schema, batch_size=1)
    assert report["status"] == "committed_and_verified"
    assert migration_source.read_bytes() == before
    with source_snapshot(migration_source) as source, psycopg.connect(dsn) as destination:
        for table in TABLES:
            columns = sql.SQL(", ").join(map(sql.Identifier, table.columns))
            copied = destination.execute(sql.SQL("SELECT {} FROM {}").format(
                columns, sql.Identifier(schema, table.name))).fetchall()
            original = source.execute(f'SELECT * FROM "{table.name}"').fetchall()
            assert set(copied) == set(original)
            if table.identity:
                sequence = destination.execute("SELECT pg_get_serial_sequence(%s,%s)",
                    (sql.Identifier(schema, table.name).as_string(destination), table.identity)).fetchone()[0]
                assert destination.execute("SELECT nextval(%s::regclass)", (sequence,)).fetchone()[0] == 1001
        ticket = destination.execute(sql.SQL("SELECT request_id FROM {} LIMIT 1").format(
            sql.Identifier(schema, "support_tickets"))).fetchone()[0]
        with pytest.raises(psycopg.errors.UniqueViolation):
            destination.execute(sql.SQL("INSERT INTO {} VALUES (%s,%s,%s,%s,%s,%s,%s)").format(
                sql.Identifier(schema, "support_tickets")), (999999, ticket, "Demo", "Issue", "Unresolved", "now", "now"))


@pytest.mark.postgres
def test_existing_target_schema_is_never_overwritten(migration_source, postgres_target):
    import psycopg
    dsn, schema = postgres_target
    migrate(migration_source, dsn, schema=schema)
    with pytest.raises(psycopg.errors.DuplicateSchema):
        migrate(migration_source, dsn, schema=schema)


@pytest.mark.postgres
def test_failure_rolls_back_new_schema_and_all_rows(migration_source, postgres_target, monkeypatch):
    import psycopg
    dsn, schema = postgres_target
    def fail(*_args, **_kwargs):
        raise MigrationError("Injected verification failure")
    monkeypatch.setattr("scripts.migrate_sqlite_to_postgres.verify_batch", fail)
    with pytest.raises(MigrationError, match="verification failure"):
        migrate(migration_source, dsn, schema=schema)
    with psycopg.connect(dsn) as connection:
        assert connection.execute("SELECT 1 FROM pg_namespace WHERE nspname=%s", (schema,)).fetchone() is None


@pytest.mark.postgres
def test_partial_source_creates_empty_trace_tables(tmp_path, postgres_target):
    import psycopg
    from psycopg import sql
    path = tmp_path / "early.db"
    TicketRepository(path).create_ticket("early", "Demo", "Issue")
    dsn, schema = postgres_target
    migrate(path, dsn, schema=schema)
    with psycopg.connect(dsn) as connection:
        for name in ("trace_events", "ticket_actions", "response_feedback"):
            assert connection.execute(sql.SQL("SELECT COUNT(*) FROM {}").format(sql.Identifier(schema, name))).fetchone()[0] == 0
            sequence = connection.execute("SELECT pg_get_serial_sequence(%s,%s)",
                (sql.Identifier(schema, name).as_string(connection),
                 next(table.identity for table in TABLES if table.name == name))).fetchone()[0]
            assert connection.execute("SELECT nextval(%s::regclass)", (sequence,)).fetchone()[0] == 1
