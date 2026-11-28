"""Copy BankCare SQLite data to a new PostgreSQL schema without changing the app.

Dry run: python -m scripts.migrate_sqlite_to_postgres --source data/support.db --dry-run
Copy: set POSTGRES_DSN, then run the same command without --dry-run.
"""

import argparse
import json
import os
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from banking_support.config import PROJECT_ROOT, load_settings

SCHEMA_FILE = PROJECT_ROOT / "migrations" / "postgresql" / "001_initial.sql"


class MigrationError(ValueError):
    """An actionable preflight or verification failure without row/credential data."""


@dataclass(frozen=True)
class TableSpec:
    name: str
    columns: tuple[str, ...]
    primary_key: tuple[str, ...]
    identity: str | None = None


TABLES = (
    TableSpec("support_tickets", ("ticket_number", "request_id", "customer_name", "message", "status",
                                   "created_at", "updated_at"), ("ticket_number",)),
    TableSpec("execution_runs", ("run_id", "request_id", "session_id", "source", "batch_id", "case_id",
                                 "model", "prompt_version", "started_at", "finished_at", "duration_ms",
                                 "outcome", "category", "sentiment", "ticket_number", "payload"), ("run_id",)),
    TableSpec("trace_events", ("event_id", "run_id", "agent", "kind", "occurred_at", "payload"),
              ("event_id",), "event_id"),
    TableSpec("ticket_actions", ("action_id", "run_id", "source", "ticket_number", "action", "occurred_at",
                                 "payload"), ("action_id",), "action_id"),
    TableSpec("evaluation_batches", ("batch_id", "created_at", "finished_at", "status", "dataset_version",
                                     "model", "judge_model", "planned_count", "summary"), ("batch_id",)),
    TableSpec("evaluation_cases", ("batch_id", "case_id", "result"), ("batch_id", "case_id")),
    TableSpec("response_feedback", ("feedback_id", "run_id", "session_id", "rating", "note", "reviewed",
                                    "updated_at"), ("feedback_id",), "feedback_id"),
)


def validate_options(schema: str, batch_size: int) -> None:
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", schema) or schema in ("public", "information_schema") or schema.startswith("pg_"):
        raise MigrationError("Use a new schema name: lowercase letters, digits, underscores; no public or system schemas.")
    if not 1 <= batch_size <= 10000:
        raise MigrationError("Batch size must be between 1 and 10,000.")


@contextmanager
def source_snapshot(source: Path):
    """A single read transaction gives every table the same SQLite snapshot."""
    source = source.resolve()
    if not source.is_file():
        raise MigrationError("SQLite source file does not exist. No database was created.")
    connection = sqlite3.connect(source.as_uri() + "?mode=ro", uri=True, isolation_level=None)
    try:
        connection.execute("PRAGMA query_only=ON")
        connection.execute("BEGIN")
        yield connection
    finally:
        connection.rollback()
        connection.close()


def inspect_source(connection: sqlite3.Connection) -> dict:
    names = {row[0] for row in connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT GLOB 'sqlite_*'"
    )}
    supported = {table.name for table in TABLES}
    if names - supported:
        raise MigrationError("Source contains unsupported tables. This utility supports only the seven BankCare tables.")
    if not names:
        raise MigrationError("No BankCare tables were found in the source database.")
    counts, sequences = {}, {}
    for table in TABLES:
        if table.name not in names:
            counts[table.name] = 0
            continue
        # These identifiers are exclusively from the fixed TABLES allowlist.
        fields = connection.execute(f'PRAGMA table_info("{table.name}")').fetchall()
        columns = {field[1] for field in fields}
        primary_key = tuple(field[1] for field in sorted(fields, key=lambda field: field[5]) if field[5])
        if columns != set(table.columns) or primary_key != table.primary_key:
            raise MigrationError(f"Source schema differs from this migration's supported version: {table.name}.")
        counts[table.name] = connection.execute(f'SELECT COUNT(*) FROM "{table.name}"').fetchone()[0]
        null_keys = " OR ".join(f'"{column}" IS NULL' for column in table.primary_key)
        if connection.execute(f'SELECT 1 FROM "{table.name}" WHERE {null_keys} LIMIT 1').fetchone():
            raise MigrationError(f"Source has a null primary key in {table.name}.")
        if table.identity:
            maximum = connection.execute(f'SELECT MAX("{table.identity}") FROM "{table.name}"').fetchone()[0]
            has_sequence = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sqlite_sequence'"
            ).fetchone()
            sequence = connection.execute("SELECT seq FROM sqlite_sequence WHERE name=?", (table.name,)).fetchone() if has_sequence else None
            sequences[table.name] = max(0, maximum or 0, sequence[0] if sequence else 0)
    return {"row_counts": counts, "present_tables": sorted(names),
            "missing_source_tables": sorted(supported - names), "sequence_high_watermarks": sequences}


def batches(connection: sqlite3.Connection, table: TableSpec, batch_size: int):
    columns = ", ".join(f'"{column}"' for column in table.columns)
    cursor = connection.execute(f'SELECT {columns} FROM "{table.name}"')
    try:
        while rows := cursor.fetchmany(batch_size):
            yield rows
    finally:
        cursor.close()


def verify_batch(destination, sql, qualified_table, table: TableSpec, rows: list[tuple]) -> None:
    key_indices = [table.columns.index(column) for column in table.primary_key]
    wanted = {tuple(row[index] for index in key_indices): tuple(row) for row in rows}
    if len(wanted) != len(rows):
        raise MigrationError(f"Duplicate primary keys in source table {table.name}.")
    key_columns = sql.SQL(", ").join(map(sql.Identifier, table.primary_key))
    placeholders = sql.SQL(", ").join(sql.Placeholder() for _ in table.primary_key)
    predicates = sql.SQL(", ").join(sql.SQL("({})").format(placeholders) for _ in rows)
    query = sql.SQL("SELECT {} FROM {} WHERE ({}) IN ({})").format(
        sql.SQL(", ").join(map(sql.Identifier, table.columns)), qualified_table, key_columns, predicates)
    values = [row[index] for row in rows for index in key_indices]
    copied = destination.execute(query, values).fetchall()
    if len(copied) != len(rows) or any(
        wanted.get(tuple(row[index] for index in key_indices)) != tuple(row) for row in copied
    ):
        raise MigrationError(f"Copied row verification failed for {table.name}; nothing will be committed.")


def copy_snapshot(source: sqlite3.Connection, destination, report: dict, schema: str,
                  batch_size: int) -> None:
    from psycopg import sql

    destination.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    destination.execute(sql.SQL("SET LOCAL search_path TO {}, pg_catalog").format(sql.Identifier(schema)))
    # This is a repository-owned SQL file; no user content is interpolated into it.
    destination.execute(SCHEMA_FILE.read_text(encoding="utf-8"), prepare=False)
    for table in TABLES:
        qualified = sql.Identifier(schema, table.name)
        if table.name in report["present_tables"]:
            insert = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
                qualified, sql.SQL(", ").join(map(sql.Identifier, table.columns)),
                sql.SQL(", ").join(sql.Placeholder() for _ in table.columns),
            )
            for rows in batches(source, table, batch_size):
                with destination.cursor() as cursor:
                    cursor.executemany(insert, rows)
                verify_batch(destination, sql, qualified, table, rows)
        count = destination.execute(sql.SQL("SELECT COUNT(*) FROM {}").format(qualified)).fetchone()[0]
        if count != report["row_counts"][table.name]:
            raise MigrationError(f"Row-count verification failed for {table.name}; nothing will be committed.")
        if table.identity:
            high_watermark = report["sequence_high_watermarks"].get(table.name, 0)
            destination.execute(
                "SELECT pg_catalog.setval(pg_catalog.pg_get_serial_sequence(%s, %s), %s, %s)",
                (qualified.as_string(destination), table.identity, high_watermark or 1, high_watermark > 0),
            )


def migrate(source: str | Path, dsn: str | None = None, *, schema: str = "bankcare",
            batch_size: int = 1000, dry_run: bool = False) -> dict:
    """Commit schema/data together only after every copied row has been checked."""
    validate_options(schema, batch_size)
    with source_snapshot(Path(source)) as snapshot:
        report = inspect_source(snapshot)
        report.update({"schema": schema, "dry_run": dry_run})
        if dry_run:
            report["status"] = "preflight_passed"
            return report
        if not dsn or not dsn.strip():
            raise MigrationError("Set POSTGRES_DSN in the environment or .env before copying.")
        try:
            import psycopg
        except ImportError:
            raise MigrationError("Install the optional driver: pip install -r requirements-postgres.txt") from None
        # A fresh schema prevents overwrites and avoids sequence effects on existing tables.
        # The connection context commits on success and rolls back schema/data on failure.
        with psycopg.connect(dsn, connect_timeout=10) as destination:
            copy_snapshot(snapshot, destination, report, schema, batch_size)
        report["status"] = "committed_and_verified"
        return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="SQLite file; defaults to DATABASE_PATH or data/support.db.")
    parser.add_argument("--schema", default="bankcare", help="New PostgreSQL schema to create (default: bankcare).")
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--dry-run", action="store_true", help="Inspect SQLite only; never connect to PostgreSQL.")
    args = parser.parse_args(argv)
    try:
        settings = load_settings()  # Loads .env without modifying it.
        report = migrate(args.source or settings.database_path, os.getenv("POSTGRES_DSN"),
                         schema=args.schema, batch_size=args.batch_size, dry_run=args.dry_run)
        print(json.dumps(report, indent=2))  # Counts/metadata only; no DSN or row contents.
        return 0
    except MigrationError as exc:
        print(f"Migration stopped: {exc}")
    except Exception as exc:
        # Server exceptions may contain connection strings, passwords or customer rows.
        # A lost connection during COMMIT can leave an uncertain target outcome.
        print(f"Migration failed ({type(exc).__name__}). No source changes were requested. "
              "Check the target state before retrying; connection and row details were omitted.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
