"""SQLite operations. Agents never generate or execute SQL themselves."""

import secrets
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

from banking_support.schemas import TICKET_STATUSES, TicketStatus
from banking_support.database_time import utc_now
from banking_support.observability import ticket_event


class TicketNumberExhausted(RuntimeError):
    """No unused number was found within the bounded allocation attempts."""


@dataclass(frozen=True)
class Ticket:
    ticket_number: int
    request_id: str
    customer_name: str
    message: str
    status: TicketStatus
    created_at: str
    updated_at: str

    def to_dict(self) -> dict:
        return asdict(self)


class TicketRepository:
    """Open a fresh, short-lived connection per operation for Streamlit threads."""

    def __init__(self, database_path: str | Path, *, audit_store=None):
        self.database_path = Path(database_path)
        self.audit_store = audit_store
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            with connection:  # Commit on success, roll back on exceptions.
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS support_tickets (
                    ticket_number INTEGER PRIMARY KEY
                        CHECK (ticket_number BETWEEN 100000 AND 999999),
                    request_id TEXT NOT NULL UNIQUE,
                    customer_name TEXT NOT NULL,
                    message TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'Unresolved'
                        CHECK (status IN ('Unresolved', 'In Progress', 'Resolved')),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )"""
            )

    def create_ticket(self, request_id: str, customer_name: str, message: str) -> Ticket:
        """Allocate and save once. Replaying a request returns its original ticket."""
        try:
            ticket, created = self._create_ticket_record(request_id, customer_name, message)
        except (sqlite3.Error, TicketNumberExhausted):
            ticket_event("create_failed", None, self.audit_store)
            raise
        ticket_event("created" if created else "reused", ticket.ticket_number,
                     self.audit_store, status=ticket.status)
        return ticket

    def _create_ticket_record(self, request_id: str, customer_name: str,
                              message: str) -> tuple[Ticket, bool]:
        with self._connection() as connection:
            existing = connection.execute(
                "SELECT * FROM support_tickets WHERE request_id = ?", (request_id,)
            ).fetchone()
            if existing:
                return Ticket(**dict(existing)), False

            for _ in range(100):
                number = secrets.randbelow(900000) + 100000
                timestamp = utc_now()
                try:
                    connection.execute(
                        """INSERT INTO support_tickets
                        (ticket_number, request_id, customer_name, message, status,
                         created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (number, request_id, customer_name or "Guest", message,
                         "Unresolved", timestamp, timestamp),
                    )
                except sqlite3.IntegrityError:
                    # Another request may have chosen this number, or another
                    # thread may already have committed this same request ID.
                    existing = connection.execute(
                        "SELECT * FROM support_tickets WHERE request_id = ?", (request_id,)
                    ).fetchone()
                    if existing:
                        return Ticket(**dict(existing)), False
                    if connection.execute(
                        "SELECT 1 FROM support_tickets WHERE ticket_number = ?", (number,)
                    ).fetchone():
                        continue
                    raise
                return Ticket(number, request_id, customer_name or "Guest", message,
                              "Unresolved", timestamp, timestamp), True
        raise TicketNumberExhausted("Ticket allocation attempts exhausted.")

    def get_ticket(self, ticket_number: int) -> Ticket | None:
        try:
            with self._connection() as connection:
                row = connection.execute(
                    "SELECT * FROM support_tickets WHERE ticket_number = ?", (ticket_number,)
                ).fetchone()
        except sqlite3.Error:
            ticket_event("lookup_failed", ticket_number, self.audit_store)
            raise
        ticket = Ticket(**dict(row)) if row else None
        ticket_event("found" if ticket else "not_found", ticket_number, self.audit_store,
                     status=ticket.status if ticket else None)
        return ticket

    def list_tickets(self, status: TicketStatus | None = None) -> list[Ticket]:
        with self._connection() as connection:
            if status:
                rows = connection.execute(
                    "SELECT * FROM support_tickets WHERE status = ? ORDER BY created_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM support_tickets ORDER BY created_at DESC"
                ).fetchall()
            return [Ticket(**dict(row)) for row in rows]

    def update_status(self, ticket_number: int, status: TicketStatus) -> bool:
        if status not in TICKET_STATUSES:
            raise ValueError("Unsupported ticket status.")
        with self._connection() as connection:
            previous = connection.execute(
                "SELECT status FROM support_tickets WHERE ticket_number = ?", (ticket_number,)
            ).fetchone()
            cursor = connection.execute(
                "UPDATE support_tickets SET status = ?, updated_at = ? WHERE ticket_number = ?",
                (status, utc_now(), ticket_number),
            )
            updated = cursor.rowcount == 1
        ticket_event("updated" if updated else "update_not_found", ticket_number,
                     self.audit_store, previous_status=previous["status"] if previous else None,
                     status=status)
        return updated

    def load_sample_tickets(self) -> int:
        """Explicit demo action; never overwrite complaints or status updates."""
        samples = (
            (650932, "demo-650932", "Aarav", "Net banking login issue", "Resolved"),
            (784521, "demo-784521", "Priya", "Debit card replacement delayed", "Unresolved"),
        )
        inserted = 0
        actions = []
        with self._connection() as connection:
            for number, request_id, name, message, status in samples:
                timestamp = utc_now()
                cursor = connection.execute(
                    """INSERT INTO support_tickets
                    (ticket_number, request_id, customer_name, message, status,
                     created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT DO NOTHING""",
                    (number, request_id, name, message, status, timestamp, timestamp),
                )
                inserted += cursor.rowcount
                if cursor.rowcount:
                    actions.append((number, status))
        for number, status in actions:
            ticket_event("sample_loaded", number, self.audit_store, status=status)
        return inserted
