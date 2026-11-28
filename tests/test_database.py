import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from banking_support.database import TicketNumberExhausted, TicketRepository


def test_create_persist_and_update_ticket(repository):
    ticket = repository.create_ticket("request-1", "Aarav", "My card hasn't arrived.")
    assert 100000 <= ticket.ticket_number <= 999999
    assert ticket.status == "Unresolved"
    reopened = TicketRepository(repository.database_path)
    assert reopened.get_ticket(ticket.ticket_number) == ticket
    assert reopened.update_status(ticket.ticket_number, "In Progress")
    assert repository.get_ticket(ticket.ticket_number).status == "In Progress"
    assert reopened.update_status(ticket.ticket_number, "Resolved")
    assert len(repository.list_tickets("Resolved")) == 1
    assert not repository.list_tickets("Unresolved")


def test_replaying_request_does_not_duplicate_or_reset_status(repository):
    original = repository.create_ticket("same-request", "Priya", "Card issue")
    repository.update_status(original.ticket_number, "Resolved")
    replayed = repository.create_ticket("same-request", "Priya", "Card issue")
    assert replayed.ticket_number == original.ticket_number
    assert replayed.status == "Resolved"
    assert len(repository.list_tickets()) == 1


def test_concurrent_replay_creates_one_ticket(repository):
    with ThreadPoolExecutor(max_workers=4) as executor:
        tickets = list(executor.map(
            lambda _: repository.create_ticket("shared-request", "Aarav", "Card issue"),
            range(4),
        ))
    assert len({ticket.ticket_number for ticket in tickets}) == 1
    assert len(repository.list_tickets()) == 1


def test_number_collision_retries(repository, monkeypatch):
    choices = iter([12, 12, 13])
    monkeypatch.setattr("banking_support.database.secrets.randbelow", lambda _: next(choices))
    first = repository.create_ticket("first", "", "Issue one")
    second = repository.create_ticket("second", "", "Issue two")
    assert first.ticket_number == 100012
    assert second.ticket_number == 100013


def test_collision_exhaustion_is_bounded(repository, monkeypatch):
    monkeypatch.setattr("banking_support.database.secrets.randbelow", lambda _: 12)
    repository.create_ticket("first", "", "Issue one")
    with pytest.raises(TicketNumberExhausted):
        repository.create_ticket("second", "", "Issue two")
    assert len(repository.list_tickets()) == 1


def test_samples_preserve_updates_and_are_idempotent(repository):
    assert repository.load_sample_tickets() == 2
    repository.update_status(650932, "In Progress")
    assert repository.load_sample_tickets() == 0
    assert repository.get_ticket(650932).status == "In Progress"


def test_samples_do_not_overwrite_number_conflicts(repository, monkeypatch):
    monkeypatch.setattr("banking_support.database.secrets.randbelow", lambda _: 550932)
    real_ticket = repository.create_ticket("real-request", "Real customer", "Real complaint")
    assert repository.load_sample_tickets() == 1
    assert repository.get_ticket(650932) == real_ticket


def test_parameterized_storage_and_invalid_status(repository):
    text = "'); DROP TABLE support_tickets; --"
    ticket = repository.create_ticket("sql-like-input", text, text)
    assert repository.get_ticket(ticket.ticket_number).message == text
    with pytest.raises(ValueError):
        repository.update_status(ticket.ticket_number, "Deleted")
    assert not repository.update_status(999999, "Resolved")
    assert len(repository.list_tickets()) == 1


def test_database_rejects_invalid_ticket_number(repository):
    with sqlite3.connect(repository.database_path) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO support_tickets VALUES (?, ?, ?, ?, ?, ?, ?)",
                (12345, "bad", "Name", "Issue", "Unresolved", "now", "now"),
            )
