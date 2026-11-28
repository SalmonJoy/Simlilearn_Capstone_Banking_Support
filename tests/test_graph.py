import sqlite3

import pytest
from langchain_core.runnables import RunnableLambda

from banking_support.graph import SupportAssistant
from banking_support.schemas import Classification


def test_positive_feedback_example(assistant_factory, repository):
    assistant = assistant_factory("positive_feedback", "positive", False)
    result = assistant.handle_message("Thanks for sorting out my net banking login issue.", "Aarav")
    assert result["category"] == "positive_feedback"
    assert result["agent_path"] == ["Classifier", "Feedback Handler"]
    assert result["response"] == "Thank you for your kind words, Aarav! We're happy we could help."
    assert repository.list_tickets() == []


def test_negative_feedback_example_and_replay(assistant_factory, repository):
    assistant = assistant_factory("negative_feedback", "negative", False)
    first = assistant.handle_message("My debit card replacement still hasn't arrived.",
                                     "Priya", request_id="complaint")
    second = assistant.handle_message("My debit card replacement still hasn't arrived.",
                                      "Priya", request_id="complaint")
    ticket = repository.get_ticket(first["ticket_number"])
    assert ticket.status == "Unresolved"
    assert first["ticket_number"] == second["ticket_number"]
    assert first["response"] == (
        f"We apologize for the inconvenience. A new ticket #{ticket.ticket_number} "
        "has been generated, and our team will follow up shortly."
    )
    assert first["agent_path"] == ["Classifier", "Feedback Handler"]
    assert len(repository.list_tickets()) == 1


def test_query_example_reads_live_status(assistant_factory, repository):
    repository.load_sample_tickets()
    assistant = assistant_factory()
    result = assistant.handle_message("Could you check the status of ticket 650932?")
    assert result["response"] == "Your ticket #650932 is currently marked as: Resolved."
    assert result["agent_path"] == ["Classifier", "Query Handler"]
    repository.update_status(650932, "In Progress")
    updated = assistant.handle_message("Status of ticket #650932?")
    assert updated["response"] == "Your ticket #650932 is currently marked as: In Progress."


@pytest.mark.parametrize("message", ["What is my ticket status?", "Ticket 12345?", "Ticket 1234567?"])
def test_missing_or_invalid_ticket_number(assistant_factory, message):
    result = assistant_factory().handle_message(message)
    assert result["awaiting_ticket_number"]
    assert "six-digit" in result["response"]


def test_ticket_clarification_follow_up(assistant_factory, repository):
    repository.load_sample_tickets()
    assistant = assistant_factory()
    result = assistant.handle_message("650932", awaiting_ticket_number=True)
    assert result["ticket_status"] == "Resolved"
    assert not result["awaiting_ticket_number"]


def test_multiple_ticket_numbers_require_one(assistant_factory):
    result = assistant_factory().handle_message("Status of tickets 650932 and 784521?")
    assert result["awaiting_ticket_number"]
    assert "one six-digit" in result["response"]


def test_repeated_same_number_is_unambiguous(assistant_factory, repository):
    repository.load_sample_tickets()
    result = assistant_factory().handle_message("Ticket 650932, I mean #650932")
    assert result["ticket_status"] == "Resolved"


def test_unknown_ticket_and_other_query(assistant_factory, repository):
    unknown = assistant_factory().handle_message("Status of ticket 999999?")
    assert "couldn't find ticket #999999" in unknown["response"]
    other = assistant_factory(is_ticket_query=False).handle_message("What are your opening hours?")
    assert "six-digit ticket number" in other["response"]
    assert not repository.list_tickets()


@pytest.mark.parametrize("output", [
    RuntimeError("provider error must stay private"),
    {"category": "made_up", "sentiment": "neutral", "is_ticket_query": False},
    {"category": "negative_feedback", "sentiment": "negative", "is_ticket_query": True},
    {"category": "query", "sentiment": "neutral", "is_ticket_query": "true"},
])
def test_classification_failure_does_not_create_ticket(assistant_factory, repository, output):
    result = assistant_factory(classification=output).handle_message("My card is delayed")
    assert result["error"] == "classification_failed"
    assert result["agent_path"] == ["Classifier"]
    assert "provider error" not in result["response"]
    assert not repository.list_tickets()


def test_thank_you_failure_falls_back_to_template(assistant_factory):
    result = assistant_factory("positive_feedback", "positive", False,
                               thank_you=RuntimeError("offline")).handle_message("Thanks!")
    assert result["response"] == "Thank you for your kind words! We're delighted to assist you."
    assert "error" not in result


def test_database_write_failure_does_not_claim_ticket_created(assistant_factory, repository, monkeypatch):
    def fail(*_args):
        raise sqlite3.OperationalError("private database path")
    monkeypatch.setattr(repository, "create_ticket", fail)
    result = assistant_factory("negative_feedback", "negative", False).handle_message("Bad service")
    assert result["error"] == "ticket_creation_failed"
    assert "ticket_number" not in result
    assert "private database path" not in result["response"]


def test_database_read_failure_is_safe(assistant_factory, repository, monkeypatch):
    def fail(*_args):
        raise sqlite3.OperationalError("private database path")
    monkeypatch.setattr(repository, "get_ticket", fail)
    result = assistant_factory().handle_message("Status of ticket 650932?")
    assert result["error"] == "ticket_lookup_failed"
    assert "ticket_status" not in result


def test_new_invocation_has_no_old_ticket_state(assistant_factory, repository):
    repository.load_sample_tickets()
    assistant = assistant_factory()
    assert assistant.handle_message("Ticket 650932?")["ticket_number"] == 650932
    result = assistant.handle_message("What is my ticket status?")
    assert "ticket_number" not in result
    assert "error" not in result


@pytest.mark.parametrize("message,name", [(" ", ""), ("a" * 4001, ""), ("Hi", "a" * 81)])
def test_invalid_input_bypasses_model(assistant_factory, message, name):
    result = assistant_factory(classification=RuntimeError("should not be called")).handle_message(
        message, name
    )
    assert result["error"] == "invalid_input"
    assert result["agent_path"] == []


def test_model_adapter_requests_json_schema(repository):
    class Model(RunnableLambda):
        def with_structured_output(self, schema, **kwargs):
            assert schema is Classification
            assert kwargs == {"method": "json_schema", "strict": True}
            return RunnableLambda(lambda _: {
                "category": "query", "sentiment": "neutral", "is_ticket_query": False,
            })
    assistant = SupportAssistant(repository, Model(lambda _: "Thank you"))
    assert assistant.handle_message("Hello")["category"] == "query"
