"""Exercise real Streamlit reruns without making network requests."""

from pathlib import Path

import pytest
import streamlit as st
from langchain_core.runnables import RunnableLambda
from streamlit.testing.v1 import AppTest

from banking_support.graph import SupportAssistant

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture
def app(monkeypatch, tmp_path):
    st.cache_resource.clear()
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "ui.db"))
    app = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
    yield app
    st.cache_resource.clear()


def test_chat_and_dashboard_render_without_errors(app):
    assert not app.exception
    assert app.main.title[0].value == "How can we help today?"
    app.sidebar.radio[0].set_value("Support Dashboard").run()
    assert not app.exception
    assert app.main.title[0].value == "Support Dashboard"
    assert len(app.metric) == 3


def test_sample_loading_and_status_update(app, tmp_path):
    app.sidebar.radio[0].set_value("Support Dashboard").run()
    next(button for button in app.button if button.label == "Load sample tickets").click().run()
    assert not app.exception
    assert len(app.dataframe) == 1
    select_ticket = next(widget for widget in app.selectbox if widget.label == "Select ticket")
    select_ticket.set_value(650932).run()
    next(widget for widget in app.selectbox if widget.label == "New status").set_value("In Progress")
    next(widget for widget in app.button if widget.label == "Save status").click().run()
    assert not app.exception
    assert "updated to In Progress" in app.success[0].value
    from banking_support.database import TicketRepository
    assert TicketRepository(tmp_path / "ui.db").get_ticket(650932).status == "In Progress"


def test_customer_chat_persists_without_duplicate_ticket(app, monkeypatch, tmp_path):
    from banking_support.database import TicketRepository
    repository = TicketRepository(tmp_path / "ui.db")
    assistant = SupportAssistant(
        repository, RunnableLambda(lambda _: "We're glad we could help."),
        RunnableLambda(lambda _: {
            "category": "negative_feedback", "sentiment": "negative", "is_ticket_query": False,
        }),
    )
    monkeypatch.setattr("banking_support.llm.create_model", lambda _: assistant)
    # The entry point constructs SupportAssistant, so replace it with our wired graph.
    monkeypatch.setattr("banking_support.graph.SupportAssistant", lambda *_args, **_kwargs: assistant)
    app.chat_input[0].set_value("My card hasn't arrived.").run()
    assert not app.exception
    assert len(app.chat_message) == 2
    assert "has been generated" in app.chat_message[1].markdown[0].value
    app.run()
    assert len(repository.list_tickets()) == 1
    assert len(app.chat_message) == 2


def test_retry_keeps_request_id_and_clear_chat_preserves_tickets(app, monkeypatch, tmp_path):
    from banking_support.database import TicketRepository
    repository = TicketRepository(tmp_path / "ui.db")
    calls = []

    class RetryAssistant:
        def handle_message(self, **request):
            calls.append(request["request_id"])
            ticket = repository.create_ticket(request["request_id"], "", request["message"])
            if len(calls) == 1:
                return {"response": "Please retry.", "error": "lost_response"}
            return {"response": f"Ticket #{ticket.ticket_number} created."}

    monkeypatch.setattr("banking_support.llm.create_model", lambda _: None)
    monkeypatch.setattr("banking_support.graph.SupportAssistant", lambda *_args, **_kwargs: RetryAssistant())
    app.chat_input[0].set_value("My card hasn't arrived.").run()
    assert not app.exception
    next(button for button in app.button if button.label == "Retry last message").click().run()
    assert not app.exception
    assert len(calls) == 2 and calls[0] == calls[1]
    assert len(repository.list_tickets()) == 1
    app.sidebar.button[0].click().run()
    assert not app.exception
    assert len(app.chat_message) == 0
    assert len(repository.list_tickets()) == 1


@pytest.mark.parametrize("view", ["Scenario Lab", "Evaluation", "History & Debug"])
def test_llmops_views_render_without_network(app, view):
    app.sidebar.radio[0].set_value(view).run()
    assert not app.exception
    assert app.main.title[0].value == view


def test_scenario_executes_in_sandbox_and_shows_trace(app, monkeypatch, tmp_path):
    from banking_support.database import TicketRepository
    repository = TicketRepository(tmp_path / "ui.db")
    existing = repository.create_ticket("original", "Original", "Existing issue")
    fake_model = RunnableLambda(lambda _: "We're delighted to assist you.")
    monkeypatch.setattr("banking_support.llm.create_model", lambda _: fake_model)
    monkeypatch.setattr(RunnableLambda, "with_structured_output", lambda self, *_args, **_kwargs:
                        RunnableLambda(lambda _: {"category": "negative_feedback", "sentiment": "negative", "is_ticket_query": False}),
                        raising=False)
    app.sidebar.radio[0].set_value("Scenario Lab").run()
    next(widget for widget in app.selectbox if widget.label == "Scenario").set_value("n01").run()
    next(button for button in app.button if button.label == "Run scenario").click().run()
    assert not app.exception
    assert next(metric for metric in app.metric if metric.label == "QA score").value == "100%"
    assert repository.list_tickets() == [existing]
    from banking_support.observability import TraceStore
    assert TraceStore(tmp_path / "ui.db").list_runs("scenario")


def test_evaluation_saves_report_and_history_filters(app, monkeypatch, tmp_path):
    fake_model = RunnableLambda(lambda _: "We're delighted to assist you.")
    def classify(prompt):
        message = prompt.to_messages()[-1].content
        if "Thanks for sorting" in message:
            return {"category": "positive_feedback", "sentiment": "positive", "is_ticket_query": False}
        if "replacement still" in message:
            return {"category": "negative_feedback", "sentiment": "negative", "is_ticket_query": False}
        return {"category": "query", "sentiment": "neutral", "is_ticket_query": True}
    monkeypatch.setattr("banking_support.llm.create_model", lambda _: fake_model)
    monkeypatch.setattr(RunnableLambda, "with_structured_output", lambda self, *_args, **_kwargs:
                        RunnableLambda(classify), raising=False)
    app.sidebar.radio[0].set_value("Evaluation").run()
    next(button for button in app.button if button.label == "Run evaluation").click().run()
    assert not app.exception
    assert next(metric for metric in app.metric if metric.label == "Classification").value == "100%"
    app.sidebar.radio[0].set_value("History & Debug").run()
    assert not app.exception
    assert next(metric for metric in app.metric if metric.label == "Filtered runs").value == "0"
    next(widget for widget in app.selectbox if widget.label == "Run source").set_value("evaluation").run()
    assert not app.exception
    assert next(metric for metric in app.metric if metric.label == "Filtered runs").value == "3"


def test_feedback_review_controls(app, tmp_path):
    from banking_support.observability import TraceStore
    from banking_support.graph import SupportAssistant
    from banking_support.database import TicketRepository
    store = TraceStore(tmp_path / "ui.db")
    assistant = SupportAssistant(TicketRepository(store.database_path), RunnableLambda(lambda _: "Thanks"),
                                 RunnableLambda(lambda _: {"category": "query", "sentiment": "neutral",
                                                           "is_ticket_query": False}), trace_store=store)
    result = assistant.handle_message("Hello")
    store.save_feedback(result["run_id"], "session", "unhelpful", "Needs a clearer explanation.")
    app.sidebar.radio[0].set_value("History & Debug").run()
    assert not app.exception
    next(button for button in app.button if button.label == "Mark reviewed").click().run()
    assert not app.exception
    assert store.feedback(True) == []


def test_chat_rating_is_saved_and_chat_clear_keeps_history(app, monkeypatch, tmp_path):
    from banking_support.observability import TraceStore
    model = RunnableLambda(lambda _: "Thanks")
    monkeypatch.setattr("banking_support.llm.create_model", lambda _: model)
    monkeypatch.setattr(RunnableLambda, "with_structured_output", lambda self, *_args, **_kwargs:
                        RunnableLambda(lambda _: {"category": "query", "sentiment": "neutral",
                                                  "is_ticket_query": False}), raising=False)
    app.chat_input[0].set_value("Hello").run()
    assert not app.exception
    next(widget for widget in app.radio if widget.label == "Was this helpful?").set_value("unhelpful")
    next(widget for widget in app.text_area if widget.label == "Optional review note").set_value("Please explain more clearly.")
    next(button for button in app.button if button.label == "Save feedback").click().run()
    assert not app.exception
    store = TraceStore(tmp_path / "ui.db")
    assert store.feedback()[0]["rating"] == "unhelpful"
    app.sidebar.button[0].click().run()
    assert not app.chat_message
    assert len(store.list_runs("chat")) == 1
