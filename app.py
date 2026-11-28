r"""Run with: .venv\Scripts\python.exe -m streamlit run app.py"""

import sqlite3
from uuid import uuid4

import streamlit as st

from banking_support.config import ConfigurationError, load_settings
from banking_support.database import TicketRepository
from banking_support.graph import SupportAssistant
from banking_support.llm import create_model
from banking_support.schemas import TICKET_STATUSES
from banking_support.observability import RunContext, TraceStore
from banking_support.ui.llmops import evaluation_dashboard, feedback_form, history_debug, scenario_lab

st.set_page_config(page_title="BankCare | Customer Support", page_icon="🏦", layout="wide")


@st.cache_resource
def get_trace_store() -> TraceStore | None:
    settings = load_settings()
    try:
        return TraceStore(settings.database_path, secrets=(settings.api_key,))
    except (sqlite3.Error, OSError):
        return None


@st.cache_resource
def get_repository() -> TicketRepository:
    return TicketRepository(load_settings().database_path, audit_store=get_trace_store())


@st.cache_resource
def get_assistant() -> SupportAssistant:
    return SupportAssistant(get_repository(), create_model(load_settings()), trace_store=get_trace_store())


@st.cache_resource
def get_model():
    return create_model(load_settings())


def initialize_chat() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid4())
    defaults = {
        "chat_history": [], "pending_request": None, "retry_request": None,
        "awaiting_ticket_number": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_chat() -> None:
    for key in ("chat_history", "pending_request", "retry_request", "awaiting_ticket_number",
                "example_message"):
        st.session_state.pop(key, None)
    initialize_chat()


def queue_example(message: str) -> None:
    st.session_state.example_message = message


def load_samples() -> None:
    try:
        count = get_repository().load_sample_tickets()
        st.session_state.dashboard_notice = (
            f"Loaded {count} sample ticket(s). Existing tickets were preserved."
        )
    except (sqlite3.Error, OSError):
        st.session_state.dashboard_error = "The sample tickets could not be loaded. Please retry."


def save_ticket_status(ticket_number: int, status_key: str) -> None:
    try:
        if get_repository().update_status(ticket_number, st.session_state[status_key]):
            st.session_state.dashboard_notice = (
                f"Ticket #{ticket_number} updated to {st.session_state[status_key]}."
            )
        else:
            st.session_state.dashboard_error = "This ticket no longer exists. Refresh the list."
    except (sqlite3.Error, OSError):
        st.session_state.dashboard_error = "The ticket status could not be saved. Please retry."


def show_message(entry: dict) -> None:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        if entry["role"] == "assistant" and entry.get("details"):
            details = entry["details"]
            with st.expander("Message details"):
                st.caption(
                    f"Classification: {details.get('category', 'Unavailable').replace('_', ' ').title()}"
                    f"  ·  Sentiment: {details.get('sentiment', 'Unavailable').title()}"
                )
                st.caption("Agent path: " + (" → ".join(details.get("agent_path", [])) or "Not started"))
                if details.get("ticket_status"):
                    st.caption(f"Ticket #{details['ticket_number']} · {details['ticket_status']}")
                if details.get("error"):
                    st.caption("This request could not be completed. You can retry it below.")
                if details.get("degraded"):
                    st.caption("A template fallback was used for this response.")
                if details.get("database_actions"):
                    st.json(details["database_actions"])
                if details.get("telemetry_warning"):
                    st.warning(details["telemetry_warning"])
                if details.get("run_id"):
                    st.caption(f"Run ID: {details['run_id']}")
            if details.get("run_id") and (store := get_trace_store()):
                feedback_form(store, details["run_id"], st.session_state.session_id,
                              st.session_state.customer_name)


def customer_chat() -> None:
    st.caption("CUSTOMER SUPPORT")
    st.title("How can we help today?")
    st.write("Share your feedback or check the progress of a support ticket.")

    if not st.session_state.chat_history:
        st.info("Tell us what went well, describe an unresolved issue, or ask about a ticket.")
        examples = (
            ("Send a thank-you", "Thanks for sorting out my net banking login issue."),
            ("Report an issue", "My debit card replacement still hasn't arrived."),
            ("Check a ticket", "Could you check the status of ticket 650932?"),
        )
        for column, (label, message) in zip(st.columns(3), examples):
            column.button(label, on_click=queue_example, args=(message,), width="stretch")
        st.caption("Load sample tickets in the Support Dashboard to try ticket #650932.")

    for entry in st.session_state.chat_history:
        show_message(entry)

    if st.session_state.retry_request and not st.session_state.pending_request:
        if st.button("Retry last message", key="retry_message"):
            # Keep the exact request ID even if the previous response was lost.
            st.session_state.pending_request = st.session_state.retry_request
            st.session_state.retry_request = None

    typed_message = st.chat_input(
        "Type your message…", max_chars=4000,
        disabled=st.session_state.pending_request is not None,
    )
    message = typed_message or st.session_state.pop("example_message", None)
    if message and st.session_state.pending_request is None:
        request = {
            "message": message, "customer_name": st.session_state.customer_name,
            "request_id": str(uuid4()),
            "awaiting_ticket_number": st.session_state.awaiting_ticket_number,
            "context": RunContext(session_id=st.session_state.session_id),
        }
        st.session_state.pending_request = request
        st.session_state.retry_request = None
        entry = {"role": "user", "content": message}
        st.session_state.chat_history.append(entry)
        show_message(entry)

    if st.session_state.pending_request is not None:
        request = st.session_state.pending_request
        with st.spinner("Checking your message…"):
            try:
                result = get_assistant().handle_message(**request)
            except ConfigurationError as exc:
                result = {"response": str(exc), "error": "configuration_error"}
            except (sqlite3.Error, OSError):
                result = {"response": "The support database is unavailable. Please retry.",
                          "error": "database_unavailable"}
        st.session_state.chat_history.append({
            "role": "assistant", "content": result["response"],
            "details": {key: result[key] for key in (
                "category", "sentiment", "agent_path", "ticket_number", "ticket_status", "error",
                "run_id", "degraded", "database_actions", "telemetry_warning"
            ) if key in result},
        })
        st.session_state.awaiting_ticket_number = result.get(
            "awaiting_ticket_number", request["awaiting_ticket_number"]
        )
        st.session_state.retry_request = request if result.get("error") else None
        st.session_state.pending_request = None
        st.rerun()


def support_dashboard() -> None:
    st.caption("SUPPORT WORKSPACE")
    st.title("Support Dashboard")
    st.write("Review customer complaints and keep ticket statuses up to date.")
    try:
        repository = get_repository()
        if notice := st.session_state.pop("dashboard_notice", None):
            st.success(notice)
        if error := st.session_state.pop("dashboard_error", None):
            st.error(error)

        tools = st.columns([1, 1, 2])
        tools[0].button("Load sample tickets", width="stretch", on_click=load_samples)
        # Clicking any widget already reruns the script and refreshes DB reads.
        tools[1].button("Refresh tickets", width="stretch")

        tickets = repository.list_tickets()
        counts = {status: sum(ticket.status == status for ticket in tickets)
                  for status in TICKET_STATUSES}
        for column, status in zip(st.columns(3), TICKET_STATUSES):
            column.metric(status, counts[status])
        st.divider()

        status_filter = st.selectbox("Filter by status", ["All statuses", *TICKET_STATUSES])
        filtered = [ticket for ticket in tickets
                    if status_filter == "All statuses" or ticket.status == status_filter]
        if not filtered:
            st.info("No tickets to show. Report an issue in chat or load the sample tickets.")
            return

        st.dataframe([
            {"Ticket": f"#{ticket.ticket_number}", "Customer": ticket.customer_name,
             "Status": ticket.status, "Complaint": ticket.message,
             "Created (UTC)": ticket.created_at, "Updated (UTC)": ticket.updated_at}
            for ticket in filtered
        ], hide_index=True, width="stretch")

        st.subheader("Update a ticket")
        by_number = {ticket.ticket_number: ticket for ticket in filtered}
        selected = st.selectbox(
            "Select ticket", list(by_number),
            format_func=lambda number: f"#{number} · {by_number[number].customer_name}",
        )
        ticket = by_number[selected]
        st.caption(f"Current status: {ticket.status}")
        st.text(ticket.message)
        status_key = f"new_status_{selected}_{ticket.updated_at}"
        with st.form(f"status_form_{selected}_{ticket.updated_at}"):
            st.selectbox("New status", TICKET_STATUSES,
                         index=TICKET_STATUSES.index(ticket.status), key=status_key)
            st.form_submit_button("Save status", type="primary", on_click=save_ticket_status,
                                  args=(selected, status_key))
    except (sqlite3.Error, OSError):
        st.error("The support database is unavailable. Check DATABASE_PATH and file permissions.")


initialize_chat()
with st.sidebar:
    st.title("🏦 BankCare")
    st.caption("A little support goes a long way.")
    st.divider()
    view = st.radio("Workspace", ["Customer Chat", "Support Dashboard", "Scenario Lab",
                                   "Evaluation", "History & Debug"], label_visibility="collapsed")
    st.text_input("Customer name (optional)", key="customer_name", max_chars=80,
                  placeholder="e.g. Aarav")
    st.caption("Used to personalize your thank-you message.")
    st.button("Clear chat", on_click=clear_chat, width="stretch")
    st.divider()
    st.caption("LOCAL CAPSTONE DEMO")
    st.caption("Sample data only. This demo has no login or real bank connection. "
               "Ticket follow-ups are simulated; no notifications are sent.")
    st.caption(f"Model: {load_settings().model}")

if view == "Customer Chat":
    customer_chat()
elif view == "Support Dashboard":
    support_dashboard()
else:
    store = get_trace_store()
    if store is None:
        st.error("Execution history is unavailable. Check the database path and file permissions.")
    else:
        try:
            if view == "Scenario Lab":
                scenario_lab(store, get_model)
            elif view == "Evaluation":
                evaluation_dashboard(store, get_model)
            else:
                history_debug(store)
        except (sqlite3.Error, OSError):
            st.error("Saved execution data could not be read. Please retry.")
