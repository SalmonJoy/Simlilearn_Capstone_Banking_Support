"""Compose the agents. Routing is explicit and easy to follow in one place."""

from uuid import uuid4
from hashlib import sha256

from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph

from banking_support.agents.classifier import CLASSIFIER_PROMPT, ClassifierAgent
from banking_support.agents.feedback import THANK_YOU_PROMPT, FeedbackHandlerAgent
from banking_support.agents.query import QueryHandlerAgent
from banking_support.database import TicketRepository
from banking_support.schemas import AssistantState, Classification
from banking_support.observability import ACTIVE_TRACE, RunContext, RunTrace, TraceStore, traced_agent

PROMPT_VERSION = sha256((CLASSIFIER_PROMPT + THANK_YOU_PROMPT).encode()).hexdigest()[:12]


def route_message(state: AssistantState) -> str:
    if state.get("error"):
        return "finish"
    return "query" if state["category"] == "query" else "feedback"


def build_graph(repository: TicketRepository, model: Runnable, structured_model: Runnable):
    graph = StateGraph(AssistantState)
    graph.add_node("classifier", traced_agent("Classifier", ClassifierAgent(structured_model)))
    graph.add_node("feedback_handler", traced_agent("Feedback Handler", FeedbackHandlerAgent(repository, model)))
    graph.add_node("query_handler", traced_agent("Query Handler", QueryHandlerAgent(repository)))
    graph.add_edge(START, "classifier")
    graph.add_conditional_edges("classifier", route_message, {
        "feedback": "feedback_handler", "query": "query_handler", "finish": END,
    })
    graph.add_edge("feedback_handler", END)
    graph.add_edge("query_handler", END)
    return graph.compile()


class SupportAssistant:
    """UI-independent interface, with injectable models for offline testing."""

    def __init__(self, repository: TicketRepository, model: Runnable,
                 structured_model: Runnable | None = None, *,
                 trace_store: TraceStore | None = None):
        if structured_model is None:
            structured_model = model.with_structured_output(
                Classification, method="json_schema", strict=True
            )
        self.graph = build_graph(repository, model, structured_model)
        self.trace_store = trace_store
        self.model_name = getattr(model, "model_name", "injected-model")

    def handle_message(self, message: str, customer_name: str = "", *,
                       request_id: str | None = None,
                       awaiting_ticket_number: bool = False,
                       context: RunContext | None = None) -> AssistantState:
        state: AssistantState = {
            "message": message.strip(), "customer_name": customer_name.strip(),
            "request_id": request_id or str(uuid4()), "agent_path": [],
            "awaiting_ticket_number": awaiting_ticket_number,
        }
        trace = RunTrace(self.trace_store, context or RunContext(), state["customer_name"],
                         self.model_name, PROMPT_VERSION)
        state["run_id"] = trace.run_id
        if self.trace_store:
            trace.safe(self.trace_store.start_run, trace, state)
        token = ACTIVE_TRACE.set(trace)
        try:
            if not state["message"] or len(state["message"]) > 4000:
                result = {**state, "error": "invalid_input",
                          "response": "Please enter a message between 1 and 4,000 characters."}
            elif len(state["customer_name"]) > 80:
                result = {**state, "error": "invalid_input",
                          "response": "Please use a customer name of 80 characters or fewer."}
            else:
                result = self.graph.invoke(state, config={"callbacks": [trace]})
        except Exception as exc:
            trace.event("execution_error", error_type=type(exc).__name__)
            result = {**state, "error": "execution_failed",
                      "response": "I couldn't complete this request. Please retry the same message."}
        finally:
            ACTIVE_TRACE.reset(token)
        result["database_actions"] = trace.actions
        outcome = "failure" if result.get("error") else "degraded" if result.get("degraded") else "success"
        if self.trace_store:
            trace.safe(self.trace_store.finish_run, trace, result, outcome)
        if trace.warning:
            result["telemetry_warning"] = "Some execution history could not be saved."
        return result
