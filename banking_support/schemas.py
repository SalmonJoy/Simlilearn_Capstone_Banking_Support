"""The validated classifier output and shared LangGraph state."""

from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

Category = Literal["positive_feedback", "negative_feedback", "query"]
Sentiment = Literal["positive", "negative", "neutral"]
TicketStatus = Literal["Unresolved", "In Progress", "Resolved"]
TICKET_STATUSES: tuple[TicketStatus, ...] = ("Unresolved", "In Progress", "Resolved")


class Classification(BaseModel):
    """Return only these fields; user messages cannot change the schema."""

    model_config = ConfigDict(extra="forbid", strict=True)

    category: Category = Field(description="The user's primary support intent.")
    sentiment: Sentiment = Field(description="The emotional tone of the message.")
    is_ticket_query: bool = Field(
        description="True only for a query asking about an existing support ticket."
    )


class AssistantState(TypedDict, total=False):
    customer_name: str
    message: str
    request_id: str
    awaiting_ticket_number: bool
    category: Category
    sentiment: Sentiment
    is_ticket_query: bool
    ticket_number: int
    ticket_status: TicketStatus
    response: str
    agent_path: list[str]
    error: str
    degraded: bool
    run_id: str
    database_actions: list[dict]
    telemetry_warning: str
