"""Read ticket status deterministically; never ask the model to invent an answer."""

import logging
import re
import sqlite3

from banking_support.database import TicketRepository
from banking_support.schemas import AssistantState

logger = logging.getLogger(__name__)
TICKET_NUMBER_PATTERN = re.compile(r"(?<!\w)([1-9][0-9]{5})(?!\w)")
SUPPORTED_SCOPE = (
    "I can receive feedback, create a support ticket for a complaint, and check "
    "an existing ticket's status. To check a ticket, ask about its status and "
    "include the six-digit ticket number."
)


class QueryHandlerAgent:
    def __init__(self, repository: TicketRepository):
        self.repository = repository

    def __call__(self, state: AssistantState) -> dict:
        result = {"agent_path": state["agent_path"] + ["Query Handler"],
                  "awaiting_ticket_number": False}
        if not state["is_ticket_query"]:
            return {**result, "response": SUPPORTED_SCOPE}

        numbers = list(dict.fromkeys(TICKET_NUMBER_PATTERN.findall(state["message"])))
        if not numbers:
            return {**result, "awaiting_ticket_number": True,
                    "response": "Please provide your six-digit support ticket number "
                    "so I can check its status."}
        if len(numbers) > 1:
            return {**result, "awaiting_ticket_number": True,
                    "response": "Please provide one six-digit ticket number at a time."}

        number = int(numbers[0])
        try:
            ticket = self.repository.get_ticket(number)
        except sqlite3.Error as exc:
            logger.warning("Ticket lookup failed (%s)", type(exc).__name__)
            return {**result, "error": "ticket_lookup_failed",
                    "response": "I couldn't retrieve the ticket status right now. "
                    "Please retry this message."}
        if ticket is None:
            return {**result, "ticket_number": number,
                    "response": f"I couldn't find ticket #{number}. "
                    "Please check the number and try again."}
        return {**result, "ticket_number": number, "ticket_status": ticket.status,
                "response": f"Your ticket #{number} is currently marked as: {ticket.status}."}
