import pytest
from langchain_core.runnables import RunnableLambda

from banking_support.database import TicketRepository
from banking_support.graph import SupportAssistant


@pytest.fixture
def repository(tmp_path):
    return TicketRepository(tmp_path / "support.db")


@pytest.fixture
def assistant_factory(repository):
    """Run the real graph and database while replacing only network calls."""
    def make(category="query", sentiment="neutral", is_ticket_query=True,
             thank_you="We're happy we could help.", classification=None):
        output = classification if classification is not None else {
            "category": category, "sentiment": sentiment, "is_ticket_query": is_ticket_query,
        }
        def classify(_prompt):
            if isinstance(output, Exception):
                raise output
            return output

        def generate(_prompt):
            if isinstance(thank_you, Exception):
                raise thank_you
            return thank_you

        return SupportAssistant(repository, RunnableLambda(generate), RunnableLambda(classify))
    return make
