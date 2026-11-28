"""A small live check using synthetic messages and a disposable database.

Run from the project root: .venv/Scripts/python.exe -m scripts.smoke_openrouter
This uses the configured model and its applicable OpenRouter rate limits/pricing.
"""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from banking_support.config import ConfigurationError, load_settings
from banking_support.database import TicketRepository
from banking_support.graph import SupportAssistant
from banking_support.llm import create_model


def main() -> int:
    settings = load_settings()
    try:
        model = create_model(settings)
        with TemporaryDirectory(prefix="bankcare-smoke-") as directory:
            repository = TicketRepository(Path(directory) / "smoke.db")
            repository.load_sample_tickets()
            assistant = SupportAssistant(repository, model)
            examples = [
                ("Thanks for sorting out my net banking login issue.", "positive_feedback"),
                ("My debit card replacement still hasn't arrived.", "negative_feedback"),
                ("Could you check the status of ticket 650932?", "query"),
            ]
            for message, expected in examples:
                result = assistant.handle_message(message, "Demo Customer")
                if result.get("error") or result.get("category") != expected:
                    print(f"FAIL: expected {expected}; category={result.get('category')}; "
                          f"error={result.get('error', 'none')}")
                    return 1
                if expected == "negative_feedback":
                    assert repository.get_ticket(result["ticket_number"]).status == "Unresolved"
                if expected == "query":
                    assert result["response"] == "Your ticket #650932 is currently marked as: Resolved."
                print(f"PASS: {expected} via {' -> '.join(result['agent_path'])}")
            assert len(repository.list_tickets()) == 3
        print(f"Live smoke check passed using {settings.model}. No app tickets were changed.")
        return 0
    except ConfigurationError as exc:
        print(str(exc))
    except Exception as exc:
        print(f"Live smoke check failed ({type(exc).__name__}). No credentials were printed.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
