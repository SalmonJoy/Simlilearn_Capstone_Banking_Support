"""Load configuration without changing or printing the user's credentials."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "baidu/ernie-5.5-flash-preview:free"


class ConfigurationError(ValueError):
    """Configuration that the person running the app can correct."""


@dataclass(frozen=True)
class Settings:
    api_key: str = field(repr=False)
    model: str = DEFAULT_MODEL
    database_path: Path = PROJECT_ROOT / "data" / "support.db"
    timeout_seconds: int = 30
    judge_model: str = ""


def load_settings() -> Settings:
    # Existing process variables take priority over .env.
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    api_key = (
        os.getenv("OPENROUTER_API_KEY", "").strip()
        or os.getenv("OPEN_ROUTER_API_KEY", "").strip()
    )
    database_path = Path(os.getenv("DATABASE_PATH", "data/support.db"))
    if not database_path.is_absolute():
        database_path = PROJECT_ROOT / database_path
    return Settings(
        api_key=api_key,
        model=os.getenv("OPENROUTER_MODEL", "").strip() or DEFAULT_MODEL,
        database_path=database_path,
        judge_model=os.getenv("OPENROUTER_JUDGE_MODEL", "").strip(),
    )
