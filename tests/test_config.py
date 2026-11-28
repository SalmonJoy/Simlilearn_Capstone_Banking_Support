from pathlib import Path

import httpx
import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import RunnableLambda

from banking_support.config import DEFAULT_MODEL, ConfigurationError, PROJECT_ROOT, Settings, load_settings
from banking_support.llm import create_model, with_model_retry


def test_existing_key_alias_and_relative_database(monkeypatch):
    monkeypatch.setattr("banking_support.config.load_dotenv", lambda *_args, **_kwargs: None)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("OPEN_ROUTER_API_KEY", "test-alias-key")
    monkeypatch.setenv("DATABASE_PATH", "data/test.db")
    monkeypatch.setenv("OPENROUTER_MODEL", "")
    settings = load_settings()
    assert settings.api_key == "test-alias-key"
    assert settings.database_path == PROJECT_ROOT / "data/test.db"
    assert settings.model == DEFAULT_MODEL
    assert "test-alias-key" not in repr(settings)


def test_standard_key_takes_priority_and_absolute_database(monkeypatch, tmp_path):
    monkeypatch.setattr("banking_support.config.load_dotenv", lambda *_args, **_kwargs: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "canonical-test-key")
    monkeypatch.setenv("OPEN_ROUTER_API_KEY", "alias-test-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "provider/example-model")
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "custom.db"))
    settings = load_settings()
    assert settings.api_key == "canonical-test-key"
    assert settings.model == "provider/example-model"
    assert settings.database_path == tmp_path / "custom.db"


def test_missing_key_has_actionable_error():
    with pytest.raises(ConfigurationError, match="OPEN_ROUTER_API_KEY"):
        create_model(Settings(api_key="", database_path=Path("unused.db")))


def test_model_timeout_units_and_sdk_retries():
    model = create_model(Settings(api_key="synthetic-test-key"))
    assert model.request_timeout == 30000
    assert model.max_retries == 0
    assert model.model_kwargs["retries"] is None
    assert model.max_tokens == 2048
    assert model.reasoning == {"effort": "none", "exclude": True}


def test_transport_retry_is_bounded():
    attempts = []
    def fail(_):
        attempts.append(1)
        raise httpx.ConnectError("offline")
    with pytest.raises(httpx.ConnectError):
        with_model_retry(RunnableLambda(fail)).invoke("message")
    assert len(attempts) == 2


def test_malformed_structured_output_can_recover():
    attempts = []
    def generate(_):
        attempts.append(1)
        if len(attempts) == 1:
            raise OutputParserException("Empty model output")
        return {"category": "query", "sentiment": "neutral", "is_ticket_query": True}
    result = with_model_retry(RunnableLambda(generate), structured=True).invoke("message")
    assert result["category"] == "query"
    assert len(attempts) == 2
