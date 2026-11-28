"""One replaceable OpenRouter model shared by the LLM-backed agents."""

import httpx
from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import Runnable
from langchain_openrouter import ChatOpenRouter

from banking_support.config import DEFAULT_MODEL, ConfigurationError, Settings


def create_model(settings: Settings) -> ChatOpenRouter:
    if not settings.api_key or settings.api_key == "replace-with-your-openrouter-key":
        raise ConfigurationError(
            "Add OPEN_ROUTER_API_KEY (or OPENROUTER_API_KEY) to .env, then restart the app."
        )
    return ChatOpenRouter(
        model=settings.model,
        api_key=settings.api_key,
        temperature=0,
        # This adapter uses milliseconds, unlike some other chat integrations.
        timeout=settings.timeout_seconds * 1000,
        max_retries=0,
        # Explicit None also disables the underlying SDK's default retry policy.
        model_kwargs={"retries": None},
        # Free models can spend part of this budget on internal reasoning before
        # emitting the small JSON result. 512 tokens can yield empty content.
        max_tokens=2048,
        # This verified free model supports disabling reasoning for fast triage.
        # Leave custom models' reasoning settings alone for compatibility.
        reasoning={"effort": "none", "exclude": True} if settings.model == DEFAULT_MODEL else None,
        openrouter_provider={"require_parameters": True},
        app_title="BankCare Capstone",
    )


def with_model_retry(runnable: Runnable, *, structured: bool = False) -> Runnable:
    """One extra attempt for transport failures or malformed structured output."""
    exceptions = (httpx.TransportError,)
    if structured:
        exceptions += (OutputParserException,)
    return runnable.with_retry(
        retry_if_exception_type=exceptions,
        stop_after_attempt=2,
        wait_exponential_jitter=False,
    )
