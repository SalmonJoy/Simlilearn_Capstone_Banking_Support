"""Best-effort masking for the local demo's persisted traces and review notes."""

import re
from typing import Any


class Redactor:
    def __init__(self, customer_name: str = "", secrets: tuple[str, ...] = ()):
        self.customer_name = customer_name.strip()
        self.secrets = tuple(secret for secret in secrets if secret)

    def text(self, value: str) -> str:
        for secret in self.secrets:
            value = value.replace(secret, "[SECRET]")
        value = re.sub(r"\bsk-(?:or-v1-)?[A-Za-z0-9_-]+", "[SECRET]", value)
        value = re.sub(r"(?i)\bBearer\s+\S+", "Bearer [SECRET]", value)
        value = re.sub(r"(?i)(api[_ -]?key\s*[:=]\s*)\S+", r"\1[SECRET]", value)
        value = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "[EMAIL]", value)
        if self.customer_name:
            value = re.sub(r"(?<!\w)" + re.escape(self.customer_name) + r"(?!\w)",
                           "[CUSTOMER]", value, flags=re.I)
        value = re.sub(r"(?i)\b(pin|cvv|password|otp)\s*[:=]?\s*\S+", r"\1 [SECRET]", value)
        value = re.sub(
            r"(?i)\b(account|acct|a/c|card)\s*(?:number|no\.?|#)?\s*[:=]?\s*\d[\d -]{4,}\d",
            r"\1 [ACCOUNT]", value,
        )
        value = re.sub(r"(?<!\w)\+?\d(?:[\s()-]*\d){9,18}(?!\w)", "[PHONE_OR_CARD]", value)
        value = re.sub(r"\b\d{7,}\b", "[NUMBER]", value)
        return value[:20000]

    def clean(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            forbidden = {"api_key", "authorization", "reasoning", "reasoning_details",
                         "additional_kwargs", "body", "raw_error"}
            return {str(key): self.clean(item) for key, item in value.items()
                    if str(key).lower() not in forbidden}
        if isinstance(value, (list, tuple)):
            return [self.clean(item) for item in value]
        if value is None or isinstance(value, (int, float, bool)):
            return value
        return self.text(str(value))
