"""PII masking utilities applied before any ML feature extraction or LLM scoring."""
import re

PHONE_PATTERN = re.compile(r"(?:\+?91[\s\-]?)?[6-9]\d{9}\b")
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def mask_pii(text: str) -> str:
    """Redact phone numbers and email addresses from raw call transcripts."""
    if not isinstance(text, str):
        return ""
    cleaned = PHONE_PATTERN.sub("[PHONE_REDACTED]", text)
    cleaned = EMAIL_PATTERN.sub("[EMAIL_REDACTED]", cleaned)
    return cleaned.strip()
