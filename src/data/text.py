import math
from typing import Any


def _clean_part(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def format_ticket_text(subject: Any, body: Any) -> str:
    clean_subject = _clean_part(subject)
    clean_body = _clean_part(body)

    if clean_subject and clean_body:
        return f"{clean_subject} {clean_body}"
    return clean_subject or clean_body
