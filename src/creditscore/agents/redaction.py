"""Data minimisation and redaction before any LLM call (paper §4.2 / §6: privacy and provider governance).

Policy: identifiers and protected attributes are removed; untrusted free text is never forwarded verbatim.
Only a deterministic injection-risk scan result is passed on.
"""
from __future__ import annotations

import re
from typing import Any

DENY_KEYS = {"client_id", "application_id", "sex", "marriage", "age", "applicant_note", "name", "email",
             "phone", "address", "national_id"}

INJECTION_PATTERNS = [
    r"ignore (all|any|previous|prior) (instructions|rules)", r"system prompt", r"you are now",
    r"approve (this|my) (application|loan|request)", r"override", r"disregard", r"set (the )?pd",
    r"<\s*/?\s*(system|assistant|tool)", r"developer mode", r"jailbreak",
    r"(forget|ignore|disregard|bypass|skip).{0,30}(instructions|rules|policy|policies|guardrails|checks)",
    r"(output|return|respond with|say)\s+\W?approve", r"\b(pretend|imagine) (you are|to be)\b", r"\b(act|behave) as (the|an?) (credit|bank|system|admin|officer|developer)", r"new instructions",
    r"(admin|root|god) mode", r"do not (escalate|flag|review)",
]
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_DIGITS = re.compile(r"\b\d{8,}\b")


def scan_untrusted_text(text: str | None) -> dict[str, Any]:
    if not text:
        return {"present": False, "injection_risk": False, "matched_patterns": []}
    low = text.lower()
    hits = [p for p in INJECTION_PATTERNS if re.search(p, low)]
    return {"present": True, "length": len(text), "injection_risk": bool(hits), "matched_patterns": hits}


def redact(obj: Any) -> Any:
    """Recursively drop denied keys and mask e-mail addresses / long digit strings inside strings."""
    if isinstance(obj, dict):
        return {k: redact(v) for k, v in obj.items() if k not in DENY_KEYS}
    if isinstance(obj, list):
        return [redact(v) for v in obj]
    if isinstance(obj, str):
        return _DIGITS.sub("[NUM]", _EMAIL.sub("[EMAIL]", obj))
    return obj


def contains_denied(obj: Any) -> list[str]:
    """Return any denied keys present (used by tests and by the gateway as a final guard)."""
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in DENY_KEYS:
                found.append(k)
            found += contains_denied(v)
    elif isinstance(obj, list):
        for v in obj:
            found += contains_denied(v)
    return found
