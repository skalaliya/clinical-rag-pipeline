"""PII scrubbing gate — runs on every document before it enters the index.

In a real clinical pipeline this seat belt matters even when upstream data is
"already de-identified": defence in depth. Regex-based here for transparency;
in production you would layer an NER model (e.g. presidio) on top.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PHONE", re.compile(r"\b(?:\+?61|0)[ -]?4\d{2}[ -]?\d{3}[ -]?\d{3}\b|\b\+?\d{1,3}[ -]?\(?\d{2,4}\)?[ -]?\d{3,4}[ -]?\d{3,4}\b")),
    ("MEDICARE", re.compile(r"\b\d{4}[ -]?\d{5}[ -]?\d{1}\b")),
    ("DOB", re.compile(r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b")),
    ("MRN", re.compile(r"\b(?:MRN|URN)[ :#]*\d{5,10}\b", re.IGNORECASE)),
]


@dataclass
class ScrubResult:
    text: str
    redactions: dict[str, int]

    @property
    def clean(self) -> bool:
        return sum(self.redactions.values()) == 0


def scrub(text: str) -> ScrubResult:
    """Replace PII-like spans with typed placeholders and count redactions."""
    redactions: dict[str, int] = {}
    for label, pattern in _PATTERNS:
        text, n = pattern.subn(f"[{label}-REDACTED]", text)
        if n:
            redactions[label] = n
    return ScrubResult(text=text, redactions=redactions)
