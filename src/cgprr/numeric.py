from __future__ import annotations
from dataclasses import dataclass
import re

_DOC = re.compile(r"\b(?:FEE|BOND|GEN)-[A-Z0-9-]+\b", re.I)
_SESSION = re.compile(r"\b20\d{2}-\d{2}\b")
_NUM = re.compile(r"(?<![\w])(?:₹|Rs\.?\s*)?((?:\d{1,3}(?:,\d{2})*,\d{3}|\d+)(?:\.\d+)?)\s*(lakh|lakhs|lac|crore|crores|%|percent)?", re.I)

def parse_numbers(text: str) -> set[float]:
    cleaned = _SESSION.sub(" ", _DOC.sub(" ", text))
    out: set[float] = set()
    for match in _NUM.finditer(cleaned):
        raw, unit = match.group(1), (match.group(2) or "").lower()
        try: value = float(raw.replace(",", ""))
        except ValueError: continue
        if unit in ("lakh", "lakhs", "lac"): value *= 100_000
        elif unit in ("crore", "crores"): value *= 10_000_000
        out.add(value)
    return out

@dataclass(frozen=True)
class GuardResult:
    ok: bool
    bad_numbers: set[float]

def numeric_guard(answer: str, cited_chunks: list[str]) -> GuardResult:
    allowed=set().union(*(parse_numbers(c) for c in cited_chunks)) if cited_chunks else set()
    bad=parse_numbers(answer)-allowed
    return GuardResult(not bad,bad)
