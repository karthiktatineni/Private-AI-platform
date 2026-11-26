from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Iterable

_DOC = re.compile(r"\b(?:FEE|BOND|GEN)-[A-Z0-9-]+\b", re.I)
_SESSION = re.compile(r"\b20\d{2}[-–]\d{2}\b")
_DATE_NUMERIC = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")
_DATE_MONTH = re.compile(r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2},?\s+20\d{2}\b", re.I)
_DATE_DAY_MONTH = re.compile(r"\b\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+20\d{2}\b", re.I)
_NUM = r"[+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
_MULT = r"(?:thousand|million|lakh|lakhs|lac|crore|crores|k)?"
_CURRENCY = r"(?:₹|INR\b|Rs\.?\b)?"
_RANGE_RE = re.compile(rf"(?<![\w.])(?P<cur>{_CURRENCY})\s*(?P<a>{_NUM})\s*(?P<ma>{_MULT})\s*(?:-|–|\bto\b)\s*(?P<b>{_NUM})\s*(?P<mb>{_MULT})\s*(?P<pct>%|percent)?", re.I)
_NUMBER_RE = re.compile(rf"(?<![\w.])(?P<cur>{_CURRENCY})\s*(?P<num>{_NUM})\s*(?P<mult>{_MULT})\s*(?P<pct>%|percent)?(?![\w])", re.I)

_ONES = {"zero":0,"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,"nine":9,"ten":10,"eleven":11,"twelve":12,"thirteen":13,"fourteen":14,"fifteen":15,"sixteen":16,"seventeen":17,"eighteen":18,"nineteen":19}
_TENS = {"twenty":20,"thirty":30,"forty":40,"fifty":50,"sixty":60,"seventy":70,"eighty":80,"ninety":90}
_WORD_ATOM = r"zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|lakh|lakhs|lac|crore|crores|k|and"
_WORD_VALUE = r"zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
_WORD_NUM = re.compile(rf"(?<![\w])(?:{_WORD_VALUE})(?:[ -]+(?:{_WORD_ATOM}))*", re.I)

@dataclass(frozen=True)
class NumberToken:
    value: Decimal
    unit: str
    is_range: bool = False

@dataclass(frozen=True)
class ParsedNumbers:
    numbers: tuple[NumberToken, ...]
    unparseable: bool = False

@dataclass(frozen=True)
class GuardResult:
    ok: bool
    bad_numbers: set[NumberToken]
    reason: str = ""

def _normalize_digits(text: str) -> tuple[str, bool]:
    out: list[str] = []
    for char in text:
        if char.isdecimal():
            try:
                out.append(str(unicodedata.digit(char)))
            except (TypeError, ValueError):
                out.append(char)
        else:
            out.append("-" if char == "−" else char)
    # Mixed-script detection is per numeric token. Separate scripts in separate
    # numbers are valid; mixing scripts inside one number is not.
    mixed = False
    token_re = re.compile(r"(?<![\w])[+\-−]?\d[\d,.]*", re.UNICODE)
    for match in token_re.finditer(text):
        scripts: set[str] = set()
        for char in match.group(0):
            if char.isdecimal():
                name = unicodedata.name(char, "")
                scripts.add("ASCII" if ord(char) < 128 else (name.split(" DIGIT")[0] if " DIGIT" in name else name))
        mixed = mixed or len(scripts) > 1
    return "".join(out), mixed

def _clean(text: str) -> tuple[str, bool]:
    normalized, mixed_digits = _normalize_digits(text)
    cleaned = _DOC.sub(" ", normalized)
    cleaned = _SESSION.sub(" ", cleaned)
    cleaned = _DATE_NUMERIC.sub(" ", cleaned)
    cleaned = _DATE_MONTH.sub(" ", cleaned)
    cleaned = _DATE_DAY_MONTH.sub(" ", cleaned)
    return cleaned, mixed_digits

def _valid_decimal(raw: str) -> Decimal | None:
    if "," in raw:
        western = re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", raw)
        indian = re.fullmatch(r"\d{1,2}(?:,\d{2})*,\d{3}(?:\.\d+)?", raw)
        if not (western or indian):
            return None
    try:
        return Decimal(raw.replace(",", ""))
    except InvalidOperation:
        return None

def _scale(multiplier: str) -> Decimal:
    return {"":Decimal(1),"k":Decimal(1000),"thousand":Decimal(1000),"million":Decimal(1_000_000),"lakh":Decimal(100_000),"lakhs":Decimal(100_000),"lac":Decimal(100_000),"crore":Decimal(10_000_000),"crores":Decimal(10_000_000)}[multiplier.lower()]

def _unit(currency: str, pct: str) -> str:
    if pct:
        return "percent"
    if currency.strip():
        return "INR"
    return "bare"

def _word_value(phrase: str) -> tuple[Decimal | None, str]:
    total = Decimal(0)
    current = Decimal(0)
    tokens = phrase.lower().replace("-", " ").split()
    previous_scale: Decimal | None = None
    last_kind = ""
    expect_after_and = False
    for word in tokens:
        if word == "and":
            if last_kind not in ("hundred", "scale") or expect_after_and:
                return None, ""
            expect_after_and = True
            continue
        if word in _ONES:
            if last_kind == "tens" and Decimal(_ONES[word]) < 10:
                current += Decimal(_ONES[word])
            elif last_kind == "" or expect_after_and:
                current += Decimal(_ONES[word])
            else:
                return None, ""
            last_kind = "ones"
            expect_after_and = False
        elif word in _TENS:
            if last_kind != "" and not expect_after_and:
                return None, ""
            current += Decimal(_TENS[word])
            last_kind = "tens"
            expect_after_and = False
        elif word == "hundred":
            if not (Decimal(1) <= current <= Decimal(19)) or last_kind not in ("ones", "tens"):
                return None, ""
            current *= 100
            last_kind = "hundred"
            expect_after_and = False
        elif word in ("thousand", "k", "million", "lakh", "lakhs", "lac", "crore", "crores"):
            scale = _scale(word)
            if current <= 0 or (previous_scale is not None and scale >= previous_scale):
                return None, ""
            total += current * scale
            current = Decimal(0)
            previous_scale = scale
            last_kind = "scale"
            expect_after_and = False
        else:
            return None, ""
    if expect_after_and:
        return None, ""
    return total + current, ""

def parse_numbers(text: str) -> ParsedNumbers:
    """Parse numeric claims to exact Decimal values and fail closed on malformed tokens."""
    cleaned, mixed_digits = _clean(text)
    numbers: list[NumberToken] = []
    bad = mixed_digits
    spans: list[tuple[int, int]] = []
    for match in _RANGE_RE.finditer(cleaned):
        a = _valid_decimal(match.group("a"))
        b = _valid_decimal(match.group("b"))
        if a is None or b is None:
            bad = True
        else:
            mult = match.group("mb") or match.group("ma") or ""
            factor = _scale(mult)
            unit = _unit(match.group("cur") or "", match.group("pct") or "")
            numbers.extend((NumberToken(a*factor,unit,True),NumberToken(b*factor,unit,True)))
        spans.append(match.span())
    for match in _NUMBER_RE.finditer(cleaned):
        if any(start <= match.start() < end for start,end in spans):
            continue
        raw = match.group("num")
        value = _valid_decimal(raw)
        if value is None:
            bad = True
        else:
            value *= _scale(match.group("mult") or "")
            numbers.append(NumberToken(value,_unit(match.group("cur") or "",match.group("pct") or "")))
        spans.append(match.span())
    word_clean = list(cleaned)
    for start,end in spans:
        word_clean[start:end] = " "*(end-start)
    word_text = "".join(word_clean)
    for match in _WORD_NUM.finditer(word_text):
        phrase = match.group(0)
        value, multiplier = _word_value(phrase)
        if value is None:
            bad = True
            continue
        before = word_text[max(0,match.start()-6):match.start()]
        after = word_text[match.end():match.end()+12]
        currency = re.search(r"(?:₹|\bINR\b|\bRs\.?\s*)\s*$",before,re.I)
        pct = re.match(r"\s*(?:%|percent\b)",after,re.I)
        unit = _unit(currency.group(0) if currency else "",pct.group(0) if pct else "")
        numbers.append(NumberToken(value,unit))
    # Reject unsupported magnitude words attached to numeric claims.
    if re.search(r"\b(?:billion|trillion|dozen|score|quadrillion|quintillion)\b",word_text,re.I):
        bad = True
    return ParsedNumbers(tuple(numbers),bad)

_FIELD_PATTERNS: dict[str, re.Pattern[str]] = {
    "tuition":re.compile(r"\b(?:annual\s+)?tuition(?:\s+fee)?\b",re.I),
    "hostel":re.compile(r"\bhostel\s+(?:charge|fee)\b",re.I),
    "bond":re.compile(r"\bbond\s+amount\b",re.I),
    "seats":re.compile(r"\bseat(?:\s+count|\s+matrix)?\b",re.I),
    "cutoff":re.compile(r"\bcut[ -]?off\b",re.I),
}

def _field_values(text: str) -> dict[str, set[NumberToken]]:
    values: dict[str,set[NumberToken]]={key:set() for key in _FIELD_PATTERNS}
    for key,pattern in _FIELD_PATTERNS.items():
        for match in pattern.finditer(text):
            end=len(text)
            for other in _FIELD_PATTERNS.values():
                next_field=other.search(text,match.end())
                if next_field:
                    end=min(end,next_field.start())
            period=re.search(r"\.(?!\d)",text[match.end():end])
            if period:
                end=match.end()+period.start()
            parsed=parse_numbers(text[match.end():end])
            if parsed.numbers and not parsed.unparseable:
                values[key].add(parsed.numbers[0])
    return values

def _chunk_text(chunk: object) -> str:
    return str(getattr(chunk,"text",chunk))

def numeric_guard(answer: str, cited_chunks: Iterable[object]) -> GuardResult:
    chunks=[_chunk_text(chunk) for chunk in cited_chunks]
    parsed_answer=parse_numbers(answer)
    if parsed_answer.unparseable:
        return GuardResult(False,set(parsed_answer.numbers),"unparseable numeric token")
    if not parsed_answer.numbers:
        return GuardResult(True,set())
    all_source: set[NumberToken]=set()
    source_fields: dict[str,set[NumberToken]]={key:set() for key in _FIELD_PATTERNS}
    for chunk in chunks:
        parsed_source=parse_numbers(chunk)
        all_source.update(parsed_source.numbers)
        for key,values in _field_values(chunk).items():
            source_fields[key].update(values)
    bad=set(parsed_answer.numbers)-all_source
    answer_fields=_field_values(answer)
    for key,values in answer_fields.items():
        if values:
            bad.update(values-source_fields[key])
    return GuardResult(not bad,bad,"unsupported or wrong-field numeric claim" if bad else "")
