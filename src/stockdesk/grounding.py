"""Checks every claim an agent makes against the evidence, in code.

A claim is *grounded* when
1. it cites at least one fact id that exists (unknown ids are removed and reported), and
2. every number in its text appears in one of the cited facts, allowing for the rounding the claim uses
   (fact 71.23 -> "71.2" or "71" are fine, "75" is not), percent/fraction forms (0.234 vs 23.4%) and
   scale words (4.88T vs 4,880 billion).

Ungrounded claims are kept in the report (marked) but never reach the next agent, so a made-up number can't
spread through the debate into the recommendation.
"""

from __future__ import annotations

import math
import re

from .schemas import Claim, Fact, VerifiedClaim

_NUM = re.compile(
    r"(?<![A-Za-z0-9_.])(?<![A-Za-z]-)([-+−]?)(\d{1,3}(?:,\d{2,3})+|\d+)(\.\d+)?\s*"
    # single-letter scales must be capitals: "4.9B" is billions, but "12m" (as in "1m, 3m, 12m returns") is months
    r"(%|x\b|×|bps\b|(?i:trillion|billion|million|crore|lakh|bn|mn|cr)\b|[TBMK]\b)?",
)
_SCALE = {"t": 1e12, "trillion": 1e12, "b": 1e9, "bn": 1e9, "billion": 1e9, "m": 1e6, "mn": 1e6, "million": 1e6,
          "k": 1e3, "crore": 1e7, "cr": 1e7, "lakh": 1e5}
_ID = re.compile(r"\b([A-Z]{1,2}\d{1,3})\b")
_DATE = re.compile(r"\b(19|20)\d{2}-\d{2}-\d{2}\b|\b\d{1,2} (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* (?:19|20)\d{2}\b")


def numbers(text: str) -> list[tuple[float, int, str]]:
    """(value, decimals, unit) for every number in `text`. Values with a scale word are multiplied out."""
    out = []
    for m in _NUM.finditer(text):
        sign, whole, frac, unit = m.group(1), m.group(2), m.group(3) or "", (m.group(4) or "").lower()
        v = float(whole.replace(",", "") + frac)
        if sign in ("-", "−"):
            v = -v
        decimals = len(frac) - 1 if frac else 0
        if unit in _SCALE:
            v *= _SCALE[unit]
        out.append((v, decimals, unit))
    return out


def _ignorable(v: float, decimals: int, unit: str, text: str) -> bool:
    if unit:
        return False
    if decimals == 0 and 1990 <= abs(v) <= 2100:  # years
        return True
    return decimals == 0 and abs(v) <= 10  # small counts ("3 quarters", "2 of 5 tests")


def _candidates(fact: Fact) -> list[float]:
    vals = [v for v, _, _ in numbers(f"{fact.label} {fact.display} {fact.text} {fact.source} {fact.date}")]
    if fact.value is not None and math.isfinite(fact.value):
        vals += [fact.value, fact.value * 100]
    return vals


def _matches(v: float, decimals: int, unit: str, cands: list[float]) -> bool:
    tol_round = 0.5 * 10 ** (-decimals) + 1e-9
    for c in cands:
        for target in (c, abs(c)) if v >= 0 else (c,):
            if unit in _SCALE:
                if abs(v - target) <= max(abs(target) * 0.006, 0.5 * 10 ** (-decimals) * _SCALE[unit]):
                    return True
            elif abs(v - target) <= tol_round or (abs(target) > 1000 and abs(v - target) <= abs(target) * 0.002):
                return True
    return False


def verify_claim(claim: Claim | dict, facts: dict[str, Fact], claim_id: str) -> VerifiedClaim:
    if isinstance(claim, dict):
        claim = Claim(**claim)
    text = claim.text.strip()
    ids = [i.strip().strip("[]").upper() for i in claim.fact_ids if i and i.strip()]
    # ids sometimes end up in the text only ("RSI is 71.2 [T7]"): accept them
    ids += [i for i in _ID.findall(text) if i in facts and i not in ids]
    unknown = [i for i in ids if i not in facts]
    known = [i for i in dict.fromkeys(ids) if i in facts]
    problems = [f"unknown fact id {i}" for i in unknown]
    if not known:
        return VerifiedClaim(id=claim_id, text=text, fact_ids=[], status="unsupported",
                             problems=problems + ["cites no existing fact"])
    cands = [c for i in known for c in _candidates(facts[i])]
    # don't treat the "7" in "T7" or the parts of a date as quantitative claims
    stripped = _DATE.sub(" ", _ID.sub(" ", text))
    bad = []
    for v, decimals, unit in numbers(stripped):
        if _ignorable(v, decimals, unit, stripped):
            continue
        if not _matches(v, decimals, unit, cands):
            bad.append(_fmt(v, decimals, unit))
    if bad:
        return VerifiedClaim(id=claim_id, text=text, fact_ids=known, status="bad_number",
                             problems=problems + [f"number not in the cited facts: {', '.join(bad)}"])
    return VerifiedClaim(id=claim_id, text=text, fact_ids=known, status="grounded", problems=problems)


def supported_by_text(claim: str, source: str) -> bool:
    """True when every non-trivial number in `claim` also appears in `source` (rounding allowed).

    The light check for free-text summaries, which have no fact IDs to cite."""
    cands = [v for v, _, _ in numbers(_DATE.sub(" ", source))]
    return all(_ignorable(v, d, u, claim) or _matches(v, d, u, cands) for v, d, u in numbers(_DATE.sub(" ", claim)))


def _fmt(v: float, decimals: int, unit: str) -> str:
    if unit in _SCALE:
        return f"{v / _SCALE[unit]:.{decimals}f}{unit}"
    return f"{v:.{decimals}f}{unit}"


def verify_all(claims: list, facts: dict[str, Fact], prefix: str) -> list[VerifiedClaim]:
    return [verify_claim(c, facts, f"{prefix}{i}") for i, c in enumerate(claims, 1)]


def rate(claims: list[VerifiedClaim]) -> tuple[int, int]:
    return sum(c.ok for c in claims), len(claims)
