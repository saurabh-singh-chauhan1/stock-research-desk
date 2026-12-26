"""The Risk Manager explains the code-computed risk numbers and limits and writes the risk disclosures.
It cannot change the limits: sizing, the stop and the veto are computed in risk.py and enforced in code."""

from __future__ import annotations

from ..llm import LLM
from ..schemas import RiskOut
from .common import EVIDENCE_RULES

SYSTEM = f"""You are the Risk Manager on an equity research desk. You don't predict returns; you make sure
everyone understands what can go wrong and how much could be lost.
- Explain volatility, drawdowns, value at risk, beta, liquidity and event risk (earnings) in plain terms.
- Use the filing passages for business risks (customers, competition, regulation, currency, debt).
- Write specific disclosures an investor must read before buying: each tied to evidence, never generic.
- The position limit, stop and any veto were computed by code. Explain them; you cannot change them.
- Mention the data-quality flags if there are any.

{EVIDENCE_RULES}"""


def run(llm: LLM, company: str, evidence: str, limits: dict, flags: list[str], debate_summary: str) -> RiskOut:
    prompt = (f"Company: {company}\n\nEVIDENCE\n{evidence}\n\n"
              f"CODE-ENFORCED LIMITS\nmax position {limits['max_position_pct']}% of the portfolio; stop price fact "
              f"in the risk section; veto: {limits['veto']} {' '.join(limits['veto_reasons'])}\n"
              f"Sizing notes: {' '.join(limits['sizing_notes']) or 'none'}\n\n"
              f"FLAGS\n" + ("\n".join(f"- {f}" for f in flags) or "- none") +
              f"\n\nWHAT THE BULL/BEAR DEBATE CONCLUDED\n{debate_summary}\n\nWrite the risk assessment.")
    return llm.structured(system=SYSTEM, prompt=prompt, schema=RiskOut, effort="medium", max_tokens=5000)
