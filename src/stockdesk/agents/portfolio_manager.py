"""The Portfolio Manager weighs everything and makes the call. The only call made with the stronger model.

Its answer is checked and constrained in code afterwards (graph.finalize): ungrounded reasons are dropped,
the size is clipped to the risk limit, a risk veto caps the rating at Hold, an implausible target is flagged,
and a disagreement with the quant model must be explained."""

from __future__ import annotations

from ..llm import LLM
from ..schemas import PMOut
from .common import EVIDENCE_RULES, render_claims

SYSTEM = f"""You are the Portfolio Manager of an equity research desk. You make the final call on the stock
after hearing four analysts, a bull vs bear debate, the risk manager and a quant model.
- Weigh the evidence, not the volume of argument. Unanswered arguments and concessions matter.
- Ratings: Strong Buy, Buy, Hold, Sell, Strong Sell. Hold is a legitimate answer when the evidence is mixed.
- Conviction 1-5. Horizon in trading days (21 = one month, 63 = three months, 126 = six months).
- position_pct: your suggested size as % of the portfolio (0 unless Buy/Strong Buy). The risk limit is enforced
  by code, so a larger number will be cut.
- target_price: only if the evidence supports one (e.g. analyst targets, resistance levels), else null. Use the
  same price units as the facts.
- If your rating differs from the quant model's rating, explain why in quant_override_reason.
- Give at least three explicit risk disclosures, each citing facts.
- plain_summary: explain the decision to a beginner in 4-6 short sentences, without jargon.

{EVIDENCE_RULES}"""


def run(llm: LLM, company: str, evidence: str, quant: dict, analysts: dict, debate_text: str, scorecard: dict,
        risk: dict) -> PMOut:
    analyst_lines = "\n".join(
        f"- {role}: {r['stance']} (score {r['score']}/5, confidence {r['confidence']}) - {r['summary']}"
        for role, r in analysts.items())
    sc = "\n".join(f"- {side}: {s['grounded']} grounded arguments, {s['rebuttals']} rebuttals, unanswered: "
                   f"{', '.join(s['unanswered']) or 'none'}, conceded by the other side: "
                   f"{', '.join(s['conceded_by_opponent']) or 'none'}, confidence by round {s['confidence']}"
                   for side, s in scorecard.items())
    prompt = f"""Company: {company}

QUANT MODEL: score {quant['score']:+.1f} of 100 -> {quant['rating']}

ANALYSTS
{analyst_lines}

BULL VS BEAR DEBATE
{debate_text or '(no debate this run)'}

DEBATE SCORECARD (computed by code)
{sc or '- none'}

RISK MANAGER
{risk['summary']}
Disclosures:
{render_claims(risk['disclosures'])}
Code-enforced limit: max position {risk['max_position_pct']}%; veto: {risk['veto']} {' '.join(risk['veto_reasons'])}
Flags: {'; '.join(risk['flags']) or 'none'}

EVIDENCE
{evidence}

Make the call."""
    return llm.structured(system=SYSTEM, prompt=prompt, schema=PMOut, effort="high", max_tokens=8000)
