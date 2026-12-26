"""Bull vs Bear. Each side argues from the analysts' verified findings and the facts, then rebuts the other
side's arguments by id. Both sides of a round run in parallel and see only the opponent's previous round, so
neither gets the last word for free. Code keeps score: grounded arguments, rebuttals, concessions and the
opponent's arguments left unanswered."""

from __future__ import annotations

from ..llm import LLM
from ..schemas import DebateOut, DebateTurn
from .common import EVIDENCE_RULES, render_claims

SIDES = {
    "bull": ("Bull", "You argue FOR buying the stock over the next few months. Build the strongest honest case: "
                     "the evidence that the business, the price trend or sentiment will surprise positively."),
    "bear": ("Bear", "You argue AGAINST owning the stock over the next few months. Build the strongest honest case: "
                     "what could go wrong, what is already priced in, and which risks the bulls underrate."),
}


def system_prompt(side: str) -> str:
    name, brief = SIDES[side]
    return (f"You are the {name} on an equity research desk's investment committee.\n{brief}\n"
            "Argue like a good analyst, not a salesperson: use the best evidence, attack the opponent's strongest "
            "points (not their weakest), and concede points that are simply true. Your confidence must move if "
            f"the other side lands a real blow.\n\n{EVIDENCE_RULES}")


def analyst_digest(analysts: dict) -> str:
    out = []
    for role, rep in analysts.items():
        out.append(f"## {role.title()} analyst: {rep['stance']} (score {rep['score']}, confidence {rep['confidence']})\n"
                   f"{rep['summary']}\nFindings:\n{render_claims(rep['points'])}\nRisks:\n{render_claims(rep['risks'])}")
    return "\n\n".join(out)


def render_turn(turn: dict) -> str:
    t = DebateTurn(**turn)
    label = t.side.upper()
    lines = [f"{label} round {t.round} (confidence {t.confidence}): {t.closing}", "Arguments:"]
    lines += [f"- [{a.id}] {a.text} (facts {', '.join(a.fact_ids)})" for a in t.arguments if a.ok]
    if any(r.ok for r in t.rebuttals):
        lines.append("Rebuttals:")
        lines += [f"- answering {r.id.removeprefix('re:')}: {r.text}" for r in t.rebuttals if r.ok]
    if t.concessions:
        lines.append(f"Conceded: {', '.join(t.concessions)}")
    return "\n".join(lines)


def run(llm: LLM, side: str, rnd: int, company: str, facts: str, analysts: dict, history: list[dict]) -> DebateOut:
    opp = "bear" if side == "bull" else "bull"
    mine = [t for t in history if t["side"] == side]
    theirs = [t for t in history if t["side"] == opp]
    parts = [f"Company: {company}", f"ANALYST REPORTS (verified findings only)\n{analyst_digest(analysts)}",
             f"EVIDENCE\n{facts}"]
    if theirs:
        parts.append("THE DEBATE SO FAR\n" + "\n\n".join(render_turn(t) for t in sorted(history, key=lambda x: (x["round"], x["side"]))))
        parts.append(f"This is round {rnd}. Rebut the {opp}'s strongest arguments from round {theirs[-1]['round']} "
                     f"by their ids (e.g. {theirs[-1]['arguments'][0]['id'] if theirs[-1]['arguments'] else opp.upper() + '1.1'}), "
                     "add or sharpen your own arguments, and concede what is true.")
    else:
        parts.append("This is round 1: make your opening case (no rebuttals yet).")
    if mine:
        parts.append(f"Your confidence last round was {mine[-1]['confidence']}.")
    return llm.structured(system=system_prompt(side), prompt="\n\n".join(parts), schema=DebateOut, effort="medium",
                          max_tokens=6000)


def scorecard(turns: list[dict]) -> dict:
    """Code-computed debate statistics for the Portfolio Manager and the report."""
    out = {}
    for side, opp in (("bull", "bear"), ("bear", "bull")):
        mine = [DebateTurn(**t) for t in turns if t["side"] == side]
        theirs = [DebateTurn(**t) for t in turns if t["side"] == opp]
        args = [a for t in mine for a in t.arguments]
        rebuttals = [r for t in mine for r in t.rebuttals]
        answered_by_opp = {r.id.removeprefix("re:") for t in theirs for r in t.rebuttals if r.ok}
        conceded_by_opp = {c for t in theirs for c in t.concessions}
        grounded = [a for a in args if a.ok]
        # only arguments the opponent had a later round to answer can count as unanswered
        last_opp_round = max((t.round for t in theirs), default=0)
        answerable = [a for t in mine if t.round < last_opp_round for a in t.arguments if a.ok]
        out[side] = {
            "arguments": len(args), "grounded": len(grounded),
            "rebuttals": sum(r.ok for r in rebuttals),
            "unanswered": [a.id for a in answerable if a.id not in answered_by_opp and a.id not in conceded_by_opp],
            "conceded_by_opponent": sorted(conceded_by_opp & {a.id for a in args}),
            "confidence": [t.confidence for t in mine],
        }
    return out
