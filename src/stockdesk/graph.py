"""The desk as a LangGraph workflow.

    collect ──┬─ news ─────────┐
              ├─ fundamentals ─┤
              ├─ technical ────┼─ open_debate ─┬─ bull ─┐
              └─ sentiment ────┘               └─ bear ─┴─ debate_check ─(another round?)─┐
                                                                   │                      │
                                                                   └─ risk_manager ─ portfolio_manager ─ finalize

- The four analysts run in parallel; so do the bull and the bear in each round.
- The debate runs up to STOCKDESK_DEBATE_ROUNDS rounds and stops early when neither side's confidence moves
  by more than STOCKDESK_DEBATE_CONVERGE points (they've stopped persuading each other).
- Every claim is checked against the fact sheet (grounding.py) as soon as it is made.
- finalize applies the code-enforced rules to the Portfolio Manager's answer.
- State is checkpointed in SQLite after every step: a run stopped by the free-tier quota resumes where it left
  off (`desk resume <run_id>`), without repeating finished calls.
"""

from __future__ import annotations

import logging
import math
import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from . import grounding, sandbox
from .agents import analysts as analyst_agents
from .agents import debate, portfolio_manager, risk_manager
from .agents.common import company_line
from .config import DISCLAIMER, Settings
from .llm import LLM
from .schemas import RATING_DIR, Claim, Fact, Recommendation, VerifiedClaim

log = logging.getLogger(__name__)

ANALYST_ROLES = ("news", "fundamentals", "technical", "sentiment")
MAX_ROUNDS = 4


def _merge(a: dict | None, b: dict | None) -> dict:
    return {**(a or {}), **(b or {})}


class DeskState(TypedDict, total=False):
    run_id: str
    ticker: str
    as_of: str
    blind: bool
    rounds: int
    meta: dict
    facts: list[dict]
    custom_facts: Annotated[list[dict], operator.add]
    doc_ids: dict
    quant: dict
    limits: dict
    risk_metrics: dict
    flags: list[str]
    fundamentals: dict
    news: list[dict]
    analysts: Annotated[dict, _merge]
    round: int
    turns: Annotated[list[dict], operator.add]
    debate_stop: str
    risk: dict
    pm: dict
    recommendation: dict


def all_facts(state: dict) -> dict[str, Fact]:
    return {f["id"]: Fact(**f) for f in state.get("facts", []) + state.get("custom_facts", [])}


def evidence(state: dict, categories: tuple[str, ...] = (), doc_role: str | None = None,
             include_docs: bool = False) -> str:
    facts = all_facts(state)
    doc_ids = set(state.get("doc_ids", {}).get(doc_role, [])) if doc_role else set()
    if include_docs:
        doc_ids = {i for ids in state.get("doc_ids", {}).values() for i in ids}
    rows = [f for f in facts.values() if (not categories or f.category in categories) and f.category != "doc"]
    rows += [facts[i] for i in sorted(doc_ids, key=lambda x: int(x[1:])) if i in facts]
    return "\n".join(f.render() for f in rows)


def build(llm: LLM, cfg: Settings, prepare_fn, checkpointer=None):
    """`prepare_fn(state) -> dict` gathers the data (research.prepare, injected so tests can use fakes)."""

    def collect(state: DeskState) -> dict:
        return prepare_fn(state)

    def make_analyst(role: str):
        spec = analyst_agents.ROLES[role]

        def node(state: DeskState) -> dict:
            cats = spec["categories"] + analyst_agents.EXTRA_FACTS.get(role, ())
            ev = evidence(state, cats, doc_role=spec["docs"])
            out = analyst_agents.run(llm, role, company_line(state), ev)
            facts = all_facts(state)
            prefix = role[:4].upper()
            report = {
                "role": role, "stance": out.stance, "score": max(-5, min(5, int(out.score))),
                "confidence": max(0, min(100, int(out.confidence))), "summary": out.summary,
                "points": [c.model_dump() for c in grounding.verify_all(out.points, facts, prefix)],
                "risks": [c.model_dump() for c in grounding.verify_all(out.risks, facts, f"{prefix}R")],
                "watch": out.watch[:3], "extras": {},
            }
            update: dict = {}
            if role == "news":
                report["extras"]["catalysts"] = [c.model_dump() for c in out.catalysts]
            if role == "sentiment":
                known = {f.id for f in facts.values() if f.category == "news"}
                scores = [h.model_dump() for h in out.headline_scores if h.id in known]
                report["extras"]["headline_scores"] = scores
                report["extras"]["agreement"] = tone_agreement(scores, facts)
            if role == "technical":
                customs = []
                for i, ci in enumerate(out.custom_indicators[:3], 1):
                    try:
                        import pandas as pd

                        prices = pd.read_pickle(f"{cfg.runs_dir / state['run_id'] / 'prices.pkl'}")
                        v = sandbox.last_value(ci.expression, prices)
                        status = "ok" if v is not None else "no value"
                    except Exception as e:  # sandbox refused or failed: report it, don't crash the run
                        v, status = None, f"rejected: {e}"
                    customs.append({"name": ci.name, "expression": ci.expression, "why": ci.why, "value": v,
                                    "status": status})
                    if v is not None:
                        update.setdefault("custom_facts", []).append(Fact(
                            id=f"C{i}", category="custom", label=f"{ci.name} = {ci.expression}",
                            display=f"{v:.4g}", value=v, text=f"Requested by the Technical Analyst: {ci.why}",
                            source="indicator sandbox").model_dump())
                report["extras"]["custom_indicators"] = customs
            update["analysts"] = {role: report}
            return update

        return node

    def open_debate(state: DeskState) -> dict:
        return {"round": 1}

    def make_debater(side: str):
        def node(state: DeskState) -> dict:
            rnd = state.get("round", 1)
            facts = all_facts(state)
            out = debate.run(llm, side, rnd, company_line(state), evidence(state, include_docs=True),
                             state["analysts"], state.get("turns", []))
            prefix = f"{side.upper()}{rnd}."
            args = grounding.verify_all(out.arguments, facts, prefix)
            opp_ids = {a["id"] for t in state.get("turns", []) if t["side"] != side for a in t["arguments"]}
            rebuttals = [grounding.verify_claim(Claim(text=r.text, fact_ids=r.fact_ids), facts, f"re:{r.target}")
                         for r in out.rebuttals if r.target in opp_ids]
            turn = {"side": side, "round": rnd, "arguments": [a.model_dump() for a in args],
                    "rebuttals": [r.model_dump() for r in rebuttals],
                    "concessions": [c for c in out.concessions if c in opp_ids],
                    "confidence": max(0, min(100, int(out.confidence))), "closing": out.closing}
            return {"turns": [turn]}

        return node

    def debate_check(state: DeskState) -> dict:
        rnd = state.get("round", 1)
        limit = min(state.get("rounds", cfg.debate_rounds), MAX_ROUNDS)
        if rnd >= limit:
            return {"debate_stop": f"completed {rnd} round(s)"}
        if rnd >= 2:
            moved = []
            for side in ("bull", "bear"):
                conf = [t["confidence"] for t in sorted(state["turns"], key=lambda t: t["round"]) if t["side"] == side]
                moved.append(abs(conf[-1] - conf[-2]) if len(conf) >= 2 else 100)
            if max(moved) <= cfg.debate_converge:
                return {"debate_stop": f"converged after round {rnd} (confidence moved at most {max(moved)} points)"}
        return {"round": rnd + 1}

    def after_check(state: DeskState):
        return "risk_manager" if state.get("debate_stop") else ["bull", "bear"]

    def after_open(state: DeskState):
        return ["bull", "bear"] if state.get("rounds", cfg.debate_rounds) > 0 else "risk_manager"

    def risk_node(state: DeskState) -> dict:
        facts = all_facts(state)
        limits = state["limits"]
        out = risk_manager.run(llm, company_line(state),
                               evidence(state, ("risk", "technical", "profile"), doc_role="risk"),
                               limits, state.get("flags", []), debate_summary(state))
        disclosures = grounding.verify_all(out.disclosures, facts, "RISK")
        return {"risk": {"metrics": state["risk_metrics"], **limits, "flags": state.get("flags", []),
                         "summary": out.summary, "disclosures": [d.model_dump() for d in disclosures],
                         "scenario": out.scenario, "monitor": out.monitor[:4]}}

    def pm_node(state: DeskState) -> dict:
        turns = sorted(state.get("turns", []), key=lambda t: (t["round"], t["side"]))
        out = portfolio_manager.run(llm, company_line(state), evidence(state, include_docs=True), state["quant"],
                                    state["analysts"], "\n\n".join(debate.render_turn(t) for t in turns),
                                    debate.scorecard(turns), state["risk"])
        return {"pm": out.model_dump()}

    def finalize(state: DeskState) -> dict:
        return {"recommendation": enforce(state, cfg).model_dump()}

    g = StateGraph(DeskState)
    g.add_node("collect", collect)
    for role in ANALYST_ROLES:
        g.add_node(role, make_analyst(role))
        g.add_edge("collect", role)
    g.add_node("open_debate", open_debate)
    g.add_node("bull", make_debater("bull"))
    g.add_node("bear", make_debater("bear"))
    g.add_node("debate_check", debate_check)
    g.add_node("risk_manager", risk_node)
    g.add_node("portfolio_manager", pm_node)
    g.add_node("finalize", finalize)
    g.add_edge(START, "collect")
    g.add_edge(list(ANALYST_ROLES), "open_debate")
    g.add_conditional_edges("open_debate", after_open, ["bull", "bear", "risk_manager"])
    g.add_edge(["bull", "bear"], "debate_check")
    g.add_conditional_edges("debate_check", after_check, ["bull", "bear", "risk_manager"])
    g.add_edge("risk_manager", "portfolio_manager")
    g.add_edge("portfolio_manager", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)


# --------------------------------------------------------------------------- helpers
def tone_agreement(scores: list[dict], facts: dict[str, Fact]) -> dict:
    """How well the LLM's headline scores agree with the word-list scores (a sanity check on both)."""
    pairs = [(s["score"], facts[s["id"]].value or 0.0) for s in scores if s.get("relevant", True) and s["id"] in facts]
    if len(pairs) < 3:
        return {"n": len(pairs)}
    same = sum((a > 0.1 and b > 0) or (a < -0.1 and b < 0) or (abs(a) <= 0.1 and b == 0) for a, b in pairs)
    xs, ys = zip(*pairs)
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    cov = sum((x - mx) * (y - my) for x, y in pairs)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return {"n": len(pairs), "direction_agreement": round(same / len(pairs), 2),
            "correlation": round(cov / (sx * sy), 2) if sx and sy else None,
            "llm_mean": round(mx, 2), "wordlist_mean": round(my, 2)}


def debate_summary(state: dict) -> str:
    turns = sorted(state.get("turns", []), key=lambda t: (t["round"], t["side"]))
    if not turns:
        return "(no debate this run)"
    last = {t["side"]: t for t in turns}
    return "\n".join(f"- {s}: {t['closing']} (confidence {t['confidence']})" for s, t in last.items())


def enforce(state: dict, cfg: Settings) -> Recommendation:
    """Apply the desk's hard rules to the Portfolio Manager's answer. Every change is recorded."""
    pm, meta, limits, q = state["pm"], state["meta"], state["limits"], state["quant"]
    facts = all_facts(state)
    notes: list[str] = []
    scale = meta.get("price_scale") or 1.0
    price = meta["price"]

    reasons = grounding.verify_all([Claim(**c) for c in pm["reasons"]], facts, "PM")
    disclosures = grounding.verify_all([Claim(**c) for c in pm["risk_disclosures"]], facts, "PMR")
    dropped = sum(not c.ok for c in reasons + disclosures)
    if dropped:
        notes.append(f"{dropped} of the Portfolio Manager's points failed the evidence check and are not counted.")
    ok_disc = [d for d in disclosures if d.ok]
    if len(ok_disc) < 3:
        have = {(d.text, tuple(d.fact_ids)) for d in ok_disc} | {tuple(d.fact_ids) for d in ok_disc}
        extra = [VerifiedClaim(**d) for d in state.get("risk", {}).get("disclosures", [])
                 if d["status"] == "grounded" and tuple(d["fact_ids"]) not in have and (d["text"], tuple(d["fact_ids"])) not in have]
        need = 3 - len(ok_disc)
        if extra:
            disclosures += extra[:need]
            notes.append(f"Added {min(need, len(extra))} of the Risk Manager's disclosures so at least three "
                         "verified risks are shown.")

    rating = pm["rating"]
    if limits["veto"] and RATING_DIR[rating] > 0:
        notes.append(f"Risk veto: rating capped from {rating} to Hold ({' '.join(limits['veto_reasons'])}).")
        rating = "Hold"
    conviction = max(1, min(5, int(pm.get("conviction") or 1)))
    horizon = max(5, min(252, int(pm.get("horizon_days") or cfg.horizon_days)))

    # quant disagreement must be explained
    qdir = RATING_DIR[q["rating"]]
    if (RATING_DIR[rating] * qdir < 0) or abs(RATING_DIR[rating] - qdir) >= 2:
        if not (pm.get("quant_override_reason") or "").strip():
            conviction = max(1, conviction - 1)
            notes.append(f"The rating disagrees with the quant model ({q['rating']}) without a reason: "
                         "conviction lowered by one.")
        else:
            notes.append(f"Overrides the quant model ({q['rating']}): {pm['quant_override_reason'].strip()}")

    # size
    asked = max(0.0, float(pm.get("position_pct") or 0.0))
    if RATING_DIR[rating] <= 0:
        size = 0.0
        if asked > 0:
            notes.append(f"Position set to 0% for a {rating} rating (the PM asked for {asked:.1f}%).")
    else:
        if asked <= 0:
            asked = limits["max_position_pct"] * conviction / 5
            notes.append(f"No size given for a {rating}: sized at {asked:.2f}% from conviction and the risk limit.")
        size = min(asked, limits["max_position_pct"])
        if asked > limits["max_position_pct"] + 1e-9:
            notes.append(f"Position cut from {asked:.1f}% to the risk limit of {limits['max_position_pct']}%.")

    # target sanity (blind replays quote index points: convert back to real prices)
    target = pm.get("target_price")
    if target is not None:
        target = float(target) / scale
        vol = (meta.get("vol_1y") or 30.0) / 100
        if target <= 0:
            target = None
            notes.append("Dropped a non-positive price target.")
        else:
            z = math.log(target / price) / (vol * math.sqrt(horizon / 252))
            if abs(z) > 2.5:
                notes.append(f"Dropped the price target {target:,.2f}: a {target / price - 1:+.0%} move in {horizon} "
                             f"trading days is {abs(z):.1f} standard deviations for this stock's volatility.")
                target = None
            elif RATING_DIR[rating] > 0 and target < price or RATING_DIR[rating] < 0 and target > price:
                notes.append(f"Note: the target {target:,.2f} points the other way from the {rating} rating.")
    stop = limits.get("stop_price") if RATING_DIR[rating] > 0 else None

    grounding_stats = {}
    for role, rep in state.get("analysts", {}).items():
        claims = [VerifiedClaim(**c) for c in rep["points"] + rep["risks"]]
        grounding_stats[role] = list(grounding.rate(claims))
    for side in ("bull", "bear"):
        claims = [VerifiedClaim(**c) for t in state.get("turns", []) if t["side"] == side
                  for c in t["arguments"] + t["rebuttals"]]
        if claims:
            grounding_stats[side] = list(grounding.rate(claims))
    if state.get("risk", {}).get("disclosures"):
        grounding_stats["risk"] = list(grounding.rate([VerifiedClaim(**d) for d in state["risk"]["disclosures"]]))
    grounding_stats["pm"] = list(grounding.rate(reasons + disclosures))

    return Recommendation(
        run_id=state["run_id"], ticker=meta["ticker"], name=meta["name"], as_of=meta["as_of"], blind=meta["blind"],
        rating=rating, pm_rating=pm["rating"], conviction=conviction, horizon_days=horizon, price=price,
        currency=meta["currency"], target_price=target, stop_price=stop, position_pct=round(size, 2),
        quant_score=q["score"], quant_rating=q["rating"], thesis=pm["thesis"], reasons=reasons,
        risk_disclosures=disclosures, change_my_mind=pm["change_my_mind"],
        quant_override_reason=pm.get("quant_override_reason", ""), plain_summary=pm["plain_summary"],
        enforcement=notes, grounding=grounding_stats, disclaimer=DISCLAIMER)

