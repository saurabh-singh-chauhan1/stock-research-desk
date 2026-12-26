"""The whole desk on the offline sample with fake agents: graph, enforcement, resume, ledger, scorecard, paper
trading, backtests and the briefing."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from conftest import FABRICATED, FakeLLM, cfg_for
from stockdesk import backtest as bt, briefing, paper
from stockdesk.agents.debate import scorecard as debate_scorecard
from stockdesk.llm import QuotaExhausted
from stockdesk.rag import DocIndex
from stockdesk.sample import SampleProvider
from stockdesk.scorecard import evaluate, past_dates, quant_history
from stockdesk.service import Desk, calls_needed

AS_OF = date(2026, 11, 30)


def desk(cfg, llm) -> Desk:
    return Desk(cfg, llm=llm, index=DocIndex(cfg, dense=False), fetch=False)


@pytest.fixture
def run(cfg):
    llm = FakeLLM()
    state = desk(cfg, llm).research("LARK.DEMO", AS_OF)
    return cfg, llm, state


def test_full_run(run):
    cfg, llm, state = run
    rec = state["recommendation"]
    # 4 analysts + 2 rounds x 2 debaters + risk + PM
    assert len(llm.calls) == calls_needed(2) == 10
    assert llm.count("PMOut") == 1 and [c["effort"] for c in llm.calls if c["schema"] == "PMOut"] == ["high"]
    assert set(state["analysts"]) == {"news", "fundamentals", "technical", "sentiment"}
    # fabricated claims were caught, grounded ones kept
    pts = state["analysts"]["fundamentals"]["points"]
    assert any(p["text"] == FABRICATED and p["status"] == "bad_number" for p in pts)
    assert sum(p["status"] == "grounded" for p in pts) >= 2
    # the debate: 2 rounds, rebuttals in round 2 only, a concession recorded
    turns = state["turns"]
    assert sorted((t["side"], t["round"]) for t in turns) == [("bear", 1), ("bear", 2), ("bull", 1), ("bull", 2)]
    assert all(not t["rebuttals"] for t in turns if t["round"] == 1)
    assert any(t["rebuttals"] for t in turns if t["round"] == 2)
    sc = debate_scorecard(turns)
    assert sc["bull"]["conceded_by_opponent"]
    # every claim copied from a real fact line passes; only the fabricated ones fail (no false rejections)
    claims = [c for a in state["analysts"].values() for c in a["points"] + a["risks"]]
    claims += [c for t in turns for c in t["arguments"]] + state["risk"]["disclosures"]
    wrong = [c for c in claims if (c["status"] == "grounded") == (c["text"] == FABRICATED)]
    assert not wrong, wrong[:3]
    # documents were retrieved and cited as facts (sample annual report / transcript)
    assert any(f["category"] == "doc" for f in state["facts"])
    assert state["meta"]["documents"] == 3


def test_enforcement(run):
    cfg, llm, state = run
    rec = state["recommendation"]
    limit = state["limits"]["max_position_pct"]
    assert rec["position_pct"] == pytest.approx(limit)  # 50% asked, cut to the limit
    assert rec["target_price"] is None  # 10x the price in 3 months is not plausible
    notes = " ".join(rec["enforcement"])
    assert "cut from 50.0%" in notes and "Dropped the price target" in notes
    assert "failed the evidence check" in notes  # the PM's fabricated reason
    grounded = [d for d in rec["risk_disclosures"] if d["status"] == "grounded"]
    assert len(grounded) >= 3 and len({d["text"] for d in grounded}) == len(grounded)  # no duplicates
    assert rec["stop_price"] and rec["stop_price"] < rec["price"]
    assert rec["disclaimer"].startswith("For education and research only")
    assert rec["grounding"]["pm"][0] < rec["grounding"]["pm"][1]


def test_quant_disagreement_needs_a_reason(cfg):
    # The sample's quant model says Sell on this date; a Strong Buy with no reason loses a conviction point.
    state = desk(cfg, FakeLLM(pm_rating="Strong Buy")).research("LARK.DEMO", AS_OF, rounds=0)
    rec = state["recommendation"]
    if rec["quant_rating"] in ("Sell", "Strong Sell", "Hold"):
        assert rec["conviction"] == 3 and "without a reason" in " ".join(rec["enforcement"])
    explained = desk(cfg, FakeLLM(pm_rating="Strong Buy", override="Orders are accelerating.")).research(
        "LARK.DEMO", AS_OF, rounds=0)["recommendation"]
    assert explained["conviction"] == 4


def test_custom_indicators_sandboxed(run):
    _, _, state = run
    customs = state["analysts"]["technical"]["extras"]["custom_indicators"]
    assert customs[0]["status"] == "ok" and customs[0]["value"] is not None
    assert customs[1]["status"].startswith("rejected")
    assert [f["id"] for f in state["custom_facts"]] == ["C1"]


def test_sentiment_agreement_and_unknown_headlines(run):
    _, _, state = run
    ex = state["analysts"]["sentiment"]["extras"]
    assert all(h["id"] != "N999" for h in ex["headline_scores"])  # made-up id dropped
    assert ex["agreement"]["n"] >= 3


def test_ledger_report_and_runs(run):
    cfg, _, state = run
    from stockdesk.store import Store

    store = Store(cfg)
    recs = store.recommendations("LARK.DEMO")
    assert len(recs) == 1 and recs[0]["source"] == "replay"  # 2026-11-30 is in the past
    run_row = store.get_run(state["run_id"])
    assert run_row["status"] == "done" and Path(run_row["report_path"]).exists()
    md = Path(state["report_paths"]["md"]).read_text(encoding="utf-8")
    assert "Bull vs Bear" in md and "Risk disclosures" in md and "not financial advice" in md
    assert "|---|---|\n| Rating | **" in md  # table rows stay together, so the tables render
    assert "<h2>Charts</h2>" in Path(state["report_paths"]["html"]).read_text(encoding="utf-8")


def test_debate_converges_early(cfg):
    import dataclasses

    c = dataclasses.replace(cfg, debate_converge=10)
    llm = FakeLLM()
    state = desk(c, llm).research("LARK.DEMO", AS_OF, rounds=4)
    assert "converged after round 2" in state["debate_stop"]
    assert llm.count("DebateOut") == 4


def test_no_debate(cfg):
    llm = FakeLLM()
    state = desk(cfg, llm).research("LARK.DEMO", AS_OF, rounds=0)
    assert llm.count("DebateOut") == 0 and state["recommendation"]["rating"]


def test_resume_after_quota_does_not_repeat_calls(cfg):
    first = FakeLLM(quota_after=5)
    d = desk(cfg, first)
    with pytest.raises(QuotaExhausted):
        d.research("LARK.DEMO", AS_OF)
    run_id = d.store.list_runs()[0]["id"]
    assert d.store.get_run(run_id)["status"] == "paused"
    second = FakeLLM()
    state = desk(cfg, second).resume(run_id)
    assert state["recommendation"]["rating"]
    assert first.count("AnalystOut") + second.count("AnalystOut") == 1  # the fundamentals analyst ran once
    assert len(first.calls) + len(second.calls) == 10


def test_blind_replay_hides_identity_from_every_prompt(cfg):
    llm = FakeLLM()
    state = desk(cfg, llm).research("LARK.DEMO", date(2025, 9, 30), blind=True, rounds=1)
    for c in llm.calls:
        assert "Larkspur" not in c["prompt"] and "LARK" not in c["prompt"], c["schema"]
    rec = state["recommendation"]
    assert rec["blind"] and rec["price"] == pytest.approx(
        SampleProvider().prices("LARK.DEMO", date(2025, 9, 1), date(2025, 9, 30))["Close"].iloc[-1])
    # the FY2026 annual report (published mid-2026) and the Oct-2026 call must not be visible in Sep 2025
    assert state["meta"]["documents"] == 1


def test_scorecard_grades_quant_history(cfg):
    from stockdesk.store import Store

    store = Store(cfg)
    dates = past_dates("LARK.DEMO", 6, 42, cfg)
    assert len(dates) == 6 and dates == sorted(dates)
    quant_history("LARK.DEMO", dates, store, cfg)
    res = evaluate(store, cfg)
    assert len(res["rows"]) == 6
    assert all(r["status"] == "done" and r["excess"] is not None for r in res["rows"])
    s = res["by_source"]["quant"]["model"]
    assert s["graded"] == 6 and (s["hit_rate"] is None or 0 <= s["hit_rate"] <= 1)


def test_rerun_replaces_earlier_call_in_scorecard(cfg):
    from stockdesk.scorecard import latest_per_call

    first = {"id": 1, "ticker": "X", "as_of": "2026-01-05", "source": "replay", "rating": "Sell"}
    again = {**first, "id": 2, "rating": "Hold"}
    other = {**first, "id": 3, "source": "quant"}
    kept = latest_per_call([first, again, other])
    assert len(kept) == 2
    assert {(r["source"], r["rating"]) for r in kept} == {("replay", "Hold"), ("quant", "Sell")}


def test_paper_trading(run):
    cfg, _, state = run
    from stockdesk.store import Store

    store = Store(cfg)
    rec = {**store.recommendations("LARK.DEMO")[0], "source": "desk", "payload": {}}
    with pytest.raises(paper.PaperError):
        paper.apply(store, {**rec, "source": "replay"}, cfg)
    rec = {**rec, "as_of": "2026-11-30", "stop_price": 450.0}
    with pytest.raises(paper.PaperError, match="Run the research again"):  # a stale call is refused
        paper.apply(store, rec, cfg, close=(date(2026, 12, 14), 500.0))
    below = paper.apply(store, rec, cfg, close=(date(2026, 12, 1), 440.0))  # never buy under the stop
    assert below["action"] == "none" and "stop" in below["reason"]
    res = paper.apply(store, rec, cfg, close=(date(2026, 12, 1), 500.0))
    assert res["action"] == "bought"
    cash, pos = paper.positions(store, "INR", cfg)
    value = pos["LARK.DEMO"]["qty"] * 500.0
    assert value / cfg.paper_cash * 100 <= rec["position_pct"] + 0.1
    assert cash == pytest.approx(cfg.paper_cash - value * (1 + 5e-4) - res["cost"], rel=1e-6)
    assert paper.apply(store, rec, cfg, close=(date(2026, 12, 2), 500.0))["action"] == "none"  # already sized
    sold = paper.apply(store, {**rec, "rating": "Sell"}, cfg, close=(date(2026, 12, 3), 520.0))
    assert sold["action"] == "sold" and not paper.positions(store, "INR", cfg)[1]


def test_backtest_rules():
    df = SampleProvider().prices("LARK.DEMO", date(2019, 1, 1), date(2026, 11, 30))
    always = pd.Series(1.0, index=df.index)
    r, held = bt.returns_from_positions(df["Close"], always, cost_bps=10, slippage_bps=5, lag=1)
    assert held.iloc[:2].sum() == 0 and held.iloc[2] == 1  # decided at close 0, traded at close 1
    assert r.iloc[2] == pytest.approx(df["Close"].iloc[2] / df["Close"].iloc[1] - 1 - 15e-4)
    res = bt.run(df, "quant", ticker="LARK.DEMO")
    assert res.configs_tried == len(bt.STRATEGIES["quant"][1]) and res.folds
    assert res.metrics["start"] == res.folds[0]["test_start"]
    assert 0 <= res.significance["p_value"] <= 1
    bh = bt.run(df, "buy_hold")
    assert bh.metrics["start"] == res.metrics["start"]  # same out-of-sample window


def test_bootstrap_detects_real_edge():
    idx = pd.bdate_range("2020-01-01", periods=1000)
    rng = __import__("numpy").random.default_rng(1)
    strong = pd.Series(0.002 + 0.01 * rng.standard_normal(1000), index=idx)
    noise = pd.Series(0.01 * rng.standard_normal(1000), index=idx)
    assert bt.block_bootstrap(strong)["p_value"] < 0.01
    assert bt.block_bootstrap(noise)["p_value"] > 0.05


def test_briefing_offline(cfg):
    from stockdesk.store import Store

    store = Store(cfg)
    res = briefing.build(store, cfg, ["LARK.DEMO", "NOPE.DEMO"], llm=FakeLLM(), day=date(2026, 12, 1))
    assert res["rows"][0]["ticker"] == "LARK.DEMO" and "error" in res["rows"][1]
    assert "Quiet day." in res["markdown"] and "not financial advice" in res["markdown"]
    assert "87.3%" not in res["markdown"] and "1 summary line(s) dropped" in res["markdown"]
    again = briefing.build(store, cfg, ["LARK.DEMO"], day=date(2026, 12, 2))
    assert again["rows"][0]["prev_score"] is not None
    paths = briefing.write(again, cfg)
    html = paths["html"].read_text(encoding="utf-8")
    assert "<table>" in html and "<h3>" in html and "| LARK.DEMO" not in html  # table and headings both render


def test_cfg_helper(tmp_path):
    c = cfg_for(tmp_path, debate_rounds=3)
    assert c.debate_rounds == 3 and c.database_url.startswith("sqlite:///")
