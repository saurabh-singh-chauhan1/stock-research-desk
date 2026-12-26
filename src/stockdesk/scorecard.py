"""Grading recommendations after the fact, and building a history of them cheaply.

`evaluate` looks at every recommendation in the ledger whose horizon has passed and measures what happened:
the stock's return vs the index over the horizon (excess return), whether the stop or target was hit first,
and whether the call's direction was right. Aggregates per source:

- hit rate         directional calls (Buy/Sell) where the excess return had the right sign
- long-short       average excess return of buy calls minus that of sell calls
- IC               Spearman rank correlation between (direction x conviction) and excess return
- vs quant         the same statistics for the quant model's rating on the same dates: did the AI add anything?

`quant_history` writes quant-model calls for many past dates with no LLM at all (point-in-time data only),
a free baseline to compare the desk and its blind replays against.
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import fundamentals, indicators as ind, quant
from .config import Settings, settings as default_settings
from .market import benchmark_for, get_provider, load_bundle
from .schemas import RATING_DIR
from .store import Store


def _forward(prices: pd.DataFrame, bench: pd.Series | None, as_of: str, horizon: int, entry: float,
             stop: float | None, target: float | None, direction: int) -> dict:
    after = prices.loc[prices.index > pd.Timestamp(as_of)]
    if after.empty:
        return {"status": "pending", "days": 0}
    window = after.iloc[:horizon]
    mature = len(after) >= horizon
    end_px = float(window["Close"].iloc[-1])
    ret = end_px / entry - 1
    exit_note = "horizon"
    if direction > 0 and stop:
        hit = window.index[window["Low"] <= stop]
        tgt = window.index[window["High"] >= target] if target else []
        if len(hit) and (not len(tgt) or hit[0] <= tgt[0]):
            exit_note, ret = f"stopped {hit[0].date()}", stop / entry - 1  # the stop limits the loss
        elif len(tgt):
            exit_note = f"target hit {tgt[0].date()}"
    out = {"status": "done" if mature else "pending", "days": int(len(window)), "return": ret, "exit": exit_note}
    if bench is not None:
        b = bench.loc[bench.index >= pd.Timestamp(as_of)]
        b_end = bench.loc[bench.index <= window.index[-1]]
        if len(b) and len(b_end):
            out["bench_return"] = float(b_end.iloc[-1] / b.iloc[0] - 1)
            out["excess"] = ret - out["bench_return"]
    return out


def _spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 5 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    rx, ry = pd.Series(x).rank(), pd.Series(y).rank()
    return float(np.corrcoef(rx, ry)[0, 1])


def _stats(rows: list[dict], key: str = "direction") -> dict:
    done = [r for r in rows if r.get("excess") is not None and r["status"] == "done"]
    directional = [r for r in done if r[key] != 0]
    buys = [r["excess"] for r in done if r[key] > 0]
    sells = [r["excess"] for r in done if r[key] < 0]
    hits = [(r[key] > 0) == (r["excess"] > 0) for r in directional]
    return {
        "calls": len(rows), "graded": len(done),
        "hit_rate": float(np.mean(hits)) if hits else None,
        "avg_excess_buys": float(np.mean(buys)) if buys else None,
        "avg_excess_sells": float(np.mean(sells)) if sells else None,
        "long_short": (float(np.mean(buys)) if buys else 0.0) - (float(np.mean(sells)) if sells else 0.0)
        if buys or sells else None,
        "ic": _spearman([r[key] * (r.get("conviction") or 3) for r in done], [r["excess"] for r in done]),
    }


def evaluate(store: Store, cfg: Settings | None = None, ticker: str | None = None) -> dict:
    cfg = cfg or default_settings
    every = store.recommendations(ticker)
    recs = latest_per_call(every)
    superseded = len(every) - len(recs)
    rows: list[dict] = []
    series: dict[str, tuple[pd.DataFrame, pd.Series | None]] = {}
    for rec in recs:
        t = rec["ticker"]
        if t not in series:
            prov = get_provider(t, cfg)
            start = date.fromisoformat(min(r["as_of"] for r in recs if r["ticker"] == t)) - timedelta(days=10)
            try:
                px = prov.prices(t, start, date.today())
            except Exception:
                continue
            try:
                bench = prov.prices(rec["benchmark"] or benchmark_for(t), start, date.today())["Close"]
            except Exception:
                bench = None
            series[t] = (px, bench)
        px, bench = series[t]
        direction = RATING_DIR.get(rec["rating"], 0)
        fwd = _forward(px, bench, rec["as_of"], rec["horizon_days"] or cfg.horizon_days, rec["price"],
                       rec.get("stop_price"), rec.get("target_price"), direction)
        q_dir = RATING_DIR.get(quant_rating(rec.get("quant_score")), 0)
        rows.append({"run_id": rec["run_id"], "ticker": t, "as_of": rec["as_of"], "source": rec["source"],
                     "rating": rec["rating"], "conviction": rec.get("conviction") or 3, "direction": direction,
                     "quant_direction": q_dir, "price": rec["price"], "horizon": rec["horizon_days"], **fwd})
    by_source = {}
    for src in sorted({r["source"] for r in rows}):
        sub = [r for r in rows if r["source"] == src]
        by_source[src] = {"model": _stats(sub), "quant_same_dates": _stats(sub, "quant_direction")}
    return {"rows": rows, "by_source": by_source, "superseded": superseded}


def latest_per_call(recs: list[dict]) -> list[dict]:
    """One call per (ticker, date, source): re-running a replay replaces it rather than counting it twice."""
    latest: dict[tuple, dict] = {}
    for r in recs:
        key = (r["ticker"], r["as_of"], r["source"])
        if key not in latest or (r.get("id") or 0) >= (latest[key].get("id") or 0):  # ids grow with insertion
            latest[key] = r
    return sorted(latest.values(), key=lambda r: (r["as_of"], r["ticker"], r["source"]))


def quant_rating(score: float | None) -> str:
    from .schemas import rating_from_score

    return rating_from_score(score) if score is not None and not math.isnan(score) else "Hold"


def quant_history(ticker: str, dates: list[date], store: Store, cfg: Settings | None = None,
                  horizon: int | None = None) -> list[dict]:
    """Quant-model calls on past dates (no LLM). News tone comes only from the archive, never from later data."""
    cfg = cfg or default_settings
    out = []
    for d in dates:
        b = load_bundle(ticker, d, cfg)
        tech = ind.snapshot(b.prices)
        fund = fundamentals.compute(b.statements, d)
        val = fundamentals.valuation(b.price, fund, b.info, b.currency, b.financial_currency, b.point_in_time)
        items = store.news_between(b.ticker, d - timedelta(days=cfg.news_days), d)
        from .news import relevant, tone

        tones = [tone(i.title) for i in items if relevant(i.title, b.short_name, b.ticker)]
        q = quant.score(tech, fund, val, sum(tones) / len(tones) if tones else None, b.analyst_counts)
        rec = {"run_id": f"quant-{b.ticker}-{d:%Y%m%d}", "ticker": b.ticker, "as_of": d.isoformat(),
               "rating": q["rating"], "pm_rating": q["rating"], "conviction": 3,
               "horizon_days": horizon or cfg.horizon_days, "price": b.price, "currency": b.currency,
               "stop_price": None, "target_price": None, "position_pct": 0.0, "quant_score": q["score"],
               "components": q["components"]}
        store.save_recommendation(rec, source="quant", benchmark=b.benchmark_symbol)
        out.append(rec)
    return out


def past_dates(ticker: str, count: int, every: int, cfg: Settings | None = None, end: date | None = None) -> list[date]:
    """`count` trading dates, `every` trading days apart, ending at least one horizon before today (so the
    calls can be graded)."""
    cfg = cfg or default_settings
    prov = get_provider(ticker, cfg)
    px = prov.prices(ticker.upper(), date.today() - timedelta(days=365 * 6), end or date.today())
    idx = px.index[: len(px) - cfg.horizon_days] if end is None else px.index
    picks = [idx[-1 - i * every] for i in range(count) if len(idx) > i * every + 260]
    return sorted(p.date() for p in picks)
