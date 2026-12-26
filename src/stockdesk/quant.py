"""The quant model: a deterministic composite score from -100 (very bearish) to +100 (very bullish).

It is the desk's reproducible baseline. It is shown next to the AI's rating, the Portfolio Manager must explain
any disagreement with it, and its technical part is exactly what `desk backtest` tests (the same function
computes both), so you can see how the baseline would have done historically.

Components, each in [-1, 1]:
  technical   trend (price vs 50/200-day averages), momentum (12-1 month and 3 month), RSI extremes, volatility
  fundamental quality (ROE, Piotroski F-score, leverage, margins), growth (revenue), value (earnings yield)
  sentiment   headline tone (word list), analyst consensus (live runs only)
Weights are renormalised over the components that are available (a bank has no gross margin; a replay of the
past has no analyst counts).
"""

from __future__ import annotations

import math

from . import indicators as ind
from .schemas import rating_from_score

WEIGHTS = {**ind.TECH_WEIGHTS, "quality": 0.15, "growth": 0.10, "value": 0.10, "news_tone": 0.05, "analysts": 0.05}


def _clip(x: float) -> float:
    return max(-1.0, min(1.0, x))


def quality(f: dict) -> float | None:
    parts = []
    if f.get("roe") is not None:
        parts.append(_clip((f["roe"] - 0.10) / 0.15))
    if f.get("fscore") is not None:
        parts.append(_clip((f["fscore"] - 4.5) / 4.5))
    if f.get("debt_to_equity") is not None:
        parts.append(_clip((1.0 - f["debt_to_equity"]) / 1.5))
    if f.get("operating_margin_change") is not None:
        parts.append(_clip(f["operating_margin_change"] / 0.05))
    if f.get("accruals_ratio") is not None:
        parts.append(_clip(-f["accruals_ratio"] / 0.10))
    return sum(parts) / len(parts) if len(parts) >= 2 else None


def growth(f: dict) -> float | None:
    g = f.get("revenue_cagr_3y", f.get("revenue_growth"))
    if g is None:
        return None
    q = f.get("quarter_revenue_yoy")
    base = math.tanh(g / 0.15)
    return base if q is None else 0.6 * base + 0.4 * math.tanh(q / 0.15)


def value(v: dict) -> float | None:
    """Crude and sector-blind on purpose (an earnings yield around 5% scores 0). The agents add the nuance."""
    pe = v.get("pe")
    if pe is None:
        return None
    if pe <= 0:
        return -0.5
    return _clip((1 / pe - 0.05) / 0.03)


def analysts(counts: dict) -> float | None:
    n = sum(counts.values()) if counts else 0
    if n < 3:
        return None
    s = 2 * counts.get("strongBuy", 0) + counts.get("buy", 0) - counts.get("sell", 0) - 2 * counts.get("strongSell", 0)
    return _clip(s / (2 * n))


def score(tech: dict, fund: dict, val: dict, news_tone: float | None, counts: dict) -> dict:
    comps: dict[str, float | None] = dict(tech.get("tech_components") or {})
    comps.update({"quality": quality(fund), "growth": growth(fund), "value": value(val),
                  "news_tone": news_tone, "analysts": analysts(counts)})
    used = {k: v for k, v in comps.items() if v is not None and not math.isnan(v)}
    w = sum(WEIGHTS[k] for k in used)
    total = 100 * sum(WEIGHTS[k] * v for k, v in used.items()) / w if w else 0.0
    return {"score": round(total, 1), "rating": rating_from_score(total),
            "components": {k: (round(v, 3) if v is not None else None) for k, v in comps.items()},
            "weights_used": round(w, 2)}
