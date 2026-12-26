"""Risk metrics, position sizing and hard limits, all in code.

The Risk Manager agent explains these numbers; it can't change them. The Portfolio Manager's answer is then
clipped to `max_position_pct`, and a veto caps the rating at Hold (see graph.finalize).

Sizing: risk `risk_per_trade_pct` of the portfolio between the entry and an ATR stop, then cap the result by
- the hard maximum position size,
- volatility targeting (a stock twice as volatile as the target gets half the size),
- liquidity (the position may be at most `max_adv_pct` of a day's traded value),
- event risk (halved when earnings are due within the blackout window).
"""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd

from . import indicators as ind
from .config import Settings


def _beta(stock: pd.Series, bench: pd.Series, n: int = 252) -> tuple[float | None, float | None]:
    r = pd.concat([stock.pct_change(), bench.pct_change()], axis=1, join="inner").dropna().tail(n)
    if len(r) < 60 or r.iloc[:, 1].var() == 0:
        return None, None
    cov = np.cov(r.iloc[:, 0], r.iloc[:, 1])
    return float(cov[0, 1] / cov[1, 1]), float(r.corr().iloc[0, 1])


def metrics(df: pd.DataFrame, bench: pd.Series | None, as_of: date, earnings_date: date | None) -> dict:
    close = df["Close"]
    rets = close.pct_change().dropna()
    last_year = rets.tail(252)
    var95 = float(-np.percentile(last_year, 5)) if len(last_year) >= 60 else None
    cvar95 = float(-last_year[last_year <= -var95].mean()) if var95 is not None else None
    q_rets = (close / close.shift(63) - 1).dropna()
    dd = ind.drawdown(close)
    downside = last_year[last_year < 0]
    m = {
        "vol_1y": float(last_year.std() * math.sqrt(252) * 100) if len(last_year) > 20 else None,
        "vol_3m": float(rets.tail(63).std() * math.sqrt(252) * 100) if len(rets) > 20 else None,
        "downside_vol_1y": float(downside.std() * math.sqrt(252) * 100) if len(downside) > 10 else None,
        "max_drawdown_1y": float((close.tail(252) / close.tail(252).cummax() - 1).min()),
        "max_drawdown_all": float(dd.min()),
        "current_drawdown": float(dd.iloc[-1]),
        "var95_1d": var95,
        "cvar95_1d": cvar95,
        "var95_10d": var95 * math.sqrt(10) if var95 is not None else None,
        # a bad quarter: the 5th percentile of all 63-day returns in the history we have
        "bad_quarter_return": float(np.percentile(q_rets, 5)) if len(q_rets) > 100 else None,
        "worst_quarter_return": float(q_rets.min()) if len(q_rets) else None,
        "worst_day": float(rets.min()) if len(rets) else None,
        "avg_value_20d": float((close * df["Volume"]).tail(20).mean()),
        "history_days": int(len(df)),
        "days_to_earnings": None,
    }
    if bench is not None and len(bench) > 60:
        m["beta"], m["correlation"] = _beta(close, bench)
    if earnings_date is not None and earnings_date >= as_of:
        m["days_to_earnings"] = int(np.busday_count(as_of, earnings_date))
    return m


def assess(df: pd.DataFrame, m: dict, cfg: Settings, portfolio_value: float, data_flags: list[str]) -> dict:
    """Stop price, maximum position size and veto, with the reason for every cap."""
    price = float(df["Close"].iloc[-1])
    a = ind.atr(df).iloc[-1]
    flags = list(data_flags)
    veto_reasons: list[str] = []
    notes: list[str] = []

    stop = None
    size = cfg.max_position_pct
    if a and not math.isnan(a):
        stop = price - cfg.atr_stop_mult * float(a)
        risk_per_share = price - stop
        risk_size = cfg.risk_per_trade_pct / (risk_per_share / price) if risk_per_share > 0 else size
        notes.append(f"Stop {cfg.atr_stop_mult}x ATR below the price risks {risk_per_share / price:.1%} per share; "
                     f"risking {cfg.risk_per_trade_pct}% of the portfolio allows {risk_size:.1f}%.")
        size = min(size, risk_size)
    vol = m.get("vol_1y") or m.get("vol_3m")
    if vol:
        vol_size = cfg.max_position_pct * min(1.0, cfg.target_vol / vol)
        if vol_size < size:
            notes.append(f"Volatility {vol:.0f}% vs a {cfg.target_vol:.0f}% target caps the size at {vol_size:.1f}%.")
            size = vol_size
        if vol > cfg.max_vol:
            veto_reasons.append(f"Volatility {vol:.0f}% is above the {cfg.max_vol:.0f}% limit for new positions.")
    adv = m.get("avg_value_20d") or 0
    if portfolio_value > 0 and adv > 0:
        liq_size = 100 * cfg.max_adv_pct / 100 * adv / portfolio_value
        if liq_size < size:
            notes.append(f"Liquidity: {cfg.max_adv_pct}% of the average daily traded value caps the size at "
                         f"{liq_size:.2f}%.")
            size = liq_size
        if liq_size < 0.25:
            veto_reasons.append("Too illiquid: a meaningful position would be a large share of daily trading.")
    dte = m.get("days_to_earnings")
    if dte is not None and dte <= cfg.earnings_blackout_days:
        size /= 2
        flags.append(f"Earnings in {dte} trading days: size halved for event risk.")
    if m.get("history_days", 0) < 200:
        flags.append(f"Only {m.get('history_days')} days of price history: long-term signals are unreliable.")
    if m.get("current_drawdown") is not None and m["current_drawdown"] < -0.4:
        flags.append(f"The stock is {-m['current_drawdown']:.0%} below its peak.")
    if veto_reasons:
        size = 0.0
    return {"max_position_pct": round(max(size, 0.0), 2), "stop_price": stop, "veto": bool(veto_reasons),
            "veto_reasons": veto_reasons, "flags": flags, "sizing_notes": notes}


def data_quality(df: pd.DataFrame, as_of: date, info: dict, m: dict, currency: str,
                 financial_currency: str) -> list[str]:
    """Sanity checks on free data, reported as flags (the desk keeps going but says so)."""
    flags = []
    last = df.index[-1].date()
    if np.busday_count(last, as_of) > 5:
        flags.append(f"Stale prices: the last bar is {last}, more than a week before {as_of}.")
    jumps = df["Close"].pct_change().abs()
    if (jumps > 0.45).any():
        d = jumps.idxmax().date()
        flags.append(f"A {jumps.max():.0%} one-day move on {d}: check for an unadjusted split or bad tick.")
    yb = info.get("beta")
    if isinstance(yb, (int, float)) and m.get("beta") is not None and abs(yb - m["beta"]) > 0.5:
        flags.append(f"Yahoo's beta ({yb:.2f}) differs from the beta computed from prices ({m['beta']:.2f}); "
                     "the computed one is used.")
    if financial_currency and currency and financial_currency != currency:
        flags.append(f"Statements are in {financial_currency} but the price is in {currency}: "
                     "price-based multiples from statements are skipped.")
    if (df["Volume"].tail(20) == 0).sum() > 5:
        flags.append("Many zero-volume days recently: prices may be unreliable.")
    return flags
