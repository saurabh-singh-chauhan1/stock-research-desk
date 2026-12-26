"""Backtesting the desk's signals honestly.

Rules that keep it honest:
- No look-ahead: indicators only use past data, and a signal decided at the close of day t is traded at the
  close of day t+1 (`lag=1`), so it earns returns from t+2 on.
- Costs: every change in position pays commission + slippage (STOCKDESK_COST_BPS + STOCKDESK_SLIPPAGE_BPS).
- Walk-forward: parameters are chosen on a training window only, then traded on the next, unseen window;
  only those out-of-sample windows are stitched into the reported result. The number of parameter sets
  tried is reported, because trying many is how backtests fool people.
- Significance: a moving-block bootstrap of daily returns over buy-and-hold (blocks keep volatility
  clustering) gives a confidence interval and a one-sided p-value. "Beat buy-and-hold" is only claimed when
  the p-value is small.

The `quant` strategy trades the technical part of the desk's quant score (indicators.technical_score_series),
the same function the live desk reports, so this is a backtest of what the desk actually shows.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import indicators as ind

TRADING_DAYS = 252


# --------------------------------------------------------------------------- strategies (target position per day)
def _hysteresis(score: pd.Series, enter: float, leave: float, short: bool = False) -> pd.Series:
    pos = np.zeros(len(score))
    cur = 0.0
    for i, s in enumerate(score.to_numpy()):
        if np.isnan(s):
            cur = 0.0
        elif cur <= 0 and s >= enter:
            cur = 1.0
        elif cur > 0 and s <= leave:
            cur = 0.0
        if short:
            if cur >= 0 and s <= -enter:
                cur = -1.0
            elif cur < 0 and s >= -leave:
                cur = 0.0
        pos[i] = cur
    return pd.Series(pos, index=score.index)


def strat_buy_hold(df: pd.DataFrame) -> pd.Series:
    return pd.Series(1.0, index=df.index)


def strat_quant(df: pd.DataFrame, enter: float = 15, leave: float = -5, short: bool = False) -> pd.Series:
    return _hysteresis(ind.technical_score_series(df), enter, leave, short)


def strat_sma_cross(df: pd.DataFrame, fast: int = 50, slow: int = 200) -> pd.Series:
    f, s = ind.sma(df["Close"], fast), ind.sma(df["Close"], slow)
    return (f > s).astype(float).where(s.notna(), 0.0)


def strat_rsi(df: pd.DataFrame, low: float = 30, high: float = 65) -> pd.Series:
    r = ind.rsi(df["Close"])
    pos = np.zeros(len(r))
    cur = 0.0
    for i, v in enumerate(r.to_numpy()):
        if not np.isnan(v):
            if cur == 0 and v < low:
                cur = 1.0
            elif cur == 1 and v > high:
                cur = 0.0
        pos[i] = cur
    return pd.Series(pos, index=df.index)


def strat_momentum(df: pd.DataFrame, lookback: int = 126) -> pd.Series:
    r = ind.pct_return(df["Close"], lookback)
    return (r > 0).astype(float).where(r.notna(), 0.0)


STRATEGIES = {
    "quant": (strat_quant, [{"enter": e, "leave": lv} for e, lv in itertools.product((5, 15, 25, 35), (-15, -5, 5))
                            if lv < e]),
    "sma_cross": (strat_sma_cross, [{"fast": f, "slow": s} for f, s in ((20, 50), (20, 100), (50, 150), (50, 200))]),
    "rsi": (strat_rsi, [{"low": lo, "high": hi} for lo, hi in itertools.product((25, 30, 35), (55, 65, 75))]),
    "momentum": (strat_momentum, [{"lookback": n} for n in (63, 126, 252)]),
    "buy_hold": (strat_buy_hold, [{}]),
}


# --------------------------------------------------------------------------- engine
def returns_from_positions(close: pd.Series, position: pd.Series, cost_bps: float, slippage_bps: float,
                           lag: int = 1) -> tuple[pd.Series, pd.Series]:
    """Daily net returns of holding `position` (decided at each close), traded `lag` days later."""
    held = position.shift(1 + lag).fillna(0.0)
    ret = close.pct_change().fillna(0.0)
    turnover = held.diff().abs().fillna(held.abs())
    net = held * ret - turnover * (cost_bps + slippage_bps) / 1e4
    return net, held


def trades(held: pd.Series, close: pd.Series) -> list[dict]:
    """Round trips: entry/exit dates and the trade's return (before costs)."""
    out, entry, side = [], None, 0.0
    vals = held.to_numpy()
    for i in range(len(vals)):
        if entry is None and vals[i] != 0:
            entry, side = i, vals[i]
        elif entry is not None and vals[i] != side:
            # held through day i-1: return from close[entry-1] to close[i-1]
            r = close.iloc[i - 1] / close.iloc[max(entry - 1, 0)] - 1
            out.append({"entry": close.index[entry].date().isoformat(), "exit": close.index[i - 1].date().isoformat(),
                        "days": i - entry, "return": float(r * side)})
            entry, side = (i, vals[i]) if vals[i] != 0 else (None, 0.0)
    if entry is not None:
        r = close.iloc[-1] / close.iloc[max(entry - 1, 0)] - 1
        out.append({"entry": close.index[entry].date().isoformat(), "exit": "open", "days": len(vals) - entry,
                    "return": float(r * side)})
    return out


def metrics(r: pd.Series, held: pd.Series | None = None, trade_list: list[dict] | None = None) -> dict:
    r = r.dropna()
    if len(r) < 2:
        return {}
    eq = (1 + r).cumprod()
    years = len(r) / TRADING_DAYS
    vol = r.std() * math.sqrt(TRADING_DAYS)
    down = r[r < 0].std() * math.sqrt(TRADING_DAYS)
    mdd = float((eq / eq.cummax() - 1).min())
    cagr = float(eq.iloc[-1] ** (1 / years) - 1) if years > 0 and eq.iloc[-1] > 0 else -1.0
    out = {"total_return": float(eq.iloc[-1] - 1), "cagr": cagr, "volatility": float(vol),
           "sharpe": float(r.mean() / r.std() * math.sqrt(TRADING_DAYS)) if r.std() > 0 else 0.0,
           "sortino": float(r.mean() * TRADING_DAYS / down) if down and down > 0 else 0.0,
           "max_drawdown": mdd, "calmar": cagr / abs(mdd) if mdd < 0 else 0.0, "days": int(len(r)),
           "start": r.index[0].date().isoformat(), "end": r.index[-1].date().isoformat()}
    if held is not None:
        h = held.loc[r.index]
        out["exposure"] = float((h != 0).mean())
        out["turnover_per_year"] = float(h.diff().abs().sum() / years) if years else 0.0
    if trade_list is not None:
        closed = [t for t in trade_list if t["exit"] != "open"]
        out["trades"] = len(trade_list)
        out["win_rate"] = float(np.mean([t["return"] > 0 for t in closed])) if closed else None
        out["avg_trade"] = float(np.mean([t["return"] for t in closed])) if closed else None
        out["avg_days"] = float(np.mean([t["days"] for t in trade_list])) if trade_list else None
    return out


def block_bootstrap(excess: pd.Series, n: int = 2000, block: int = 20, seed: int = 7) -> dict:
    """Moving-block bootstrap of the mean daily excess return. Returns the annualised mean, a 95% CI and the
    one-sided p-value that the true mean is <= 0."""
    x = excess.dropna().to_numpy()
    if len(x) < 3 * block:
        return {"n_days": len(x)}
    rng = np.random.default_rng(seed)
    starts_max = len(x) - block
    k = math.ceil(len(x) / block)
    means = np.empty(n)
    for b in range(n):
        idx = (rng.integers(0, starts_max + 1, size=k)[:, None] + np.arange(block)).ravel()[: len(x)]
        means[b] = x[idx].mean()
    centred = means - means.mean() + 0.0  # null distribution: same shape, mean 0
    obs = x.mean()
    return {"annual_excess": float(obs * TRADING_DAYS),
            "ci95": [float(np.percentile(means, 2.5) * TRADING_DAYS), float(np.percentile(means, 97.5) * TRADING_DAYS)],
            "p_value": float((centred >= obs).mean()), "n_days": len(x), "block": block, "resamples": n}


@dataclass
class Result:
    ticker: str
    strategy: str
    returns: pd.Series
    held: pd.Series
    benchmark: pd.Series  # buy-and-hold of the same stock, same period
    index: pd.Series | None  # market index, same period
    metrics: dict
    bench_metrics: dict
    index_metrics: dict
    significance: dict
    trades: list[dict]
    folds: list[dict] = field(default_factory=list)
    configs_tried: int = 1
    params: dict = field(default_factory=dict)

    def verdict(self) -> str:
        p = self.significance.get("p_value")
        ex = self.significance.get("annual_excess")
        if self.strategy == "buy_hold":
            return "The baseline every other strategy is compared with."
        if p is None:
            return "Not enough out-of-sample data to judge."
        if p < 0.05 and ex > 0:
            return f"Beat buy-and-hold by {ex:.1%} a year after costs (p = {p:.3f}): unlikely to be luck alone."
        if ex > 0:
            return (f"Ahead of buy-and-hold by {ex:.1%} a year after costs, but p = {p:.2f}: could easily be luck. "
                    "Not evidence of skill.")
        return f"Trailed buy-and-hold by {-ex:.1%} a year after costs (p = {p:.2f})."

    def summary(self) -> dict:
        return {"ticker": self.ticker, "strategy": self.strategy, "params": self.params, "metrics": self.metrics,
                "buy_hold": self.bench_metrics, "index": self.index_metrics, "significance": self.significance,
                "configs_tried": self.configs_tried, "folds": self.folds, "verdict": self.verdict(),
                "trades": self.trades[-20:]}


def run(df: pd.DataFrame, strategy: str = "quant", params: dict | None = None, cost_bps: float = 10,
        slippage_bps: float = 5, lag: int = 1, walk_forward: bool = True, train_days: int = 504,
        test_days: int = 126, ticker: str = "", index_close: pd.Series | None = None) -> Result:
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}'. Choose from: {', '.join(STRATEGIES)}")
    fn, grid = STRATEGIES[strategy]
    close = df["Close"]
    if params is not None or not walk_forward or len(grid) == 1:
        p = params if params is not None else grid[len(grid) // 2]
        r, held = returns_from_positions(close, fn(df, **p), cost_bps, slippage_bps, lag)
        # skip the indicator warm-up; buy-and-hold starts where walk-forward results start, so they compare
        warm = 252 + (train_days if walk_forward and strategy == "buy_hold" else 0)
        r, held = r.iloc[warm:], held.iloc[warm:]
        folds, tried, used = [], 1, p
    else:
        if len(df) < train_days + test_days + 252:
            raise ValueError(f"Walk-forward needs at least {train_days + test_days + 252} days of prices; got {len(df)}.")
        cache = {}
        for i, p in enumerate(grid):
            cache[i] = returns_from_positions(close, fn(df, **p), cost_bps, slippage_bps, lag)
        pieces_r, pieces_h, folds = [], [], []
        start = 252 + train_days
        while start < len(df):
            train = slice(start - train_days, start)
            test = slice(start, min(start + test_days, len(df)))

            def sharpe(i):
                x = cache[i][0].iloc[train]
                return x.mean() / x.std() if x.std() > 0 else -1e9

            best = max(range(len(grid)), key=sharpe)
            pieces_r.append(cache[best][0].iloc[test])
            pieces_h.append(cache[best][1].iloc[test])
            folds.append({"test_start": df.index[test.start].date().isoformat(),
                          "test_end": df.index[test.stop - 1].date().isoformat(), "params": grid[best],
                          "train_sharpe": round(float(sharpe(best)) * math.sqrt(TRADING_DAYS), 2),
                          "test_return": float((1 + cache[best][0].iloc[test]).prod() - 1)})
            start += test_days
        r, held = pd.concat(pieces_r), pd.concat(pieces_h)
        tried, used = len(grid), {"walk_forward": f"{train_days}-day train / {test_days}-day test"}
    bh = close.pct_change().fillna(0.0).loc[r.index]
    idx = index_close.reindex(close.index).ffill().pct_change().loc[r.index] if index_close is not None else None
    tl = trades(held, close.loc[held.index])
    return Result(ticker=ticker, strategy=strategy, returns=r, held=held, benchmark=bh, index=idx,
                  metrics=metrics(r, held, tl), bench_metrics=metrics(bh), index_metrics=metrics(idx) if idx is not None else {},
                  significance=block_bootstrap(r - bh), trades=tl, folds=folds, configs_tried=tried, params=used)
