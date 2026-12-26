"""Technical indicators, computed in code (the LLM never does arithmetic).

All functions take an OHLCV DataFrame (columns Open, High, Low, Close, Volume; date index) or a Series and only
look backwards, so values at date t use data up to t. That keeps backtests free of look-ahead bias.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def sma(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(n, min_periods=n).mean()


def ema(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(loss != 0, 100.0).where(gain.notna())


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame({"macd": line, "signal": sig, "hist": line - sig})


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    mid = sma(close, n)
    sd = close.rolling(n, min_periods=n).std()
    upper, lower = mid + k * sd, mid - k * sd
    return pd.DataFrame({"mid": mid, "upper": upper, "lower": lower,
                         "pct_b": (close - lower) / (upper - lower), "width": (upper - lower) / mid})


def true_range(df: pd.DataFrame) -> pd.Series:
    prev = df["Close"].shift()
    return pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(), (df["Low"] - prev).abs()], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return true_range(df).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Average Directional Index: trend strength (above 25 = trending), not direction."""
    up, down = df["High"].diff(), -df["Low"].diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr = true_range(df).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / tr
    minus_di = 100 * minus_dm.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / tr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["Close"].diff()).fillna(0)
    return (direction * df["Volume"]).cumsum()


def realized_vol(close: pd.Series, n: int) -> pd.Series:
    """Annualised volatility (%) of daily log returns over n days."""
    return np.log(close).diff().rolling(n, min_periods=max(5, n // 2)).std() * math.sqrt(TRADING_DAYS) * 100


def pct_return(close: pd.Series, n: int) -> pd.Series:
    return close / close.shift(n) - 1


def zscore(x: pd.Series, n: int) -> pd.Series:
    return (x - x.rolling(n, min_periods=n).mean()) / x.rolling(n, min_periods=n).std()


def drawdown(close: pd.Series) -> pd.Series:
    return close / close.cummax() - 1


# --------------------------------------------------------------------------- composite technical score
def technical_components(df: pd.DataFrame) -> pd.DataFrame:
    """Per-day technical sub-scores in [-1, 1]. The live desk uses the last row; backtests use the whole series,
    so the backtested signal is exactly the one the desk shows."""
    close = df["Close"]
    s50, s200 = sma(close, 50), sma(close, 200)
    trend = (np.sign(close - s200) + np.sign(close - s50) + np.sign(s50 - s200)) / 3
    mom_12_1 = close.shift(21) / close.shift(252) - 1
    ret_3m = pct_return(close, 63)
    momentum = 0.6 * np.tanh(mom_12_1 / 0.25) + 0.4 * np.tanh(ret_3m / 0.12)
    # short history: momentum from 3 months only
    momentum = momentum.fillna(np.tanh(ret_3m / 0.12))
    r = rsi(close, 14)
    meanrev = pd.Series(0.0, index=df.index)
    meanrev = meanrev.where(r <= 70, -(r - 70) / 30).where(r >= 30, (30 - r) / 30).where(r.notna())
    vol = realized_vol(close, 63)
    vol_pen = 0.0 - ((vol - 40) / 40).clip(0, 1)  # 0.0 - x avoids printing -0.00
    return pd.DataFrame({"trend": trend, "momentum": momentum, "meanrev": meanrev, "volatility": vol_pen})


TECH_WEIGHTS = {"trend": 0.25, "momentum": 0.20, "meanrev": 0.05, "volatility": 0.05}


def technical_score_series(df: pd.DataFrame) -> pd.Series:
    """Technical part of the quant score, -100..100, per day (NaN until enough history)."""
    comp = technical_components(df)
    w = pd.Series(TECH_WEIGHTS)
    num = (comp[w.index] * w).sum(axis=1, min_count=1)
    den = comp[w.index].notna().mul(w).sum(axis=1)
    score = 100 * num / den.replace(0, np.nan)
    return score.where(comp["trend"].notna())


# --------------------------------------------------------------------------- snapshot
def _last(x: pd.Series) -> float | None:
    x = x.dropna()
    return float(x.iloc[-1]) if len(x) else None


def _days_since_cross(a: pd.Series, b: pd.Series) -> tuple[int | None, str | None]:
    diff = np.sign((a - b).dropna())
    flips = diff[diff != diff.shift()].index[1:]
    if not len(flips):
        return None, None
    last = flips[-1]
    kind = "golden cross" if diff.loc[last] > 0 else "death cross"
    return int(len(diff.loc[last:]) - 1), kind


def swing_levels(df: pd.DataFrame, window: int = 10, lookback: int = 252) -> tuple[float | None, float | None]:
    """Nearest swing low below and swing high above the last close (local extremes in the last year)."""
    d = df.tail(lookback)
    lows = d["Low"][(d["Low"] == d["Low"].rolling(2 * window + 1, center=True).min())]
    highs = d["High"][(d["High"] == d["High"].rolling(2 * window + 1, center=True).max())]
    price = float(d["Close"].iloc[-1])
    below = [v for v in lows if v < price]
    above = [v for v in highs if v > price]
    return (float(max(below)) if below else None, float(min(above)) if above else None)


def snapshot(df: pd.DataFrame) -> dict:
    """Every technical number the desk reports, for the last day of `df`."""
    close, vol = df["Close"], df["Volume"]
    price = float(close.iloc[-1])
    m = macd(close)
    bb = bollinger(close)
    a = atr(df)
    s20, s50, s200 = sma(close, 20), sma(close, 50), sma(close, 200)
    since, cross = _days_since_cross(s50, s200)
    support, resistance = swing_levels(df)
    hi52, lo52 = float(df["High"].tail(252).max()), float(df["Low"].tail(252).min())
    vol20 = vol.rolling(20).mean()
    comp = technical_components(df).iloc[-1]
    out = {
        "price": price,
        "date": df.index[-1].date().isoformat(),
        "sma20": _last(s20), "sma50": _last(s50), "sma200": _last(s200),
        "price_vs_sma50": (price / _last(s50) - 1) if _last(s50) else None,
        "price_vs_sma200": (price / _last(s200) - 1) if _last(s200) else None,
        "rsi14": _last(rsi(close)),
        "macd": _last(m["macd"]), "macd_signal": _last(m["signal"]), "macd_hist": _last(m["hist"]),
        "bb_pct_b": _last(bb["pct_b"]), "bb_width": _last(bb["width"]),
        "atr14": _last(a), "atr_pct": (_last(a) / price) if _last(a) else None,
        "adx14": _last(adx(df)),
        "obv_slope_20d": None,
        "ret_1w": _last(pct_return(close, 5)), "ret_1m": _last(pct_return(close, 21)),
        "ret_3m": _last(pct_return(close, 63)), "ret_6m": _last(pct_return(close, 126)),
        "ret_12m": _last(pct_return(close, 252)),
        "mom_12_1": (float(close.iloc[-22] / close.iloc[-253] - 1) if len(close) > 253 else None),
        "high_52w": hi52, "low_52w": lo52,
        "from_52w_high": price / hi52 - 1, "from_52w_low": price / lo52 - 1,
        "vol_20d": _last(realized_vol(close, 20)), "vol_63d": _last(realized_vol(close, 63)),
        "volume_z20": _last(zscore(vol.astype(float), 20)),
        "avg_volume_20d": _last(vol20),
        "avg_value_20d": _last((close * vol).rolling(20).mean()),
        "cross_days": since, "cross_kind": cross,
        "support": support, "resistance": resistance,
        "history_days": int(len(df)),
        "tech_components": {k: (None if pd.isna(v) else float(v)) for k, v in comp.items()},
        "tech_score": _last(technical_score_series(df)),
    }
    ob = obv(df)
    if len(ob) > 21:
        out["obv_slope_20d"] = float((ob.iloc[-1] - ob.iloc[-21]) / (vol20.iloc[-1] * 20)) if vol20.iloc[-1] else None
    return out
