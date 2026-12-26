"""Market data: prices, company profile, financial statements, earnings calendar and analyst counts.

`YahooProvider` uses yfinance (free, no key; NSE tickers end in .NS, BSE in .BO, US tickers have no suffix) and
caches every download on disk for STOCKDESK_DATA_TTL_HOURS. `SampleProvider` (sample.py) serves a fictional
company offline, for demos and tests.

`load_bundle(ticker, as_of)` returns everything the desk needs *as it was known on as_of*: prices are cut at that
date, statements are kept only once they would have been published, and current-only data (Yahoo's profile
multiples, analyst counts, the earnings calendar) is dropped when as_of is in the past.
"""

from __future__ import annotations

import logging
import pickle
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Protocol

import pandas as pd

from .config import Settings, settings as default_settings

log = logging.getLogger(__name__)


class DataError(RuntimeError):
    pass


def benchmark_for(ticker: str) -> str:
    t = ticker.upper()
    if t.endswith(".NS"):
        return "^NSEI"  # Nifty 50
    if t.endswith(".BO"):
        return "^BSESN"  # Sensex
    if t.endswith(".DEMO"):
        return "DEMO-INDEX"
    if t.endswith(".L"):
        return "^FTSE"
    return "^GSPC"  # S&P 500


BENCHMARK_NAMES = {"^NSEI": "Nifty 50", "^BSESN": "Sensex", "^GSPC": "S&P 500", "^FTSE": "FTSE 100",
                   "DEMO-INDEX": "Demo market index"}

_SUFFIXES = (", Inc.", " Inc.", " Inc", " Limited", " Ltd.", " Ltd", " Corporation", " Corp.", " Corp", " plc",
             " PLC", " Holdings", " Company", " Co.", " N.V.", " S.A.", " AG", " SE")


def short_name(name: str) -> str:
    """'Infosys Limited' -> 'Infosys', 'Apple Inc.' -> 'Apple' (used for news search and blind mode)."""
    out = name.strip()
    changed = True
    while changed:
        changed = False
        for s in _SUFFIXES:
            if out.endswith(s) and len(out) > len(s) + 2:
                out, changed = out[: -len(s)].rstrip(" ,"), True
    return out


class Provider(Protocol):
    name: str

    def prices(self, symbol: str, start: date, end: date) -> pd.DataFrame: ...
    def profile(self, symbol: str) -> dict: ...
    def statements(self, symbol: str) -> dict[str, pd.DataFrame | None]: ...
    def calendar(self, symbol: str) -> dict: ...
    def analyst_counts(self, symbol: str) -> dict: ...
    def news(self, symbol: str) -> list[dict]: ...


class DiskCache:
    def __init__(self, root: Path, ttl_hours: float):
        self.root, self.ttl = root, ttl_hours * 3600
        root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in key)
        return self.root / f"{safe}.pkl"

    def get(self, key: str, ttl: float | None = None):
        p = self._path(key)
        ttl = self.ttl if ttl is None else ttl
        if p.exists() and (ttl <= 0 or time.time() - p.stat().st_mtime < ttl):
            try:
                with p.open("rb") as f:
                    return pickle.load(f)  # only files this program wrote
            except Exception:
                p.unlink(missing_ok=True)
        return None

    def put(self, key: str, value) -> None:
        with self._path(key).open("wb") as f:
            pickle.dump(value, f)

    def cached(self, key: str, fn, ttl: float | None = None):
        hit = self.get(key, ttl)
        if hit is not None:
            return hit
        value = fn()
        if value is not None:
            self.put(key, value)
        return value


def _clean_prices(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.dropna(subset=["Close"])


class YahooProvider:
    name = "Yahoo Finance (yfinance)"

    def __init__(self, cfg: Settings | None = None):
        self.cfg = cfg or default_settings
        self.cache = DiskCache(self.cfg.market_cache_dir, self.cfg.data_ttl_hours)

    def _t(self, symbol: str):
        import yfinance as yf

        return yf.Ticker(symbol)

    def prices(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        # Download a fixed long window once (cheap), slice per request.
        def fetch():
            df = self._t(symbol).history(period=f"{max(self.cfg.history_years, 2) + 3}y", auto_adjust=True)
            return _clean_prices(df)

        df = self.cache.cached(f"{symbol}-prices", fetch)
        if df is None or df.empty:
            raise DataError(f"No price data for '{symbol}'. Check the ticker (NSE: INFY.NS, BSE: 500209.BO, US: AAPL).")
        return df.loc[pd.Timestamp(start): pd.Timestamp(end)]

    def profile(self, symbol: str) -> dict:
        def fetch():
            try:
                return dict(self._t(symbol).info or {})
            except Exception as e:  # yfinance raises on some delisted/odd tickers
                log.warning("Profile for %s unavailable: %s", symbol, e)
                return {}

        return self.cache.cached(f"{symbol}-profile", fetch) or {}

    def statements(self, symbol: str) -> dict[str, pd.DataFrame | None]:
        def fetch():
            t = self._t(symbol)
            out = {}
            for key, attr in (("income", "income_stmt"), ("balance", "balance_sheet"), ("cashflow", "cashflow"),
                              ("q_income", "quarterly_income_stmt")):
                try:
                    out[key] = getattr(t, attr)
                except Exception as e:
                    log.warning("%s %s unavailable: %s", symbol, attr, e)
                    out[key] = None
            return out

        return self.cache.cached(f"{symbol}-statements", fetch, ttl=24 * 3600) or {}

    def calendar(self, symbol: str) -> dict:
        def fetch():
            try:
                return dict(self._t(symbol).calendar or {})
            except Exception:
                return {}

        return self.cache.cached(f"{symbol}-calendar", fetch) or {}

    def analyst_counts(self, symbol: str) -> dict:
        def fetch():
            try:
                rs = self._t(symbol).recommendations
                if rs is None or rs.empty:
                    return {}
                row = rs.iloc[0]
                return {k: int(row.get(k, 0)) for k in ("strongBuy", "buy", "hold", "sell", "strongSell")}
            except Exception:
                return {}

        return self.cache.cached(f"{symbol}-analysts", fetch) or {}

    def news(self, symbol: str) -> list[dict]:
        def fetch():
            try:
                return list(self._t(symbol).news or [])
            except Exception:
                return []

        return self.cache.cached(f"{symbol}-yahoo-news", fetch, ttl=3 * 3600) or []


@dataclass
class Bundle:
    """Everything known about one stock on `as_of`."""

    ticker: str
    as_of: date
    name: str
    short_name: str
    currency: str
    financial_currency: str
    exchange: str
    sector: str
    industry: str
    summary: str
    prices: pd.DataFrame
    benchmark_symbol: str
    benchmark: pd.Series | None
    statements: dict
    info: dict
    calendar: dict
    analyst_counts: dict
    point_in_time: bool  # True when as_of is in the past (current-only data was dropped)
    provider: str
    flags: list[str] = field(default_factory=list)

    @property
    def price(self) -> float:
        return float(self.prices["Close"].iloc[-1])

    @property
    def earnings_date(self) -> date | None:
        d = self.calendar.get("Earnings Date")
        if isinstance(d, list):
            d = d[0] if d else None
        if isinstance(d, datetime):
            d = d.date()
        return d if isinstance(d, date) else None


def get_provider(ticker: str, cfg: Settings | None = None) -> Provider:
    if ticker.upper().endswith(".DEMO") or ticker.upper() == "DEMO-INDEX":
        from .sample import SampleProvider

        return SampleProvider()
    return YahooProvider(cfg)


def load_bundle(ticker: str, as_of: date | None = None, cfg: Settings | None = None,
                provider: Provider | None = None) -> Bundle:
    cfg = cfg or default_settings
    ticker = ticker.strip().upper()
    provider = provider or get_provider(ticker, cfg)
    today = date.today()
    as_of = as_of or today
    pit = as_of < today - timedelta(days=3)
    start = as_of - timedelta(days=int(365.25 * cfg.history_years) + 30)
    prices = provider.prices(ticker, start, as_of)
    if len(prices) < 60:
        raise DataError(f"Only {len(prices)} days of prices for {ticker} up to {as_of}; need at least 60.")
    bsym = benchmark_for(ticker)
    try:
        bench = provider.prices(bsym, start, as_of)["Close"]
    except Exception as e:
        log.warning("Benchmark %s unavailable: %s", bsym, e)
        bench = None
    info = provider.profile(ticker)
    name = info.get("longName") or info.get("shortName") or ticker
    flags = []
    if pit:
        flags.append(f"Point-in-time run as of {as_of}: Yahoo's current multiples, analyst counts and earnings "
                     "calendar are left out because they describe today, not that date.")
    return Bundle(
        ticker=ticker, as_of=as_of, name=name, short_name=short_name(name),
        currency=info.get("currency") or "", financial_currency=info.get("financialCurrency") or "",
        exchange=info.get("exchange") or "", sector=info.get("sector") or "", industry=info.get("industry") or "",
        summary=info.get("longBusinessSummary") or "",
        prices=prices, benchmark_symbol=bsym, benchmark=bench,
        statements=provider.statements(ticker),
        info={} if pit else info,
        calendar={} if pit else provider.calendar(ticker),
        analyst_counts={} if pit else provider.analyst_counts(ticker),
        point_in_time=pit, provider=provider.name, flags=flags,
    )


def latest_close(ticker: str, cfg: Settings | None = None) -> tuple[date, float]:
    provider = get_provider(ticker, cfg)
    df = provider.prices(ticker.upper(), date.today() - timedelta(days=15), date.today())
    if df.empty:
        raise DataError(f"No recent price for {ticker}")
    return df.index[-1].date(), float(df["Close"].iloc[-1])


def price_history(ticker: str, start: date, end: date | None = None, cfg: Settings | None = None) -> pd.DataFrame:
    return get_provider(ticker, cfg).prices(ticker.upper(), start, end or date.today())
