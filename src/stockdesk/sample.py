"""An offline sample: Larkspur Robotics Ltd (LARK.DEMO), a FICTIONAL Indian industrial-automation company.

Everything is generated deterministically (fixed random seed), so demos, tests and backtests run without a
network or an API key and give the same numbers every time. Its documents (annual reports, an earnings-call
transcript) live in sample_data/docs/LARK.DEMO/.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .news import NewsItem

SAMPLE_DOCS = Path(__file__).parent / "sample_data" / "docs"
TICKER = "LARK.DEMO"
INDEX = "DEMO-INDEX"
START, END = date(2019, 1, 1), date(2031, 12, 31)
SHARES = np.array([6.06e8, 6.04e8, 6.025e8, 6.025e8, 6.02e8])  # FY2026 .. FY2022

# (start, end, stock drift per year, market drift per year)
REGIMES = [(date(2019, 1, 1), 0.10, 0.08), (date(2020, 2, 15), -0.9, -0.6), (date(2020, 4, 1), 0.55, 0.35),
           (date(2022, 1, 1), -0.25, -0.10), (date(2023, 1, 1), 0.40, 0.18), (date(2024, 9, 1), 0.02, 0.05),
           (date(2025, 6, 1), 0.35, 0.12), (date(2026, 9, 15), -0.30, -0.02), (date(2027, 1, 1), 0.12, 0.08)]


def _series() -> tuple[pd.DataFrame, pd.DataFrame]:
    days = pd.bdate_range(START, END)
    rng = np.random.default_rng(7)
    mkt_eps = rng.standard_normal(len(days))
    idio = rng.standard_normal(len(days))
    vol_noise = rng.standard_normal(len(days))
    intraday = rng.random((len(days), 2))
    drift_s = np.zeros(len(days))
    drift_m = np.zeros(len(days))
    for i, (d0, ds, dm) in enumerate(REGIMES):
        d1 = REGIMES[i + 1][0] if i + 1 < len(REGIMES) else END + timedelta(days=1)
        mask = (days >= pd.Timestamp(d0)) & (days < pd.Timestamp(d1))
        drift_s[mask], drift_m[mask] = ds / 252, dm / 252
    m_ret = drift_m + 0.011 * mkt_eps
    s_ret = drift_s + 1.15 * (m_ret - drift_m) + 0.015 * idio
    frames = []
    for rets, base, vol0 in ((s_ret, 412.0, 2.4e6), (m_ret, 11000.0, 3.0e8)):
        close = base * np.exp(np.cumsum(rets))
        open_ = np.r_[close[0], close[:-1]] * (1 + 0.003 * vol_noise)
        hi = np.maximum(open_, close) * (1 + 0.012 * intraday[:, 0])
        lo = np.minimum(open_, close) * (1 - 0.012 * intraday[:, 1])
        volume = vol0 * np.exp(0.35 * vol_noise + 8 * np.abs(rets))
        frames.append(pd.DataFrame({"Open": open_, "High": hi, "Low": lo, "Close": close,
                                    "Volume": volume.round()}, index=days))
    return frames[0], frames[1]


_CACHE: dict = {}


def _data():
    if not _CACHE:
        _CACHE["stock"], _CACHE["index"] = _series()
    return _CACHE["stock"], _CACHE["index"]


def _statements() -> dict[str, pd.DataFrame]:
    years = [pd.Timestamp(f"{y}-03-31") for y in (2026, 2025, 2024, 2023, 2022)]
    rev = np.array([5240, 4510, 3960, 3480, 2950]) * 1e7  # INR (crore -> rupees)
    gp = rev * np.array([0.392, 0.401, 0.396, 0.385, 0.380])
    op = rev * np.array([0.171, 0.183, 0.176, 0.168, 0.159])
    ni = op * 0.74
    eps = ni / SHARES
    income = pd.DataFrame({
        "Total Revenue": rev, "Gross Profit": gp, "Operating Income": op, "EBIT": op * 1.03,
        "EBITDA": op * 1.22, "Net Income": ni, "Diluted EPS": eps, "Interest Expense": op * 0.035,
    }, index=years).T
    assets = rev * np.array([1.18, 1.15, 1.16, 1.17, 1.19])
    equity = assets * np.array([0.58, 0.60, 0.59, 0.57, 0.55])
    balance = pd.DataFrame({
        "Total Assets": assets, "Stockholders Equity": equity, "Total Debt": equity * np.array([0.24, 0.18, 0.2, 0.23, 0.27]),
        "Long Term Debt": equity * np.array([0.17, 0.12, 0.14, 0.16, 0.2]),
        "Cash And Cash Equivalents": rev * np.array([0.11, 0.14, 0.12, 0.10, 0.09]),
        "Current Assets": assets * 0.52, "Current Liabilities": assets * np.array([0.27, 0.25, 0.26, 0.27, 0.28]),
        "Ordinary Shares Number": SHARES,
    }, index=years).T
    ocf = ni * np.array([0.86, 1.08, 1.02, 0.97, 0.94])
    capex = -rev * np.array([0.071, 0.052, 0.055, 0.058, 0.06])
    cashflow = pd.DataFrame({"Operating Cash Flow": ocf, "Capital Expenditure": capex, "Free Cash Flow": ocf + capex},
                            index=years).T
    quarters = [pd.Timestamp(d) for d in ("2026-09-30", "2026-06-30", "2026-03-31", "2025-12-31", "2025-09-30",
                                          "2025-06-30", "2025-03-31", "2024-12-31")]
    qrev = np.array([1405, 1362, 1398, 1311, 1287, 1244, 1201, 1139]) * 1e7
    qop = qrev * np.array([0.158, 0.164, 0.172, 0.170, 0.169, 0.174, 0.181, 0.184])
    q_income = pd.DataFrame({"Total Revenue": qrev, "Operating Income": qop, "Net Income": qop * 0.74},
                            index=quarters).T
    return {"income": income, "balance": balance, "cashflow": cashflow, "q_income": q_income}


POS = ["Larkspur Robotics wins {n} crore order from a European automaker",
       "Larkspur Robotics shares rally after strong quarterly growth",
       "Brokerage upgrades Larkspur Robotics on export momentum",
       "Larkspur Robotics expands Pune plant to meet record demand",
       "Larkspur Robotics announces buyback and raises dividend",
       "Larkspur Robotics signs partnership for warehouse automation"]
NEG = ["Larkspur Robotics shares fall as margins come under pressure",
       "Larkspur Robotics faces delay in commissioning new line",
       "Brokerage downgrades Larkspur Robotics citing slowdown in orders",
       "Larkspur Robotics hit by rising component costs and weak rupee hedges",
       "Larkspur Robotics shares slump after CFO resigns",
       "Larkspur Robotics warns of softer demand from auto clients"]
NEUTRAL = ["Larkspur Robotics to announce quarterly results next week",
           "Larkspur Robotics board meeting scheduled to consider fund raising",
           "Larkspur Robotics names new head of international sales"]


def _news_archive() -> list[NewsItem]:
    stock, _ = _data()
    close = stock["Close"]
    rng = np.random.default_rng(11)
    out = []
    for d in pd.bdate_range(date(2021, 1, 4), END, freq="4B"):
        if d not in close.index or rng.random() < 0.25:
            continue
        i = close.index.get_loc(d)
        r20 = close.iloc[i] / close.iloc[max(0, i - 20)] - 1
        pool = POS if r20 > 0.03 else NEG if r20 < -0.03 else NEUTRAL + POS[:2] + NEG[:2]
        title = pool[int(rng.integers(len(pool)))].format(n=int(rng.integers(80, 900)))
        src = ["Mint", "Business Standard", "Economic Times", "Moneycontrol", "Reuters"][int(rng.integers(5))]
        out.append(NewsItem(title=title, published=datetime(d.year, d.month, d.day, 9, 30, tzinfo=timezone.utc),
                            source=src, url="", origin="sample"))
    return out


class SampleProvider:
    name = "Offline sample data (fictional company)"
    offline = True

    def prices(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        stock, index = _data()
        df = stock if symbol.upper() == TICKER else index if symbol.upper() == INDEX else None
        if df is None:
            from .market import DataError

            raise DataError(f"The offline sample only has {TICKER} and {INDEX}.")
        return df.loc[pd.Timestamp(start): pd.Timestamp(min(end, date.today()))]

    def profile(self, symbol: str) -> dict:
        price = float(self.prices(TICKER, date.today() - timedelta(days=10), date.today())["Close"].iloc[-1])
        shares = SHARES[0]
        st = _statements()
        eps = float(st["income"].loc["Diluted EPS"].iloc[0])
        equity = float(st["balance"].loc["Stockholders Equity"].iloc[0])
        ebitda = float(st["income"].loc["EBITDA"].iloc[0])
        return {"longName": "Larkspur Robotics Ltd", "shortName": "Larkspur Robotics", "currency": "INR",
                "financialCurrency": "INR", "exchange": "DEMO", "sector": "Industrials",
                "industry": "Specialty Industrial Machinery",
                "longBusinessSummary": "Larkspur Robotics Ltd (fictional) designs and builds industrial robots, "
                                       "welding cells and warehouse automation systems for automotive, electronics "
                                       "and logistics customers in India, Europe and South-East Asia.",
                "marketCap": price * shares, "trailingPE": price / eps, "forwardPE": price / (eps * 1.15),
                "priceToBook": price * shares / equity, "enterpriseToEbitda": price * shares / ebitda, "dividendYield": 0.45, "beta": 1.1,
                "targetMeanPrice": price * 1.14, "numberOfAnalystOpinions": 14, "heldPercentInstitutions": 0.41}

    def statements(self, symbol: str) -> dict:
        return _statements()

    def calendar(self, symbol: str) -> dict:
        today = date.today()
        return {"Earnings Date": [today + timedelta(days=24)]}

    def analyst_counts(self, symbol: str) -> dict:
        return {"strongBuy": 4, "buy": 5, "hold": 4, "sell": 1, "strongSell": 0}

    def news(self, symbol: str) -> list[dict]:
        return []

    def news_items(self, symbol: str) -> list[NewsItem]:
        return _news_archive() if symbol.upper() == TICKER else []
