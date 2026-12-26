"""Fundamental ratios computed in code from the financial statements.

Statements are DataFrames with line items as rows and fiscal period ends as columns (newest first), as yfinance
returns them. Point-in-time rule: a fiscal year only counts once it could have been published, i.e. period end
plus a reporting lag (60 days annual, 45 days quarterly) is on or before the research date.

Data from free sources is messy: line items go missing (banks have no gross profit), and the statements can be
in a different currency from the share price (Infosys reports in USD on Yahoo but trades in INR). Every ratio
here is currency-free; valuation multiples that mix price and statements are only computed when the currencies
match.
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import pandas as pd

ANNUAL_LAG_DAYS = 60
QUARTER_LAG_DAYS = 45

ROWS = {
    "revenue": ["Total Revenue", "Operating Revenue", "Revenue"],
    "gross_profit": ["Gross Profit"],
    "operating_income": ["Operating Income", "Total Operating Income As Reported", "EBIT"],
    "ebit": ["EBIT", "Operating Income"],
    "ebitda": ["EBITDA", "Normalized EBITDA"],
    "net_income": ["Net Income", "Net Income Common Stockholders", "Net Income From Continuing Operation Net Minority Interest"],
    "eps": ["Diluted EPS", "Basic EPS"],
    "interest_expense": ["Interest Expense", "Interest Expense Non Operating"],
    "total_assets": ["Total Assets"],
    "equity": ["Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"],
    "total_debt": ["Total Debt"],
    "cash": ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"],
    "current_assets": ["Current Assets"],
    "current_liabilities": ["Current Liabilities"],
    "long_term_debt": ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"],
    "shares": ["Ordinary Shares Number", "Share Issued", "Diluted Average Shares"],
    "ocf": ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"],
    "capex": ["Capital Expenditure", "Capital Expenditure Reported"],
    "fcf": ["Free Cash Flow"],
}


def point_in_time(df: pd.DataFrame | None, as_of: date, lag_days: int) -> pd.DataFrame | None:
    """Keep only the periods that had been reported by `as_of`."""
    if df is None or df.empty:
        return df
    cutoff = pd.Timestamp(as_of - timedelta(days=lag_days))
    cols = [c for c in df.columns if pd.Timestamp(c) <= cutoff]
    return df[sorted(cols, reverse=True)]


def _get(df: pd.DataFrame | None, key: str, i: int = 0) -> float | None:
    """Line item `key` for the i-th newest period (None if missing or NaN)."""
    if df is None or df.empty or i >= len(df.columns):
        return None
    for name in ROWS[key]:
        if name in df.index:
            v = df.iloc[:, i].get(name)
            if v is not None and not pd.isna(v):
                return float(v)
    return None


def _div(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or b == 0 or math.isnan(a) or math.isnan(b):
        return None
    return a / b


def _avg(a: float | None, b: float | None) -> float | None:
    if a is None:
        return b
    return a if b is None else (a + b) / 2


def piotroski(inc: pd.DataFrame, bs: pd.DataFrame, cf: pd.DataFrame) -> tuple[int | None, list[str]]:
    """Piotroski F-score (0-9) from the two newest years, with the list of tests passed."""
    if inc is None or bs is None or cf is None or min(len(inc.columns), len(bs.columns), len(cf.columns)) < 2:
        return None, []
    ni0, ni1 = _get(inc, "net_income", 0), _get(inc, "net_income", 1)
    ta0, ta1 = _get(bs, "total_assets", 0), _get(bs, "total_assets", 1)
    ocf0 = _get(cf, "ocf", 0)
    roa0, roa1 = _div(ni0, ta0), _div(ni1, ta1)
    tests: dict[str, bool | None] = {
        "positive net income": None if ni0 is None else ni0 > 0,
        "positive operating cash flow": None if ocf0 is None else ocf0 > 0,
        "ROA improved": None if roa0 is None or roa1 is None else roa0 > roa1,
        "cash flow above net income (low accruals)": None if ocf0 is None or ni0 is None else ocf0 > ni0,
    }
    ltd0, ltd1 = _div(_get(bs, "long_term_debt", 0), ta0), _div(_get(bs, "long_term_debt", 1), ta1)
    tests["lower leverage"] = None if ltd0 is None or ltd1 is None else ltd0 <= ltd1
    cr0 = _div(_get(bs, "current_assets", 0), _get(bs, "current_liabilities", 0))
    cr1 = _div(_get(bs, "current_assets", 1), _get(bs, "current_liabilities", 1))
    tests["better current ratio"] = None if cr0 is None or cr1 is None else cr0 > cr1
    sh0, sh1 = _get(bs, "shares", 0), _get(bs, "shares", 1)
    tests["no new shares issued"] = None if sh0 is None or sh1 is None else sh0 <= sh1 * 1.005
    gm0 = _div(_get(inc, "gross_profit", 0), _get(inc, "revenue", 0))
    gm1 = _div(_get(inc, "gross_profit", 1), _get(inc, "revenue", 1))
    tests["gross margin improved"] = None if gm0 is None or gm1 is None else gm0 > gm1
    at0 = _div(_get(inc, "revenue", 0), ta0)
    at1 = _div(_get(inc, "revenue", 1), ta1)
    tests["asset turnover improved"] = None if at0 is None or at1 is None else at0 > at1
    known = {k: v for k, v in tests.items() if v is not None}
    if len(known) < 6:  # too many missing line items to be meaningful
        return None, []
    # scale to 9 when a test or two can't be computed (e.g. banks have no gross margin)
    score = round(sum(known.values()) * 9 / len(known))
    return score, [k for k, v in known.items() if v]


def latest_shares(statements: dict, as_of: date) -> float | None:
    bs = point_in_time(statements.get("balance"), as_of, ANNUAL_LAG_DAYS)
    return _get(bs, "shares")


def compute(statements: dict[str, pd.DataFrame | None], as_of: date) -> dict:
    """All fundamental metrics as of `as_of`. Missing inputs give None, never a guess."""
    inc = point_in_time(statements.get("income"), as_of, ANNUAL_LAG_DAYS)
    bs = point_in_time(statements.get("balance"), as_of, ANNUAL_LAG_DAYS)
    cf = point_in_time(statements.get("cashflow"), as_of, ANNUAL_LAG_DAYS)
    qinc = point_in_time(statements.get("q_income"), as_of, QUARTER_LAG_DAYS)
    out: dict = {"fiscal_year_end": None, "years": 0}
    if inc is None or inc.empty:
        return out
    out["fiscal_year_end"] = pd.Timestamp(inc.columns[0]).date().isoformat()
    out["years"] = len(inc.columns)

    rev = [_get(inc, "revenue", i) for i in range(len(inc.columns))]
    out["revenue"] = rev[0]
    out["revenue_growth"] = _div(rev[0], rev[1]) - 1 if len(rev) > 1 and _div(rev[0], rev[1]) else None
    if len(rev) > 3 and rev[0] and rev[3] and rev[0] > 0 and rev[3] > 0:
        out["revenue_cagr_3y"] = (rev[0] / rev[3]) ** (1 / 3) - 1
    ni = [_get(inc, "net_income", i) for i in range(min(2, len(inc.columns)))]
    out["net_income"] = ni[0]
    out["net_income_growth"] = (_div(ni[0], abs(ni[1])) - 1 if len(ni) > 1 and ni[1] and ni[0] is not None
                                and ni[1] > 0 else None)
    out["gross_margin"] = _div(_get(inc, "gross_profit"), rev[0])
    out["operating_margin"] = _div(_get(inc, "operating_income"), rev[0])
    out["net_margin"] = _div(ni[0], rev[0])
    prev_om = _div(_get(inc, "operating_income", 1), _get(inc, "revenue", 1))
    out["operating_margin_change"] = (out["operating_margin"] - prev_om
                                      if out["operating_margin"] is not None and prev_om is not None else None)
    out["eps"] = _get(inc, "eps")

    eq0, eq1 = _get(bs, "equity", 0), _get(bs, "equity", 1)
    ta0 = _get(bs, "total_assets", 0)
    out["roe"] = _div(ni[0], _avg(eq0, eq1)) if eq0 and eq0 > 0 else None
    out["roa"] = _div(ni[0], _avg(ta0, _get(bs, "total_assets", 1)))
    cl0 = _get(bs, "current_liabilities", 0)
    cap_employed = ta0 - cl0 if ta0 is not None and cl0 is not None else None
    out["roce"] = _div(_get(inc, "ebit"), cap_employed) if cap_employed and cap_employed > 0 else None
    debt = _get(bs, "total_debt")
    out["debt_to_equity"] = _div(debt, eq0) if eq0 and eq0 > 0 else None
    cash = _get(bs, "cash")
    out["net_debt_to_ebitda"] = (_div(debt - cash, _get(inc, "ebitda"))
                                 if debt is not None and cash is not None and (_get(inc, "ebitda") or 0) > 0 else None)
    intexp = _get(inc, "interest_expense")
    out["interest_coverage"] = _div(_get(inc, "ebit"), abs(intexp)) if intexp else None
    out["current_ratio"] = _div(_get(bs, "current_assets"), cl0)

    ocf, capex = _get(cf, "ocf"), _get(cf, "capex")
    fcf = _get(cf, "fcf")
    if fcf is None and ocf is not None and capex is not None:
        fcf = ocf + capex if capex < 0 else ocf - capex
    out["fcf"] = fcf
    out["fcf_margin"] = _div(fcf, rev[0])
    out["fcf_conversion"] = _div(fcf, ni[0]) if ni[0] and ni[0] > 0 else None
    out["accruals_ratio"] = _div(ni[0] - ocf, ta0) if ni[0] is not None and ocf is not None else None
    sh0, sh1 = _get(bs, "shares", 0), _get(bs, "shares", 1)
    out["share_change"] = _div(sh0, sh1) - 1 if _div(sh0, sh1) else None
    out["fscore"], out["fscore_passed"] = piotroski(inc, bs, cf)

    # latest quarter vs the same quarter a year earlier
    if qinc is not None and len(qinc.columns) >= 5:
        q0, q4 = _get(qinc, "revenue", 0), _get(qinc, "revenue", 4)
        out["quarter_end"] = pd.Timestamp(qinc.columns[0]).date().isoformat()
        out["quarter_revenue_yoy"] = _div(q0, q4) - 1 if _div(q0, q4) else None
        n0, n4 = _get(qinc, "net_income", 0), _get(qinc, "net_income", 4)
        out["quarter_net_income_yoy"] = _div(n0, abs(n4)) - 1 if n4 and n4 > 0 and n0 is not None else None
    return out


# Above these a multiple is almost always a data error (units, currency or a near-zero denominator)
PLAUSIBLE_MAX = {"pe_trailing": 500, "pe_forward": 500, "price_to_book": 200, "ev_to_ebitda": 300, "peg": 50}


def valuation(price: float, fund: dict, info: dict, currency: str, financial_currency: str,
              point_in_time_only: bool) -> dict:
    """Valuation multiples. Yahoo's own multiples are current-only (skipped when replaying the past); multiples
    from statements need the statement currency to match the price currency."""
    out: dict = {}
    same_ccy = not financial_currency or financial_currency == currency
    if same_ccy and fund.get("eps") and fund["eps"] > 0:
        out["pe_computed"] = price / fund["eps"]
    if not point_in_time_only:
        # Yahoo divides enterprise value (price currency) by EBITDA (statement currency) even when they differ
        mixed_ok = ("pe_trailing", "pe_forward", "price_to_book", "peg")
        for key, field_ in (("pe_trailing", "trailingPE"), ("pe_forward", "forwardPE"), ("price_to_book", "priceToBook"),
                            ("ev_to_ebitda", "enterpriseToEbitda"), ("peg", "trailingPegRatio")):
            v = info.get(field_)
            if not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                continue
            if not same_ccy and key not in mixed_ok:
                continue
            if v > PLAUSIBLE_MAX[key]:
                out.setdefault("dropped", []).append(f"{key} {v:,.1f} (implausible)")
                continue
            out[key] = float(v)
        dy = info.get("dividendYield")
        if isinstance(dy, (int, float)) and dy >= 0:
            # yfinance 1.x reports percent (2.5), older versions a fraction (0.025)
            out["dividend_yield"] = dy / 100 if dy > 0.3 else dy
        mc = info.get("marketCap")
        if isinstance(mc, (int, float)) and mc > 0:
            out["market_cap"] = float(mc)
            if same_ccy and fund.get("fcf"):
                out["fcf_yield"] = fund["fcf"] / mc
    out["pe"] = out.get("pe_trailing") or out.get("pe_computed")
    return out
