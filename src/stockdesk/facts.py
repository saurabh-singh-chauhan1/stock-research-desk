"""The fact sheet: every number, headline and document passage the agents may cite, each with an id.

    I = company profile      T = technical          F = fundamental       V = valuation
    N = news headline        S = sentiment          R = risk              Q = quant model
    D = document passage     C = custom indicator (added by the Technical Analyst)

Blind mode (used by replays of past dates) hides who the company is, so the model can't fall back on what it
remembers happened next: the name and ticker are scrubbed from headlines and documents, prices are rescaled so
the price one year earlier is 100, dates become "N days ago", and absolute sizes (revenue, market cap) become
buckets. Ratios, returns and risk numbers are unchanged.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import date, datetime

from .market import BENCHMARK_NAMES, Bundle
from .news import NewsItem
from .rag import Chunk
from .schemas import Fact

CCY = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥"}


def pct(v: float | None, signed: bool = False, digits: int = 1) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{v * 100:+.{digits}f}%" if signed else f"{v * 100:.{digits}f}%"


def num(v: float | None, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{v:,.{digits}f}"


def times(v: float | None, digits: int = 2) -> str:
    return "n/a" if v is None else f"{num(v, digits)}x"


def compact(v: float | None) -> str:
    if v is None:
        return "n/a"
    for div, suf in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(v) >= div:
            return f"{v / div:.2f}{suf}"
    return f"{v:.0f}"


def cap_bucket(mc: float | None, currency: str) -> str:
    if not mc:
        return "unknown"
    usd = mc / 84 if currency == "INR" else mc  # rough, only for a size bucket
    if usd >= 10e9:
        return "large cap"
    return "mid cap" if usd >= 2e9 else "small cap"


class Anonymizer:
    """Replaces the company's name and ticker with neutral words (blind mode)."""

    def __init__(self, bundle: Bundle, enabled: bool):
        self.enabled = enabled
        root = bundle.ticker.split(".")[0]
        names = {bundle.name, bundle.short_name, root}
        first = bundle.short_name.split()[0] if bundle.short_name else ""
        if len(first) >= 4:
            names.add(first)
        names = {n for n in names if n and len(n) >= 2}
        self._re = re.compile(r"\b(" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)) + r")('s)?\b",
                              flags=re.I) if names else None

    def __call__(self, text: str) -> str:
        if not self.enabled or not text:
            return text
        if self._re:
            text = self._re.sub(lambda m: "the Company" + ("'s" if m.group(2) else ""), text)
        # dates reveal when this was, and so what happened next
        text = _ISO_DATE.sub("[date]", text)
        text = _MONTH_DAY.sub("[date]", text)
        text = _DAY_MONTH.sub("[date]", text)
        text = _FISCAL.sub("the fiscal year", text)
        return _YEAR.sub("[year]", text)

    def flags(self, flags: list[str]) -> list[str]:
        """Data-quality and risk flags as the agents see them: no run date, no currencies."""
        if not self.enabled:
            return flags
        out = []
        for f in flags:
            if f.startswith("Point-in-time run"):
                continue
            out.append(_CURRENCY.sub("[currency]", self(f)))
        return out


_MONTHS = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept?(?:ember)?|"
           r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)")
_ISO_DATE = re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b")
_MONTH_DAY = re.compile(rf"\b{_MONTHS}\.? \d{{1,2}}(?:st|nd|rd|th)?\b(?:,? (?:19|20)\d{{2}})?")
_DAY_MONTH = re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)? {_MONTHS}\b(?:,? (?:19|20)\d{{2}})?")
_FISCAL = re.compile(r"\b(?:Q[1-4]\s?)?FY\s?'?(?:19|20)?\d{2}\b", flags=re.I)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b(?!\s*(?:crore|cr|lakh|million|billion|bn|mn|%|points|pts|shares|units))",
                   flags=re.I)
_CURRENCY = re.compile(r"\b(?:INR|USD|EUR|GBP|JPY)\b")


class FactSheet:
    def __init__(self, bundle: Bundle, blind: bool = False):
        self.bundle = bundle
        self.blind = blind
        self.facts: list[Fact] = []
        self._n: Counter = Counter()
        self.anon = Anonymizer(bundle, blind)
        # blind: rescale prices so the close one year before as_of is 100
        close = bundle.prices["Close"]
        base = float(close.iloc[-252]) if len(close) > 252 else float(close.iloc[0])
        self.price_scale = 100.0 / base if blind else 1.0
        self.sym = "" if blind else CCY.get(bundle.currency, f"{bundle.currency} " if bundle.currency else "")

    # ------------------------------------------------------------------ helpers
    def add(self, prefix: str, category: str, label: str, display: str = "", value: float | None = None,
            text: str = "", source: str = "", when: str = "") -> Fact:
        self._n[prefix] += 1
        f = Fact(id=f"{prefix}{self._n[prefix]}", category=category, label=label, display=display,
                 value=None if value is None or (isinstance(value, float) and math.isnan(value)) else float(value),
                 text=self.anon(text), source=self.anon(source), date=when)
        self.facts.append(f)
        return f

    def px(self, v: float | None) -> str:
        """A price, in the run's currency (blind mode: index points)."""
        if v is None:
            return "n/a"
        return f"{self.sym}{v * self.price_scale:,.2f}"

    def when(self, d: date | datetime | str) -> str:
        if isinstance(d, str):
            d = date.fromisoformat(d[:10])
        if isinstance(d, datetime):
            d = d.date()
        if self.blind:
            days = (self.bundle.as_of - d).days
            return "today" if days <= 0 else "1 day ago" if days == 1 else f"{days} days ago"
        return d.isoformat()

    def by_id(self) -> dict[str, Fact]:
        return {f.id: f for f in self.facts}

    def render(self, categories: tuple[str, ...] = (), ids: list[str] | None = None) -> str:
        rows = [f for f in self.facts if (not categories or f.category in categories) and (ids is None or f.id in ids)]
        return "\n".join(f.render() for f in rows)

    # ------------------------------------------------------------------ sections
    def profile(self, valuation: dict) -> None:
        b = self.bundle
        if self.blind:
            self.add("I", "profile", "Company", "the Company (identity hidden for this blind replay)",
                     text=f"Sector: {b.sector or 'n/a'}. Industry: {b.industry or 'n/a'}.")
            self.add("I", "profile", "Size", cap_bucket(valuation.get("market_cap") or valuation.get("market_cap_est"),
                                                        b.currency))
            return
        self.add("I", "profile", "Company", f"{b.name} ({b.ticker})",
                 text=f"Sector: {b.sector or 'n/a'}. Industry: {b.industry or 'n/a'}. Exchange: {b.exchange}. "
                      f"Price currency: {b.currency}." + (f" Statements currency: {b.financial_currency}."
                                                          if b.financial_currency else ""))
        if valuation.get("market_cap"):
            self.add("I", "profile", "Market capitalisation", f"{self.sym}{compact(valuation['market_cap'])}",
                     valuation["market_cap"], text=cap_bucket(valuation["market_cap"], b.currency))
        if b.summary:
            self.add("I", "profile", "Business description", text=b.summary[:900])

    def technical(self, t: dict, bench_rel: dict) -> None:
        a = lambda *x, **k: self.add("T", "technical", *x, **k)  # noqa: E731
        a("Last close", self.px(t["price"]), t["price"] * self.price_scale, when=self.when(t["date"]))
        a("20-day SMA", self.px(t["sma20"]), _s(t["sma20"], self.price_scale))
        a("50-day SMA", self.px(t["sma50"]), _s(t["sma50"], self.price_scale))
        a("200-day SMA", self.px(t["sma200"]), _s(t["sma200"], self.price_scale))
        a("Price vs 50-day SMA", pct(t["price_vs_sma50"], True), t["price_vs_sma50"])
        a("Price vs 200-day SMA", pct(t["price_vs_sma200"], True), t["price_vs_sma200"])
        if t.get("cross_kind"):
            a("Last 50/200-day crossover", f"{t['cross_kind']} {t['cross_days']} trading days ago", t["cross_days"])
        a("RSI(14)", num(t["rsi14"], 1), t["rsi14"], text="Above 70 = overbought, below 30 = oversold.")
        a("MACD(12,26,9)", f"line {num(t['macd'] * self.price_scale if t['macd'] is not None else None)}, "
                           f"signal {num(t['macd_signal'] * self.price_scale if t['macd_signal'] is not None else None)}, "
                           f"histogram {num(t['macd_hist'] * self.price_scale if t['macd_hist'] is not None else None)}",
          t["macd_hist"] * self.price_scale if t["macd_hist"] is not None else None)
        a("Bollinger %B (20, 2)", num(t["bb_pct_b"]), t["bb_pct_b"],
          text="Above 1 = above the upper band, below 0 = below the lower band.")
        a("Bollinger band width", pct(t["bb_width"]), t["bb_width"])
        a("ADX(14) trend strength", num(t["adx14"], 1), t["adx14"], text="Above 25 = a strong trend (either direction).")
        a("Returns", f"1w {pct(t['ret_1w'], True)}, 1m {pct(t['ret_1m'], True)}, 3m {pct(t['ret_3m'], True)}, "
                     f"6m {pct(t['ret_6m'], True)}, 12m {pct(t['ret_12m'], True)}", t["ret_3m"])
        if t.get("mom_12_1") is not None:
            a("12-1 month momentum", pct(t["mom_12_1"], True), t["mom_12_1"],
              text="Return from 12 months ago to 1 month ago (skips the last month).")
        a("52-week range", f"high {self.px(t['high_52w'])} ({pct(t['from_52w_high'], True)} from it), "
                           f"low {self.px(t['low_52w'])} ({pct(t['from_52w_low'], True)} from it)", t["from_52w_high"])
        if t.get("support") or t.get("resistance"):
            a("Swing levels", f"support {self.px(t['support'])}, resistance {self.px(t['resistance'])}")
        a("Volume", f"z-score vs 20 days {num(t['volume_z20'])}, OBV 20-day slope {num(t['obv_slope_20d'])}",
          t["volume_z20"])
        a("ATR(14)", f"{self.px(t['atr14'])} ({pct(t['atr_pct'], digits=2)} of price)", t["atr_pct"])
        a("Realised volatility", f"20-day {num(t['vol_20d'], 1)}%, 63-day {num(t['vol_63d'], 1)}% (annualised)",
          t["vol_63d"])
        bname = "the market index" if self.blind else BENCHMARK_NAMES.get(self.bundle.benchmark_symbol,
                                                                         self.bundle.benchmark_symbol)
        if bench_rel:
            a(f"Relative strength vs {bname}", ", ".join(f"{k} {pct(v, True)}" for k, v in bench_rel.items()),
              bench_rel.get("3m"), text="Stock return minus index return over the same period.")

    def fundamental(self, f: dict) -> None:
        if not f.get("years"):
            self.add("F", "fundamental", "Financial statements", "not available from the data source")
            return
        a = lambda *x, **k: self.add("F", "fundamental", *x, **k)  # noqa: E731
        fy = "the latest fiscal year" if self.blind else f"fiscal year ended {f['fiscal_year_end']}"
        ccy = self.bundle.financial_currency or self.bundle.currency
        if not self.blind and f.get("revenue"):
            a("Revenue", f"{CCY.get(ccy, ccy + ' ')}{compact(f['revenue'])}", f["revenue"], text=fy)
        a("Revenue growth (YoY)", pct(f.get("revenue_growth"), True), f.get("revenue_growth"), text=fy)
        if f.get("revenue_cagr_3y") is not None:
            a("Revenue growth, 3-year CAGR", pct(f["revenue_cagr_3y"], True), f["revenue_cagr_3y"])
        if f.get("net_income_growth") is not None:
            a("Net income growth (YoY)", pct(f["net_income_growth"], True), f["net_income_growth"])
        a("Margins", f"gross {pct(f.get('gross_margin'))}, operating {pct(f.get('operating_margin'))}, "
                     f"net {pct(f.get('net_margin'))}", f.get("operating_margin"))
        if f.get("operating_margin_change") is not None:
            a("Operating margin change (YoY)", f"{f['operating_margin_change'] * 100:+.1f} percentage points",
              f["operating_margin_change"])
        a("Returns on capital", f"ROE {pct(f.get('roe'))}, ROCE {pct(f.get('roce'))}, ROA {pct(f.get('roa'))}",
          f.get("roe"))
        a("Leverage", f"debt/equity {times(f.get('debt_to_equity'))}, net debt/EBITDA {times(f.get('net_debt_to_ebitda'))}, "
                      f"interest coverage {times(f.get('interest_coverage'), 1)}, current ratio {num(f.get('current_ratio'))}",
          f.get("debt_to_equity"))
        a("Cash flow", f"FCF margin {pct(f.get('fcf_margin'))}, FCF / net income {times(f.get('fcf_conversion'))}, "
                       f"accruals ratio {pct(f.get('accruals_ratio'))}", f.get("fcf_margin"))
        if f.get("share_change") is not None:
            a("Share count change (YoY)", pct(f["share_change"], True), f["share_change"],
              text="Positive = dilution, negative = buybacks.")
        if f.get("fscore") is not None:
            a("Piotroski F-score", f"{f['fscore']} / 9", f["fscore"],
              text="Passed: " + "; ".join(f["fscore_passed"]) + ". 7-9 = strong, 0-3 = weak.")
        if f.get("quarter_revenue_yoy") is not None:
            q = "the latest quarter" if self.blind else f"quarter ended {f['quarter_end']}"
            a("Latest quarter vs a year earlier", f"revenue {pct(f['quarter_revenue_yoy'], True)}, net income "
                                                  f"{pct(f.get('quarter_net_income_yoy'), True)}",
              f["quarter_revenue_yoy"], text=q)

    def valuation(self, v: dict) -> None:
        a = lambda *x, **k: self.add("V", "valuation", *x, **k)  # noqa: E731
        names = {"pe_trailing": "P/E (trailing, Yahoo)", "pe_forward": "P/E (forward, Yahoo)",
                 "pe_computed": "P/E (price / latest annual diluted EPS)", "price_to_book": "Price / book",
                 "ev_to_ebitda": "EV / EBITDA", "peg": "PEG ratio"}
        for k, label in names.items():
            if v.get(k) is not None:
                a(label, f"{num(v[k], 1)}x", v[k])
        if v.get("dividend_yield") is not None:
            a("Dividend yield", pct(v["dividend_yield"], digits=2), v["dividend_yield"])
        if v.get("fcf_yield") is not None:
            a("Free-cash-flow yield", pct(v["fcf_yield"], digits=2), v["fcf_yield"])
        if not any(f.category == "valuation" for f in self.facts):
            a("Valuation multiples", "not available for this date or data source")

    def news(self, items: list[NewsItem]) -> None:
        for it in items:
            self.add("N", "news", self.anon(it.title), f"word-list tone {it.tone:+.2f}", it.tone,
                     source=it.source, when=self.when(it.published))

    def sentiment(self, items: list[NewsItem], counts: dict, info: dict, t: dict) -> float | None:
        a = lambda *x, **k: self.add("S", "sentiment", *x, **k)  # noqa: E731
        avg = None
        if items:
            tones = [i.tone for i in items]
            avg = sum(tones) / len(tones)
            pos, neg = sum(x > 0 for x in tones), sum(x < 0 for x in tones)
            a("Headline tone (word list)", f"average {avg:+.2f} over {len(items)} headlines: {pos} positive, "
                                           f"{neg} negative, {len(items) - pos - neg} neutral", avg,
              text=f"Headlines from the last {(self.bundle.as_of - items[-1].published.date()).days + 1} days.")
        else:
            a("Headline tone", "no relevant headlines found for the period")
        if counts and sum(counts.values()):
            n = sum(counts.values())
            a("Analyst ratings (sell-side)", f"{counts.get('strongBuy', 0)} strong buy, {counts.get('buy', 0)} buy, "
                                             f"{counts.get('hold', 0)} hold, {counts.get('sell', 0)} sell, "
                                             f"{counts.get('strongSell', 0)} strong sell ({n} analysts)", n)
        tgt, n_op = info.get("targetMeanPrice"), info.get("numberOfAnalystOpinions")
        if isinstance(tgt, (int, float)) and tgt > 0 and t.get("price"):
            gap = tgt / t["price"] - 1
            a("Analyst mean price target", f"{self.px(tgt)}, {abs(gap) * 100:.1f}% {'above' if gap >= 0 else 'below'} "
                                           f"the last close ({n_op or '?'} analysts)", gap)
        spf = info.get("shortPercentOfFloat")
        if isinstance(spf, (int, float)):
            a("Short interest", f"{pct(spf)} of float", spf)
        inst = info.get("heldPercentInstitutions")
        if isinstance(inst, (int, float)):
            a("Institutional ownership", pct(inst), inst)
        return avg

    def risk(self, m: dict, limits: dict) -> None:
        a = lambda *x, **k: self.add("R", "risk", *x, **k)  # noqa: E731
        a("Volatility (annualised)", f"1-year {num(m.get('vol_1y'), 1)}%, 3-month {num(m.get('vol_3m'), 1)}%, "
                                     f"downside {num(m.get('downside_vol_1y'), 1)}%", m.get("vol_1y"))
        if m.get("beta") is not None:
            a("Beta and correlation vs the index (1 year, computed from prices)",
              f"beta {num(m['beta'])}, correlation {num(m['correlation'])}", m["beta"])
        a("Drawdowns", f"max 1-year {pct(m.get('max_drawdown_1y'))}, max in the history loaded "
                       f"{pct(m.get('max_drawdown_all'))}, now {pct(m.get('current_drawdown'))} below the peak",
          m.get("max_drawdown_1y"))
        a("Value at risk (historical, 95%)", f"1-day VaR {pct(m.get('var95_1d'), digits=2)}, 1-day CVaR "
                                             f"{pct(m.get('cvar95_1d'), digits=2)}, 10-day VaR "
                                             f"{pct(m.get('var95_10d'), digits=2)}", m.get("var95_1d"))
        if m.get("bad_quarter_return") is not None:
            a("Bad-quarter scenario", f"5th-percentile 63-day return {pct(m['bad_quarter_return'], True)}; worst "
                                      f"{pct(m.get('worst_quarter_return'), True)}; worst day {pct(m.get('worst_day'), True)}",
              m["bad_quarter_return"])
        a("Liquidity", f"average daily traded value {self.sym if not self.blind else ''}{compact(m.get('avg_value_20d'))} "
                       f"(20 days)", m.get("avg_value_20d"))
        if m.get("days_to_earnings") is not None:
            a("Next earnings date", f"in {m['days_to_earnings']} trading days", m["days_to_earnings"])
        a("Position limit (code-enforced)", f"max {limits['max_position_pct']}% of the portfolio, stop at "
                                            f"{self.px(limits['stop_price'])}" + (" - VETO: no new long position"
                                                                                  if limits["veto"] else ""),
          limits["max_position_pct"], text=" ".join(limits["sizing_notes"] + limits["veto_reasons"]))

    def quant(self, q: dict) -> None:
        self.add("Q", "quant", "Quant model score", f"{q['score']:+.1f} of 100 ({q['rating']})", q["score"],
                 text="Deterministic composite of trend, momentum, RSI, volatility, quality, growth, value, headline "
                      "tone and analyst consensus. -100 very bearish, +100 very bullish.")
        comps = ", ".join(f"{k} {v:+.2f}" for k, v in q["components"].items() if v is not None)
        self.add("Q", "quant", "Quant components (each -1..1)", comps)

    def documents(self, by_role: dict[str, list[Chunk]]) -> dict[str, list[str]]:
        ids: dict[str, list[str]] = {}
        seen: dict[str, str] = {}
        for role, chunks in by_role.items():
            for c in chunks:
                if c.id not in seen:
                    label = self.anon(c.label) if self.blind else c.label
                    f = self.add("D", "doc", label, text=c.text, source="" if self.blind else _short_src(c.source),
                                 when=self.when(c.date))
                    seen[c.id] = f.id
                ids.setdefault(role, []).append(seen[c.id])
        return ids


def _s(v, k):
    return None if v is None else v * k


def _short_src(src: str) -> str:
    return src if len(src) < 90 else "..." + src[-80:]
