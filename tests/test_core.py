"""Code-only parts: grounding, the sandbox, indicators, fundamentals, risk, news, facts, retrieval, filings."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from stockdesk import fundamentals, grounding, indicators as ind, news, risk, sandbox
from stockdesk.facts import FactSheet
from stockdesk.filings import Document, _file_date, _kind, extract_sections, html_to_text
from stockdesk.market import load_bundle, short_name
from stockdesk.rag import DocIndex, chunk_document
from stockdesk.sample import SampleProvider, _statements
from stockdesk.schemas import Claim, Fact

AS_OF = date(2026, 11, 30)


def fact(id_, label, display="", value=None, text=""):
    return Fact(id=id_, category="technical", label=label, display=display, value=value, text=text)


FACTS = {f.id: f for f in [
    fact("T7", "RSI(14)", "71.23", 71.23),
    fact("F2", "Revenue growth (YoY)", "+16.2%", 0.162),
    fact("I3", "Market capitalisation", "₹4.88T", 4.88e12),
    fact("T2", "50-day SMA", "₹1,523.40", 1523.4),
    fact("T13", "Relative strength vs S&P 500", "1m +2.7%, 3m +9.1%, 12m +19.5%", 0.091),
    fact("D1", "10-K · Risk Factors", text="Our five largest customers accounted for 41% of revenue in 2025."),
]}


# --------------------------------------------------------------------------- grounding
@pytest.mark.parametrize("text,ids,status", [
    ("RSI(14) is 71.2, close to overbought", ["T7"], "grounded"),
    ("RSI(14) is 71", ["T7"], "grounded"),
    ("RSI(14) is 75", ["T7"], "bad_number"),
    ("Revenue grew 16.2% in FY2026", ["F2"], "grounded"),
    ("Revenue grew 16%", ["F2"], "grounded"),
    ("Revenue grew 18%", ["F2"], "bad_number"),
    ("Market cap is ₹4.88T", ["I3"], "grounded"),
    ("Market cap is about 4.9 trillion", ["I3"], "grounded"),
    ("The 50-day SMA sits at ₹1,523.40", ["T2"], "grounded"),
    ("Five customers are 41% of revenue", ["D1"], "grounded"),
    ("RSI is high [T7] at 71.23", [], "grounded"),  # id only in the text
    ("RSI is 71.23", ["X9"], "unsupported"),
    ("Something with no citation", [], "unsupported"),
    ("Two of 3 tests passed in 2024", ["T7"], "grounded"),  # small counts and years are ignored
    ("RSI(14) was 71.2 on 2026-11-30", ["T7"], "grounded"),  # dates are not numeric claims
    ("Customers were 41% of revenue on 21 October 2026", ["D1"], "grounded"),
    ("Strong relative strength over the past 3 and 12 months", ["T13"], "grounded"),  # "12m" is months
])
def test_grounding(text, ids, status):
    v = grounding.verify_claim(Claim(text=text, fact_ids=ids), FACTS, "X1")
    assert v.status == status, v.problems


def test_grounding_reports_unknown_ids_but_keeps_known():
    v = grounding.verify_claim(Claim(text="RSI(14) is 71.2", fact_ids=["T7", "Z1"]), FACTS, "X1")
    assert v.status == "grounded" and v.fact_ids == ["T7"] and "unknown fact id Z1" in v.problems


def test_numbers_parsing():
    vals = [(v, u) for v, _, u in grounding.numbers("up 12.5% to ₹1,23,456.7 with 2.1x cover and $3.4 bn")]
    assert (12.5, "%") in vals and (123456.7, "") in vals and (2.1, "x") in vals
    assert any(abs(v - 3.4e9) < 1 and u == "bn" for v, u in vals)


# --------------------------------------------------------------------------- sandbox
@pytest.fixture(scope="module")
def prices():
    return SampleProvider().prices("LARK.DEMO", date(2022, 1, 1), AS_OF)


@pytest.mark.parametrize("expr", ["close / sma(close, 100) - 1", "rsi(close, 7) - rsi(close, 28)",
                                  "(close - min(low, 20)) / (max(high, 20) - min(low, 20))", "zscore(volume, 50)",
                                  "close > sma(close, 200)", "-pct(close, 21) + 2 ** 2"])
def test_sandbox_accepts(expr, prices):
    assert sandbox.last_value(expr, prices) is not None


@pytest.mark.parametrize("expr", ["__import__('os').system('x')", "close.__class__", "open('f').read()",
                                  "[x for x in range(9)]", "sma(close, 100000)", "lambda: 1", "close ** 99",
                                  "shift(close, -5)", "eval('1')", "sma(close, 2.5)", "x" * 400])
def test_sandbox_rejects(expr, prices):
    with pytest.raises(sandbox.SandboxError):
        sandbox.evaluate(expr, prices)


# --------------------------------------------------------------------------- indicators
def test_indicators_ranges_and_snapshot(prices):
    r = ind.rsi(prices["Close"]).dropna()
    assert r.between(0, 100).all()
    snap = ind.snapshot(prices)
    assert snap["tech_score"] == pytest.approx(ind.technical_score_series(prices).iloc[-1])
    assert -100 <= snap["tech_score"] <= 100
    assert snap["low_52w"] <= snap["price"] <= snap["high_52w"]


def test_technical_score_has_no_lookahead(prices):
    """The score on a date must not change when later prices are added."""
    full = ind.technical_score_series(prices)
    cut = ind.technical_score_series(prices.iloc[:-60])
    pd.testing.assert_series_equal(full.iloc[:-60], cut, check_names=False)


# --------------------------------------------------------------------------- fundamentals
def test_point_in_time_statements():
    st = _statements()
    # FY ending 2026-03-31 is only usable 60 days later
    early = fundamentals.compute(st, date(2026, 5, 1))
    late = fundamentals.compute(st, date(2026, 6, 15))
    assert early["fiscal_year_end"] == "2025-03-31" and late["fiscal_year_end"] == "2026-03-31"
    assert late["revenue_growth"] == pytest.approx(5240 / 4510 - 1)
    assert late["fscore"] is not None and 0 <= late["fscore"] <= 9
    assert late["operating_margin_change"] == pytest.approx(0.171 - 0.183)


def test_valuation_skips_mixed_currency_and_past_dates():
    f = {"eps": 10.0, "fcf": 1e9}
    info = {"trailingPE": 25.0, "marketCap": 1e11, "dividendYield": 2.5}
    live = fundamentals.valuation(200, f, info, "INR", "INR", point_in_time_only=False)
    assert live["pe_computed"] == 20 and live["dividend_yield"] == pytest.approx(0.025) and live["pe"] == 25
    mixed = fundamentals.valuation(200, f, info, "INR", "USD", point_in_time_only=True)
    assert "pe_computed" not in mixed and "pe_trailing" not in mixed and mixed["pe"] is None


# --------------------------------------------------------------------------- risk
def test_risk_limits(cfg, prices):
    m = risk.metrics(prices, None, AS_OF, None)
    a = risk.assess(prices, m, cfg, 1_000_000, [])
    assert 0 < a["max_position_pct"] <= cfg.max_position_pct and a["stop_price"] < prices["Close"].iloc[-1]
    assert not a["veto"]
    m2 = {**m, "vol_1y": 150.0}
    assert risk.assess(prices, m2, cfg, 1_000_000, [])["veto"]
    m3 = {**m, "days_to_earnings": 2}
    halved = risk.assess(prices, m3, cfg, 1_000_000, [])
    assert halved["max_position_pct"] == pytest.approx(a["max_position_pct"] / 2, abs=0.01)
    tiny_liquidity = risk.assess(prices, {**m, "avg_value_20d": 1000.0}, cfg, 1_000_000, [])
    assert tiny_liquidity["veto"]


def test_data_quality_flags(prices):
    flags = risk.data_quality(prices, AS_OF + timedelta(days=30), {"beta": 0.02}, {"beta": 1.1}, "INR", "USD")
    text = " ".join(flags)
    assert "Stale prices" in text and "beta" in text and "USD" in text


# --------------------------------------------------------------------------- news
def test_tone_and_relevance():
    assert news.tone("Infosys shares surge after strong results beat estimates") > 0
    assert news.tone("Infosys shares plunge as margins come under pressure") < 0
    assert news.tone("Company says demand is not weak") > 0  # negated
    assert news.relevant("Infosys wins $2 billion deal", "Infosys", "INFY.NS")
    assert not news.relevant("Asian equities edge higher", "Infosys", "INFY.NS")
    assert news.relevant("AAPL options activity jumps", "Apple", "AAPL")


def test_rss_parsing_and_dedupe():
    xml = """<rss><channel>
      <item><title>Infosys wins deal - Mint</title><source>Mint</source>
        <pubDate>Tue, 24 Nov 2026 10:00:00 GMT</pubDate><link>http://x</link></item>
      <item><title>Infosys wins deal - ET</title><source>ET</source>
        <pubDate>Tue, 24 Nov 2026 11:00:00 GMT</pubDate><link>http://y</link></item>
      <item><title>No date</title></item></channel></rss>"""
    items = news.parse_rss(xml)
    assert [i.title for i in items] == ["Infosys wins deal", "Infosys wins deal"] and items[0].source == "Mint"
    assert len(news.dedupe(items)) == 1


# --------------------------------------------------------------------------- facts and blind mode
def test_blind_fact_sheet_hides_identity(cfg):
    b = load_bundle("LARK.DEMO", AS_OF, cfg)
    assert b.point_in_time and b.info == {} and b.analyst_counts == {}
    items = [news.NewsItem("Larkspur Robotics wins order", datetime(2026, 11, 20, tzinfo=timezone.utc), "Mint", "",
                           "sample")]
    sheet = FactSheet(b, blind=True)
    sheet.profile({"market_cap": 3e11})
    sheet.technical(ind.snapshot(b.prices), {})
    sheet.news(items)
    text = sheet.render()
    assert "Larkspur" not in text and "LARK" not in text and "the Company wins order" in text
    assert "10 days ago" in text
    price = sheet.by_id()["T1"].value
    year_ago = b.prices["Close"].iloc[-252]
    assert price == pytest.approx(b.price / year_ago * 100)


def test_short_name():
    assert short_name("Infosys Limited") == "Infosys"
    assert short_name("Apple Inc.") == "Apple"
    assert short_name("Larkspur Robotics Ltd") == "Larkspur Robotics"


# --------------------------------------------------------------------------- documents and retrieval
def test_sec_sections_pick_the_real_section_not_the_toc():
    html = ("<html><body><ix:header>hidden xbrl</ix:header><p>Item 1A. Risk Factors .... 12</p>"
            "<p>Item 1B. Unresolved</p><p>Item 1A. Risk Factors</p>" + "<p>Competition could hurt margins.</p>" * 40 +
            "<p>Item 1B. Unresolved Staff Comments</p><p>Item 7. Management's Discussion and Analysis</p>" +
            "<p>Revenue grew 12% on services.</p>" * 30 + "<p>Item 8. Financial Statements</p></body></html>")
    text = html_to_text(html)
    assert "hidden xbrl" not in text
    sec = extract_sections(text, "10-K")
    assert "Competition could hurt margins." in sec["Risk Factors"] and sec["Risk Factors"].count("Competition") == 40
    assert "Revenue grew 12%" in sec["MD&A"]


def test_local_doc_dates_and_kinds(tmp_path):
    p1 = tmp_path / "earnings-call-transcript-2026-10-21.md"
    p2 = tmp_path / "annual-report-FY2025.pdf"
    p1.write_text("x")
    p2.write_text("x")
    assert _file_date(p1) == date(2026, 10, 21) and _kind(p1) == "call transcript"
    assert _file_date(p2) == date(2025, 6, 30) and _kind(p2) == "annual report"


def test_retrieval_respects_publication_date(cfg):
    idx = DocIndex(cfg, dense=False)
    old = Document("X.NS", "annual report", "AR 2024", date(2024, 6, 30), "f", "Margins expanded on pricing. " * 20)
    new = Document("X.NS", "call transcript", "Call 2026", date(2026, 10, 1), "g",
                   "Margins fell on component costs and weak demand. " * 20)
    idx.add([old, new])
    assert [c.title for c in idx.search("margins component costs", "X.NS", date(2025, 1, 1))] == ["AR 2024"]
    assert idx.search("margins component costs", "X.NS", date(2026, 12, 1))[0].title == "Call 2026"
    assert idx.search("margins", "OTHER", date(2026, 12, 1)) == []


def test_chunking_keeps_text():
    doc = Document("X", "document", "t", date(2026, 1, 1), "s", "\n\n".join(f"Paragraph {i}. " + "word " * 60
                                                                         for i in range(12)))
    chunks = chunk_document(doc)
    assert len(chunks) > 3 and all(len(c.text) <= 1300 for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)
    assert chunk_document(doc)[0].id == chunks[0].id  # stable ids: re-indexing is idempotent


def test_sample_series_is_stable():
    a = SampleProvider().prices("LARK.DEMO", date(2023, 1, 1), date(2023, 6, 1))
    assert len(a) > 100 and np.isfinite(a["Close"]).all()
    assert a["Close"].iloc[0] == pytest.approx(SampleProvider().prices("LARK.DEMO", date(2023, 1, 1),
                                                                       date(2024, 1, 1))["Close"].iloc[0])


def test_mixed_currency_and_implausible_multiples_are_dropped():
    # Infosys on Yahoo: EV in INR divided by EBITDA in USD gives ~1,000x
    info = {"trailingPE": 16.0, "enterpriseToEbitda": 1014.9, "priceToBook": 5.0, "marketCap": 4.9e12}
    v = fundamentals.valuation(1204, {"eps": 0.85, "fcf": 3.7e9}, info, "INR", "USD", point_in_time_only=False)
    assert v["pe"] == 16.0 and "ev_to_ebitda" not in v and "fcf_yield" not in v and "pe_computed" not in v
    same = fundamentals.valuation(100, {}, {"trailingPE": 2500.0, "enterpriseToEbitda": 18.0}, "USD", "USD", False)
    assert "pe_trailing" not in same and same["ev_to_ebitda"] == 18.0 and same["dropped"]


def test_word_list_reads_market_slang():
    assert news.tone("Top Nifty laggards of 2026: Infosys among them") < 0
    assert news.tone("Infosys advances, outperforms competitors") > 0


def test_codes_are_not_numbers():
    assert grounding.numbers("New H-1B rules and COVID-19 effects") == []
    v = grounding.verify_claim(Claim(text="H-1B wage rules hit RSI(14) of 71.2", fact_ids=["T7"]), FACTS, "X")
    assert v.ok


def test_blind_scrubs_dates_years_and_currencies(cfg):
    b = load_bundle("LARK.DEMO", AS_OF, cfg)
    sheet = FactSheet(b, blind=True)
    a = sheet.anon
    assert a("Top gainers and losers, September 9: Larkspur drops 4%") == "Top gainers and losers, [date]: the Company drops 4%"
    assert a("Laggards of 2026 and Q2 FY27 results on 2026-10-21, 21st Oct") == (
        "Laggards of [year] and the fiscal year results on [date], [date]")
    assert a("wins 2000 crore order") == "wins 2000 crore order"  # an amount, not a year
    flags = a.flags(["Point-in-time run as of 2026-09-09: ...", "Statements are in USD but the price is in INR."])
    assert flags == ["Statements are in [currency] but the price is in [currency]."]
    live = FactSheet(b, blind=False).anon
    assert live("September 9, 2026 Larkspur") == "September 9, 2026 Larkspur" and live.flags(["x 2026"]) == ["x 2026"]


def test_news_is_spread_over_the_window():
    base = datetime(2026, 9, 9, 12, tzinfo=timezone.utc)
    burst = [news.NewsItem(f"Infosys burst {i}", base, "s", "", "google") for i in range(30)]
    older = [news.NewsItem(f"Infosys day {d}", base - timedelta(days=d), "s", "", "google") for d in range(1, 20)]
    picked = news.spread(burst + older, 25)
    days = {i.published.date() for i in picked}
    assert len(picked) == 25 and len(days) == 20  # every day represented, the burst fills the rest
    assert picked == sorted(picked, key=lambda x: x.published, reverse=True)


def test_size_bucket_from_share_count_when_replaying(cfg):
    from stockdesk.research import prepare

    out = prepare("LARK.DEMO", AS_OF, True, cfg, fetch=False)
    size = next(f for f in out["facts"] if f["label"] == "Size")
    assert size["display"] in ("large cap", "mid cap", "small cap")
    assert all("2026" not in f for f in out["flags"])
