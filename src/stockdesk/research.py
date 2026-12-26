"""Step 1 of a run (no LLM): gather the data, compute every number, retrieve documents, build the fact sheet.

The heavy objects (price history) are saved under data/runs/<run_id>/ for charts and reports; the graph state
only carries plain dicts, so it can be checkpointed and resumed.
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import pandas as pd

from . import filings, fundamentals, indicators as ind, news, quant, risk
from .config import Settings
from .facts import FactSheet
from .market import BENCHMARK_NAMES, load_bundle
from .rag import DocIndex, retrieve_for_roles

log = logging.getLogger(__name__)


def relative_strength(prices: pd.DataFrame, bench: pd.Series | None) -> dict:
    if bench is None or bench.empty:
        return {}
    s = prices["Close"]
    b = bench.reindex(s.index).ffill()
    out = {}
    for label, n in (("1m", 21), ("3m", 63), ("12m", 252)):
        if len(s) > n and not pd.isna(b.iloc[-n - 1]):
            out[label] = float((s.iloc[-1] / s.iloc[-n - 1] - 1) - (b.iloc[-1] / b.iloc[-n - 1] - 1))
    return out


def prepare(ticker: str, as_of: date, blind: bool, cfg: Settings, store=None, index: DocIndex | None = None,
            run_dir: Path | None = None, fetch: bool = True, provider=None) -> dict:
    bundle = load_bundle(ticker, as_of, cfg, provider=provider)
    prices = bundle.prices
    tech = ind.snapshot(prices)
    rel = relative_strength(prices, bundle.benchmark)
    fund = fundamentals.compute(bundle.statements, as_of)
    val = fundamentals.valuation(bundle.price, fund, bundle.info, bundle.currency, bundle.financial_currency,
                                 bundle.point_in_time)
    from .market import get_provider

    items = news.collect(bundle.ticker, bundle.short_name, as_of, provider=provider or get_provider(bundle.ticker, cfg),
                         store=store, cfg=cfg, fetch=fetch)
    avg_tone = sum(i.tone for i in items) / len(items) if items else None
    m = risk.metrics(prices, bundle.benchmark, as_of, bundle.earnings_date)
    dq = risk.data_quality(prices, as_of, bundle.info, m, bundle.currency, bundle.financial_currency)
    dq += [f"Dropped Yahoo multiples that look like data errors: {', '.join(val['dropped'])}."] if val.get("dropped") else []
    limits = risk.assess(prices, m, cfg, cfg.paper_cash, dq)
    q = quant.score(tech, fund, val, avg_tone, bundle.analyst_counts)

    by_role: dict = {}
    n_docs = 0
    if index is not None:
        docs = filings.gather(bundle.ticker, as_of, cfg, fetch=fetch)
        n_docs = len(docs)
        if docs:
            index.add(docs)
            by_role = retrieve_for_roles(index, bundle.ticker, as_of)

    if not val.get("market_cap"):  # replays have no Yahoo market cap: estimate it from the reported share count
        shares = fundamentals.latest_shares(bundle.statements, as_of)
        if shares:
            val = {**val, "market_cap_est": shares * bundle.price}
    sheet = FactSheet(bundle, blind)
    sheet.profile(val)
    sheet.technical(tech, rel)
    sheet.fundamental(fund)
    sheet.valuation(val)
    sheet.news(items)
    sheet.sentiment(items, bundle.analyst_counts, bundle.info, tech)
    sheet.risk(m, limits)
    sheet.quant(q)
    doc_ids = sheet.documents(by_role)

    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        prices.to_pickle(run_dir / "prices.pkl")
        if bundle.benchmark is not None:
            bundle.benchmark.to_frame("Close").to_pickle(run_dir / "benchmark.pkl")

    meta = {
        "ticker": bundle.ticker, "name": bundle.name, "short_name": bundle.short_name, "as_of": as_of.isoformat(),
        "blind": blind, "currency": bundle.currency, "sector": bundle.sector, "industry": bundle.industry,
        "price": bundle.price, "price_date": tech["date"], "price_scale": sheet.price_scale,
        "benchmark": bundle.benchmark_symbol, "benchmark_name": BENCHMARK_NAMES.get(bundle.benchmark_symbol, ""),
        "provider": bundle.provider, "point_in_time": bundle.point_in_time, "headlines": len(items),
        "documents": n_docs, "vol_1y": m.get("vol_1y") or m.get("vol_3m"),
    }
    return {
        "meta": meta,
        "facts": [f.model_dump() for f in sheet.facts],
        "doc_ids": doc_ids,
        "quant": q,
        "limits": limits,
        "risk_metrics": m,
        "flags": sheet.anon.flags(bundle.flags + limits["flags"]),
        "fundamentals": {k: v for k, v in fund.items() if not isinstance(v, list)},
        "news": [{"id": i.id, "title": sheet.anon(i.title), "source": i.source, "date": sheet.when(i.published),
                  "tone": i.tone, "url": "" if blind else i.url} for i in items],
    }
