"""The daily briefing: one page per morning for the watchlist (STOCKDESK_WATCHLIST).

For each stock: price moves, the quant score and how it changed since the last briefing, technical events
(crossovers, RSI extremes, 52-week highs/lows, volume spikes), upcoming earnings, new headlines and the status
of the desk's open recommendation. Then the paper accounts. Everything is computed in code; one optional
model call (light model) writes a five-bullet summary on top. Schedule it with Windows Task Scheduler, cron or
the GitHub Actions example in the README.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

from pydantic import BaseModel, Field

from . import fundamentals, indicators as ind, news, paper, quant
from .grounding import supported_by_text
from .config import DISCLAIMER, Settings, settings as default_settings
from .llm import LLM, LLMError
from .market import get_provider, load_bundle
from .schemas import RATING_DIR
from .store import Store

log = logging.getLogger(__name__)


class BriefingOut(BaseModel):
    headline: str = Field(description="The single most important development today, stated directly as a fact "
                                      "about a named stock (not 'the briefing covers ...')")
    bullets: list[str] = Field(description="Up to 5 short bullets, each one concrete fact from the briefing text "
                                           "about a named stock: a price move, a score change, an event, a desk "
                                           "call or a headline. Copy numbers exactly. No advice, no predictions")


def _events(t: dict, prev_score: float | None, score: float) -> list[str]:
    ev = []
    if t.get("cross_days") is not None and t["cross_days"] <= 5:
        ev.append(f"{t['cross_kind']} {t['cross_days']} days ago")
    if t.get("rsi14") is not None and t["rsi14"] >= 70:
        ev.append(f"RSI {t['rsi14']:.0f} (overbought)")
    if t.get("rsi14") is not None and t["rsi14"] <= 30:
        ev.append(f"RSI {t['rsi14']:.0f} (oversold)")
    if t["from_52w_high"] >= -0.005:
        ev.append("at a 52-week high")
    if t["from_52w_low"] <= 0.005:
        ev.append("at a 52-week low")
    if t.get("volume_z20") is not None and t["volume_z20"] >= 2:
        ev.append(f"volume spike (z {t['volume_z20']:.1f})")
    if prev_score is not None and abs(score - prev_score) >= 10:
        ev.append(f"quant score moved {score - prev_score:+.0f} points")
    return ev


def build(store: Store, cfg: Settings | None = None, tickers: list[str] | None = None, llm: LLM | None = None,
          day: date | None = None) -> dict:
    cfg = cfg or default_settings
    day = day or date.today()
    tickers = tickers or cfg.watchlist_tickers
    prev = store.previous_briefing(day.isoformat())
    rows, scores = [], []
    for tk in tickers:
        try:
            b = load_bundle(tk, day, cfg)
        except Exception as e:
            rows.append({"ticker": tk, "error": str(e)})
            continue
        t = ind.snapshot(b.prices)
        fund = fundamentals.compute(b.statements, day)
        val = fundamentals.valuation(b.price, fund, b.info, b.currency, b.financial_currency, b.point_in_time)
        items = news.collect(b.ticker, b.short_name, day, store=store, cfg=cfg, provider=get_provider(b.ticker, cfg))
        q = quant.score(t, fund, val, sum(i.tone for i in items) / len(items) if items else None, b.analyst_counts)
        p = prev.get(b.ticker, {})
        fresh = [i for i in items if i.published.date() >= day - timedelta(days=2)][:4]
        recs = [r for r in store.recommendations(b.ticker) if r["source"] == "desk"]
        open_rec = None
        if recs:
            r = recs[-1]
            move = b.price / r["price"] - 1
            status = "open"
            if r.get("stop_price") and b.prices["Low"].loc[r["as_of"]:].min() <= r["stop_price"]:
                status = "stop hit"
            elif r.get("target_price") and b.prices["High"].loc[r["as_of"]:].max() >= r["target_price"]:
                status = "target reached"
            open_rec = {"as_of": r["as_of"], "rating": r["rating"], "move": move, "status": status,
                        "right_way": (move > 0) == (RATING_DIR.get(r["rating"], 0) > 0)}
        rows.append({"ticker": b.ticker, "name": b.name, "price": b.price, "currency": b.currency,
                     "ret_1d": float(b.prices["Close"].iloc[-1] / b.prices["Close"].iloc[-2] - 1),
                     "ret_1w": t["ret_1w"], "rsi": t["rsi14"], "score": q["score"], "rating": q["rating"],
                     "prev_score": p.get("quant_score"), "events": _events(t, p.get("quant_score"), q["score"]),
                     "earnings_in": (b.earnings_date - day).days if b.earnings_date and b.earnings_date >= day else None,
                     "headlines": [(i.title, i.source, i.tone) for i in fresh], "open_rec": open_rec})
        scores.append((b.ticker, q["score"], b.price))
    store.save_briefing_scores(day.isoformat(), scores)
    accounts = []
    for ccy in paper.currencies(store):
        try:
            accounts.append(paper.equity(store, ccy, cfg))
        except Exception as e:
            log.warning("Paper account %s unavailable: %s", ccy, e)
    md = render(day, rows, accounts)
    summary = None
    if llm is not None:
        try:
            summary = llm.structured(
                system="You summarise a stock-watchlist briefing for a busy reader. Use only facts in the text "
                       "and copy every number exactly as written. Prefer concrete moves and events over vague "
                       "commentary. Do not give investment advice or predictions.",
                prompt=md, schema=BriefingOut, effort="low", max_tokens=1500)
        except LLMError as e:
            log.warning("Briefing summary skipped: %s", e)
    if summary:
        # the summary cites no fact IDs, so any line with a number the briefing doesn't contain is dropped
        bullets = [b for b in summary.bullets[:5] if supported_by_text(b, md)]
        dropped = len(summary.bullets[:5]) - len(bullets)
        headline = summary.headline if supported_by_text(summary.headline, md) else ""
        if headline or bullets:
            top = (f"**{headline}**\n\n" if headline else "") + "\n".join(f"- {b}" for b in bullets)
            if dropped:
                top += f"\n\n*{dropped} summary line(s) dropped: their numbers were not in the briefing.*"
            md = md.replace("\n\n", "\n\n## Summary\n\n" + top + "\n\n", 1)
    return {"day": day.isoformat(), "rows": rows, "accounts": accounts, "markdown": md}


def render(day: date, rows: list[dict], accounts: list[dict]) -> str:
    out = [f"# Daily briefing — {day:%A %d %B %Y}", ""]
    out += ["| stock | price | 1d | 1w | RSI | quant | change | events |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            out.append(f"| {r['ticker']} | — | | | | | | data unavailable: {r['error'][:60]} |")
            continue
        if r["prev_score"] is None:
            change = "new"
        else:
            d = round(r["score"] - r["prev_score"])
            change = f"{d:+d}" if d else "0"
        ev = list(r["events"])
        if r["earnings_in"] is not None and r["earnings_in"] <= 14:
            ev.append(f"earnings in {r['earnings_in']} days")
        out.append(f"| {r['ticker']} | {r['price']:,.2f} {r['currency']} | {r['ret_1d']:+.1%} | {r['ret_1w']:+.1%} | "
                   f"{r['rsi']:.0f} | {r['score']:+.0f} ({r['rating']}) | {change} | {', '.join(ev) or '—'} |")
    for r in rows:
        if "error" in r:
            continue
        lines = []
        if r["open_rec"]:
            o = r["open_rec"]
            lines.append(f"- Desk call {o['rating']} on {o['as_of']}: {o['move']:+.1%} since ({o['status']}).")
        lines += [f"- {t} — *{s}* (tone {tone:+.2f})" for t, s, tone in r["headlines"]]
        if lines:
            out += ["", f"### {r['name']} ({r['ticker']})", "", *lines]
    if accounts:
        out += ["", "## Paper accounts", "", "| account | equity | return | positions |", "|---|---|---|---|"]
        for a in accounts:
            out.append(f"| {a['currency']} | {a['equity']:,.0f} | {a['return']:+.2%} | "
                       f"{', '.join(p['ticker'] for p in a['positions']) or 'cash only'} |")
    out += ["", f"> {DISCLAIMER}"]
    return "\n".join(out)


def write(result: dict, cfg: Settings | None = None) -> dict:
    from markdown_it import MarkdownIt

    from .report import CSS

    cfg = cfg or default_settings
    cfg.briefings_dir.mkdir(parents=True, exist_ok=True)
    md_path = cfg.briefings_dir / f"{result['day']}.md"
    html_path = cfg.briefings_dir / f"{result['day']}.html"
    md_path.write_text(result["markdown"], encoding="utf-8")
    body = MarkdownIt("commonmark").enable("table").render(result["markdown"])
    html_path.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Briefing {result['day']}</title>"
                         f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    return {"md": md_path, "html": html_path}
