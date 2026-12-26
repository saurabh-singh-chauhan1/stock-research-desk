"""Research reports: Markdown (readable anywhere) and a self-contained HTML page with interactive charts."""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd

from . import charts
from .config import DISCLAIMER, Settings
from .schemas import RATING_DIR, VerifiedClaim

MARK = {"grounded": "✓", "unsupported": "✗ no evidence", "bad_number": "✗ number not in evidence"}


def _claims(claims: list[dict], show_rejected: bool = True) -> str:
    rows = []
    for c in claims:
        v = VerifiedClaim(**c) if isinstance(c, dict) else c
        if v.ok:
            rows.append(f"- {v.text} `{', '.join(v.fact_ids)}`")
        elif show_rejected:
            rows.append(f"- ~~{v.text}~~ — *{MARK[v.status]}* ({'; '.join(v.problems)})")
    return "\n".join(rows) or "- (none)"


def _money(v: float | None, ccy: str) -> str:
    if v is None:
        return "—"
    sym = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£"}.get(ccy, f"{ccy} ")
    return f"{sym}{v:,.2f}"


def markdown(state: dict) -> str:
    rec, meta, q = state["recommendation"], state["meta"], state["quant"]
    risk = state.get("risk", {})
    ccy = rec["currency"]
    blind_note = (" — **blind replay**: the agents did not see the company's name, dates or price level"
                  if meta["blind"] else "")
    out = [f"# {rec['name']} ({rec['ticker']}) — {rec['rating']}",
           f"*Research date {rec['as_of']} · price {_money(rec['price'], ccy)} on {meta['price_date']} · "
           f"run `{rec['run_id']}`{blind_note}*",
           f"> **Disclaimer.** {DISCLAIMER}",
           "## Recommendation",
           "\n".join(["| | |", "|---|---|",
                      f"| Rating | **{rec['rating']}**" + (f" (PM asked for {rec['pm_rating']})"
                                                           if rec['pm_rating'] != rec['rating'] else "") + " |",
                      f"| Conviction | {rec['conviction']} / 5 |",
                      f"| Horizon | {rec['horizon_days']} trading days |",
                      f"| Position size | {rec['position_pct']:.2f}% of the portfolio (risk limit "
                      f"{risk.get('max_position_pct', '—')}%) |",
                      f"| Stop | {_money(rec['stop_price'], ccy)} |",
                      f"| Target | {_money(rec['target_price'], ccy)} |",
                      f"| Quant model | {rec['quant_score']:+.1f} → {rec['quant_rating']} |"]),
           "### In plain words", rec["plain_summary"],
           "### Thesis", rec["thesis"],
           "### Decisive reasons", _claims(rec["reasons"]),
           "### Risk disclosures", _claims(rec["risk_disclosures"]),
           "### What would change our mind", "\n".join(f"- {x}" for x in rec["change_my_mind"]) or "- —"]
    if rec["enforcement"]:
        out += ["### Checks applied by code", "\n".join(f"- {x}" for x in rec["enforcement"])]

    out.append("## Analysts")
    for role, a in state.get("analysts", {}).items():
        out += [f"### {role.title()} — {a['stance']} (score {a['score']:+d}/5, confidence {a['confidence']})",
                a["summary"], "**Findings**", _claims(a["points"]), "**Risks**", _claims(a["risks"])]
        ex = a.get("extras", {})
        if ex.get("catalysts"):
            out += ["**Catalysts**", "\n".join(f"- {c['event']} ({c['impact']}) `{', '.join(c['fact_ids'])}`"
                                               for c in ex["catalysts"])]
        if ex.get("custom_indicators"):
            out += ["**Custom indicators (sandbox)**", "\n".join(
                f"- {c['name']}: `{c['expression']}` = {c['value']:.4g}" if c["value"] is not None
                else f"- {c['name']}: `{c['expression']}` — {c['status']}" for c in ex["custom_indicators"])]
        if ex.get("agreement", {}).get("n", 0) >= 3:
            g = ex["agreement"]
            out.append(f"*Headline scores vs the word list: same direction {g['direction_agreement']:.0%}, "
                       f"correlation {g['correlation']} over {g['n']} headlines.*")

    turns = sorted(state.get("turns", []), key=lambda t: (t["round"], t["side"]))
    if turns:
        out.append("## Bull vs Bear")
        if state.get("debate_stop"):
            out.append(f"*Debate {state['debate_stop']}.*")
        for t in turns:
            out += [f"### Round {t['round']} — {t['side'].title()} (confidence {t['confidence']})", f"*{t['closing']}*",
                    _claims(t["arguments"])]
            if t["rebuttals"]:
                out += ["**Rebuttals**", "\n".join(
                    f"- answering **{r['id'].removeprefix('re:')}**: {r['text']}"
                    + ("" if r["status"] == "grounded" else f" — *{MARK[r['status']]}*") for r in t["rebuttals"])]
            if t["concessions"]:
                out.append(f"Conceded: {', '.join(t['concessions'])}")
        from .agents.debate import scorecard

        sc = scorecard(turns)
        rows = ["| | grounded arguments | rebuttals | left unanswered | conceded by opponent |", "|---|---|---|---|---|"]
        for side, s in sc.items():
            rows.append(f"| {side} | {s['grounded']} / {s['arguments']} | {s['rebuttals']} | "
                        f"{', '.join(s['unanswered']) or '—'} | {', '.join(s['conceded_by_opponent']) or '—'} |")
        out += ["### Scorecard (computed by code)", "\n".join(rows)]

    if risk:
        m = risk.get("metrics", {})
        rows = ["| metric | value |", "|---|---|"]
        for k, label, fmt in (("vol_1y", "Volatility (1y, annualised)", "{:.1f}%"), ("beta", "Beta vs index", "{:.2f}"),
                              ("max_drawdown_1y", "Max drawdown (1y)", "{:.1%}"),
                              ("var95_1d", "1-day VaR (95%)", "{:.2%}"), ("cvar95_1d", "1-day CVaR (95%)", "{:.2%}"),
                              ("bad_quarter_return", "Bad quarter (5th pct.)", "{:+.1%}"),
                              ("days_to_earnings", "Trading days to earnings", "{}")):
            if m.get(k) is not None:
                rows.append(f"| {label} | {fmt.format(m[k])} |")
        out += ["## Risk", risk.get("summary", ""), "\n".join(rows),
                f"**Limit (code-enforced):** max {risk.get('max_position_pct')}% · stop "
                f"{_money(risk.get('stop_price'), ccy)} · veto: {'YES — ' + ' '.join(risk['veto_reasons']) if risk.get('veto') else 'no'}",
                "\n".join(f"- {n}" for n in risk.get("sizing_notes", [])),
                "**Disclosures**", _claims(risk.get("disclosures", [])),
                f"**Bad-quarter scenario.** {risk.get('scenario', '')}",
                "**Monitor**", "\n".join(f"- {x}" for x in risk.get("monitor", [])) or "- —"]
        if risk.get("flags"):
            out += ["**Flags**", "\n".join(f"- {f}" for f in risk["flags"])]

    out += ["## Evidence", "Every fact the agents could cite. Numbers are computed in code from the data sources.",
            "\n".join(["| agent | grounded claims |", "|---|---|"] +
                      [f"| {k} | {a} / {b} |" for k, (a, b) in rec["grounding"].items()])]
    facts = state.get("facts", []) + state.get("custom_facts", [])
    cited = {i for c in _all_claims(state) for i in c.get("fact_ids", [])}
    for f in facts:
        if f["id"] in cited or f["category"] not in ("doc", "news"):
            body = f"**[{f['id']}]** {f['label']}" + (f": {f['display']}" if f["display"] else "")
            meta_s = ", ".join(x for x in (f.get("source"), f.get("date")) if x)
            body += f" *({meta_s})*" if meta_s else ""
            if f["category"] == "doc" and f["text"]:
                body += f"\n  > {f['text'][:500].replace(chr(10), ' ')}…"
            out.append(f"- {body}")
    out += ["", f"*Data: {meta['provider']}; {meta['headlines']} headlines; {meta['documents']} documents. "
                f"Benchmark: {meta['benchmark_name'] or meta['benchmark']}.*", f"> {DISCLAIMER}"]
    return "\n\n".join(x for x in out if x is not None)


def _all_claims(state: dict) -> list[dict]:
    rec = state["recommendation"]
    out = list(rec["reasons"]) + list(rec["risk_disclosures"])
    for a in state.get("analysts", {}).values():
        out += a["points"] + a["risks"]
    for t in state.get("turns", []):
        out += t["arguments"] + t["rebuttals"]
    out += state.get("risk", {}).get("disclosures", [])
    return [c if isinstance(c, dict) else c.model_dump() for c in out]


CSS = """
body{font-family:Inter,'Segoe UI',system-ui,sans-serif;max-width:980px;margin:32px auto;padding:0 20px;color:#1f2937;
line-height:1.55}h1{font-size:28px;margin-bottom:4px}h2{margin-top:36px;border-bottom:1px solid #e5e7eb;padding-bottom:6px}
table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #e5e7eb;padding:6px 10px;text-align:left}
blockquote{margin:12px 0;padding:10px 14px;background:#fff7ed;border-left:4px solid #d97706;color:#7c2d12}
code{background:#f3f4f6;padding:1px 5px;border-radius:4px;font-size:12px}del{color:#9ca3af}
.badge{display:inline-block;padding:6px 14px;border-radius:999px;font-weight:600;color:white}
"""


def html_page(state: dict, md: str) -> str:
    from markdown_it import MarkdownIt

    rec, meta = state["recommendation"], state["meta"]
    body = MarkdownIt("commonmark").enable("table").enable("strikethrough").render(md)
    figs = []
    run_dir = Path(state.get("_run_dir", ""))
    prices = run_dir / "prices.pkl"
    if prices.exists():
        df = pd.read_pickle(prices)
        bench = pd.read_pickle(run_dir / "benchmark.pkl")["Close"] if (run_dir / "benchmark.pkl").exists() else None
        figs.append(charts.price_chart(df, f"{rec['ticker']} price, averages and RSI", rec["stop_price"],
                                       rec["target_price"]))
        figs.append(charts.drawdown_chart(df.tail(756), bench))
    figs.append(charts.components_chart(state["quant"]["components"]))
    if state.get("turns"):
        figs.append(charts.debate_chart(state["turns"]))
    chart_html = "".join(f.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False)
                         for i, f in enumerate(figs))
    color = {2: "#047857", 1: "#059669", 0: "#6b7280", -1: "#dc2626", -2: "#991b1b"}[RATING_DIR[rec["rating"]]]
    badge = f'<p><span class="badge" style="background:{color}">{html.escape(rec["rating"])}</span></p>'
    # charts go after the recommendation section
    marker = "<h2>Analysts</h2>"
    body = body.replace(marker, f"<h2>Charts</h2>{chart_html}{marker}", 1) if marker in body else body + chart_html
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(rec['ticker'])} — "
            f"{html.escape(rec['rating'])} ({meta['as_of']})</title><style>{CSS}</style></head><body>{badge}{body}"
            "</body></html>")


def write_reports(state: dict, cfg: Settings) -> dict[str, Path]:
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    run_id = state["run_id"]
    state = {**state, "_run_dir": str(cfg.runs_dir / run_id)}
    md = markdown(state)
    paths = {"md": cfg.reports_dir / f"{run_id}.md", "html": cfg.reports_dir / f"{run_id}.html"}
    paths["md"].write_text(md, encoding="utf-8")
    paths["html"].write_text(html_page(state, md), encoding="utf-8")
    return paths
