"""Command line: `desk --help`."""

from __future__ import annotations

import json
import logging
import shutil
import webbrowser
from datetime import date
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .config import DISCLAIMER, settings

app = typer.Typer(help="Multi-agent stock research desk (education and research only, not financial advice).",
                  no_args_is_help=True, pretty_exceptions_enable=False)
paper_app = typer.Typer(help="Paper trading (pretend money).", no_args_is_help=True)
app.add_typer(paper_app, name="paper")
console = Console()


def _date(s: str | None) -> date | None:
    return date.fromisoformat(s) if s else None


def _desk(offline: bool = False):
    from .service import Desk

    return Desk(settings, fetch=not offline)


def _progress(node: str, update: dict) -> None:
    from .service import NODE_LABELS

    label = NODE_LABELS.get(node, node)
    if node in ("news", "fundamentals", "technical", "sentiment"):
        a = update.get("analysts", {}).get(node, {})
        ok = sum(c["status"] == "grounded" for c in a.get("points", []) + a.get("risks", []))
        n = len(a.get("points", []) + a.get("risks", []))
        console.print(f"  [cyan]{label}[/]: {a.get('stance')} ({a.get('score', 0):+d}/5), {ok}/{n} claims grounded")
    elif node in ("bull", "bear"):
        t = update["turns"][0]
        ok = sum(c["status"] == "grounded" for c in t["arguments"])
        console.print(f"  [{'green' if node == 'bull' else 'red'}]{label} round {t['round']}[/]: confidence "
                      f"{t['confidence']}, {ok}/{len(t['arguments'])} arguments grounded, "
                      f"{len(t['rebuttals'])} rebuttals")
    elif node == "debate_check" and update.get("debate_stop"):
        console.print(f"  Debate {update['debate_stop']}")
    elif node == "collect":
        m = update.get("meta", {})
        console.print(f"  {label}: {len(update.get('facts', []))} facts, {m.get('headlines', 0)} headlines, "
                      f"{m.get('documents', 0)} documents; quant score {update.get('quant', {}).get('score', 0):+.1f}")
    elif node in ("risk_manager", "portfolio_manager", "finalize"):
        console.print(f"  {label}")


def _print_rec(state: dict) -> None:
    rec = state["recommendation"]
    t = Table(show_header=False, box=None)
    t.add_row("Rating", f"[bold]{rec['rating']}[/]" + (f" (PM asked {rec['pm_rating']})"
                                                       if rec["pm_rating"] != rec["rating"] else ""))
    t.add_row("Conviction", f"{rec['conviction']}/5, horizon {rec['horizon_days']} trading days")
    t.add_row("Price", f"{rec['price']:,.2f} {rec['currency']}")
    t.add_row("Position", f"{rec['position_pct']:.2f}% of portfolio")
    fmt = lambda v: f"{v:,.2f}" if v else "—"  # noqa: E731
    t.add_row("Stop / target", f"{fmt(rec['stop_price'])} / {fmt(rec['target_price'])}")
    t.add_row("Quant model", f"{rec['quant_score']:+.1f} ({rec['quant_rating']})")
    t.add_row("Grounded claims", ", ".join(f"{k} {a}/{b}" for k, (a, b) in rec["grounding"].items()))
    console.print(t)
    console.print(f"\n{rec['plain_summary']}\n")
    for n in rec["enforcement"]:
        console.print(f"  [yellow]•[/] {n}")
    console.print(f"\n[dim]{DISCLAIMER}[/]")


@app.command()
def research(ticker: str, as_of: str = typer.Option(None, help="Research date YYYY-MM-DD (default today)"),
             blind: bool = typer.Option(False, help="Hide the company's identity from the agents"),
             rounds: int = typer.Option(None, help="Bull/bear debate rounds (0 skips the debate)"),
             offline: bool = typer.Option(False, help="Don't fetch news or filings (archive and local files only)"),
             open_report: bool = typer.Option(False, "--open", help="Open the HTML report when done")):
    """Run the full desk on one stock (e.g. INFY.NS, RELIANCE.NS, AAPL, or LARK.DEMO offline)."""
    from .service import calls_needed

    r = settings.debate_rounds if rounds is None else rounds
    console.print(f"[bold]Researching {ticker.upper()}[/] ({calls_needed(r)} model calls; cached answers are free)")
    state = _desk(offline).research(ticker, _date(as_of), blind=blind, rounds=rounds, on_step=_progress)
    _print_rec(state)
    paths = state.get("report_paths", {})
    console.print(f"Report: {paths.get('html')}\nRun id: {state['run_id']}")
    if open_report and paths.get("html"):
        webbrowser.open(Path(paths["html"]).resolve().as_uri())


@app.command()
def resume(run_id: str):
    """Continue a run that stopped (quota, network); finished steps are not repeated."""
    state = _desk().resume(run_id, on_step=_progress)
    if state.get("recommendation"):
        _print_rec(state)
        console.print(f"Report: {state.get('report_paths', {}).get('html')}")


@app.command()
def runs(limit: int = 20):
    """List recent runs."""
    from .store import Store

    t = Table("run id", "ticker", "as of", "mode", "status", "rating", "quant")
    for r in Store(settings).list_runs(limit):
        t.add_row(r["id"], r["ticker"], r["as_of"], r["mode"] + (" blind" if r["blind"] else ""), r["status"],
                  r["rating"] or "", f"{r['quant_score']:+.1f}" if r["quant_score"] is not None else "")
    console.print(t)


@app.command()
def quote(ticker: str, as_of: str = typer.Option(None)):
    """The quant model and key numbers for a stock, with no model calls."""
    from . import fundamentals, indicators as ind, quant
    from .market import load_bundle

    d = _date(as_of) or date.today()
    b = load_bundle(ticker, d, settings)
    t = ind.snapshot(b.prices)
    f = fundamentals.compute(b.statements, d)
    v = fundamentals.valuation(b.price, f, b.info, b.currency, b.financial_currency, b.point_in_time)
    q = quant.score(t, f, v, None, b.analyst_counts)
    console.print(f"[bold]{b.name}[/] ({b.ticker}) {b.price:,.2f} {b.currency} on {t['date']}")
    console.print(f"Quant {q['score']:+.1f} → {q['rating']}  " + ", ".join(
        f"{k} {x:+.2f}" for k, x in q["components"].items() if x is not None))
    console.print(f"RSI {t['rsi14']:.1f} · 3m {t['ret_3m']:+.1%} · 12m {(t['ret_12m'] or 0):+.1%} · "
                  f"vol {t['vol_63d']:.0f}% · P/E {v.get('pe') or 0:.1f}")


@app.command()
def indicator(ticker: str, expression: str, as_of: str = typer.Option(None)):
    """Evaluate a custom indicator in the sandbox, e.g. desk indicator AAPL "close / sma(close, 100) - 1"."""
    from datetime import timedelta

    from . import sandbox
    from .market import price_history

    d = _date(as_of) or date.today()
    df = price_history(ticker, d - timedelta(days=900), d, settings)
    s = sandbox.evaluate(expression, df).dropna()
    console.print(s.tail(10).to_string())


@app.command()
def backtest(ticker: str, strategy: str = typer.Option("quant", help="quant | sma_cross | rsi | momentum | buy_hold | all"),
             years: int = typer.Option(None, help="Years of history (default 8)"),
             walk_forward: bool = typer.Option(True, help="Choose parameters on past windows only"),
             as_json: bool = typer.Option(False, "--json")):
    """Backtest the desk's signals with costs, walk-forward selection and a bootstrap significance test."""
    from datetime import timedelta

    from . import backtest as bt
    from .market import benchmark_for, price_history

    yrs = years or 8
    start = date.today() - timedelta(days=int(365.25 * yrs))
    df = price_history(ticker, start, cfg=settings)
    try:
        idx = price_history(benchmark_for(ticker), start, cfg=settings)["Close"]
    except Exception:
        idx = None
    names = list(bt.STRATEGIES) if strategy == "all" else [strategy]
    out = []
    t = Table("strategy", "CAGR", "Sharpe", "max DD", "exposure", "trades", "vs buy&hold /yr", "p-value", "configs")
    for name in names:
        r = bt.run(df, name, cost_bps=settings.cost_bps, slippage_bps=settings.slippage_bps,
                   walk_forward=walk_forward, ticker=ticker.upper(), index_close=idx)
        out.append(r.summary())
        m, s = r.metrics, r.significance
        t.add_row(name, f"{m['cagr']:+.1%}", f"{m['sharpe']:.2f}", f"{m['max_drawdown']:.1%}",
                  f"{m.get('exposure', 1):.0%}", str(m.get("trades", "")),
                  f"{s.get('annual_excess', 0):+.1%}", f"{s.get('p_value', float('nan')):.3f}", str(r.configs_tried))
    if as_json:
        console.print_json(json.dumps(out, default=str))
        return
    bh = out[0]["buy_hold"]
    console.print(f"[bold]{ticker.upper()}[/] {out[0]['metrics']['start']} → {out[0]['metrics']['end']} "
                  f"(out-of-sample); buy & hold CAGR {bh['cagr']:+.1%}, Sharpe {bh['sharpe']:.2f}, "
                  f"max DD {bh['max_drawdown']:.1%}")
    console.print(t)
    for o in out:
        console.print(f"  {o['strategy']}: {o['verdict']}")
    console.print(f"[dim]Costs {settings.cost_bps} bps + slippage {settings.slippage_bps} bps per trade; "
                  "signals traded one day after they appear. Past performance does not predict future results.[/]")


@app.command()
def replay(ticker: str, dates: str = typer.Option(None, help="Comma-separated YYYY-MM-DD dates"),
           count: int = typer.Option(3, help="How many past dates (when --dates is not given)"),
           every: int = typer.Option(63, help="Trading days between dates"),
           rounds: int = typer.Option(1, help="Debate rounds per replay (fewer = fewer model calls)"),
           blind: bool = typer.Option(True, help="Hide the company's identity from the agents"),
           quant_only: bool = typer.Option(False, help="Only the quant model (no model calls): a free baseline")):
    """Re-run the desk as of past dates (point-in-time data, blind by default), then grade with `desk scorecard`."""
    from .scorecard import past_dates, quant_history
    from .service import calls_needed
    from .store import Store

    ds = [date.fromisoformat(x.strip()) for x in dates.split(",")] if dates else past_dates(ticker, count, every, settings)
    if quant_only:
        recs = quant_history(ticker, ds, Store(settings), settings)
        for r in recs:
            console.print(f"  {r['as_of']}: quant {r['quant_score']:+.1f} → {r['rating']} at {r['price']:,.2f}")
        return
    console.print(f"Replaying {ticker.upper()} on {len(ds)} dates, about {calls_needed(rounds) * len(ds)} model calls.")
    desk = _desk()
    quant_history(ticker, ds, desk.store, settings)  # the baseline on the same dates, for comparison
    for d in ds:
        console.print(f"[bold]{d}[/]")
        state = desk.research(ticker, d, blind=blind, rounds=rounds, mode="replay", on_step=_progress)
        rec = state["recommendation"]
        console.print(f"  → {rec['rating']} (quant {rec['quant_rating']}), conviction {rec['conviction']}")


@app.command()
def scorecard(ticker: str = typer.Option(None), as_json: bool = typer.Option(False, "--json")):
    """Grade past recommendations against what the stock then did vs the index."""
    from .scorecard import evaluate
    from .store import Store

    res = evaluate(Store(settings), settings, ticker)
    if as_json:
        console.print_json(json.dumps(res, default=str))
        return
    t = Table("ticker", "as of", "source", "rating", "days", "return", "index", "excess", "exit")
    for r in res["rows"]:
        t.add_row(r["ticker"], r["as_of"], r["source"], r["rating"], str(r.get("days", "")),
                  f"{r['return']:+.1%}" if r.get("return") is not None else "—",
                  f"{r['bench_return']:+.1%}" if r.get("bench_return") is not None else "—",
                  f"{r['excess']:+.1%}" if r.get("excess") is not None else "—",
                  r.get("exit", r["status"]) + ("" if r["status"] == "done" else " (pending)"))
    console.print(t)
    for src, s in res["by_source"].items():
        m, qb = s["model"], s["quant_same_dates"]
        fmt = lambda v, p=True: "—" if v is None else (f"{v:+.1%}" if p else f"{v:.2f}")  # noqa: E731
        line = (f"[bold]{src}[/]: {m['graded']}/{m['calls']} graded · hit rate {fmt(m['hit_rate'], False)} · "
                f"long-short {fmt(m['long_short'])} · IC {fmt(m['ic'], False)}")
        if src != "quant":
            line += (f"   | quant model on the same dates: hit rate {fmt(qb['hit_rate'], False)}, "
                     f"long-short {fmt(qb['long_short'])}")
        console.print(line)
    if res.get("superseded"):
        console.print(f"[dim]{res['superseded']} earlier run(s) of the same ticker, date and source were replaced "
                      "by the latest one, so a re-run is never counted twice.[/]")
    console.print("[dim]Small samples prove little: dozens of graded calls are needed before a hit rate means much.[/]")


@app.command()
def brief(tickers: str = typer.Option(None, help="Comma-separated (default STOCKDESK_WATCHLIST)"),
          ai: bool = typer.Option(True, help="Add a five-bullet AI summary (one light-model call)")):
    """Write today's briefing for the watchlist to data/briefings/."""
    from . import briefing
    from .llm import make_llm
    from .store import Store

    llm = None
    if ai:
        try:
            llm = make_llm(settings, max_calls=1)
        except Exception as e:
            console.print(f"[yellow]No AI summary: {e}[/]")
    res = briefing.build(Store(settings), settings, [x.strip().upper() for x in tickers.split(",")] if tickers else None,
                         llm=llm)
    paths = briefing.write(res, settings)
    console.print(res["markdown"])
    console.print(f"\nSaved {paths['md']} and {paths['html']}")


@app.command()
def ingest(ticker: str, files: list[Path]):
    """Add your own documents (annual reports, call transcripts, SEBI filings) for a ticker.
    Put a date in the file name (2025-07-18 or FY2025) so replays only see what was published by then."""
    dest = settings.docs_dir / ticker.upper()
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, dest / f.name)
        console.print(f"  added {f.name}")
    from .filings import local_documents
    from .rag import DocIndex

    docs = local_documents(ticker, [settings.docs_dir])
    n = DocIndex(settings).add(docs)
    console.print(f"Indexed {len(docs)} documents for {ticker.upper()} ({n} new chunks embedded).")


@app.command()
def usage():
    """Model calls made today (Gemini free-tier quotas reset at midnight Pacific time)."""
    from .llm import UsageTracker

    console.print_json(json.dumps(UsageTracker(settings.usage_path).get_today()))


@paper_app.command("apply")
def paper_apply(run_id: str):
    """Trade a live recommendation in the paper account."""
    from . import paper
    from .store import Store

    store = Store(settings)
    rec = store.get_recommendation(run_id)
    if not rec:
        raise typer.BadParameter(f"No recommendation for run {run_id}")
    try:
        res = paper.apply(store, rec, settings)
    except paper.PaperError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1)
    if res["action"] == "none":
        console.print(f"No trade: {res['reason']}.")
    else:
        console.print(f"{res['side']} {res['qty']:.0f} {res['ticker']} @ {res['price']:,.2f} "
                      f"(costs {res['cost']:,.2f}, {rec.get('currency') or 'USD'} paper account)")


@paper_app.command("show")
def paper_show():
    """Positions, cash and returns per currency account."""
    from . import paper
    from .store import Store

    store = Store(settings)
    if not paper.currencies(store):
        console.print("No paper trades yet: `desk paper apply <run_id>` after a research run.")
    for ccy in paper.currencies(store):
        a = paper.equity(store, ccy, settings)
        console.print(f"[bold]{ccy}[/] equity {a['equity']:,.0f} ({a['return']:+.2%}), cash {a['cash']:,.0f}")
        for p in a["positions"]:
            console.print(f"  {p['ticker']}: {p['qty']:.0f} @ {p['price']:,.2f} = {p['value']:,.0f} "
                          f"(P&L {p['pnl']:+,.0f}, {p['pnl_pct']:+.1%}), stop {p['stop'] or '—'}")


@paper_app.command("update")
def paper_update():
    """Close positions whose stop was hit."""
    from . import paper
    from .store import Store

    acts = paper.update(Store(settings), settings)
    console.print(acts or "No stops hit.")


def main():
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    app()


if __name__ == "__main__":
    main()
