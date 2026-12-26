"""Streamlit front end: `uv run streamlit run app/streamlit_app.py`.

cd "d:\GenAI Projects\stock-research-desk"
uv run streamlit run app/streamlit_app.py
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

from stockdesk import backtest as bt, briefing, charts, paper
from stockdesk.config import DISCLAIMER, settings
from stockdesk.market import benchmark_for, price_history
from stockdesk.schemas import VerifiedClaim
from stockdesk.service import NODE_LABELS, Desk, calls_needed
from stockdesk.store import Store

st.set_page_config(page_title="Stock Research Desk", page_icon="📈", layout="wide")


@st.cache_resource
def desk() -> Desk:
    return Desk(settings)


def store() -> Store:
    return desk().store


def claims_md(claims: list[dict], show_rejected: bool = True) -> str:
    out = []
    for c in claims:
        v = VerifiedClaim(**c)
        if v.ok:
            out.append(f"- {v.text} `{', '.join(v.fact_ids)}`")
        elif show_rejected:
            out.append(f"- :gray[~~{v.text}~~] — :red[rejected: {'; '.join(v.problems)}]")
    return "\n".join(out) or "_none_"


def rating_color(r: str) -> str:
    return {"Strong Buy": "green", "Buy": "green", "Hold": "gray", "Sell": "red", "Strong Sell": "red"}[r]


# --------------------------------------------------------------------------- research
def page_research():
    st.title("📈 Multi-Agent Stock Research Desk")
    st.caption(DISCLAIMER)
    with st.sidebar:
        st.subheader("New research")
        ticker = st.text_input("Ticker", "INFY.NS", help="NSE: INFY.NS · BSE: 500209.BO · US: AAPL · offline demo: LARK.DEMO")
        past = st.toggle("Research a past date (point-in-time)")
        as_of = st.date_input("As of", date.today() - timedelta(days=180)) if past else date.today()
        blind = st.toggle("Blind (hide the company's identity from the agents)", value=past)
        rounds = st.slider("Bull vs bear rounds", 0, 4, settings.debate_rounds)
        st.caption(f"{calls_needed(rounds)} model calls (cached answers are free)")
        go = st.button("Run the desk", type="primary", width="stretch")
        st.divider()
        runs = store().list_runs(30)
        labels = {r["id"]: f"{r['ticker']} {r['as_of']} · {r['rating'] or r['status']}" for r in runs}
        pick = st.selectbox("Past runs", [""] + list(labels), format_func=lambda x: labels.get(x, "—"))

    if go:
        log = st.status(f"Researching {ticker.upper()} …", expanded=True)

        def on_step(node, update):
            label = NODE_LABELS.get(node, node)
            if node in ("bull", "bear") and update.get("turns"):
                t = update["turns"][0]
                label += f" round {t['round']} — confidence {t['confidence']}"
            elif node in update.get("analysts", {}):
                a = update["analysts"][node]
                label += f" — {a['stance']} ({a['score']:+d}/5)"
            log.write(f"✓ {label}")

        try:
            state = desk().research(ticker, as_of, blind=blind, rounds=rounds,
                                    mode="replay" if past else "live", on_step=on_step)
            log.update(label="Done", state="complete")
            st.session_state["run_id"] = state["run_id"]
        except Exception as e:
            log.update(label="Stopped", state="error")
            st.error(f"{e}\n\nFinished steps are saved: pick the run under *Past runs* and resume it later.")
            return
    run_id = pick or st.session_state.get("run_id")
    if run_id:
        show_run(run_id)
    else:
        st.info("Enter a ticker and run the desk. Try **LARK.DEMO** for an offline demo with a fictional company.")


def show_run(run_id: str):
    run = store().get_run(run_id)
    state = desk().result(run_id)
    if run and run["status"] != "done":
        st.warning(f"This run is **{run['status']}**: {run.get('error') or ''}")
        if st.button("Resume this run"):
            with st.spinner("Resuming …"):
                desk().resume(run_id)
            st.rerun()
        return
    rec, meta = state["recommendation"], state["meta"]
    st.subheader(f"{rec['name']} ({rec['ticker']}) — :{rating_color(rec['rating'])}[{rec['rating']}]")
    if meta["blind"]:
        st.caption("Blind replay: the agents saw neither the name, the dates nor the price level.")
    c = st.columns(6)
    c[0].metric("Price", f"{rec['price']:,.2f} {rec['currency']}", help=f"as of {meta['price_date']}")
    c[1].metric("Conviction", f"{rec['conviction']}/5")
    c[2].metric("Position", f"{rec['position_pct']:.2f}%", help=f"risk limit {state['limits']['max_position_pct']}%")
    c[3].metric("Stop", f"{rec['stop_price']:,.2f}" if rec["stop_price"] else "—")
    c[4].metric("Target", f"{rec['target_price']:,.2f}" if rec["target_price"] else "—")
    c[5].metric("Quant model", f"{rec['quant_score']:+.0f}", rec["quant_rating"], delta_color="off")
    tabs = st.tabs(["Decision", "Analysts", "Bull vs Bear", "Risk", "Charts", "Evidence"])
    with tabs[0]:
        st.markdown(f"**In plain words.** {rec['plain_summary']}")
        st.markdown(f"**Thesis.** {rec['thesis']}")
        st.markdown("**Decisive reasons**\n" + claims_md(rec["reasons"]))
        st.markdown("**Risk disclosures**\n" + claims_md(rec["risk_disclosures"]))
        st.markdown("**What would change our mind**\n" + "\n".join(f"- {x}" for x in rec["change_my_mind"]))
        if rec["enforcement"]:
            st.markdown("**Checks applied by code**\n" + "\n".join(f"- {x}" for x in rec["enforcement"]))
        g = rec["grounding"]
        st.caption("Grounded claims per agent: " + " · ".join(f"{k} {a}/{b}" for k, (a, b) in g.items()))
        paths = state.get("report_paths", {})
        if paths.get("html") and Path(paths["html"]).exists():
            st.download_button("Download HTML report", Path(paths["html"]).read_bytes(), Path(paths["html"]).name,
                               "text/html")
        if not meta["point_in_time"] and st.button("Paper-trade this recommendation"):
            try:
                res = paper.apply(store(), {**store().get_recommendation(run_id), "payload": {}}, settings)
            except paper.PaperError as e:
                st.warning(str(e))
            else:
                if res["action"] == "none":
                    st.info(f"No trade: {res['reason']}.")
                else:
                    st.success(f"{res['side']} {res['qty']:.0f} {res['ticker']} @ {res['price']:,.2f} "
                               f"(costs {res['cost']:,.2f})")
    with tabs[1]:
        cols = st.columns(2)
        for i, (role, a) in enumerate(state["analysts"].items()):
            with cols[i % 2].container(border=True):
                st.markdown(f"#### {role.title()} · {a['stance']} ({a['score']:+d}/5, confidence {a['confidence']})")
                st.write(a["summary"])
                st.markdown(claims_md(a["points"]))
                st.markdown("**Risks**\n" + claims_md(a["risks"]))
                ex = a.get("extras", {})
                for ci in ex.get("custom_indicators", []):
                    st.caption(f"Sandbox: `{ci['expression']}` = {ci['value']:.4g}" if ci["value"] is not None
                               else f"Sandbox: `{ci['expression']}` — {ci['status']}")
                if ex.get("agreement", {}).get("n", 0) >= 3:
                    ag = ex["agreement"]
                    st.caption(f"LLM headline scores vs word list: same direction {ag['direction_agreement']:.0%}, "
                               f"correlation {ag['correlation']}")
    with tabs[2]:
        turns = sorted(state.get("turns", []), key=lambda t: (t["round"], t["side"]))
        if not turns:
            st.info("No debate in this run.")
        else:
            st.caption(f"Debate {state.get('debate_stop', '')}")
            st.plotly_chart(charts.debate_chart(turns), width="stretch")
            for t in turns:
                with st.chat_message("🐂" if t["side"] == "bull" else "🐻"):
                    st.markdown(f"**{t['side'].title()} — round {t['round']}** (confidence {t['confidence']}) · "
                                f"*{t['closing']}*")
                    st.markdown(claims_md(t["arguments"]))
                    for r in t["rebuttals"]:
                        st.markdown(f"↪ answering **{r['id'].removeprefix('re:')}**: {r['text']}")
                    if t["concessions"]:
                        st.caption(f"Conceded: {', '.join(t['concessions'])}")
    with tabs[3]:
        risk = state["risk"]
        st.write(risk["summary"])
        m = risk["metrics"]
        mc = st.columns(5)
        mc[0].metric("Volatility (1y)", f"{(m.get('vol_1y') or 0):.0f}%")
        mc[1].metric("Beta", f"{m['beta']:.2f}" if m.get("beta") is not None else "—")
        mc[2].metric("Max drawdown (1y)", f"{m['max_drawdown_1y']:.0%}")
        mc[3].metric("1-day VaR 95%", f"{(m.get('var95_1d') or 0):.2%}")
        mc[4].metric("Bad quarter", f"{(m.get('bad_quarter_return') or 0):+.0%}")
        if risk["veto"]:
            st.error("Risk veto: " + " ".join(risk["veto_reasons"]))
        st.markdown("\n".join(f"- {n}" for n in risk["sizing_notes"]))
        st.markdown("**Disclosures**\n" + claims_md(risk["disclosures"]))
        st.markdown(f"**Bad-quarter scenario.** {risk['scenario']}")
        for f in risk["flags"]:
            st.warning(f)
    with tabs[4]:
        rd = settings.runs_dir / run_id
        if (rd / "prices.pkl").exists():
            df = pd.read_pickle(rd / "prices.pkl")
            bench = pd.read_pickle(rd / "benchmark.pkl")["Close"] if (rd / "benchmark.pkl").exists() else None
            st.plotly_chart(charts.price_chart(df, "Price, averages and RSI", rec["stop_price"], rec["target_price"]),
                            width="stretch")
            st.plotly_chart(charts.drawdown_chart(df.tail(756), bench), width="stretch")
        st.plotly_chart(charts.components_chart(state["quant"]["components"]), width="stretch")
    with tabs[5]:
        facts = pd.DataFrame(state["facts"] + state.get("custom_facts", []))
        cat = st.multiselect("Categories", sorted(facts["category"].unique()))
        view = facts[facts["category"].isin(cat)] if cat else facts
        st.dataframe(view[["id", "category", "label", "display", "source", "date", "text"]], hide_index=True,
                     width="stretch")


# --------------------------------------------------------------------------- backtest
def page_backtest():
    st.title("Backtest the desk's signals")
    st.caption("Signals are traded the day after they appear, with costs. Parameters are chosen on past windows "
               "only (walk-forward), and a block bootstrap says whether beating buy-and-hold could be luck.")
    c = st.columns(4)
    ticker = c[0].text_input("Ticker", "INFY.NS")
    strategies = c[1].multiselect("Strategies", list(bt.STRATEGIES), ["quant", "sma_cross", "momentum"])
    years = c[2].slider("Years", 3, 8, 8)
    wf = c[3].toggle("Walk-forward", True)
    if st.button("Run backtest", type="primary"):
        start = date.today() - timedelta(days=int(365.25 * years))
        df = price_history(ticker, start, cfg=settings)
        try:
            idx = price_history(benchmark_for(ticker), start, cfg=settings)["Close"]
        except Exception:
            idx = None
        results = [bt.run(df, s, cost_bps=settings.cost_bps, slippage_bps=settings.slippage_bps, walk_forward=wf,
                          ticker=ticker.upper(), index_close=idx) for s in strategies]
        if not results:
            return
        curves = {r.strategy: (1 + r.returns).cumprod() for r in results}
        curves["buy & hold"] = (1 + results[0].benchmark).cumprod()
        if results[0].index is not None:
            curves["index"] = (1 + results[0].index.fillna(0)).cumprod()
        st.plotly_chart(charts.equity_chart(curves, f"{ticker.upper()}: out-of-sample growth of 1"),
                        width="stretch")
        rows = []
        for r in results:
            m, s = r.metrics, r.significance
            rows.append({"strategy": r.strategy, "CAGR": m["cagr"], "Sharpe": m["sharpe"], "max DD": m["max_drawdown"],
                         "exposure": m.get("exposure"), "trades": m.get("trades"),
                         "excess / yr": s.get("annual_excess"), "p-value": s.get("p_value"),
                         "configs tried": r.configs_tried})
        st.dataframe(pd.DataFrame(rows).style.format({"CAGR": "{:+.1%}", "Sharpe": "{:.2f}", "max DD": "{:.1%}",
                                                      "exposure": "{:.0%}", "excess / yr": "{:+.1%}",
                                                      "p-value": "{:.3f}"}), hide_index=True)
        for r in results:
            st.markdown(f"- **{r.strategy}**: {r.verdict()}")
            if r.folds:
                with st.expander(f"{r.strategy}: walk-forward folds"):
                    st.dataframe(pd.DataFrame(r.folds), hide_index=True)


# --------------------------------------------------------------------------- scorecard
def page_scorecard():
    from stockdesk.scorecard import evaluate, past_dates, quant_history

    st.title("Scorecard: were the calls right?")
    st.caption("Each recommendation is graded once its horizon has passed: the stock's return minus the index's. "
               "Blind replays of past dates and the quant model's calls on the same dates show whether the AI adds "
               "anything over a simple rule.")
    with st.expander("Build history"):
        c = st.columns(4)
        t = c[0].text_input("Ticker", "INFY.NS", key="sc_t")
        n = c[1].number_input("Dates", 2, 40, 12)
        every = c[2].number_input("Every N trading days", 5, 126, 21)
        if c[3].button("Quant-only history (free)"):
            quant_history(t, past_dates(t, int(n), int(every), settings), store(), settings)
        st.caption("For blind AI replays use the CLI: `desk replay INFY.NS --count 3` "
                   f"(about {calls_needed(1)} model calls per date).")
    res = evaluate(store(), settings)
    if not res["rows"]:
        st.info("No recommendations yet.")
        return
    for src, s in res["by_source"].items():
        m, q = s["model"], s["quant_same_dates"]
        cols = st.columns(5)
        cols[0].metric(f"{src}: graded", f"{m['graded']}/{m['calls']}")
        cols[1].metric("Hit rate", f"{m['hit_rate']:.0%}" if m["hit_rate"] is not None else "—",
                       f"quant {q['hit_rate']:.0%}" if q["hit_rate"] is not None else None, delta_color="off")
        cols[2].metric("Long-short", f"{m['long_short']:+.1%}" if m["long_short"] is not None else "—")
        cols[3].metric("IC", f"{m['ic']:.2f}" if m["ic"] is not None else "—")
    if res.get("superseded"):
        st.caption(f"{res['superseded']} earlier run(s) of the same ticker, date and source were replaced by the "
                   "latest one, so a re-run is never counted twice.")
    st.plotly_chart(charts.scorecard_chart(res["rows"]), width="stretch")
    st.dataframe(pd.DataFrame(res["rows"]), hide_index=True, width="stretch")


# --------------------------------------------------------------------------- paper
def page_paper():
    st.title("Paper portfolio")
    st.caption("Pretend money (one account per currency). Nothing here touches a broker.")
    if st.button("Check stops"):
        st.write(paper.update(store(), settings) or "No stops hit.")
    ccys = paper.currencies(store())
    if not ccys:
        st.info("No paper trades yet. Run the desk and press *Paper-trade this recommendation*.")
    for ccy in ccys:
        a = paper.equity(store(), ccy, settings)
        c = st.columns(3)
        c[0].metric(f"{ccy} equity", f"{a['equity']:,.0f}", f"{a['return']:+.2%}")
        c[1].metric("Cash", f"{a['cash']:,.0f}")
        c[2].metric("Positions", len(a["positions"]))
        if a["positions"]:
            st.dataframe(pd.DataFrame(a["positions"]), hide_index=True)
    trades = store().trades()
    if trades:
        st.subheader("Trades")
        st.dataframe(pd.DataFrame(trades).drop(columns=["id"]), hide_index=True)


# --------------------------------------------------------------------------- briefing
def page_briefing():
    st.title("Daily briefing")
    tickers = st.text_input("Watchlist", ",".join(settings.watchlist_tickers))
    ai = st.toggle("AI summary (one light-model call)", True)
    if st.button("Build today's briefing", type="primary"):
        from stockdesk.llm import make_llm

        llm = make_llm(settings, max_calls=1) if ai else None
        res = briefing.build(store(), settings, [t.strip().upper() for t in tickers.split(",") if t.strip()], llm=llm)
        briefing.write(res, settings)
        st.markdown(res["markdown"])
    else:
        files = sorted(settings.briefings_dir.glob("*.md"), reverse=True)
        if files:
            st.markdown(files[0].read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- documents
def page_docs():
    from stockdesk.filings import local_documents

    st.title("Documents for retrieval")
    st.caption("Annual reports, earnings-call transcripts and SEBI filings you add here are searched by the "
               "agents. US filings (10-K, 10-Q) are fetched from SEC EDGAR automatically. Put a date in the file "
               "name (2025-07-18 or FY2025) so replays of past dates only see what had been published.")
    ticker = st.text_input("Ticker", "INFY.NS").upper()
    files = st.file_uploader("Add files", type=["pdf", "md", "txt", "html"], accept_multiple_files=True)
    if files and st.button("Save"):
        d = settings.docs_dir / ticker
        d.mkdir(parents=True, exist_ok=True)
        for f in files:
            (d / f.name).write_bytes(f.getvalue())
        st.success(f"Saved {len(files)} file(s). They are indexed on the next research run.")
    docs = local_documents(ticker, [settings.docs_dir])
    if docs:
        st.dataframe(pd.DataFrame([{"title": d.title, "kind": d.kind, "date": d.date, "characters": len(d.text)}
                                   for d in docs]), hide_index=True)


PAGES = {"Research": page_research, "Backtest": page_backtest, "Scorecard": page_scorecard,
         "Paper portfolio": page_paper, "Daily briefing": page_briefing, "Documents": page_docs}
choice = st.sidebar.radio("Desk", list(PAGES), label_visibility="collapsed")
PAGES[choice]()
