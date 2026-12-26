# 📈 Multi-Agent Stock Research Desk

Give it a ticker (NSE `INFY.NS`, BSE `500209.BO`, US `AAPL`). Four specialist analysts (news, fundamentals,
technicals, sentiment) study the stock, a **Bull and a Bear argue it out** over several rounds, a **Risk
Manager** sets limits and a **Portfolio Manager** makes the call, with explicit risk disclosures. Then the
desk checks itself: it **backtests** its own signals honestly, **replays** itself on past dates with the
company's identity hidden, and **grades** every recommendation once its horizon has passed.

> **For education and research only. Not financial advice.** It is an experimental AI system; its data can
> be wrong or late, and past performance (backtests included) does not predict future results.

It runs on the **Gemini free tier** (10 model calls per stock), and everything except the agents' writing
runs **with no API key**: market data, every number, retrieval, backtests, the scorecard, paper trading,
the briefing and an offline demo company.

```
 collect (no LLM) ──┬─ News ─────────┐
 prices, statements,├─ Fundamentals ─┤                 ┌── Bull ──┐   another round?
 news, SEC filings, ├─ Technical ────┼─ open debate ─► │          ├─► (until rounds run out or
 your PDFs → facts  └─ Sentiment ────┘                 └── Bear ──┘    confidence stops moving)
 with ids (T7, F2, D4)                                                         │
                                                                               v
                      ledger + report ◄─ code-enforced limits ◄─ Portfolio Manager ◄─ Risk Manager
                            │
          scorecard (graded later) · paper trading · daily briefing
```

## What makes it trustworthy (or at least honest)

**Numbers come from code, never from the model.** Every price, ratio, indicator and risk number is computed
in Python and put on a *fact sheet* with an id (`T7 RSI(14): 41.8`, `F2 Revenue growth: +15.1%`,
`D4 10-K · MD&A: "…"`). Agents must cite fact ids, and `grounding.py` checks every claim: the ids must exist
and **every number in the claim must appear in a cited fact** (allowing for rounding, % vs fraction and
"4.9 trillion" vs "4.88T"). Claims that fail are shown struck through in the report and never reach the next
agent, so a made-up number can't travel from an analyst through the debate into the recommendation.

**The Portfolio Manager can't override risk.** After the PM answers, code
- clips the position to the Risk Manager's limit (ATR stop, 1% portfolio risk, volatility targeting,
  liquidity cap, halved before earnings),
- caps the rating at Hold under a risk veto (volatility above 80%, too illiquid),
- drops a price target that would be a >2.5σ move for the stock's volatility over the horizon,
- lowers conviction when the PM disagrees with the quant model without saying why,
- guarantees at least three verified risk disclosures, and appends the disclaimer.

Every change is listed under *Checks applied by code* in the report.

**The debate is a real debate.** Bull and Bear speak in parallel each round and only see the other side's
previous round, so nobody gets a free last word. They rebut each other's arguments **by id** and may concede.
Code keeps score (grounded arguments, rebuttals, arguments left unanswered, concessions), stops early when
neither side's confidence moves, and hands the scorecard to the PM.

In the first live runs (Gemini free tier, 12 Dec 2026), 41 of 42 claims on INFY.NS and 47 of 47 on AAPL
passed the check. The one rejection cited "[Bear debate]" instead of a fact. Both runs ended in a Hold
against the quant model's Buy, with the 10-K's MD&A and Risk Factors cited for AAPL.

**Free data is checked, not trusted.** Live runs found that Yahoo reports Infosys's beta as 0.02 (computed
from prices: 0.75), its statements in USD while it trades in INR, and an EV/EBITDA of 1,015x (INR enterprise
value over USD EBITDA). The desk flags all three, computes beta itself, skips multiples that mix currencies and
drops implausible ones.

**Custom indicators run in a sandbox.** The Technical Analyst may ask for up to three extra indicators
(`close / sma(close, 100) - 1`). They are evaluated by walking the AST with a whitelist (no `eval`, no
attributes, no imports, capped sizes, backward-looking only) and become facts `C1-C3` for the debate.

## Is any of it any good? Checking the desk

### 1. Backtests that don't fool you
`desk backtest` tests the desk's quant signal and simple baselines with:
- **no look-ahead**: a signal at today's close trades at tomorrow's close;
- **costs**: 10 bps commission + 5 bps slippage on every change of position;
- **walk-forward**: parameters are picked on a 2-year window and traded on the next, unseen 6 months; only
  those out-of-sample months are reported, along with how many parameter sets were tried;
- **significance**: a moving-block bootstrap of daily returns over buy-and-hold gives a p-value, and the
  verdict only says "beat buy-and-hold" when it is unlikely to be luck.

Live results on 11 Dec 2026 (5 years out of sample, after costs):

| | AAPL CAGR | vs buy & hold | p | INFY.NS CAGR | vs buy & hold | p | INFY.NS max DD |
|---|---|---|---|---|---|---|---|
| buy & hold | +14.9% | — | — | −6.0% | — | — | −48.2% |
| **quant (the desk's signal)** | +3.6% | −12.1%/yr | 0.96 | −4.9% | −1.2%/yr | 0.55 | **−33.1%** |
| SMA 50/200 cross | +3.7% | −12.0%/yr | 0.95 | −10.2% | −6.7%/yr | 0.77 | −47.6% |
| RSI mean reversion | +12.8% | −3.0%/yr | 0.67 | −1.9% | +2.4%/yr | 0.39 | −29.3% |
| 6-month momentum | +1.6% | −14.1%/yr | 0.96 | −14.6% | −11.8%/yr | 0.90 | −54.8% |

That is the honest answer: on these two stocks no rule beats holding by more than luck would explain. The
quant signal cut Infosys's worst drawdown from −48% to −33% by sitting out most of the decline, at a cost
in return. The desk says so in plain words ("could easily be luck; not evidence of skill").

### 2. Blind replays
`desk replay INFY.NS --count 3` re-runs the **whole desk as of past dates** with point-in-time data only:
prices cut at that date, statements kept only once they'd have been published (period end + 60 days), SEC
filings and your documents filtered by publication date, Google News queried for that window, and
today-only data (Yahoo multiples, analyst counts, earnings calendar) left out. In **blind mode** the agents
also don't see the company's name or ticker (scrubbed from headlines and filings), dates become "12 days
ago" (calendar dates, years and currency codes inside headlines and data-quality notes are scrubbed too),
prices are rescaled so a year ago = 100, and sizes become buckets. Headlines are spread across the whole
news window, so one busy day can't crowd out the rest. The model can't simply remember what happened next.
Live check: a blind replay of INFY.NS on 2026-09-09 had no name, ticker, date, ₹ or INR anywhere in its
prompts.

### 3. The scorecard
Every recommendation goes into a ledger. `desk scorecard` grades each one once its horizon has passed:
return vs the index (excess), stop or target hit first, hit rate of directional calls, long-short spread and
an information coefficient, **next to the quant model's calls on the same dates**: did the AI add anything
over a simple rule? `desk replay --quant-only` builds a free quant baseline for any number of dates.
Re-running the same ticker, date and source replaces the earlier call instead of counting twice.
Live check: 33 quant calls on INFY.NS and AAPL, hit rate 52%, long-short +2.4%, IC -0.02. In other words, no
evidence of skill yet, which is what an honest scorecard should say about 33 calls.

## Quick start

```powershell
cd stock-research-desk
uv sync
copy .env.example .env        # add GEMINI_API_KEY (free: https://aistudio.google.com/apikey)

uv run desk quote INFY.NS                      # quant model + key numbers, no model calls
uv run desk research INFY.NS --open            # the full desk (10 calls), opens the HTML report
uv run desk research LARK.DEMO                 # offline demo company (fictional), no network needed
uv run streamlit run app/streamlit_app.py      # the app
```

Out of quota halfway? Every finished step is checkpointed: `uv run desk resume <run_id>`.

## The agents

| Agent | Sees | Writes | Model |
|---|---|---|---|
| News Analyst | headlines (Google News + Yahoo, relevance-filtered), news-related passages | events, catalysts, direction of the news flow | light |
| Fundamentals Analyst | statements → growth, margins, ROE/ROCE, leverage, cash conversion, Piotroski F-score; valuation; MD&A / annual-report passages | business quality and valuation, with management's reasons | light |
| Technical Analyst | trend, crossovers, RSI, MACD, Bollinger, ADX, ATR, volume, relative strength, swing levels | the setup and what would invalidate it; up to 3 sandboxed custom indicators | light |
| Sentiment Analyst | headlines, analyst ratings and targets, short interest, ownership | a score for every headline (compared with a finance word list), crowding | light |
| Bull / Bear | verified analyst findings + all facts + the other side's last round | arguments, rebuttals by id, concessions, confidence | light |
| Risk Manager | volatility, beta, drawdowns, VaR/CVaR, bad-quarter scenario, liquidity, earnings date, Risk-Factor passages | risk disclosures and the scenario (limits are code's) | light |
| Portfolio Manager | everything above + the quant model + the debate scorecard | rating, conviction, horizon, size, target, thesis, ≥3 risk disclosures, a plain-language summary | strong |

On the Gemini free tier the light model has the bigger daily quota; if the strong model's quota runs out the
PM finishes on the light one (`llm.py`, shared with the other portfolio projects).

## Data (all free, no keys)

| | Source |
|---|---|
| Prices, profile, statements, earnings calendar, analyst counts | Yahoo Finance via yfinance (NSE `.NS`, BSE `.BO`, US), cached on disk |
| News | Google News RSS (supports date windows, so past dates can be replayed) + Yahoo; archived in the database |
| Filings | SEC EDGAR: latest 10-K and 10-Q on or before the date, split into Business, Risk Factors, MD&A, Market Risk |
| Your documents | `desk ingest INFY.NS annual-report-FY2026.pdf concall-2026-10-17.pdf` (annual reports, call transcripts, SEBI filings) |
| Retrieval | fastembed `bge-small-en-v1.5` (local ONNX) in **Qdrant** (local mode) + BM25, fused with RRF, filtered by ticker and publication date |
| Storage | SQLAlchemy: SQLite by default, **Postgres** with `STOCKDESK_DB_URL`; LangGraph checkpoints in SQLite |

SEC asks automated clients to identify themselves; if EDGAR refuses, set `STOCKDESK_SEC_USER_AGENT` to your
name and email. Indian filings (SEBI/NSE/BSE) aren't fetched automatically (NSE blocks scripts): add them as
files. Put a date in the file name (`2026-10-17` or `FY2026`) so replays only see what had been published.

## Paper trading and the daily briefing

```powershell
uv run desk paper apply <run_id>     # buy up to the recommended size at the last close (+ costs); Sell closes
uv run desk paper show               # equity, cash and P&L per currency account
uv run desk paper update             # close positions whose stop was hit
uv run desk brief                    # today's briefing for STOCKDESK_WATCHLIST → data/briefings/
```

The briefing shows, per stock: moves, the quant score and its change since the last briefing, technical
events (crossovers, RSI extremes, 52-week highs/lows, volume spikes), upcoming earnings, fresh headlines, the
status of the desk's last call, then the paper accounts. One optional light-model call adds a 5-bullet summary;
it cites no fact ids, so any summary line with a number that isn't in the briefing is dropped (and the drop is
noted).

Paper trades only take live calls no more than 7 days old, and never buy when the last close is already at
or below the call's stop.

Schedule it every weekday morning, either with Windows Task Scheduler:

```powershell
schtasks /Create /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 08:45 /TN "Stock desk briefing" `
  /TR "cmd /c cd /d \"D:\GenAI Projects\stock-research-desk\" && uv run desk brief"
```

or with GitHub Actions:

```yaml
on: { schedule: [{ cron: "15 3 * * 1-5" }] }   # 08:45 IST
jobs:
  brief:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v6
      - run: uv sync && uv run desk brief
        env: { GEMINI_API_KEY: "${{ secrets.GEMINI_API_KEY }}" }
      - uses: actions/upload-artifact@v4
        with: { name: briefing, path: data/briefings/ }
```

## CLI

| Command | What it does | Model calls |
|---|---|---|
| `desk research TICKER [--as-of D] [--blind] [--rounds N] [--open]` | the full desk | 4 + 2×rounds + 2 |
| `desk resume RUN_ID` | continue a stopped run | only the missing steps |
| `desk runs` | recent runs and their status | 0 |
| `desk quote TICKER` | quant model and key numbers | 0 |
| `desk indicator TICKER "EXPR"` | evaluate a custom indicator in the sandbox | 0 |
| `desk backtest TICKER --strategy quant\|sma_cross\|rsi\|momentum\|buy_hold\|all` | honest backtest | 0 |
| `desk replay TICKER [--count N --every D \| --dates ...] [--rounds 1]` | blind point-in-time replays | per date |
| `desk replay TICKER --quant-only --count 20` | quant baseline on past dates | 0 |
| `desk scorecard [--ticker T]` | grade past calls | 0 |
| `desk paper apply\|show\|update` | paper trading | 0 |
| `desk brief [--no-ai]` | daily briefing | 0-1 |
| `desk ingest TICKER FILES...` | add documents for retrieval | 0 |
| `desk usage` | model calls made today | 0 |

## The app

`uv run streamlit run app/streamlit_app.py`: run the desk and watch each agent finish; then tabs for the
decision, the analysts (rejected claims struck through), the debate as a chat with a confidence chart, risk,
interactive charts (candles, averages, Bollinger bands, RSI, drawdown, quant components) and the full
evidence table. Other pages: backtests with equity curves and walk-forward folds, the scorecard, the paper
portfolio, the daily briefing and document upload. (Qdrant's local mode locks its folder: don't index from
the CLI and the app at the same time, or point both at a Qdrant server with `STOCKDESK_QDRANT_URL`.)

## Project layout

```
src/stockdesk/
  config.py            settings (STOCKDESK_*), the disclaimer
  llm.py               Gemini / Claude, disk cache, quota fallback, per-run call budget
  market.py            Yahoo provider, disk cache, point-in-time bundles, benchmarks
  sample.py            LARK.DEMO: a fictional company for offline demos and tests (+ sample_data/docs)
  news.py              Google News RSS + Yahoo, relevance filter, finance word list
  filings.py           SEC EDGAR sections, your PDFs / transcripts
  rag.py               chunking, fastembed + Qdrant + BM25 hybrid retrieval, per-role queries
  indicators.py        indicators and the technical score (shared by the desk and the backtests)
  fundamentals.py      ratios, Piotroski F-score, point-in-time statements, valuation sanity checks
  risk.py              risk metrics, sizing, limits, veto, data-quality flags
  quant.py             the deterministic quant model
  facts.py             the fact sheet and blind-mode anonymisation
  grounding.py         claim verification
  sandbox.py           safe custom-indicator evaluation
  agents/              analysts, debate, risk manager, portfolio manager
  graph.py             the LangGraph workflow and the code-enforced rules
  research.py          the data step of a run
  service.py           runs, streaming progress, resume
  backtest.py          vectorised backtester, walk-forward, block bootstrap
  scorecard.py         grading the ledger, quant history
  paper.py             paper trading
  briefing.py          the daily briefing
  report.py, charts.py Markdown / HTML reports with Plotly charts
  store.py             SQLAlchemy tables
  cli.py               `desk`
app/streamlit_app.py
tests/                 74 offline tests (fake agents, the sample company)
```

## Tests

`uv run pytest`: 74 tests, offline, in about 10 seconds. A fake LLM cites the real fact ids it finds in
each prompt, plus one fabricated claim per agent, an oversized position, an absurd target and a malicious
custom indicator, so the tests check that:
- every claim copied from a real fact passes and every fabricated one fails;
- the size is clipped, the target dropped, the sandbox refuses the attack and there are no duplicate disclosures;
- a run stopped by the quota resumes without repeating a single call;
- blind replays never show the company's name, dates or currencies in any prompt, and documents published
  after the date stay hidden;
- indicators have no look-ahead, backtests trade with the stated lag and costs, and the bootstrap tells a
  real edge from noise;
- the paper account's cash adds up, and stale calls or buys under the stop are refused;
- a briefing summary line with an invented number is dropped.

## Limitations

- **Not advice.** A few minutes of automated research on free data is not due diligence.
- Yahoo's data is unofficial and sometimes wrong (see the data-quality flags); Google News results vary.
- Statement history on Yahoo is short (4-5 years) and has no filing dates, so the point-in-time rule uses a
  fixed 60-day lag. The quant backtest uses only the technical part of the score, because older fundamentals
  can't be reconstructed reliably from free data.
- Blind mode reduces but can't remove the model's memory: sector, ratios and headlines can still hint at
  the company.
- The scorecard needs dozens of graded calls before a hit rate means much; each blind AI replay costs about
  8 model calls, so on the free tier build the baseline with `--quant-only` and replay a few dates per day.
- The word list is crude; that's why the Sentiment Analyst's scores are compared with it, not replaced by it.
