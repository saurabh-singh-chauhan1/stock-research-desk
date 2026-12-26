"""High-level operations shared by the CLI and the Streamlit app."""

from __future__ import annotations

import logging
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import date, datetime
from typing import Callable, Iterator

from .config import Settings, settings as default_settings
from .llm import LLM, BudgetExceeded, LLMError, QuotaExhausted, make_llm
from .rag import DocIndex
from .store import Store

log = logging.getLogger(__name__)

NODE_LABELS = {
    "collect": "Gathered prices, statements, news and filings; computed the fact sheet",
    "news": "News Analyst", "fundamentals": "Fundamentals Analyst", "technical": "Technical Analyst",
    "sentiment": "Sentiment Analyst", "open_debate": "Debate opened", "bull": "Bull", "bear": "Bear",
    "debate_check": "Debate round checked", "risk_manager": "Risk Manager", "portfolio_manager": "Portfolio Manager",
    "finalize": "Risk limits enforced and recommendation recorded",
}
# model calls per run: 4 analysts + 2 per debate round + risk manager + portfolio manager
def calls_needed(rounds: int) -> int:
    return 4 + 2 * rounds + 2


class Desk:
    def __init__(self, cfg: Settings | None = None, llm: LLM | None = None, store: Store | None = None,
                 index: DocIndex | None = None, provider=None, fetch: bool = True):
        self.cfg = cfg or default_settings
        self.cfg.ensure_dirs()
        self.store = store or Store(self.cfg)
        self._llm = llm
        self.index = index if index is not None else DocIndex(self.cfg)
        self.provider = provider
        self.fetch = fetch

    def llm(self, rounds: int) -> LLM:
        return self._llm or make_llm(self.cfg, max_calls=calls_needed(rounds) + 4)

    @contextmanager
    def _graph(self, llm: LLM) -> Iterator:
        from langgraph.checkpoint.sqlite import SqliteSaver

        from .graph import build
        from .research import prepare

        def prepare_fn(state):
            return prepare(state["ticker"], date.fromisoformat(state["as_of"]), state["blind"], self.cfg, self.store,
                           self.index, self.cfg.runs_dir / state["run_id"], fetch=self.fetch, provider=self.provider)

        conn = sqlite3.connect(str(self.cfg.checkpoint_path), check_same_thread=False)
        try:
            yield build(llm, self.cfg, prepare_fn, SqliteSaver(conn))
        finally:
            conn.close()

    # ------------------------------------------------------------------ runs
    def research(self, ticker: str, as_of: date | None = None, blind: bool = False, rounds: int | None = None,
                 mode: str = "live", on_step: Callable[[str, dict], None] | None = None) -> dict:
        ticker = ticker.strip().upper()
        as_of = as_of or date.today()
        rounds = self.cfg.debate_rounds if rounds is None else rounds
        run_id = f"{ticker.replace('.', '-').replace('^', '')}-{as_of:%Y%m%d}-{uuid.uuid4().hex[:6]}"
        self.store.start_run(run_id, ticker, as_of, blind, mode)
        state = {"run_id": run_id, "ticker": ticker, "as_of": as_of.isoformat(), "blind": blind, "rounds": rounds}
        return self._execute(run_id, state, rounds, on_step)

    def resume(self, run_id: str, on_step: Callable[[str, dict], None] | None = None) -> dict:
        run = self.store.get_run(run_id)
        if not run:
            raise LLMError(f"No run '{run_id}'.")
        if run["status"] == "done":
            return self.result(run_id)
        self.store.set_run(run_id, status="running", error="")
        return self._execute(run_id, None, self.cfg.debate_rounds, on_step)

    def _execute(self, run_id: str, state: dict | None, rounds: int, on_step) -> dict:
        config = {"configurable": {"thread_id": run_id}}
        llm = self.llm(rounds)
        with self._graph(llm) as graph:
            try:
                for chunk in graph.stream(state, config, stream_mode="updates"):
                    for node, update in chunk.items():
                        if on_step and not node.startswith("__"):
                            on_step(node, update or {})
                final = graph.get_state(config).values
            except (QuotaExhausted, BudgetExceeded, LLMError) as e:
                self.store.set_run(run_id, status="paused", error=str(e))
                raise
            except Exception as e:
                self.store.set_run(run_id, status="failed", error=f"{type(e).__name__}: {e}")
                raise
        rec = final.get("recommendation")
        if not rec:
            self.store.set_run(run_id, status="paused", error="The run stopped before the final step.")
            return final
        source = "replay" if final["meta"]["point_in_time"] else "desk"
        self.store.save_recommendation(rec, source=source, benchmark=final["meta"]["benchmark"])
        from .report import write_reports

        paths = write_reports(final, self.cfg)
        self.store.set_run(run_id, status="done", rating=rec["rating"], quant_score=rec["quant_score"],
                           report_path=str(paths["html"]))
        final["report_paths"] = {k: str(v) for k, v in paths.items()}
        return final

    def result(self, run_id: str) -> dict:
        with self._graph(self._llm or _NoLLM()) as graph:
            values = graph.get_state({"configurable": {"thread_id": run_id}}).values
        run = self.store.get_run(run_id) or {}
        if run.get("report_path"):
            values["report_paths"] = {"html": run["report_path"], "md": run["report_path"].replace(".html", ".md")}
        return values


class _NoLLM:
    def structured(self, **_):
        raise LLMError("Reading a saved run needs no model.")


def ago(ts: datetime | None) -> str:
    return ts.strftime("%Y-%m-%d %H:%M") if ts else ""
