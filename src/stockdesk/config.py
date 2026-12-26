"""Central settings. Override any value with an environment variable (or a .env file).

Provider choice (STOCKDESK_PROVIDER):
  auto (default) -> Gemini if GEMINI_API_KEY is set, else Claude if ANTHROPIC_API_KEY is set
  gemini         -> Google Gemini API (has a free tier)
  anthropic      -> Claude API (paid)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DISCLAIMER = (
    "For education and research only. This is not financial advice, an offer, or a solicitation to buy or sell "
    "any security. The desk is an experimental AI system: it can be wrong, its data can be wrong or late, and "
    "past performance (including backtests) does not predict future results. Do your own research and consult "
    "a registered investment adviser before investing."
)


def _env(name: str, default: str) -> str:
    return os.getenv(name) or default


def _flag(name: str, default: str) -> bool:
    return _env(name, default).strip().lower() not in ("0", "false", "no", "off")


def _detect_provider() -> str:
    p = _env("STOCKDESK_PROVIDER", "auto").lower()
    if p != "auto":
        return p
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return "gemini"
    return "anthropic"


@dataclass(frozen=True)
class Settings:
    provider: str = field(default_factory=_detect_provider)

    # Claude
    model: str = field(default_factory=lambda: _env("STOCKDESK_MODEL", "claude-opus-5-5"))

    # Gemini free tier: analysts, debaters and the risk manager use the light model (bigger daily quota);
    # the Portfolio Manager's final call uses the stronger one.
    gemini_model: str = field(default_factory=lambda: _env("STOCKDESK_GEMINI_MODEL", "gemini-3.6-flash"))
    gemini_fast_model: str = field(default_factory=lambda: _env("STOCKDESK_GEMINI_FAST_MODEL", "gemini-3.5-flash-lite"))
    gemini_rpm: int = field(default_factory=lambda: int(_env("STOCKDESK_GEMINI_RPM", "8")))
    gemini_thinking: str = field(default_factory=lambda: _env("STOCKDESK_GEMINI_THINKING", "low").lower())
    gemini_timeout_s: int = field(default_factory=lambda: int(_env("STOCKDESK_GEMINI_TIMEOUT", "180")))

    data_dir: Path = field(default_factory=lambda: Path(_env("STOCKDESK_DATA_DIR", "data")))
    # SQLite by default; any SQLAlchemy URL works, e.g. postgresql+psycopg://user:pw@localhost:5432/stockdesk
    db_url: str = field(default_factory=lambda: _env("STOCKDESK_DB_URL", ""))
    cache_enabled: bool = field(default_factory=lambda: _flag("STOCKDESK_CACHE", "1"))
    # Market data is re-downloaded after this many hours (prices, statements, news)
    data_ttl_hours: float = field(default_factory=lambda: float(_env("STOCKDESK_DATA_TTL_HOURS", "6")))

    # Retrieval: hybrid = BM25 + local fastembed vectors in Qdrant (local mode, no server); bm25 = keywords only
    retrieval: str = field(default_factory=lambda: _env("STOCKDESK_RETRIEVAL", "hybrid").lower())
    embed_model: str = field(default_factory=lambda: _env("STOCKDESK_EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
    qdrant_url: str = field(default_factory=lambda: _env("STOCKDESK_QDRANT_URL", ""))  # empty = local file mode

    # SEC EDGAR asks automated clients to identify themselves. Put your own "Name email" here if SEC refuses.
    sec_user_agent: str = field(default_factory=lambda: _env(
        "STOCKDESK_SEC_USER_AGENT", "stockdesk-research/0.1 (educational research tool)"))

    # Research
    history_years: int = field(default_factory=lambda: int(_env("STOCKDESK_HISTORY_YEARS", "5")))
    news_days: int = field(default_factory=lambda: int(_env("STOCKDESK_NEWS_DAYS", "30")))
    max_headlines: int = field(default_factory=lambda: int(_env("STOCKDESK_MAX_HEADLINES", "25")))
    debate_rounds: int = field(default_factory=lambda: int(_env("STOCKDESK_DEBATE_ROUNDS", "2")))
    # The debate stops early when neither side moves its confidence by more than this many points
    debate_converge: float = field(default_factory=lambda: float(_env("STOCKDESK_DEBATE_CONVERGE", "5")))
    horizon_days: int = field(default_factory=lambda: int(_env("STOCKDESK_HORIZON_DAYS", "63")))  # trading days

    # Risk limits (enforced in code: the Portfolio Manager cannot exceed them)
    max_position_pct: float = field(default_factory=lambda: float(_env("STOCKDESK_MAX_POSITION_PCT", "10")))
    risk_per_trade_pct: float = field(default_factory=lambda: float(_env("STOCKDESK_RISK_PER_TRADE_PCT", "1.0")))
    target_vol: float = field(default_factory=lambda: float(_env("STOCKDESK_TARGET_VOL", "25")))  # % annualised
    max_vol: float = field(default_factory=lambda: float(_env("STOCKDESK_MAX_VOL", "80")))  # % annualised: veto above
    atr_stop_mult: float = field(default_factory=lambda: float(_env("STOCKDESK_ATR_STOP_MULT", "2.5")))
    earnings_blackout_days: int = field(default_factory=lambda: int(_env("STOCKDESK_EARNINGS_BLACKOUT", "7")))
    # A position may be at most this % of the stock's average daily traded value
    max_adv_pct: float = field(default_factory=lambda: float(_env("STOCKDESK_MAX_ADV_PCT", "5")))

    # Backtests and paper trading
    cost_bps: float = field(default_factory=lambda: float(_env("STOCKDESK_COST_BPS", "10")))
    slippage_bps: float = field(default_factory=lambda: float(_env("STOCKDESK_SLIPPAGE_BPS", "5")))
    paper_cash: float = field(default_factory=lambda: float(_env("STOCKDESK_PAPER_CASH", "1000000")))

    watchlist: str = field(default_factory=lambda: _env("STOCKDESK_WATCHLIST", "INFY.NS,RELIANCE.NS,AAPL"))

    @property
    def database_url(self) -> str:
        return self.db_url or f"sqlite:///{(self.data_dir / 'stockdesk.db').as_posix()}"

    @property
    def checkpoint_path(self) -> Path:
        return self.data_dir / "checkpoints.db"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "llm_cache"

    @property
    def market_cache_dir(self) -> Path:
        return self.data_dir / "market_cache"

    @property
    def usage_path(self) -> Path:
        return self.data_dir / "usage.json"

    @property
    def docs_dir(self) -> Path:
        """Your own documents per ticker: data/docs/<TICKER>/*.pdf|md|txt (annual reports, call transcripts)."""
        return self.data_dir / "docs"

    @property
    def qdrant_path(self) -> Path:
        return self.data_dir / "qdrant"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def runs_dir(self) -> Path:
        return self.data_dir / "runs"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def briefings_dir(self) -> Path:
        return self.data_dir / "briefings"

    @property
    def watchlist_tickers(self) -> list[str]:
        return [t.strip().upper() for t in self.watchlist.split(",") if t.strip()]

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.docs_dir, self.runs_dir, self.reports_dir, self.briefings_dir,
                  self.market_cache_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
