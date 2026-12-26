"""Storage (SQLAlchemy Core): SQLite by default, Postgres with STOCKDESK_DB_URL.

Tables
- runs             every research run (live, replay) and its status, so a paused run can be resumed
- recommendations  the ledger the scorecard grades: rating, price, stop, target and size at the time
- news             the growing headline archive (replays of past dates can use it)
- paper_trades     the paper-trading account's fills (one account per currency)
- briefings        quant scores from each daily briefing, to report what changed
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone

from sqlalchemy import (JSON, Boolean, Column, DateTime, Float, Integer, MetaData, String, Table, Text, create_engine,
                        select, update)
from sqlalchemy.engine import Engine

from .config import Settings, settings as default_settings
from .news import NewsItem

meta = MetaData()

runs = Table(
    "runs", meta,
    Column("id", String(40), primary_key=True),
    Column("ticker", String(32), index=True),
    Column("as_of", String(10)),
    Column("blind", Boolean, default=False),
    Column("mode", String(16)),  # live | replay
    Column("status", String(16)),  # running | paused | done | failed
    Column("error", Text, default=""),
    Column("created_at", DateTime(timezone=True)),
    Column("updated_at", DateTime(timezone=True)),
    Column("rating", String(16), default=""),
    Column("quant_score", Float),
    Column("report_path", Text, default=""),
)

recommendations = Table(
    "recommendations", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(40), index=True),
    Column("ticker", String(32), index=True),
    Column("as_of", String(10)),
    Column("source", String(16)),  # desk | replay | quant
    Column("rating", String(16)),
    Column("pm_rating", String(16)),
    Column("conviction", Integer),
    Column("horizon_days", Integer),
    Column("price", Float),
    Column("currency", String(8)),
    Column("stop_price", Float),
    Column("target_price", Float),
    Column("position_pct", Float),
    Column("quant_score", Float),
    Column("benchmark", String(16)),
    Column("payload", JSON),
    Column("created_at", DateTime(timezone=True)),
)

news = Table(
    "news", meta,
    Column("id", String(20), primary_key=True),
    Column("ticker", String(32), primary_key=True),
    Column("published", DateTime(timezone=True), index=True),
    Column("title", Text),
    Column("source", String(120)),
    Column("url", Text),
    Column("origin", String(16)),
)

paper_trades = Table(
    "paper_trades", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("ts", DateTime(timezone=True)),
    Column("trade_date", String(10)),
    Column("currency", String(8), index=True),
    Column("ticker", String(32)),
    Column("side", String(4)),  # BUY | SELL
    Column("qty", Float),
    Column("price", Float),
    Column("cost", Float),
    Column("run_id", String(40), default=""),
    Column("note", Text, default=""),
)

briefings = Table(
    "briefings", meta,
    Column("day", String(10), primary_key=True),
    Column("ticker", String(32), primary_key=True),
    Column("quant_score", Float),
    Column("price", Float),
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Store:
    def __init__(self, cfg: Settings | None = None, engine: Engine | None = None):
        self.cfg = cfg or default_settings
        if engine is None:
            if self.cfg.database_url.startswith("sqlite"):
                self.cfg.data_dir.mkdir(parents=True, exist_ok=True)
            engine = create_engine(self.cfg.database_url, future=True)
        self.engine = engine
        meta.create_all(engine)

    # ------------------------------------------------------------------ runs
    def start_run(self, run_id: str, ticker: str, as_of: date, blind: bool, mode: str) -> None:
        with self.engine.begin() as c:
            c.execute(runs.insert().values(id=run_id, ticker=ticker, as_of=as_of.isoformat(), blind=blind, mode=mode,
                                           status="running", created_at=_now(), updated_at=_now(), error=""))

    def set_run(self, run_id: str, **values) -> None:
        with self.engine.begin() as c:
            c.execute(update(runs).where(runs.c.id == run_id).values(updated_at=_now(), **values))

    def get_run(self, run_id: str) -> dict | None:
        with self.engine.connect() as c:
            row = c.execute(select(runs).where(runs.c.id == run_id)).mappings().first()
        return dict(row) if row else None

    def list_runs(self, limit: int = 50) -> list[dict]:
        with self.engine.connect() as c:
            rows = c.execute(select(runs).order_by(runs.c.created_at.desc()).limit(limit)).mappings().all()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ ledger
    def save_recommendation(self, rec: dict, source: str, benchmark: str) -> None:
        with self.engine.begin() as c:
            c.execute(recommendations.delete().where(recommendations.c.run_id == rec["run_id"]))
            c.execute(recommendations.insert().values(
                run_id=rec["run_id"], ticker=rec["ticker"], as_of=rec["as_of"], source=source, rating=rec["rating"],
                pm_rating=rec.get("pm_rating", rec["rating"]), conviction=rec.get("conviction", 0),
                horizon_days=rec["horizon_days"], price=rec["price"], currency=rec.get("currency", ""),
                stop_price=rec.get("stop_price"), target_price=rec.get("target_price"),
                position_pct=rec.get("position_pct", 0.0), quant_score=rec.get("quant_score"), benchmark=benchmark,
                payload=json.loads(json.dumps(rec, default=str)), created_at=_now()))

    def recommendations(self, ticker: str | None = None, source: str | None = None) -> list[dict]:
        q = select(recommendations).order_by(recommendations.c.as_of)
        if ticker:
            q = q.where(recommendations.c.ticker == ticker.upper())
        if source:
            q = q.where(recommendations.c.source == source)
        with self.engine.connect() as c:
            return [dict(r) for r in c.execute(q).mappings().all()]

    def get_recommendation(self, run_id: str) -> dict | None:
        with self.engine.connect() as c:
            row = c.execute(select(recommendations).where(recommendations.c.run_id == run_id)).mappings().first()
        return dict(row) if row else None

    # ------------------------------------------------------------------ news archive
    def save_news(self, ticker: str, items: list[NewsItem]) -> None:
        if not items:
            return
        with self.engine.begin() as c:
            have = {r[0] for r in c.execute(select(news.c.id).where(news.c.ticker == ticker,
                                                                     news.c.id.in_([i.id for i in items])))}
            new = [i for i in items if i.id not in have and i.origin != "sample"]
            if new:
                c.execute(news.insert(), [dict(id=i.id, ticker=ticker, published=i.published, title=i.title,
                                               source=i.source, url=i.url, origin=i.origin) for i in new])

    def news_between(self, ticker: str, start: date, end: date) -> list[NewsItem]:
        lo = datetime.combine(start, datetime.min.time(), tzinfo=timezone.utc)
        hi = datetime.combine(end, datetime.max.time(), tzinfo=timezone.utc)
        with self.engine.connect() as c:
            rows = c.execute(select(news).where(news.c.ticker == ticker, news.c.published >= lo,
                                                news.c.published <= hi)).mappings().all()
        out = []
        for r in rows:
            pub = r["published"] if r["published"].tzinfo else r["published"].replace(tzinfo=timezone.utc)
            out.append(NewsItem(title=r["title"], published=pub, source=r["source"], url=r["url"] or "",
                                origin=r["origin"]))
        return out

    # ------------------------------------------------------------------ paper trading
    def add_trade(self, **values) -> None:
        with self.engine.begin() as c:
            c.execute(paper_trades.insert().values(ts=_now(), **values))

    def trades(self, currency: str | None = None) -> list[dict]:
        q = select(paper_trades).order_by(paper_trades.c.id)
        if currency:
            q = q.where(paper_trades.c.currency == currency)
        with self.engine.connect() as c:
            return [dict(r) for r in c.execute(q).mappings().all()]

    # ------------------------------------------------------------------ briefings
    def save_briefing_scores(self, day: str, rows: list[tuple[str, float, float]]) -> None:
        with self.engine.begin() as c:
            c.execute(briefings.delete().where(briefings.c.day == day))
            if rows:
                c.execute(briefings.insert(), [dict(day=day, ticker=t, quant_score=s, price=p) for t, s, p in rows])

    def previous_briefing(self, before: str) -> dict[str, dict]:
        with self.engine.connect() as c:
            day = c.execute(select(briefings.c.day).where(briefings.c.day < before)
                            .order_by(briefings.c.day.desc()).limit(1)).scalar()
            if not day:
                return {}
            rows = c.execute(select(briefings).where(briefings.c.day == day)).mappings().all()
        return {r["ticker"]: {"day": day, "quant_score": r["quant_score"], "price": r["price"]} for r in rows}
