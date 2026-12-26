"""News: Google News RSS (free, no key, supports date windows, so past dates can be replayed) and Yahoo's
ticker news. Headlines are filtered for relevance, de-duplicated, scored with a finance word list and archived
in the database, so the archive keeps growing and later replays can use it.

The word-list score is a deterministic baseline: the Sentiment Analyst's LLM scores are compared with it, and
the quant model uses it (it is cheap and reproducible for backtests).
"""

from __future__ import annotations

import hashlib
import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

from .config import Settings, settings as default_settings

log = logging.getLogger(__name__)


@dataclass
class NewsItem:
    title: str
    published: datetime  # UTC
    source: str
    url: str
    origin: str  # google | yahoo | sample
    tone: float = 0.0  # word-list score, -1..1

    @property
    def id(self) -> str:
        return hashlib.sha1(_norm(self.title).encode()).hexdigest()[:16]


# A compact finance word list in the spirit of Loughran-McDonald (general-purpose sentiment lists misread
# words like "liability" or "tax" as negative).
POSITIVE = set("""beat beats beating surge surges soared soars jump jumps jumped rally rallies record upgrade upgraded
upgrades outperform outperforms strong stronger strongest growth grows grew gain gains gained profit profits
profitable rise rises rising rose boost boosts boosted expand expands expansion win wins won award awarded
bullish buyback dividend raises raised hike optimistic exceeds exceeded robust momentum breakthrough approval
approved launch launches partnership acquire acquires upbeat recovery rebound rebounds high highs gainer gainers
outperforms outperformed advances advanced order orders contract contracts deal deals""".split())
NEGATIVE = set("""miss misses missed plunge plunges plunged fall falls fell drop drops dropped slump slumps
downgrade downgraded downgrades underperform weak weaker weakest loss losses decline declines declined cut cuts
cutting lawsuit sued probe investigation fraud penalty fine fined default defaults risk risks warning warns
warned bearish layoff layoffs resign resigns resigned slowdown slows slowing concern concerns crash crashes
tumble tumbles tumbled sink sinks sank recall recalls delay delayed delays halt halted ban banned low lows
pressure pressures selloff sell-off volatile volatility headwind headwinds shortfall loser losers laggard
laggards slip slips slipped slide slides slid weigh weighs weighed underperforms underperformed""".split())
NEGATORS = {"no", "not", "never", "without", "despite"}


def tone(text: str) -> float:
    words = re.findall(r"[a-z][a-z\-]+", text.lower())
    score, hits = 0, 0
    for i, w in enumerate(words):
        s = 1 if w in POSITIVE else -1 if w in NEGATIVE else 0
        if s and i and words[i - 1] in NEGATORS:
            s = -s
        if s:
            score += s
            hits += 1
    return 0.0 if not hits else max(-1.0, min(1.0, score / max(hits, 2)))


def _norm(title: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", title.lower()).strip()[:90]


def relevant(title: str, short: str, ticker: str) -> bool:
    root = ticker.split(".")[0].upper()
    t = title.lower()
    if short and len(short) >= 3 and short.lower() in t:
        return True
    first = short.split()[0].lower() if short else ""
    if len(first) >= 5 and re.search(rf"\b{re.escape(first)}\b", t):
        return True
    return bool(len(root) >= 2 and re.search(rf"\b{re.escape(root)}\b", title))


def _google_url(query: str, ticker: str) -> str:
    india = ticker.upper().endswith((".NS", ".BO"))
    region = "hl=en-IN&gl=IN&ceid=IN:en" if india else "hl=en-US&gl=US&ceid=US:en"
    return f"https://news.google.com/rss/search?q={quote_plus(query)}&{region}"


def parse_rss(xml_text: str, origin: str = "google") -> list[NewsItem]:
    items = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        source = (it.findtext("source") or "").strip()
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3].strip()
        try:
            pub = parsedate_to_datetime(it.findtext("pubDate") or "").astimezone(timezone.utc)
        except (TypeError, ValueError):
            continue
        if title:
            items.append(NewsItem(title=title, published=pub, source=source or "Google News",
                                  url=(it.findtext("link") or "").strip(), origin=origin))
    return items


def google_news(short: str, ticker: str, start: date, end: date, timeout: int = 20) -> list[NewsItem]:
    import requests

    query = f'"{short}" stock after:{start.isoformat()} before:{(end + timedelta(days=1)).isoformat()}'
    try:
        r = requests.get(_google_url(query, ticker), timeout=timeout,
                         headers={"User-Agent": "Mozilla/5.0 (stockdesk research tool)"})
        r.raise_for_status()
    except Exception as e:
        log.warning("Google News unavailable: %s", e)
        return []
    return parse_rss(r.text)


def yahoo_items(raw: list[dict]) -> list[NewsItem]:
    out = []
    for n in raw:
        c = n.get("content") or n
        title = (c.get("title") or "").strip()
        pub = c.get("pubDate") or c.get("displayTime")
        if not title or not pub:
            continue
        try:
            dt = datetime.fromisoformat(pub.replace("Z", "+00:00")).astimezone(timezone.utc)
        except ValueError:
            continue
        url = ((c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url") or "")
        out.append(NewsItem(title=title, published=dt, source=(c.get("provider") or {}).get("displayName", "Yahoo"),
                            url=url, origin="yahoo"))
    return out


def dedupe(items: list[NewsItem]) -> list[NewsItem]:
    seen: dict[str, NewsItem] = {}
    for it in sorted(items, key=lambda x: x.published):
        key = _norm(it.title)[:60]
        if key and key not in seen:
            seen[key] = it
    return list(seen.values())


def collect(ticker: str, short: str, as_of: date, provider=None, store=None, cfg: Settings | None = None,
            fetch: bool = True) -> list[NewsItem]:
    """Relevant headlines in [as_of - news_days, as_of], newest first, with word-list tone.

    Sources: the archive in the database, Google News for that window (when `fetch`), Yahoo's feed for live runs,
    or the sample provider's headlines for .DEMO tickers."""
    cfg = cfg or default_settings
    start = as_of - timedelta(days=cfg.news_days)
    items: list[NewsItem] = []
    if store is not None:
        items += store.news_between(ticker, start, as_of)
    if provider is not None and getattr(provider, "offline", False):
        items += provider.news_items(ticker)
    elif fetch:
        items += google_news(short, ticker, start, as_of)
        if provider is not None and as_of >= date.today() - timedelta(days=3):
            items += yahoo_items(provider.news(ticker))
    lo = datetime.combine(start, datetime.min.time(), tzinfo=timezone.utc)
    hi = datetime.combine(as_of, datetime.max.time(), tzinfo=timezone.utc)
    items = [i for i in items if lo <= i.published <= hi and relevant(i.title, short, ticker)]
    items = dedupe(items)
    for it in items:
        it.tone = tone(it.title)
    if store is not None:
        store.save_news(ticker, items)
    return spread(items, cfg.max_headlines)


def spread(items: list[NewsItem], n: int) -> list[NewsItem]:
    """Up to n headlines, newest first, spread over the whole window: a burst of stories on one day (a results
    day, a sector sell-off) must not crowd out the rest of the month. Round-robin over days, newest first."""
    by_day: dict = {}
    for it in sorted(items, key=lambda x: x.published, reverse=True):
        by_day.setdefault(it.published.date(), []).append(it)
    picked: list[NewsItem] = []
    while len(picked) < n and any(by_day.values()):
        for day in sorted(by_day, reverse=True):
            if by_day[day] and len(picked) < n:
                picked.append(by_day[day].pop(0))
    return sorted(picked, key=lambda x: x.published, reverse=True)
