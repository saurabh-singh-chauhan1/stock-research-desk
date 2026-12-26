"""Documents for retrieval: SEC filings and your own files.

- SEC EDGAR (US tickers, free, no key): the latest 10-K and 10-Q filed on or before the research date. Only the
  sections that matter for research are kept: Business, Risk Factors, MD&A and market-risk disclosures.
- Your files: data/docs/<TICKER>/*.pdf|.md|.txt - annual reports, earnings-call transcripts, SEBI filings,
  broker notes. Put a date in the file name (2025-07-18 or FY2025) so point-in-time replays only see what had
  been published by then.

SEC asks automated clients to identify themselves (User-Agent). The default names this tool; set
STOCKDESK_SEC_USER_AGENT to your own "Name email" if SEC refuses requests.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path

from .config import Settings, settings as default_settings
from .market import DiskCache

log = logging.getLogger(__name__)


@dataclass
class Document:
    ticker: str
    kind: str  # 10-K | 10-Q | annual report | call transcript | filing | document
    title: str
    date: date  # publication / filing date
    source: str  # URL or file path
    text: str
    section: str = ""

    @property
    def key(self) -> str:
        return f"{self.ticker}|{self.kind}|{self.title}|{self.section}|{self.date.isoformat()}"


# --------------------------------------------------------------------------- HTML -> text
class _Text(HTMLParser):
    BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "section"}
    SKIP = {"script", "style", "ix:header", "head"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")
        elif tag == "td":
            self.parts.append(" | ")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    p = _Text()
    p.feed(html)
    text = "".join(p.parts).replace("\xa0", " ")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"( ?\| ?)+\n", "\n", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


# Section boundaries. A filing's table of contents also lists these headings, so the longest span wins.
SECTIONS = {
    "10-K": [("Business", r"item\s*1\.?\s*business", r"item\s*1a\.?\s*risk\s*factors"),
             ("Risk Factors", r"item\s*1a\.?\s*risk\s*factors", r"item\s*1b\.?|item\s*1c\.?|item\s*2\.?\s*properties"),
             ("MD&A", r"item\s*7\.?\s*management.s\s*discussion", r"item\s*7a\.?|item\s*8\.?\s*financial"),
             ("Market Risk", r"item\s*7a\.?\s*quantitative", r"item\s*8\.?\s*financial")],
    "10-Q": [("MD&A", r"item\s*2\.?\s*management.s\s*discussion", r"item\s*3\.?\s*quantitative|item\s*4\.?\s*controls"),
             ("Risk Factors", r"item\s*1a\.?\s*risk\s*factors", r"item\s*2\.?\s*unregistered|item\s*5\.?|item\s*6\.?\s*exhibits")],
}
MAX_SECTION_CHARS = 60_000


def extract_sections(text: str, form: str) -> dict[str, str]:
    out = {}
    for name, start_re, end_re in SECTIONS.get(form, []):
        best = ""
        for m in re.finditer(start_re, text, flags=re.I):
            end = re.search(end_re, text[m.end():], flags=re.I)
            span = text[m.start(): m.end() + end.start()] if end else text[m.start(): m.start() + MAX_SECTION_CHARS]
            if len(span) > len(best):
                best = span
        if len(best) > 500:
            out[name] = best[:MAX_SECTION_CHARS]
    return out


# --------------------------------------------------------------------------- SEC EDGAR
class SecClient:
    def __init__(self, cfg: Settings | None = None):
        self.cfg = cfg or default_settings
        self.cache = DiskCache(self.cfg.market_cache_dir / "sec", 24 * 7)

    def _get(self, url: str, text: bool = True):
        import requests

        r = requests.get(url, timeout=30, headers={"User-Agent": self.cfg.sec_user_agent,
                                                   "Accept-Encoding": "gzip, deflate"})
        if r.status_code == 403:
            raise PermissionError("SEC EDGAR refused the request: set STOCKDESK_SEC_USER_AGENT to "
                                  "'Your Name your@email' in .env (SEC's fair-access rule).")
        r.raise_for_status()
        return r.text if text else r.json()

    def cik(self, ticker: str) -> str | None:
        if "." in ticker or ticker.startswith("^"):
            return None  # not a US listing
        table = self.cache.cached("company_tickers", lambda: self._get(
            "https://www.sec.gov/files/company_tickers.json", text=False))
        for row in (table or {}).values():
            if row.get("ticker", "").upper() == ticker.upper():
                return f"{int(row['cik_str']):010d}"
        return None

    def latest_filings(self, cik: str, as_of: date, forms=("10-K", "10-Q")) -> list[dict]:
        sub = self.cache.cached(f"submissions-{cik}", lambda: self._get(
            f"https://data.sec.gov/submissions/CIK{cik}.json", text=False), ttl=24 * 3600)
        recent = (sub or {}).get("filings", {}).get("recent", {})
        rows = [dict(zip(recent.keys(), vals)) for vals in zip(*recent.values())] if recent else []
        out = []
        for form in forms:
            cands = [r for r in rows if r.get("form") == form and r.get("filingDate", "9999") <= as_of.isoformat()]
            if cands:
                out.append(max(cands, key=lambda r: r["filingDate"]))
        return out

    def documents(self, ticker: str, as_of: date) -> list[Document]:
        cik = self.cik(ticker)
        if not cik:
            return []
        docs = []
        for f in self.latest_filings(cik, as_of):
            acc = f["accessionNumber"].replace("-", "")
            url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/{f['primaryDocument']}"
            text = self.cache.cached(f"doc-{acc}", lambda u=url: html_to_text(self._get(u)), ttl=0)
            filed = datetime.strptime(f["filingDate"], "%Y-%m-%d").date()
            period = f.get("reportDate") or ""
            for section, body in extract_sections(text or "", f["form"]).items():
                docs.append(Document(ticker=ticker, kind=f["form"], title=f"{f['form']} for period {period}",
                                     date=filed, source=url, text=body, section=section))
        return docs


# --------------------------------------------------------------------------- your files
_DATE_RE = re.compile(r"(20\d{2})[-_.](\d{2})[-_.](\d{2})")
_FY_RE = re.compile(r"FY[-_ ]?(20\d{2}|\d{2})", re.I)


def _file_date(path: Path) -> date:
    m = _DATE_RE.search(path.stem)
    if m:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = _FY_RE.search(path.stem)
    if m:
        year = int(m.group(1)) if len(m.group(1)) == 4 else 2000 + int(m.group(1))
        return date(year, 6, 30)  # annual reports usually come out a few months after the fiscal year
    return datetime.fromtimestamp(path.stat().st_mtime).date()


def _kind(path: Path) -> str:
    s = path.stem.lower()
    if any(k in s for k in ("transcript", "concall", "earnings-call", "earnings_call", "call")):
        return "call transcript"
    if any(k in s for k in ("annual", "ar-", "ar_", "10-k", "integrated-report")):
        return "annual report"
    if any(k in s for k in ("sebi", "filing", "disclosure", "bse", "nse")):
        return "filing"
    return "document"


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    if path.suffix.lower() in (".html", ".htm"):
        return html_to_text(path.read_text(encoding="utf-8", errors="ignore"))
    return path.read_text(encoding="utf-8", errors="ignore")


def local_documents(ticker: str, folders: list[Path]) -> list[Document]:
    docs = []
    for folder in folders:
        d = folder / ticker.upper()
        if not d.is_dir():
            continue
        for path in sorted(d.iterdir()):
            if path.suffix.lower() not in (".pdf", ".md", ".txt", ".html", ".htm"):
                continue
            try:
                text = read_file(path)
            except Exception as e:
                log.warning("Could not read %s: %s", path, e)
                continue
            if text.strip():
                docs.append(Document(ticker=ticker.upper(), kind=_kind(path), title=path.stem, date=_file_date(path),
                                     source=str(path), text=text))
    return docs


def gather(ticker: str, as_of: date, cfg: Settings | None = None, fetch: bool = True) -> list[Document]:
    """Every document available for `ticker` that was published on or before `as_of`."""
    cfg = cfg or default_settings
    from .sample import SAMPLE_DOCS

    docs = local_documents(ticker, [cfg.docs_dir, SAMPLE_DOCS])
    if fetch and not ticker.upper().endswith(".DEMO"):
        try:
            docs += SecClient(cfg).documents(ticker, as_of)
        except Exception as e:
            log.warning("SEC filings unavailable for %s: %s", ticker, e)
    return [d for d in docs if d.date <= as_of]

