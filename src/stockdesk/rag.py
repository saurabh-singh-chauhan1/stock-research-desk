"""Hybrid retrieval over filings, annual reports, call transcripts and the news archive.

- Dense: fastembed (local ONNX model, no API quota) vectors stored in Qdrant. Qdrant runs in local file mode
  (data/qdrant, no server); set STOCKDESK_QDRANT_URL to use a Qdrant server instead (needed if the CLI and the
  Streamlit app index at the same time, because local mode locks its folder).
- Sparse: BM25 over the same chunks (exact terms such as "deferred revenue" or "FY26").
- Fusion: Reciprocal Rank Fusion. Every search is filtered by ticker and by publication date <= as_of, so a
  replay of a past date never sees a document published later.

Chunks are indexed once (ids are derived from the content), so re-running research doesn't re-embed anything.
"""

from __future__ import annotations

import atexit
import hashlib
import logging
import os
import re
import threading
import uuid
from dataclasses import dataclass
from datetime import date

from rank_bm25 import BM25Okapi

from .config import Settings, settings as default_settings
from .filings import Document

log = logging.getLogger(__name__)

COLLECTION = "stockdesk_docs"
_TOKEN = re.compile(r"[a-z0-9][a-z0-9&.\-]*")
_STOP = set("a an and are as at be by for from has have in is it its of on or that the this to was were will with we "
            "our us they their which these those such may could would can also other than not".split())


def tokenize(text: str) -> list[str]:
    return [t.strip(".-") for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


@dataclass
class Chunk:
    id: str
    ticker: str
    kind: str
    title: str
    section: str
    date: str  # ISO
    source: str
    text: str

    @property
    def label(self) -> str:
        parts = [self.kind, self.title if self.kind not in self.title else "", self.section]
        return " · ".join(p for p in parts if p)


def chunk_document(doc: Document, size: int = 1100, overlap: int = 150) -> list[Chunk]:
    """Paragraph-aware chunks of about `size` characters with a little overlap."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", doc.text) if p.strip()]
    pieces, buf = [], ""
    for p in paras:
        while len(p) > size:  # very long paragraph: cut at a sentence end
            cut = p.rfind(". ", 0, size)
            cut = cut + 1 if cut > size // 2 else size
            if buf:
                pieces.append(buf)
                buf = ""
            pieces.append(p[:cut].strip())
            p = p[cut:].strip()
        if buf and len(buf) + len(p) + 2 > size:
            pieces.append(buf)
            buf = buf[-overlap:].split(" ", 1)[-1] + "\n" if overlap else ""
        buf += p + "\n\n"
    if buf.strip():
        pieces.append(buf.strip())
    out = []
    for i, text in enumerate(pieces):
        if len(text.split()) < 30:  # headings and table fragments retrieve badly
            continue
        cid = str(uuid.UUID(hashlib.md5(f"{doc.key}|{i}|{text[:200]}".encode()).hexdigest()))
        out.append(Chunk(id=cid, ticker=doc.ticker, kind=doc.kind, title=doc.title, section=doc.section,
                         date=doc.date.isoformat(), source=doc.source, text=text))
    return out


# --------------------------------------------------------------------------- embeddings
class Embedder:
    _lock = threading.Lock()
    _models: dict[str, object] = {}

    def __init__(self, cfg: Settings):
        self.name = cfg.embed_model
        self.cache_dir = cfg.models_dir

    def _model(self):
        with self._lock:
            if self.name not in self._models:
                os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
                from fastembed import TextEmbedding

                self.cache_dir.mkdir(parents=True, exist_ok=True)
                self._models[self.name] = TextEmbedding(model_name=self.name, cache_dir=str(self.cache_dir))
            return self._models[self.name]

    def passages(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model().passage_embed(texts)]

    def query(self, text: str) -> list[float]:
        return next(iter(self._model().query_embed([text]))).tolist()

    @property
    def dim(self) -> int:
        return len(self.query("dimension probe"))


# --------------------------------------------------------------------------- index
class DocIndex:
    """All chunks for all tickers. Dense search via Qdrant; BM25 computed per (ticker, as_of) view."""

    _clients: dict[str, object] = {}
    _client_lock = threading.Lock()

    def __init__(self, cfg: Settings | None = None, dense: bool | None = None):
        self.cfg = cfg or default_settings
        self.dense = (self.cfg.retrieval == "hybrid") if dense is None else dense
        self.embedder = Embedder(self.cfg) if self.dense else None
        self._client = None
        self._mem: dict[str, Chunk] = {}  # every chunk known in this process (for BM25 and the payload view)

    # -- qdrant
    def client(self):
        if self._client is not None:
            return self._client
        from qdrant_client import QdrantClient

        key = self.cfg.qdrant_url or str(self.cfg.qdrant_path.resolve())
        with self._client_lock:
            if key not in self._clients:
                if self.cfg.qdrant_url:
                    self._clients[key] = QdrantClient(url=self.cfg.qdrant_url)
                else:
                    self.cfg.qdrant_path.mkdir(parents=True, exist_ok=True)
                    self._clients[key] = QdrantClient(path=str(self.cfg.qdrant_path))
                atexit.register(self._clients[key].close)
            self._client = self._clients[key]
        return self._client

    def _ensure_collection(self) -> None:
        from qdrant_client import models

        c = self.client()
        if not c.collection_exists(COLLECTION):
            c.create_collection(COLLECTION, vectors_config=models.VectorParams(
                size=self.embedder.dim, distance=models.Distance.COSINE))
            if self.cfg.qdrant_url:  # local mode has no payload indexes
                c.create_payload_index(COLLECTION, "ticker", models.PayloadSchemaType.KEYWORD)

    def add(self, docs: list[Document]) -> int:
        """Index documents; returns how many new chunks were embedded."""
        chunks = [c for d in docs for c in chunk_document(d)]
        for c in chunks:
            self._mem[c.id] = c
        if not self.dense or not chunks:
            return 0
        try:
            from qdrant_client import models

            self._ensure_collection()
            c = self.client()
            existing = {str(p.id) for p in c.retrieve(COLLECTION, ids=[x.id for x in chunks], with_payload=False)}
            new = [x for x in chunks if x.id not in existing]
            for i in range(0, len(new), 64):
                batch = new[i: i + 64]
                vecs = self.embedder.passages([f"{x.label}\n{x.text}" for x in batch])
                c.upsert(COLLECTION, points=[models.PointStruct(id=x.id, vector=v, payload=x.__dict__)
                                             for x, v in zip(batch, vecs)])
            return len(new)
        except Exception as e:
            log.warning("Vector index unavailable (%s); using BM25 only.", e)
            self.dense = False
            return 0

    def _view(self, ticker: str, as_of: date) -> list[Chunk]:
        cutoff = as_of.isoformat()
        return [c for c in self._mem.values() if c.ticker == ticker.upper() and c.date <= cutoff]

    def search(self, query: str, ticker: str, as_of: date, k: int = 4, kinds: tuple[str, ...] = ()) -> list[Chunk]:
        view = [c for c in self._view(ticker, as_of) if not kinds or c.kind in kinds]
        if not view:
            return []
        fused: dict[str, float] = {}
        docs = [tokenize(f"{c.label} {c.text}") or ["_"] for c in view]
        q = tokenize(query)
        scores = BM25Okapi(docs).get_scores(q)
        # BM25's idf goes to zero or below for tiny views (one or two documents): require word overlap instead
        qs = set(q)
        matching = [i for i in range(len(view)) if qs & set(docs[i])]
        ranked = sorted(matching, key=lambda i: (scores[i], len(qs & set(docs[i]))), reverse=True)
        for pos, i in enumerate(ranked[:30]):
            fused[view[i].id] = 1 / (60 + pos + 1)
        if self.dense:
            try:
                from qdrant_client import models

                must = [models.FieldCondition(key="ticker", match=models.MatchValue(value=ticker.upper()))]
                hits = self.client().query_points(COLLECTION, query=self.embedder.query(query), limit=60,
                                                  query_filter=models.Filter(must=must), with_payload=False).points
                allowed = {c.id for c in view}  # the date and kind cut-offs are applied here, exactly
                for pos, h in enumerate(h for h in hits if str(h.id) in allowed):
                    fused[str(h.id)] = fused.get(str(h.id), 0) + 1 / (60 + pos + 1)
            except Exception as e:
                log.warning("Dense search failed (%s); BM25 only for this query.", e)
        by_id = {c.id: c for c in view}
        return [by_id[i] for i, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True)[:k]]


# Questions each agent asks the documents. Retrieved passages become D-facts everyone can cite.
ROLE_QUERIES = {
    "fundamentals": ["revenue growth drivers and segment performance", "operating margin outlook cost pressures",
                     "guidance for the next fiscal year", "capital allocation buybacks dividends debt"],
    "news": ["recent developments acquisitions partnerships contracts", "management commentary on demand"],
    "risk": ["principal risk factors that could adversely affect the business", "competition and regulatory risks",
             "currency interest rate and market risk exposure"],
}


def retrieve_for_roles(index: DocIndex, ticker: str, as_of: date, k: int = 3) -> dict[str, list[Chunk]]:
    out: dict[str, list[Chunk]] = {}
    seen: set[str] = set()
    for role, queries in ROLE_QUERIES.items():
        picked: list[Chunk] = []
        for q in queries:
            for c in index.search(q, ticker, as_of, k=k + 2):
                sig = " ".join(tokenize(c.text)[:25])  # the 10-K and the 10-Q often repeat a paragraph
                if c.id not in seen and sig not in seen and len(picked) < k * 2:
                    seen.update((c.id, sig))
                    picked.append(c)
        out[role] = picked
    return out
