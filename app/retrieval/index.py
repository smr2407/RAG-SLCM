"""Per-course hybrid index: BM25 + dense vectors, fused with Reciprocal Rank Fusion.

Pipeline for a query:
    BM25 top-N  ─┐
                 ├─ RRF fusion ─> (optional cross-encoder rerank) ─> (optional MMR diversity) ─> top-k
    Dense top-N ─┘

Vectors are persisted per course in `data/indexes/<course_id>.npz`; BM25 is
rebuilt in memory on load (milliseconds for course-sized corpora).
"""
from __future__ import annotations

import logging
import os
import random
import threading
from dataclasses import dataclass, field

import numpy as np

from .. import db
from ..config import settings
from ..ingestion.chunker import contextualize
from .bm25 import BM25, tokenize
from .embeddings import get_embedder, get_reranker

log = logging.getLogger(__name__)
RRF_K = 60


@dataclass
class Hit:
    chunk: dict
    score: float                     # fused score, normalised to ~[0, 1]
    lexical: float = 0.0             # raw BM25
    semantic: float | None = None    # cosine similarity (if dense enabled)
    coverage: float = 0.0            # fraction of query terms present in the chunk
    tag: str = ""                    # citation tag, e.g. "S1"

    def to_source(self) -> dict:
        c = self.chunk
        pages = f"{c['page_start']}" if c["page_start"] == c["page_end"] else f"{c['page_start']}–{c['page_end']}"
        return {
            "tag": self.tag,
            "chunk_id": c["id"],
            "document_id": c["document_id"],
            "filename": c["filename"],
            "pages": pages,
            "unit_label": c.get("unit_kind") or "page",
            "heading": c["heading"],
            "text": c["text"],
            "score": round(self.score, 4),
        }


@dataclass
class CourseIndex:
    course_id: str
    chunks: list[dict] = field(default_factory=list)
    vectors: np.ndarray | None = None
    bm25: BM25 | None = None

    # ------------------------------------------------------------------ build
    @classmethod
    def load(cls, course_id: str) -> "CourseIndex":
        rows = db.query(
            """SELECT c.*, d.filename, d.kind AS doc_kind, d.unit_kind FROM chunks c
               JOIN documents d ON d.id = c.document_id
               WHERE c.course_id = ? AND d.status = 'ready' ORDER BY d.created_at, c.ord""",
            (course_id,),
        )
        idx = cls(course_id=course_id, chunks=rows)
        texts = [contextualize(r["filename"], r["heading"], r["text"]) for r in rows]
        idx.bm25 = BM25(texts) if rows else None
        idx.vectors = idx._load_vectors(texts)
        return idx

    def _vector_path(self):
        return settings.indexes_dir / f"{self.course_id}.npz"

    def _load_vectors(self, texts: list[str]) -> np.ndarray | None:
        embedder = get_embedder()
        if embedder is None or not self.chunks:
            return None
        stored: dict[str, np.ndarray] = {}
        path = self._vector_path()
        if path.exists():
            try:
                data = np.load(path, allow_pickle=False)
                if data["vecs"].shape[1] == embedder.dim and str(data["model"]) == embedder.name:
                    stored = dict(zip(data["ids"].tolist(), data["vecs"]))
            except Exception as exc:  # corrupted / old format -> rebuild
                log.warning("Rebuilding vector file for %s: %s", self.course_id, exc)
        ids = [c["id"] for c in self.chunks]
        missing = [i for i, cid in enumerate(ids) if cid not in stored]
        if missing:  # self-healing: embed anything not yet embedded
            vecs = embedder.embed_documents([texts[i] for i in missing])
            for i, v in zip(missing, vecs):
                stored[ids[i]] = v
            self._save(ids, np.stack([stored[i] for i in ids]), embedder.name)
        return np.stack([stored[i] for i in ids]).astype(np.float32)

    def _save(self, ids: list[str], vecs: np.ndarray, model: str) -> None:
        # Write to a temp file then rename, so a crash never leaves a half-written index.
        path = self._vector_path()
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, ids=np.array(ids), vecs=vecs, model=np.array(model))
        try:
            os.replace(tmp, path)
        except OSError as exc:  # e.g. Windows file lock: keep working from memory
            log.warning("Could not save vectors for %s (%s); they will be recomputed next time", self.course_id, exc)
            tmp.unlink(missing_ok=True)

    # ------------------------------------------------------------------ search
    def _mask(self, doc_ids: list[str] | None, kinds: tuple[str, ...] | None) -> np.ndarray:
        mask = np.ones(len(self.chunks), dtype=bool)
        if doc_ids:
            allowed = set(doc_ids)
            mask &= np.array([c["document_id"] in allowed for c in self.chunks])
        if kinds:
            mask &= np.array([c["doc_kind"] in kinds for c in self.chunks])
        return mask

    def search(
        self,
        query: str,
        k: int | None = None,
        doc_ids: list[str] | None = None,
        kinds: tuple[str, ...] | None = ("material", "syllabus"),
        diverse: bool = False,
        pool: int = 50,
    ) -> list[Hit]:
        k = k or settings.top_k
        if not self.chunks or not query.strip():
            return []
        mask = self._mask(doc_ids, kinds)
        if not mask.any():
            return []

        fused: dict[int, float] = {}
        lex = np.array(self.bm25.scores(query)) if self.bm25 else np.zeros(len(self.chunks))
        lex_masked = np.where(mask, lex, -1)
        for rank, i in enumerate(np.argsort(-lex_masked)[:pool]):
            if lex_masked[i] <= 0:
                break
            fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + rank + 1)

        sem = None
        embedder = get_embedder()
        if self.vectors is not None and embedder is not None:
            q = embedder.embed_query(query)
            sem = self.vectors @ q
            sem_masked = np.where(mask, sem, -2)
            for rank, i in enumerate(np.argsort(-sem_masked)[:pool]):
                if sem_masked[i] <= -2:
                    break
                fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + rank + 1)

        if not fused:
            return []
        max_possible = 2.0 / (RRF_K + 1) if sem is not None else 1.0 / (RRF_K + 1)
        qtok = set(tokenize(query))
        ranked = sorted(fused.items(), key=lambda kv: -kv[1])[: max(pool, k * 4)]
        hits = []
        for i, s in ranked:
            ctok = set(tokenize(self.chunks[i]["heading"] + " " + self.chunks[i]["text"]))
            hits.append(
                Hit(
                    chunk=self.chunks[i],
                    score=s / max_possible,
                    lexical=float(lex[i]),
                    semantic=float(sem[i]) if sem is not None else None,
                    coverage=len(qtok & ctok) / len(qtok) if qtok else 0.0,
                )
            )

        reranker = get_reranker()
        if reranker is not None:
            top = hits[:30]
            scores = reranker.score(query, [h.chunk["text"] for h in top])
            order = np.argsort(-np.array(scores))
            hits = [top[i] for i in order] + hits[30:]

        if diverse:
            hits = self._mmr(hits, k)
        else:
            hits = hits[:k]
        for n, h in enumerate(hits, start=1):
            h.tag = f"S{n}"
        return hits

    def _mmr(self, hits: list[Hit], k: int, lam: float = 0.7) -> list[Hit]:
        """Maximal Marginal Relevance: trade relevance for coverage (used by generators)."""
        if len(hits) <= k:
            return hits
        pos = {c["id"]: i for i, c in enumerate(self.chunks)}

        def sim(a: Hit, b: Hit) -> float:
            if self.vectors is not None:
                return float(self.vectors[pos[a.chunk["id"]]] @ self.vectors[pos[b.chunk["id"]]])
            ta, tb = set(tokenize(a.chunk["text"])), set(tokenize(b.chunk["text"]))
            return len(ta & tb) / (len(ta | tb) or 1)

        chosen = [hits[0]]
        rest = hits[1:]
        while rest and len(chosen) < k:
            best = max(rest, key=lambda h: lam * h.score - (1 - lam) * max(sim(h, c) for c in chosen))
            chosen.append(best)
            rest.remove(best)
        return chosen

    # ------------------------------------------------------------------ sampling
    def sample(self, n: int, doc_ids: list[str] | None = None, seed: int | None = None,
               kinds: tuple[str, ...] = ("material",)) -> list[dict]:
        """Stratified sample across documents and positions (for whole-syllabus coverage)."""
        mask = self._mask(doc_ids, kinds)
        pool = [c for c, m in zip(self.chunks, mask) if m and c["words"] >= 20]
        if len(pool) <= n:
            return pool
        rng = random.Random(seed)
        by_doc: dict[str, list[dict]] = {}
        for c in pool:
            by_doc.setdefault(c["document_id"], []).append(c)
        out: list[dict] = []
        docs = list(by_doc.values())
        per = max(1, n // len(docs))
        for chunks in docs:
            step = max(1, len(chunks) // per)
            picks = chunks[rng.randrange(step)::step][:per]
            out.extend(picks)
        remaining = [c for c in pool if c not in out]
        rng.shuffle(remaining)
        out.extend(remaining[: max(0, n - len(out))])
        return out[:n]

    def stats(self) -> dict:
        return {
            "chunks": len(self.chunks),
            "dense": self.vectors is not None,
            "embedding_model": get_embedder().name if get_embedder() else None,
        }


class IndexManager:
    def __init__(self) -> None:
        self._cache: dict[str, CourseIndex] = {}
        self._lock = threading.Lock()

    def get(self, course_id: str) -> CourseIndex:
        idx = self._cache.get(course_id)
        if idx is None:
            with self._lock:
                idx = self._cache.get(course_id)
                if idx is None:
                    idx = CourseIndex.load(course_id)
                    self._cache[course_id] = idx
        return idx

    def invalidate(self, course_id: str) -> None:
        self._cache.pop(course_id, None)

    def drop(self, course_id: str) -> None:
        self.invalidate(course_id)
        path = settings.indexes_dir / f"{course_id}.npz"
        if path.exists():
            path.unlink()


indexes = IndexManager()


def confidence(hits: list[Hit]) -> float:
    """A 0..1 grounding signal for the best hit (shown in the UI, used to warn the student)."""
    if not hits:
        return 0.0
    top = hits[0]
    sem = 0.0
    if top.semantic is not None:
        # bge cosine similarities live in a compressed band (~0.45 irrelevant .. ~0.85 exact).
        sem = min(1.0, max(0.0, (top.semantic - 0.5) / 0.3))
    return round(max(top.coverage, sem), 3)
