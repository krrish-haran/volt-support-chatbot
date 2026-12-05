"""Vector store over KB chunks, persisted per KB version (snapshot directory).

Two channels, fused at query time:
  dense   MiniLM sentence embeddings in a FAISS ``IndexFlatIP`` (exact inner-product search on
          normalised vectors = cosine similarity). Only source-language chunks are embedded:
          approved translations are rendered, never retrieved.
  sparse  TF-IDF (word + character n-grams) as a scipy sparse matrix.
score = dense_weight * dense_cosine + (1 - dense_weight) * sparse_cosine

With the plain ``tfidf`` embedder (or when the dense model is unavailable) only the
sparse channel is used. Files per version: chunks.json, embedder.pkl, matrix.npz and,
for the dense channel, dense.faiss.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from ..kb.documents import Chunk
from ..security.logging_setup import get_logger
from .embeddings import Embedder, HybridEmbedder, TfidfEmbedder

log = get_logger("index")
_SPARSE_CACHE: dict = {}


def search_text(chunk: Chunk) -> str:
    """Text used for retrieval: titles carry topic words ("Return Policy") that the body may omit."""
    return chunk.text if chunk.answer_text else f"{chunk.title}\n{chunk.text}"


def _is_source(chunk: Chunk) -> bool:
    return chunk.metadata.get("language", "en") == "en"


class VectorIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder, matrix=None, faiss_index=None):
        self.chunks = chunks
        self.embedder = embedder
        self.matrix = matrix
        self.faiss_index = faiss_index

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> "VectorIndex":
        texts = [search_text(c) for c in chunks]
        if not texts:
            raise ValueError("cannot build an index with no chunks")
        # vocabulary/IDF come from the source-language documents only: translations are rendered,
        # never retrieved, and must not shift term weights for the English pivot queries
        source = [t for t, c in zip(texts, chunks, strict=True) if _is_source(c)]
        # the sparse channel is a pure function of the texts: a rebuild of an unchanged knowledge base (a new
        # version with the same content, restarts in one process) reuses the fitted vectorisers and matrix
        key = hashlib.sha256("\x1e".join(texts).encode("utf-8") + b"|" + "\x1e".join(source).encode("utf-8")).hexdigest()
        target = embedder.sparse if isinstance(embedder, HybridEmbedder) else embedder
        cached = _SPARSE_CACHE.get((key, type(target).__name__))
        if cached is not None and isinstance(target, TfidfEmbedder):
            target.word, target.char = cached[0].word, cached[0].char
            matrix = cached[1]
        else:
            embedder.fit(source or texts)
            matrix = embedder.embed(texts)
            if isinstance(target, TfidfEmbedder):
                if len(_SPARSE_CACHE) >= 4:
                    _SPARSE_CACHE.pop(next(iter(_SPARSE_CACHE)))
                _SPARSE_CACHE[(key, type(target).__name__)] = (target, matrix)
        faiss_index = None
        if isinstance(embedder, HybridEmbedder) and embedder.dense_available:
            faiss_index = cls._build_faiss(chunks, texts, embedder)
        return cls(chunks, embedder, matrix, faiss_index)

    @staticmethod
    def _build_faiss(chunks, texts, embedder: HybridEmbedder):
        import faiss
        dim = embedder.dense.dim
        vectors = np.zeros((len(texts), dim), dtype=np.float32)
        src_idx = [i for i, c in enumerate(chunks) if _is_source(c)]
        if src_idx:
            vectors[src_idx] = embedder.dense.encode([texts[i] for i in src_idx])
            embedder.dense.persist([texts[i] for i in src_idx])
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)
        return index

    # ------------------------------------------------------------------ query
    @property
    def mode(self) -> str:
        """'hybrid' when the dense channel is in use, else 'tfidf' (decides the relevance threshold)."""
        if self.faiss_index is not None and isinstance(self.embedder, HybridEmbedder) \
                and self.embedder.dense_available:
            return "hybrid"
        return "tfidf"

    def _sparse_scores(self, query: str) -> np.ndarray:
        q = self.embedder.embed([query])
        scores = self.matrix @ q.T
        return scores.toarray().ravel() if sparse.issparse(scores) else np.asarray(scores).ravel()

    def _dense_scores(self, query: str) -> np.ndarray:
        q = self.embedder.dense.encode_query(query)
        n = self.faiss_index.ntotal
        sims, ids = self.faiss_index.search(q, n)
        out = np.zeros(n, dtype=np.float32)
        valid = ids[0] >= 0
        out[ids[0][valid]] = sims[0][valid]
        return np.clip(out, 0.0, None)

    def scores(self, query: str) -> np.ndarray:
        sparse_s = self._sparse_scores(query)
        if self.mode != "hybrid":
            return sparse_s
        w = float(self.embedder.dense_weight)
        return w * self._dense_scores(query) + (1.0 - w) * sparse_s

    def channel_scores(self, query: str) -> dict[str, np.ndarray]:
        """Per-channel scores (for the evaluation report and the UI's retrieval inspector)."""
        out = {"sparse": self._sparse_scores(query)}
        if self.mode == "hybrid":
            out["dense"] = self._dense_scores(query)
        return out

    def search(self, query: str, k: int = 50) -> list[tuple[Chunk, float]]:
        scores = self.scores(query)
        order = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]

    # ------------------------------------------------------------------ persistence
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "chunks.json", "w", encoding="utf-8") as fh:
            json.dump([c.to_dict() for c in self.chunks], fh, ensure_ascii=False)
        self.embedder.save(directory / "embedder.pkl")
        if sparse.issparse(self.matrix):
            sparse.save_npz(directory / "matrix.npz", self.matrix)
        else:
            np.save(directory / "matrix.npy", self.matrix)
        if self.faiss_index is not None:
            import faiss
            faiss.write_index(self.faiss_index, str(directory / "dense.faiss"))

    @classmethod
    def load(cls, directory: Path) -> "VectorIndex":
        with open(directory / "chunks.json", encoding="utf-8") as fh:
            chunks = [Chunk(**c) for c in json.load(fh)]
        embedder = Embedder.load(directory / "embedder.pkl")
        if (directory / "matrix.npz").exists():
            matrix = sparse.load_npz(directory / "matrix.npz")
        else:
            matrix = np.load(directory / "matrix.npy")
        faiss_index = None
        if (directory / "dense.faiss").exists() and isinstance(embedder, HybridEmbedder) and embedder.dense_available:
            import faiss
            faiss_index = faiss.read_index(str(directory / "dense.faiss"))
        elif isinstance(embedder, HybridEmbedder) and embedder.dense_available:
            # the version was built while the model was unavailable: add the dense channel now
            faiss_index = cls._build_faiss(chunks, [search_text(c) for c in chunks], embedder)
        return cls(chunks, embedder, matrix, faiss_index)
