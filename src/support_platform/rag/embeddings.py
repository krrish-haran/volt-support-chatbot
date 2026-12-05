"""Embedding providers.

* ``hybrid`` (default): dense sentence embeddings from ``sentence-transformers/all-MiniLM-L6-v2``
  (run through fastembed/ONNX when installed - no PyTorch, much faster to install and load - else sentence-transformers;
  (384 dimensions, normalised, so the inner product is cosine similarity; a BGE model, if configured, also gets
  its search instruction prefix on queries) **plus** a sparse TF-IDF channel (word 1-2-grams +
  character 3-5-grams). Dense vectors catch paraphrases ("keeps disconnecting" ~ "connection drops");
  the sparse channel keeps exact identifiers (VE-500, GW3-101, 1050MB/s) and
  spelling-noise tolerance. The dense vectors are stored in a FAISS index (rag/index.py).
  If the model can't be loaded (no internet on the first run, package missing) the
  embedder falls back to the sparse channel alone and says so in the logs; the
  relevance threshold for that mode is ``rag.min_relevance_tfidf``.
* ``tfidf``: the sparse channel only (fully offline, deterministic).
* ``sentence_transformers``: the dense channel only.

Dense vectors are cached by text hash - in memory for the process and on disk in
the data directory - so incremental KB updates only embed new or changed chunks.
"""
from __future__ import annotations

import hashlib
import pickle
import threading
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from ..security.logging_setup import get_logger

log = get_logger("embeddings")
DEFAULT_DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# BGE models are trained with this instruction in front of short search queries (passages get no prefix)
QUERY_INSTRUCTIONS = {"BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
                      "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: "}

SEED_CACHE = Path(__file__).resolve().parents[3] / "assets" / "embedding_cache_minilm.npz"
_MODELS: dict[str, object] = {}
_MODEL_LOCK = threading.Lock()
_VECTORS: dict[str, np.ndarray] = {}      # process-wide cache: sha256(model|text) -> vector


def load_dense_model(model_name: str):
    """One shared model instance per process (loading takes a few seconds). Returns None if unavailable."""
    with _MODEL_LOCK:
        if model_name in _MODELS:
            return _MODELS[model_name]
        try:
            import os
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            model = _FastEmbedModel(model_name)          # ONNX, ~25 MB install, no PyTorch - fast start
            log.info("dense embeddings: %s via fastembed (ONNX)", model_name)
        except Exception as fe_exc:  # noqa: BLE001
            try:
                from sentence_transformers import SentenceTransformer  # optional dependency (pulls in PyTorch)
                model = SentenceTransformer(model_name)
                log.info("dense embeddings: %s via sentence-transformers", model_name)
            except Exception as exc:  # noqa: BLE001 - any failure means "run without the dense channel"
                log.warning("dense embedding model %s unavailable (fastembed: %s; sentence-transformers: %s); "
                            "using TF-IDF only", model_name, fe_exc, exc)
                model = None
        _MODELS[model_name] = model
        return model


class _FastEmbedModel:
    """fastembed (ONNX Runtime) wrapper exposing the small part of the SentenceTransformer API we use.
    Same weights as sentence-transformers/all-MiniLM-L6-v2, so the vectors match (cosine 1.0 in our check)."""

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding  # optional dependency
        self._m = TextEmbedding(model_name=model_name)
        self._dim = len(next(iter(self._m.embed(["dimension probe"]))))

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def encode(self, texts, normalize_embeddings: bool = True, batch_size: int = 64, show_progress_bar: bool = False):
        vecs = np.asarray(list(self._m.embed(list(texts), batch_size=batch_size)), dtype=np.float32)
        if normalize_embeddings and len(vecs):
            vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
        return vecs


def faiss_available() -> bool:
    try:
        import faiss  # noqa: F401
        return True
    except ImportError:
        log.warning("faiss-cpu is not installed; using TF-IDF only")
        return False


def _key(model_name: str, text: str) -> str:
    return hashlib.sha256(f"{model_name}|{text}".encode("utf-8")).hexdigest()


class Embedder:
    name = "base"

    def fit(self, texts: list[str]) -> None: ...

    def embed(self, texts: list[str]):
        raise NotImplementedError

    def save(self, path: Path) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: Path) -> "Embedder":
        # Only ever loads files this system wrote into its own data directory.
        with open(path, "rb") as fh:
            return pickle.load(fh)


class TfidfEmbedder(Embedder):
    name = "tfidf"

    def __init__(self):
        self.word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1,
                                    token_pattern=r"(?u)\b\w+\b", lowercase=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)

    def fit(self, texts: list[str]) -> None:
        self.word.fit(texts)
        self.char.fit(texts)

    def embed(self, texts: list[str]):
        w = self.word.transform(texts)
        c = self.char.transform(texts)
        return normalize(sparse.hstack([w * 0.6, c * 0.4]).tocsr())


class DenseEncoder:
    """sentence-transformers encoder with a text-hash cache (memory + optional disk file)."""

    def __init__(self, model_name: str = DEFAULT_DENSE_MODEL, cache_file: Path | None = None):
        self.model_name = model_name
        self.cache_file = cache_file
        self._disk_loaded = False

    @property
    def available(self) -> bool:
        return load_dense_model(self.model_name) is not None

    @property
    def dim(self) -> int:
        model = load_dense_model(self.model_name)
        if model is None:
            return 0
        getter = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
        return int(getter())

    def _load_disk(self) -> None:
        if self._disk_loaded:
            return
        # 1) the pre-computed vectors shipped with the project for the bundled knowledge base (keyed by
        #    sha256(model|text), so a changed chunk simply misses and is embedded fresh) - first start in seconds
        # 2) this installation's own cache in the data directory
        for f in (SEED_CACHE, self.cache_file):
            if not f or not Path(f).exists():
                continue
            try:
                data = np.load(f, allow_pickle=False)
                for k, v in zip(data["keys"], data["vectors"], strict=True):
                    _VECTORS.setdefault(str(k), v.astype(np.float32))
            except Exception as exc:  # noqa: BLE001 - a broken cache is rebuilt, never fatal
                log.warning("embedding cache %s unreadable (%s); rebuilding", f, exc)
        self._disk_loaded = True

    def _save_disk(self, keys: list[str]) -> None:
        if not self.cache_file:
            return
        try:
            Path(self.cache_file).parent.mkdir(parents=True, exist_ok=True)
            known = [k for k in keys if k in _VECTORS]
            if known:
                np.savez(self.cache_file, keys=np.array(known), vectors=np.vstack([_VECTORS[k] for k in known]))
        except OSError as exc:
            log.warning("could not write embedding cache: %s", exc)

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode([QUERY_INSTRUCTIONS.get(self.model_name, "") + text])

    def encode(self, texts: list[str]) -> np.ndarray:
        model = load_dense_model(self.model_name)
        if model is None:
            raise RuntimeError("dense model unavailable")
        self._load_disk()
        keys = [_key(self.model_name, t) for t in texts]
        todo = [(k, t) for k, t in zip(keys, texts, strict=True) if k not in _VECTORS]
        if todo:
            vecs = model.encode([t for _, t in todo], normalize_embeddings=True, batch_size=64,
                                show_progress_bar=False)
            for (k, _), v in zip(todo, vecs, strict=True):
                _VECTORS[k] = np.asarray(v, dtype=np.float32)
        return np.vstack([_VECTORS[k] for k in keys]) if keys else np.zeros((0, self.dim), dtype=np.float32)

    def persist(self, texts: list[str]) -> None:
        self._save_disk([_key(self.model_name, t) for t in texts])


class HybridEmbedder(Embedder):
    """Sparse TF-IDF + dense MiniLM. The index (rag/index.py) keeps the two channels separately and
    fuses their cosine scores: ``dense_weight * dense + (1 - dense_weight) * sparse``."""
    name = "hybrid"

    def __init__(self, model_name: str = DEFAULT_DENSE_MODEL, dense_weight: float = 0.65,
                 cache_file: Path | None = None):
        self.sparse = TfidfEmbedder()
        self.dense = DenseEncoder(model_name, cache_file)
        self.dense_weight = dense_weight

    @property
    def dense_available(self) -> bool:
        return self.dense.available and faiss_available()

    @property
    def mode(self) -> str:
        return "hybrid" if self.dense_available else "tfidf"

    def fit(self, texts: list[str]) -> None:
        self.sparse.fit(texts)

    def embed(self, texts: list[str]):
        return self.sparse.embed(texts)


class SentenceTransformerEmbedder(HybridEmbedder):
    """Dense channel only (sparse weight 0)."""
    name = "sentence_transformers"

    def __init__(self, model_name: str = DEFAULT_DENSE_MODEL, cache_file: Path | None = None):
        super().__init__(model_name, dense_weight=1.0, cache_file=cache_file)


def make_embedder(provider: str, model_name: str | None = None, dense_weight: float = 0.65,
                  cache_file: Path | None = None) -> Embedder:
    if provider == "hybrid":
        return HybridEmbedder(model_name or DEFAULT_DENSE_MODEL, dense_weight, cache_file)
    if provider == "sentence_transformers":
        return SentenceTransformerEmbedder(model_name or DEFAULT_DENSE_MODEL, cache_file)
    if provider == "tfidf":
        return TfidfEmbedder()
    raise ValueError(f"unknown embeddings provider {provider}")
