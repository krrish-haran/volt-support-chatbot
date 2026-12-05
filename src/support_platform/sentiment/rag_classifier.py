"""Retrieval-augmented sentiment: the customer's mood is read the way the assistant answers questions - by
retrieving the most similar labelled examples and letting them (and, when configured, the LLM) decide.

1. Example bank (the "knowledge base" of moods)
   * ``dataset/sentiment/support_messages.csv`` - support-chat messages written and labelled by the team in six
     moods (neutral, positive, negative, frustrated, urgent, sarcastic), in English, Hindi, Hinglish, Spanish, French.
   * real customer review titles from ``dataset/amazon_reviews_2023/reviews.csv`` (Amazon Reviews 2023), labelled by
     their own star rating: 5 stars -> positive, 3 -> neutral, 1 -> negative.
2. Retrieval - the same hybrid as the RAG pipeline: dense MiniLM embeddings (cosine) fused with character n-gram
   TF-IDF (which also matches Hindi/Hinglish/Spanish/French spellings); top-k neighbours.
3. Decision - similarity-weighted vote of the neighbours' labels -> a probability per mood. When an LLM is
   configured, it gets the message and the retrieved labelled examples (few-shot, retrieval-augmented) and picks the
   label; the vote is kept as its confidence and as the fallback if the model is unavailable.

So the mood is never a keyword count: "Amazing support, only waited 3 weeks" is close to labelled sarcastic
examples, not to "amazing" in a happy review. Style signals that words cannot carry (ALL CAPS, "!!!", eye-roll
emoji) are added as small extra evidence.
"""
from __future__ import annotations

import csv
import random
import re
from pathlib import Path

import numpy as np

from ..security.logging_setup import get_logger

log = get_logger("support.sentiment")
ROOT = Path(__file__).resolve().parents[3]
SUPPORT_BANK = ROOT / "dataset" / "sentiment" / "support_messages.csv"
REVIEWS = ROOT / "dataset" / "amazon_reviews_2023" / "reviews.csv"
BANK_CACHE = ROOT / "assets" / "sentiment_bank_minilm.npz"
LABELS = ["positive", "neutral", "negative", "frustrated", "urgent", "sarcastic"]

LLM_PROMPT = """You classify the mood of ONE customer-support message. Labels:
positive (happy, thankful), neutral (a plain question or information), negative (unhappy with a product or
service), frustrated (repeated problem, waited long, losing patience), urgent (needs help immediately, a deadline),
sarcastic (praise words that mean the opposite).
Similar messages retrieved from our labelled examples (most similar first):
{examples}
Message: {message}
Reply with the label only."""


def _review_examples(per_label: int = 220, seed: int = 7) -> list[tuple[str, str, str]]:
    if not REVIEWS.exists():
        return []
    by: dict[str, list[str]] = {"positive": [], "neutral": [], "negative": []}
    star = {"5.0": "positive", "3.0": "neutral", "1.0": "negative"}
    with REVIEWS.open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            lab = star.get(row.get("rating", ""))
            title = (row.get("title") or "").strip()
            if lab and 3 <= len(title.split()) <= 14 and not re.search(r"(?i)\bstars?\b", title):
                by[lab].append(title)
    rnd = random.Random(seed)
    out = []
    for lab, titles in by.items():
        titles = sorted(set(titles))
        rnd.shuffle(titles)
        out += [(lab, "en", t) for t in titles[:per_label]]
    return out


def _brand_pattern() -> re.Pattern | None:
    """Brand and product names carry no mood but dominate similarity ("SanDisk" pulls in angry SanDisk reviews):
    they are replaced by "the product" in the examples and in the message before searching."""
    pcsv = ROOT / "dataset" / "amazon_reviews_2023" / "products.csv"
    if not pcsv.exists():
        return None
    names = set()
    with pcsv.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            for v in (r.get("brand_store"), r.get("short_name")):
                if v and len(v) >= 2:
                    names.add(v.strip())
            names.update(w for w in re.findall(r"[A-Za-z][A-Za-z0-9+-]{2,}", r.get("short_name") or "")
                         if any(ch.isdigit() for ch in w) or w.isupper())          # model names: T7, VG249Q1R, WD
    names.update({"Samsung", "SanDisk", "Galaxy Watch", "Flip", "Echo", "Kindle"})
    alts = sorted(names, key=len, reverse=True)
    return re.compile(r"\b(?:the\s+)?(?:" + "|".join(re.escape(n) for n in alts) + r")\b", re.I)


_BRANDS = _brand_pattern()


def mask_names(text: str) -> str:
    return _BRANDS.sub("the product", text or "") if _BRANDS else (text or "")


def load_bank() -> list[tuple[str, str, str]]:
    """(label, language, text) rows: the team-labelled support messages plus labelled real review titles."""
    rows = []
    if SUPPORT_BANK.exists():
        with SUPPORT_BANK.open(encoding="utf-8") as fh:
            rows += [(r["label"], r["language"], r["text"]) for r in csv.DictReader(fh)]
    return rows + _review_examples()


class RetrievalSentiment:
    """k-nearest labelled examples by hybrid similarity, optionally re-ranked by an LLM."""

    def __init__(self, k: int = 8, dense_weight: float = 0.6, llm=None):
        self.k, self.dense_weight, self.llm = k, dense_weight, llm
        self.bank = load_bank()
        self.labels = np.array([b[0] for b in self.bank])
        self.texts = [mask_names(b[2]) for b in self.bank]
        self.support = np.array([i < self._n_support() for i in range(len(self.bank))])
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, lowercase=True)
        self.sparse = self.tfidf.fit_transform(self.texts)
        self.dense = None
        try:
            from ..rag.embeddings import DenseEncoder
            enc = DenseEncoder(cache_file=BANK_CACHE)
            if enc.available:
                self.dense = enc.encode(self.texts)
                self.encoder = enc
                # ship/refresh the pre-computed vectors so later starts skip embedding the bank
                enc.persist(self.texts) if not BANK_CACHE.exists() or self._stale(BANK_CACHE) else None
        except Exception as exc:  # noqa: BLE001 - character n-grams alone still retrieve
            log.warning("sentiment: dense model unavailable (%s); using the character n-gram channel only", exc)

    def _stale(self, path: Path) -> bool:
        try:
            return len(np.load(path, allow_pickle=False)["keys"]) != len(set(self.texts))
        except Exception:  # noqa: BLE001
            return True

    def _n_support(self) -> int:
        if not SUPPORT_BANK.exists():
            return 0
        with SUPPORT_BANK.open(encoding="utf-8") as fh:
            return sum(1 for _ in csv.DictReader(fh))

    def neighbours(self, text: str, pivot: str | None = None) -> list[tuple[float, str, str]]:
        """(similarity, label, example text), most similar first."""
        text, pivot = mask_names(text), mask_names(pivot) if pivot else None
        sims = (self.sparse @ self.tfidf.transform([text]).T).toarray().ravel()
        if self.dense is not None:
            q = self.encoder.encode([pivot or text])[0]
            dense = self.dense @ q
            sims = self.dense_weight * dense + (1 - self.dense_weight) * sims
        # support-chat examples are the closer register; review titles are many: a small preference keeps them
        # from outvoting the chat examples on chat-style messages
        sims = sims + 0.04 * self.support
        idx = np.argsort(-sims)[: self.k]
        return [(float(sims[i]), str(self.labels[i]), self.texts[i]) for i in idx]

    def classify(self, text: str, pivot: str | None = None) -> tuple[dict[str, float], list, str]:
        """Return (probability per label, neighbours, how decided)."""
        nb = self.neighbours(text, pivot)
        votes = {lab: 0.0 for lab in LABELS}
        for sim, lab, _t in nb:
            votes[lab] += float(np.exp(sim / 0.1))      # softmax over similarity: the closest examples count most
        total = sum(votes.values()) or 1.0
        probs = {k: v / total for k, v in votes.items()}
        how = "retrieval vote"
        if self.llm is not None:
            try:
                ex = "\n".join(f'- "{t}" -> {lab}' for _s, lab, t in nb)
                out = self.llm.chat([{"role": "user", "content": LLM_PROMPT.format(examples=ex, message=text)}])
                lab = re.sub(r"[^a-z]", "", (out or "").strip().lower().split()[0]) if out and out.strip() else ""
                if lab in LABELS:
                    # the model's label wins; the retrieved vote stays as the spread of the other labels
                    probs = {k: 0.35 * v for k, v in probs.items()}
                    probs[lab] += 0.65
                    how = "LLM with retrieved examples"
            except Exception as exc:  # noqa: BLE001 - the retrieval vote is the fallback
                log.debug("sentiment LLM unavailable: %s", exc)
        return probs, nb, how


_SHARED: dict[str, RetrievalSentiment] = {}


def shared() -> RetrievalSentiment | None:
    """One example index per process (it is read-only); None if it cannot be built."""
    if "x" not in _SHARED:
        try:
            _SHARED["x"] = RetrievalSentiment()
        except Exception as exc:  # noqa: BLE001
            log.warning("retrieval sentiment unavailable: %s", exc)
            return None
    return _SHARED["x"]
