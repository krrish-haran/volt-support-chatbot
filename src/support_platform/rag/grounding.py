"""Grounding verification: every sentence of an answer must be supported by the
cited sources. Numbers (days, amounts, percentages) must appear verbatim in a
source. Used for LLM output, extractive output, and to check customer claims."""
from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field

STOPWORDS = set("""a an the and or but if then of to in on at for from by with without is are was were be been being
this that these those it its as can could will would should may might do does did done have has had not no yes
you your yours we our ours they their them he she his her i me my mine us so such than too very just also only
about into over under after before again more most some any each other all both own same there here what which who
whom whose when where why how please kindly thank thanks hi hello dear""".split())
NUM = re.compile(r"\d+(?:[.,]\d+)*")
CITE = re.compile(r"\[(\d+)\]")


def content_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[^\W\d_]{3,}", (text or "").lower()) if w not in STOPWORDS]


_SUFFIXES = ("ations", "ation", "ments", "ment", "ings", "ing", "ies", "ers", "er", "ed", "es", "ly", "s")
CODE = re.compile(r"\b[A-Za-z]{2,5}-?\d{2,6}\b")


@functools.lru_cache(maxsize=200_000)
def _stem(w: str) -> str:
    for suf in _SUFFIXES:
        if len(w) - len(suf) >= 3 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    return w[:5]


def stems(text: str) -> set[str]:
    return {_stem(w) for w in content_words(text)}


def codes(text: str) -> set[str]:
    return {c.upper().replace("-", "") for c in CODE.findall(text or "")}


NUM_UNIT = re.compile(r"\b(\d+(?:\.\d+)?)\s?(hz|khz|gb|tb|mb/s|mbps|mb|w|mah|mm|inch|in|ft|hours?|hrs?|ms|p|k|v|db|years?|months?)\b", re.I)


def numtokens(text: str) -> set[str]:
    """Quantities with units, normalised: "144 Hz" ~ "144Hz" -> "144hz"; "15-hour" -> "15hour"."""
    out = set()
    for n, unit in NUM_UNIT.findall((text or "").replace("-", " ")):
        unit = unit.lower().rstrip("s") if unit.lower() not in ("ms", "mb/s") else unit.lower()
        out.add(f"{n}{unit}")
    return out


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?।])\s+(?=[A-Z0-9\"'(]|[^\x00-\x7f])|(?<=\])\s+|\n+", (text or "").strip())
    return [p.strip() for p in parts if p and p.strip()]


@dataclass
class GroundingReport:
    supported: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    missing_citation: list[str] = field(default_factory=list)

    @property
    def score(self) -> float:
        total = len(self.supported) + len(self.unsupported)
        return len(self.supported) / total if total else 0.0


# the words a comparison adds on top of two cited facts ("A is cheaper [1][2]")
COMPARE_WORDS = {"cheaper", "cheapest", "costlier", "expensive", "pricier", "lower", "lowest", "higher", "highest",
                 "more", "less", "fewer", "better", "worse", "larger", "smaller", "bigger", "rated", "both", "than",
                 "compared", "whereas", "while", "difference", "option", "one", "two", "winner", "slightly", "much"}


def sentence_supported(sentence: str, source_text: str, min_overlap: float, comparison: bool = False) -> bool:
    body = CITE.sub("", sentence)
    src_low = source_text.lower()
    src_stems = {_stem(w) for w in content_words(source_text)}
    src_nums = {n.replace(",", "") for n in NUM.findall(source_text)}
    nums = [n.replace(",", "") for n in NUM.findall(body)]
    if any(n not in src_nums for n in nums):
        return False
    words = content_words(body)
    if comparison:          # cites two sources: judge it on the facts it states, not on the comparing words
        words = [w for w in words if w.lower() not in COMPARE_WORDS]
    if not words:
        return True
    hits = sum(1 for w in words if _stem(w) in src_stems or w in src_low)
    return hits / len(words) >= min_overlap


def verify_answer(answer: str, sources: list[str], min_overlap: float = 0.5,
                  require_citations: bool = True) -> GroundingReport:
    rep = GroundingReport()
    for s in split_sentences(answer):
        cites = [int(c) for c in CITE.findall(s)]
        valid = [c for c in cites if 1 <= c <= len(sources)]
        if require_citations and not valid:
            rep.missing_citation.append(s)
        pool = " ".join(sources[c - 1] for c in valid) if valid else " ".join(sources)
        ok = sentence_supported(s, pool, min_overlap, comparison=len(set(valid)) >= 2)
        (rep.supported if ok else rep.unsupported).append(s)
    return rep


def unsupported_claims(text: str, sources: list[str]) -> list[str]:
    """Customer-stated numeric claims (e.g. 'your policy gives 60 days') that the
    sources do not support. Only sentences containing numbers are checked."""
    src = " ".join(sources)
    src_nums = {n.replace(",", "") for n in NUM.findall(src)}
    out = []
    for s in split_sentences(text):
        nums = [n.replace(",", "") for n in NUM.findall(s)]
        claim_like = re.search(r"\b(policy|says|said|promised|guarantee|offer|refund|days?|%|percent|discount|right)\b", s, re.I)
        if nums and claim_like and any(n not in src_nums for n in nums):
            out.append(s)
    return out
