"""Metadata-aware retrieval: authorisation, region/product scoping, effective /
expiry dates, conflict resolution (latest applicable policy wins), and catalogue
rules: customer reviews are evidence only for opinion questions or a named product,
and a product model that isn't in the knowledge base is reported, not guessed."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from ..kb.documents import Chunk
from ..security.rbac import Principal
from .grounding import codes, numtokens, stems
from .index import VectorIndex, search_text


def lexical_coverage(query: str, text: str) -> float:
    """Share of the query's content-word stems (and codes like VP-101) present in the text."""
    q = stems(query) | codes(query) | numtokens(query)
    if not q:
        return 0.0
    t = stems(text) | codes(text) | numtokens(text)
    return len(q & t) / len(q)


@dataclass
class Hit:
    chunk: Chunk
    score: float

    @property
    def meta(self) -> dict:
        return self.chunk.metadata


@dataclass
class RetrievalResult:
    hits: list[Hit]
    reference_date: date
    historical: bool
    trace: dict = field(default_factory=dict)

    @property
    def top_score(self) -> float:
        return self.hits[0].score if self.hits else 0.0


def is_active_on(meta: dict, on: date) -> bool:
    eff = meta.get("effective_date")
    exp = meta.get("expiry_date")
    if eff and date.fromisoformat(eff) > on:
        return False
    if exp and date.fromisoformat(exp) <= on:
        return False
    return True


def _product_terms(product: str, meta: dict) -> list[str]:
    terms = [product.replace("_", " ")]
    terms += [str(a).lower() for a in meta.get("aliases", []) or []]
    return [t for t in terms if t and t != "all"]


OPINION = re.compile(
    r"(?<!manual )(?<!under )(?<!for )\b(reviews?|reviewed|reviewers?|ratings?|rated|stars?)\b(?! (process|queue|team))"
    r"|\b(customers?|buyers?|users?|people|owners?)\b.{0,25}\b(say|says|said|think|feel|like|love|hate|complain\w*|report\w*|mention\w*|"
    r"experience|happy|satisfied|unhappy|disappointed|recommend)\b"
    r"|\b(opinions?|experiences?|worth (it|buying|the money)|reliab\w*|durab\w*|complain\w*|problems? with|issues? with|"
    r"pros and cons|good or bad|is it (any )?good|any good|how good|sound quality|build quality|comfortable|comfort)\b", re.I)


STOP_ITEM = {"any", "some", "the", "new", "good", "best", "cheap", "other", "more", "products", "product", "items", "item",
             "things", "stuff", "kind", "type", "types", "here", "there", "now", "today", "please"}


def is_opinion_question(text: str) -> bool:
    return bool(OPINION.search(text or ""))


# identifiers that name a product model: letters+digits in one token ("s23", "hero11", "wh-1000xm5") or a
# product line followed by a number ("iphone 15", "watch 5"). Measurements ("1080p", "144hz", "1tb") are not models.
MODEL_TOKEN = re.compile(r"\b(?=[a-z0-9-]*[a-z])(?=[a-z0-9-]*\d)[a-z0-9]+(?:-[a-z0-9]+)*\b")
LINE_NUMBER = re.compile(r"\b(iphone|ipad|pixel|galaxy|watch|airpods|macbook|playstation|ps|xbox|kindle|hero|redmi|"
                         r"oneplus|nord|series|note|tab|buds|echo|fire tv|surface|thinkpad|ideapad|xps|zenbook|vivobook)"
                         r"\s+(?:[a-z]+\s+)?(\d{1,4}[a-z]{0,3})\b")
MEASURE = re.compile(r"^\d+(?:\.\d+)?(?:p|hz|khz|gb|tb|mb|mbps|gbps|w|v|mah|wh|mm|cm|m|k|g|kg|ms|x|in|inch|ft|ft|db|nm|"
                     r"am|pm|st|nd|rd|th|s|yrs?|years?|months?|days?|hrs?|hours?|mins?|gen|bit)$")
# well-known brands Volt doesn't stock; platforms customers *connect to* (iphone, android, mac, windows) are excluded
CATEGORY_NOUNS = ("headphone", "earbud", "earphone", "speaker", "soundbar", "subwoofer", "tv", "television", "monitor",
                  "laptop", "notebook", "tablet", "phone", "smartphone", "camera", "watch", "router", "modem", "printer",
                  "keyboard", "mouse", "drone", "console", "projector", "ssd", "hard drive", "ram", "memory")
OTHER_BRANDS = re.compile(r"\b(sony|jbl|sennheiser|beats|marshall|skullcandy|dell|lenovo|acer|msi|razer|corsair|lg|"
                          r"oneplus|realme|oppo|vivo|nothing phone|garmin|fitbit|canon|nikon|dji|philips|panasonic|"
                          r"tp-link|d-link|seagate|western digital|sandisk|kingston|crucial|nintendo|playstation|xbox|tesla|"
                          r"apple watch|airpods|macbook|ipad|pixel)\b", re.I)


# "do you sell drones?" - the item asked for; its head noun (last content word) must exist somewhere in the KB
SELL = re.compile(r"\b(?:do|does|can|will) (?:you|volt|u) (?:guys )?(?:sell|stock|carry|have|offer|deliver|ship|repair)\s+"
                  r"(?:any |a |an |the |some )?(?P<item>[a-z0-9][a-z0-9' -]{1,50}?)(?=\s+(?:in|for|at|with|under|below|above|that|which|"
                  r"from|on|to|near)\b|\s*[?.!]|$)", re.I)


def code_pattern(code: str) -> re.Pattern:
    """Exact-identifier match for an error code, tolerant to separators: ERR-5021 ~ ERR_5021 ~ ERR 5021.
    A bare number ("error 5021") matches only a code-like token ending in that number."""
    norm = re.sub(r"[^A-Z0-9]", "", code.upper())
    m = re.match(r"([A-Z]*)(\d+)$", norm)
    if not m:
        return re.compile(re.escape(code), re.I)
    letters, digits = m.groups()
    if letters:
        return re.compile(rf"\b{letters}[-_ ]?{digits}\b", re.I)
    return re.compile(rf"\b[A-Z]{{1,5}}[-_ ]?{digits}\b|\b(error|code|err)\s*[:#]?\s*{digits}\b", re.I)


class Retriever:
    def __init__(self, index: VectorIndex, source_language: str = "en"):
        self.index = index
        self.source_language = source_language
        self.products: dict[str, list[str]] = {}
        # approved translations, looked up by (source doc_id, language) when rendering answers
        self.translations: dict[tuple[str, str], Chunk] = {}
        self._pos = {c.chunk_id: i for i, c in enumerate(index.chunks)}
        self.vocab: set[str] = set()
        self.text_low = ""
        texts, catalogue_texts = [], []
        self.brand_text: dict[str, str] = {}      # brands we stock -> text of their fact sheets
        for c in index.chunks:
            lang = c.metadata.get("language", "en")
            if lang != source_language:
                if c.metadata.get("translation_of"):
                    self.translations[(c.metadata["translation_of"], lang)] = c
                continue
            texts.append(f"{c.title} {c.text} {c.metadata.get('sku', '')} {' '.join(c.metadata.get('aliases') or [])}".lower())
            if c.metadata.get("doc_type") != "review":
                catalogue_texts.append(texts[-1])
            if c.metadata.get("doc_type") == "product" and c.metadata.get("product", "all") != "all":
                head = f"{c.title} {c.text[:600]}".lower()
                # what kind of product it is: its name and category path, not every word of its spec sheet
                # (a radio's "headphone jack" does not make it headphones)
                kind = " ".join([c.title.lower()] + re.findall(r"category\. ([^\n]+)", c.text.lower()))
                for b in OTHER_BRANDS.finditer(head):
                    self.brand_text[b.group(0).lower()] = self.brand_text.get(b.group(0).lower(), "") + " " + kind
            p = c.metadata.get("product", "all")
            if p != "all":
                self.products.setdefault(p, [])
                for t in _product_terms(p, c.metadata):
                    if t not in self.products[p]:
                        self.products[p].append(t)

        self.text_low = re.sub(r"\s+", " ", " ".join(texts))
        self.vocab = set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", self.text_low))
        self.stem_vocab = stems(self.text_low)
        # "do you sell X?" is judged on what the store documents describe, not on words customers use in reviews
        # ("my old projector" in a soundbar review does not mean the store sells projectors)
        # product lines with a number in their name ("flip 4", "charge 3", "watch 3", "gts 3") -> numbers we sell
        self.line_numbers: dict[str, set[str]] = {}
        for terms in self.products.values():
            for t in terms:
                for m in re.finditer(r"\b([a-z][a-z+]{2,})[\s-]?(\d{1,3})\b", t.lower()):
                    self.line_numbers.setdefault(m.group(1), set()).add(m.group(2))
        self.sell_vocab = set(re.findall(r"[a-z]+", " ".join(catalogue_texts)))

    def unknown_models(self, text: str, ignore: list[str] | None = None) -> list[str]:
        """Product models / other-brand products named in the question that appear nowhere in the KB."""
        low = (text or "").lower()
        for x in ignore or []:
            low = low.replace(x.lower(), " ")
        out = []
        for m in MODEL_TOKEN.finditer(low):
            tok = m.group(0)
            if MEASURE.match(tok) or tok in self.vocab or tok.replace("-", "") in self.vocab:
                continue
            out.append(tok)
        for m in LINE_NUMBER.finditer(low):
            phrase = f"{m.group(1)} {m.group(2)}"
            full = m.group(0)
            if full not in self.text_low and phrase not in self.text_low and f"{m.group(1)}{m.group(2)}" not in self.vocab:
                out.append(full)
        # a different number of a product line we sell: "JBL Flip 6" when we sell the Flip 4, "Charge 5" vs Charge 3
        for m in re.finditer(r"\b([a-z][a-z+]{2,})[\s-]?(\d{1,3})\b", low):
            word, num = m.group(1), m.group(2)
            nums = self.line_numbers.get(word)
            if nums and num not in nums and f"{word} {num}" not in self.text_low and f"{word}{num}" not in self.vocab \
                    and not any(f"{word} {num}" in o.lower() for o in out):
                out.append(f"{word} {num}")
        if not self.detect_products(text):
            # a brand we don't stock, with none of our products named: mentions of it inside customer
            # reviews ("better than my Sony") don't make it something we sell
            for b in OTHER_BRANDS.finditer(low):
                name = b.group(0).lower()
                stocked = self.brand_text.get(name)
                if not stocked:
                    out.append(name)                 # a brand we don't sell at all
                    continue
                # a brand we do sell, but maybe not that kind of product ("Sony headphones" when we sell a Sony camera)
                # the product kind must be what the brand describes ("sony headphones", "jbl bluetooth earbuds"),
                # not any noun elsewhere in the sentence ("my jbl cuts out when connected to my laptop")
                tail = " ".join(low[b.end():].split()[:3])
                asked = [n for n in CATEGORY_NOUNS if re.search(rf"\b{n}", tail)]
                if asked and not any(re.search(rf"\b{n}", stocked) for n in asked):
                    out.append(f"{name} {asked[0]}")
            sell = SELL.search(low)
            if sell:   # "do you sell drones?": the head noun (last word) of the item must exist somewhere in the KB
                words = [w for w in re.findall(r"[a-z]{3,}", sell.group("item")) if w not in STOP_ITEM]
                w = words[-1] if words else ""
                forms = {w, w[:-1] if w.endswith("s") else w + "s", w[:-2] if w.endswith("es") else w}
                if words and not (forms & self.sell_vocab):
                    out.append(sell.group("item").strip())
        seen, uniq = set(), []
        for o in out:
            if o not in seen:
                seen.add(o)
                uniq.append(o)
        return uniq

    def detect_products(self, text: str) -> list[str]:
        low = (text or "").lower()
        spans: dict[str, list[tuple[int, int]]] = {}
        for p, terms in self.products.items():
            for t in terms:
                for m in re.finditer(rf"\b{re.escape(t)}\b", low):
                    spans.setdefault(p, []).append(m.span())
        # the longest name wins: "galaxy watch" inside "galaxy watch 4" is not a mention of the Galaxy Watch 3
        def inside(a, b):
            return b[0] <= a[0] and a[1] <= b[1] and (b[1] - b[0]) > (a[1] - a[0])
        found = []
        for p, sp in spans.items():
            others = [x for q, xs in spans.items() if q != p for x in xs]
            if any(not any(inside(a, o) for o in others) for a in sp):
                found.append(p)
        return found

    def translation(self, doc_id: str, language: str, version: int) -> Chunk | None:
        """An approved translation is used only if it was made from the same document version."""
        c = self.translations.get((doc_id, language))
        if c and int(c.metadata.get("version", 0)) == int(version):
            return c
        return None

    def retrieve(self, query: str, principal: Principal, reference_date: date, historical: bool = False,
                 region: str = "global", product: str | None = None, k: int = 5, fetch_k: int = 200,
                 codes: list[str] | None = None, opinion: bool | None = None,
                 ignore_terms: list[str] | None = None, selection: bool = False,
                 mmr_lambda: float = 1.0, doc_ids: list[str] | None = None) -> RetrievalResult:
        trace = {"excluded": {"unauthorised": 0, "region": 0, "product": 0, "not_yet_effective": 0, "expired": 0,
                              "translation": 0, "code_mismatch": 0, "review_not_asked": 0, "outside_scope": 0},
                 "conflicts_resolved": []}
        # hybrid relevance: vector similarity + lexical coverage of the query terms
        # identifier queries scan everything; otherwise the candidate pool grows with the knowledge base, since
        # ~half the chunks are customer reviews that are dropped below for non-opinion questions
        fetch = len(self.index.chunks) if codes else max(fetch_k, len(self.index.chunks) // 3)
        # lexical coverage ignores the product's own name: once the product is known, "galaxy watch" in the
        # question must not make that product's reviews outrank the store's battery-safety guide
        lex_query = query
        for t in ignore_terms or []:
            lex_query = re.sub(rf"\b{re.escape(t)}\b", " ", lex_query, flags=re.I)
        raw = [(c, 0.55 * s + 0.45 * lexical_coverage(lex_query, search_text(c))) for c, s in self.index.search(query, fetch)]
        opinion = is_opinion_question(query) if opinion is None else opinion
        if not opinion:
            # reviews are opinions, not facts: without an opinion question they rank below the store's documents
            raw = [(c, sc * 0.6 if c.metadata.get("doc_type") == "review" else sc) for c, sc in raw]
        if not product and not selection:
            # a how-to question that names no product ("how do I pair my earbuds?") is answered from the
            # store's general guides first; one particular product's fact sheet is the fallback
            raw = [(c, sc * 0.85 if c.metadata.get("doc_type") == "product" and c.metadata.get("product", "all") != "all"
                    else sc) for c, sc in raw]
        raw.sort(key=lambda x: -x[1])
        region = (region or "global").lower()
        candidates: list[Hit] = []
        code_rx = [code_pattern(c) for c in (codes or [])]
        for chunk, score in raw:
            m = chunk.metadata
            if m.get("language", "en") != self.source_language:
                trace["excluded"]["translation"] += 1
                continue
            if doc_ids and chunk.doc_id not in doc_ids:
                # a diagnosis step or a safety answer reads only the manual sections it names
                trace["excluded"]["outside_scope"] += 1
                continue
            if m.get("doc_type") == "review" and not opinion and not product:
                trace["excluded"]["review_not_asked"] += 1
                continue
            if code_rx and not any(rx.search(chunk.text) for rx in code_rx):
                # an exact identifier was asked about: only passages naming that identifier qualify
                trace["excluded"]["code_mismatch"] += 1
                continue
            if not principal.can_read_level(m.get("access_level", "public")):
                trace["excluded"]["unauthorised"] += 1
                continue
            if m.get("region", "global") not in ("global", region):
                trace["excluded"]["region"] += 1
                continue
            if product and m.get("product", "all") not in ("all", product):
                trace["excluded"]["product"] += 1
                continue
            eff, exp = m.get("effective_date"), m.get("expiry_date")
            if eff and date.fromisoformat(eff) > reference_date:
                trace["excluded"]["not_yet_effective"] += 1
                continue
            if exp and date.fromisoformat(exp) <= reference_date:
                trace["excluded"]["expired"] += 1
                continue
            candidates.append(Hit(chunk, score))

        # Conflict resolution: one document per policy_key (+product). Prefer the
        # region-specific doc, then the latest effective date, then the highest version.
        best: dict[tuple, Hit] = {}
        best_rank: dict[tuple, tuple] = {}
        for h in candidates:
            m = h.meta
            if m.get("doc_type") == "faq":
                key = ("faq", h.chunk.chunk_id)
            else:
                key = (m.get("policy_key"), m.get("product"))
            rank = (1 if m.get("region") == region and region != "global" else 0,
                    m.get("effective_date") or "", int(m.get("version", 0)), h.score)
            if key not in best or rank > best_rank[key]:
                if key in best and best[key].chunk.doc_id != h.chunk.doc_id:
                    trace["conflicts_resolved"].append({"policy_key": key[0], "kept": h.chunk.doc_id,
                                                        "dropped": best[key].chunk.doc_id})
                best[key], best_rank[key] = h, rank
            elif best[key].chunk.doc_id != h.chunk.doc_id:
                trace["conflicts_resolved"].append({"policy_key": key[0], "kept": best[key].chunk.doc_id,
                                                    "dropped": h.chunk.doc_id})
        # the winning document per key may have several relevant chunks: keep its best-scoring one,
        # but carry the score of the best chunk *of the winning doc* (not of a dropped doc)
        resolved: list[Hit] = []
        for h in best.values():
            same_doc = [c for c in candidates if c.chunk.doc_id == h.chunk.doc_id
                        and c.chunk.doc_version == h.chunk.doc_version]
            resolved.append(max(same_doc, key=lambda x: x.score))
        resolved.sort(key=lambda x: -x.score)
        dedup, seen = [], set()
        for h in resolved:
            if h.chunk.chunk_id not in seen:
                seen.add(h.chunk.chunk_id)
                dedup.append(h)
        # MMR decides *which* k chunks are kept (diverse, not five near-copies); they are then ordered by relevance,
        # because everything downstream (threshold, primary source, ambiguity) reads the list best-first
        picked = sorted(self.mmr(dedup, k, mmr_lambda)[:k], key=lambda h: -h.score)
        trace["mmr_lambda"] = mmr_lambda
        # retrieval scores are kept with every answer (qa_log, RAG inspector) so a miss is visible and explainable
        trace["hits"] = [{"doc": h.chunk.doc_id, "chunk": h.chunk.chunk_id, "score": round(h.score, 3)} for h in picked]
        return RetrievalResult(picked, reference_date, historical, trace)

    # ------------------------------------------------------------------ MMR
    def _vector(self, chunk: Chunk):
        import numpy as np
        i = self._pos.get(chunk.chunk_id)
        if i is None:
            return None
        if self.index.mode == "hybrid":
            return np.asarray(self.index.faiss_index.reconstruct(int(i)), dtype=float)
        row = self.index.matrix[i]
        return row.toarray().ravel() if hasattr(row, "toarray") else np.asarray(row, dtype=float).ravel()

    def mmr(self, hits: list[Hit], k: int, lam: float = 0.7) -> list[Hit]:
        """Maximal Marginal Relevance: pick the next hit maximising
        lam * relevance(hit, query) - (1 - lam) * max cosine(hit, already picked).
        lam = 1 is plain top-k; lower values trade a little relevance for less redundancy (e.g. five near-identical
        reviews). Vectors are the chunk's MiniLM embedding (TF-IDF row if the dense channel is off)."""
        if lam >= 1.0 or len(hits) <= 2:
            return hits
        import numpy as np
        vecs = [self._vector(h.chunk) for h in hits]
        chosen: list[int] = []
        rest = list(range(len(hits)))
        while rest and len(chosen) < k:
            best, best_val = None, -1e9
            for i in rest:
                red = 0.0
                if chosen and vecs[i] is not None:
                    # only chunks about the same product (or both general) can be redundant: the Volt Care+ plans
                    # for two different products look alike but are the options a clarifying question must offer
                    # (and of the same type: a policy is not a duplicate of the FAQ row that summarises it)
                    same = [j for j in chosen if vecs[j] is not None
                            and hits[j].meta.get("product", "all") == hits[i].meta.get("product", "all")
                            and hits[j].meta.get("doc_type") == hits[i].meta.get("doc_type")]
                    sims = [float(np.dot(vecs[i], vecs[j]) / ((np.linalg.norm(vecs[i]) * np.linalg.norm(vecs[j])) or 1.0))
                            for j in same]
                    red = max(sims) if sims else 0.0
                val = lam * hits[i].score - (1 - lam) * red
                if val > best_val:
                    best, best_val = i, val
            chosen.append(best)
            rest.remove(best)
        return [hits[i] for i in chosen] + [hits[i] for i in rest]
