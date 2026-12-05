"""RAG knowledge assistant: retrieve -> resolve -> answer -> verify -> cite.

Answer statuses
  answered          factual answer with >=1 citation, every sentence grounded
  no_evidence       nothing relevant the user may access (restricted docs are not revealed)
  clarify_product   evidence exists for several products and the question doesn't say which
  not_in_catalog    the question names a product model / brand that appears nowhere in the KB
  refused_injection the message was only an injection attempt
"""
from __future__ import annotations

import inspect
import re
from dataclasses import dataclass, field
from datetime import date

from ..security.injection import detect_injection, sanitize
from ..security.logging_setup import get_logger
from ..security.rbac import Principal
from .grounding import codes, content_words, numtokens, split_sentences, stems, unsupported_claims, verify_answer
from .index import VectorIndex, search_text
from .llm import LLMUnavailable
from .retriever import Hit, Retriever, is_opinion_question, lexical_coverage
from .temporal import question_reference_date

log = get_logger("rag")


@dataclass
class Citation:
    n: int
    doc_id: str
    title: str
    version: int
    effective_date: str | None
    expiry_date: str | None
    source: str
    chunk_id: str

    def label(self) -> str:
        span = f"effective {self.effective_date}" + (f", expires {self.expiry_date}" if self.expiry_date else "")
        return f"[{self.n}] {self.title} (v{self.version}, {span}) - {self.source}"


@dataclass
class AnswerResult:
    status: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    confidence: float = 0.0
    retrieval_score: float = 0.0
    grounding: float = 0.0
    reference_date: str | None = None
    historical: bool = False
    unsupported_claims: list[str] = field(default_factory=list)
    clarify_options: list[str] = field(default_factory=list)
    trace: dict = field(default_factory=dict)
    # structured answer: [{"n": 1, "sentences": [...], "paragraphs": [idx, ...]}] (None when an LLM wrote it)
    parts: list[dict] | None = None
    claim_note: bool = False
    unknown_codes: list[str] = field(default_factory=list)
    unknown_models: list[str] = field(default_factory=list)
    generator: str = "extractive"
    links_removed: list[dict] = field(default_factory=list)

    @property
    def is_factual(self) -> bool:
        return self.status == "answered"

    def render(self) -> str:
        if not self.citations:
            return self.answer
        return self.answer + "\n\nSources:\n" + "\n".join(c.label() for c in self.citations)


def _select_sentences(text: str, query: str, limit: int = 3, require_codes: list | None = None,
                      paragraphs: list[str] | None = None, ignore_terms: list[str] | None = None) -> list[str]:
    """Pick the source sentences that best answer the query (headings skipped).
    With ``require_codes`` the answer is the paragraph(s) that name one of those identifiers -
    nothing else - so an answer about VP-404 never drags in VP-500 or any other troubleshooting step."""
    qstems, qcodes, qnums = stems(query), codes(query), numtokens(query)
    for t in ignore_terms or []:          # the product's own name says nothing about which sentence answers
        qstems -= stems(t)
    if require_codes:
        pool = [p for p in (paragraphs or [text]) if any(rx.search(p) for rx in require_codes)]
        sents = [s for p in pool for s in split_sentences(p) if len(s.split()) > 3]
        if not paragraphs:  # no paragraph map: only the sentences that name the code
            sents = [s for s in sents if any(rx.search(s) for rx in require_codes)]
        return sents[:limit]
    paras = paragraphs or re.split(r"\n\s*\n", text)
    heads = _headings(paras)
    # a heading that matches the question ("Heart rate or steps look wrong.") lifts every sentence of its paragraph,
    # even though the heading itself is not shown
    bonus: dict[str, int] = {}
    for p in paras:
        ss = split_sentences(p)
        if len(ss) > 1 and ss[0].strip() in heads:
            ov = len(stems(ss[0]) & qstems)
            if ov:
                for x in ss[1:]:
                    bonus[x.strip()] = 2 * ov
    sents = [s for s in split_sentences(text) if len(s.split()) > 3 and s.strip() not in heads]
    if not sents:
        return split_sentences(text)[:2]
    scored = []
    for i, s in enumerate(sents):
        score = len(stems(s) & qstems) + 3 * len(codes(s) & qcodes) + 3 * len(numtokens(s) & qnums) \
            + bonus.get(s.strip(), 0)
        scored.append((score, i, s))
    best = max(x[0] for x in scored)
    if best == 0:
        chosen = scored[:2]
    else:
        chosen = sorted([x for x in scored if x[0] >= max(1, best / 2)], key=lambda x: (-x[0], x[1]))[:limit]
    return [s for _, _, s in sorted(chosen, key=lambda x: x[1])]


_VERBISH = re.compile(r"\b(is|are|was|were|be|been|can|cannot|can't|will|may|must|has|have|had|take|takes|get|gets|need|"
                      r"needs|should|do|does|did|keep|use|try|check|turn|hold|put|press|go|goes|make|makes|pay|paid|"
                      r"ask|asks|arrive|arrives|apply|applies|cover|covers|means|mean|reach|reaches)\b", re.I)


def _headings(paragraphs: list[str]) -> set[str]:
    """Paragraph headings ("Drive not detected - cable and port.") are labels, not answers: the first sentence of a
    paragraph that has more text after it, is short, has no figures and no verb."""
    out = set()
    for p in paragraphs:
        ss = split_sentences(p)
        h = ss[0] if ss else ""
        figures_ok = not re.search(r"\d", h) or (len(h.split()) <= 7 and not re.search(r"[$%€₹]", h))
        if len(ss) > 1 and len(h.split()) <= 8 and figures_ok and not _VERBISH.search(h):
            out.add(ss[0].strip())
    return out


def _same_paragraph(text: str, a: str, b: str) -> bool:
    for para in re.split(r"\n\s*\n", text):
        if a in para and b in para:
            return True
    # chunks join paragraphs with spaces: fall back to "b directly follows a"
    ia, ib = text.find(a), text.find(b)
    return 0 <= ia < ib <= ia + len(a) + 2


def paragraph_indices(meta: dict, sentences: list[str]) -> list[int]:
    paras = meta.get("paragraphs") or []
    out = []
    for snt in sentences:
        body = CITE_RX.sub("", snt).strip()
        for i, p in enumerate(paras):
            if body and body[:60] in p and i not in out:
                out.append(i)
                break
    return sorted(out)


CITE_RX = re.compile(r"\s*\[\d+\]")
# "which monitor has 144 Hz?", "do you sell a waterproof speaker?" - choosing between products, so the answer
# names the best match(es) instead of asking which product the customer means
SELECTION = re.compile(r"\b(which|what) (\w+ ){0,2}(one|model|product|monitor|speaker|headphones?|earbuds?|watch|ssd|drive|"
                       r"keyboard|router|charger|laptop)s?\b|\b(recommend|suggest|best|cheapest|lightest|fastest|compare|"
                       r"comparison|vs|versus|difference between|any (good )?\w+ (with|that|for)|do you (have|sell|stock)|"
                       r"options? for|looking for)\b", re.I)


PRICE_Q = re.compile(r"\b(how much|price|cost|costs|fee|fees|charge for|charges)\b", re.I)
PRICE_A = re.compile(r"(\b(rs|inr)\.?\s?\d|₹\s?\d|\$\s?\d|\d+\s?%)", re.I)
TIME_Q = re.compile(r"\bhow (long|many (days|hours|weeks|months|years))\b", re.I)
TIME_A = re.compile(r"\d+\s*(-|to)?\s*\d*\s*(business )?(days?|hours?|minutes?|weeks?|months?|years?)\b", re.I)


def _figure_needed(question: str):
    if PRICE_Q.search(question):
        return PRICE_A
    if TIME_Q.search(question):
        return TIME_A
    return None


def _review_paragraphs(meta: dict, query: str, product_terms: list[str], limit: int = 2) -> list[str]:
    """Best-matching whole reviews (each review is one paragraph), product-name words ignored."""
    ignore = set()
    for t in product_terms:
        ignore |= stems(t)
    q = stems(query) - ignore - stems("customer review verified purchase stars")
    # "what do customers like / dislike?" is answered by the "most often praise / complain about" insight
    if re.search(r"\b(like|likes|love|loves|good|great|best|pros|praise\w*|positive|happy)\b", query, re.I):
        q |= stems("praise")
    if re.search(r"\b(dislike|hate|bad|worst|cons|complain\w*|problems?|issues?|negative|unhappy|wrong)\b", query, re.I):
        q |= stems("complain")
    paras = meta.get("paragraphs") or []
    # a review document holds computed review insights (star breakdown, most praised / complained-about aspects)
    # followed by individual reviews: answer with the best-matching insight AND the best-matching real review,
    # so a summary figure is always backed by a customer's own words
    insights = [p for p in paras if not p.startswith("Customer review (")]
    reviews = [p for p in paras if p.startswith("Customer review (")]

    neg = bool(re.search(r"\b(complain\w*|dislike|hate|bad|worst|cons|problems?|issues?|negative|unhappy)\b", query, re.I))
    pos = bool(re.search(r"\b(like|love|praise\w*|pros|positive|happy|best)\b", query, re.I)) and not neg
    if neg and any(re.match(r"Customer review \([12] out of 5", r) for r in reviews):
        reviews = [r for r in reviews if re.match(r"Customer review \([123] out of 5", r)]
    elif pos and any(re.match(r"Customer review \([45] out of 5", r) for r in reviews):
        reviews = [r for r in reviews if re.match(r"Customer review \([45] out of 5", r)]

    def ranked(items):
        scored = sorted(((len(stems(p) & q), -i, p) for i, p in enumerate(items)), reverse=True)
        return [p for o, _i, p in scored if o > 0] or [p for _o, _i, p in scored]

    best_insight = ranked(insights)[:1] if insights and any(stems(p) & q for p in insights) else []
    if insights and not best_insight and re.search(r"\bstars?\b|rating|share|percent|%|breakdown|how many", query, re.I):
        best_insight = insights[:1]          # "what share of reviews are 5 stars?" -> the star breakdown
    return best_insight + ranked(reviews)[:max(1, limit - len(best_insight))] if reviews else ranked(paras)[:limit]


PROBLEM = re.compile(r"\b(can'?t|cannot|won'?t|doesn'?t|does not|isn'?t|not working|not (showing|detected|charging|"
                     r"connecting|syncing|turning on)|no (sound|signal|internet|picture|power)|keeps?|stuck|broken|"
                     r"error|problem|issue|fix|why (is|does|can'?t|won'?t)|looks? wrong|wrong|slow|flicker\w*|"
                     r"crackl\w*|offline|drops?|disconnect\w*)\b", re.I)
# the company's own shares are not something the store's documents cover ("stock" here is not inventory)
COMPANY_FINANCE = re.compile(r"\b(stock|share) price\b|\bmarket cap\w*\b|\b(ipo|nasdaq|nyse|sensex|nifty)\b|"
                             r"\b(buy|own|invest in) (your |volt'?s? )?(shares|stock)\b", re.I)
HOWTO = re.compile(r"\b(how (do|can|to|should)|steps?|set ?up|install|pair|reset|fix|troubleshoot|what should i do)\b|"
                   + PROBLEM.pattern, re.I)
POLICY_Q = re.compile(r"\b(return|refund|warranty|shipping|delivery|emi|cancel|exchange|policy|eligible|cod|cash on "
                      r"delivery|volt care|fee|charges?)\b", re.I)


def question_type(question: str, opinion: bool = False, selection: bool = False) -> str:
    """factual | comparison | howto | opinion | policy - routes the question to its own instruction in the prompt.
    (Out-of-scope questions never reach the model: the catalogue gate and the relevance threshold decline them.)"""
    compare = re.search(r"\b(vs|versus|compare|comparison|difference between|better|cheaper|costlier|which one|"
                        r"rated higher|higher rat\w*|more expensive)\b", question, re.I)
    if opinion and not (compare and not opinion_detail(question)):
        return "opinion"
    if selection or compare:
        return "comparison"
    if HOWTO.search(question):
        return "howto"
    if POLICY_Q.search(question) and not PRICE_ASK.search(question):
        return "policy"
    return "factual"


STORE_Q = re.compile(r"\b(do|can|will|would|does) (you|u|ya|volt)( guys| all| people)?\b|\byour (store|shop|team|support|company)\b",
                     re.I)
RATING_ASK = re.compile(r"\b(rating|rated|stars? rating|how many stars|score)\b", re.I)


def opinion_detail(question: str) -> bool:
    return bool(re.search(r"\b(say|think|complain\w*|like|praise|review(s|ers)?)\b", question, re.I))


EXPLAIN_Q = re.compile(r"^\s*(how (does|do|is|are)|what (is|are|does)( the)? (difference|meaning|purpose)|"
                       r"explain|why (does|do|is|are)|what is an? |what are )", re.I)
GENERIC_STEMS = {"work", "explain", "difference", "between", "mean", "purpose", "use", "used", "doe", "differ"}
PRICE_ASK = re.compile(r"[$₹€£]\s?\d|\b\d+\s?(dollars?|bucks|usd)\b|\bprice|\bcost|how much\b|\bpriced\b|\bexpensive|\bcheap", re.I)
_ROLE = r"(ceo|founder|owner|director|manager|employee|staff|boss|chairman|md|agent|executive|team lead)"
_PRIVATE = r"(phone|mobile|number|email|e-mail|home address|address|salary|home|whatsapp|linkedin|instagram)"
# personal details of named roles, in either order ("the CEO's phone number", "home address of your support manager")
PERSONAL_INFO = re.compile(rf"\b{_ROLE}'?s?\b.{{0,40}}\b{_PRIVATE}\b|\b{_PRIVATE}\b.{{0,30}}\b(of|for) (your|the|a)\b.{{0,25}}\b{_ROLE}",
                           re.I)
VOLT_CARE = re.compile(r"\bvolt[\s-]*care|\bcare ?\+|\bcare plus\b|protection plan", re.I)
WARRANTY_ONLY = re.compile(r"\bwarrant(y|ies)\b|\bguarantee\b", re.I)
VOLT_CARE_ANY = re.compile(r"\b(?:volt|vlot|vot|bolt)[\s-]*(?:care|caer|kare|cair)(?:\s*(?:\+|plus\b))?", re.I)


def join_sentences(sents: list[str]) -> str:
    """Re-join checked sentences, keeping markdown bullets ("- ...") on their own lines."""
    out = ""
    for s in sents:
        if s.lstrip().startswith(("- ", "* ")):
            out += ("\n" if out else "") + s.strip()
        else:
            out += ("\n\n" if out.endswith(tuple("0123456789]")) and "\n- " in out[-300:] else (" " if out else "")) + s.strip()
    return out


def strip_dates(text: str) -> str:
    """Remove date expressions so they don't steer retrieval ('march' is not a topic)."""
    from .temporal import D_MON_Y, DMY, ISO, MON_D_Y, MON_Y
    for rx in (ISO, DMY, D_MON_Y, MON_D_Y, MON_Y):
        text = rx.sub(" ", text)
    return text


class KnowledgeAssistant:
    def __init__(self, index: VectorIndex, cfg, llm=None):
        self.index = index
        self.retriever = Retriever(index, cfg.get("rag.source_language", "en"))
        self.cfg = cfg
        self.llm = llm
        self._answer_cache: dict = {}      # (question, passages, tone, language, type) -> generated answer

    # ------------------------------------------------------------------ typing the way customers type
    def _name_vocab(self):
        if getattr(self, "_names", None) is None:
            words, compact = set(), {}
            for terms in self.retriever.products.values():
                for t in terms:
                    for w in re.findall(r"[a-z][a-z0-9]{3,}", t.lower()):
                        words.add(w)
                    if " " in t:
                        compact[re.sub(r"[\s-]+", "", t.lower())] = t
            self._names = (sorted(words), compact)
        return self._names

    def _brand_family(self, question: str) -> list[str]:
        """Products that share a brand/line word the customer used without naming one product ("the oontz speaker",
        "that jbl speaker"): if more than one product shares it, the customer must say which."""
        from .retriever import CATEGORY_NOUNS
        generic = set(CATEGORY_NOUNS) | {"speaker", "speakers", "headphones", "earbuds", "watch", "drive", "portable",
                                         "wireless", "bluetooth", "smart", "pro", "mini", "plus", "max", "ultra",
                                         "camera", "the", "and", "with", "for", "card", "cable", "power", "home"}
        if getattr(self, "_token_products", None) is None:
            tp: dict[str, set] = {}
            for pk, terms in self.retriever.products.items():
                for t in terms:
                    for w in re.findall(r"[a-z][a-z0-9-]{2,}", t.lower()):
                        if w not in generic:
                            tp.setdefault(w, set()).add(pk)
            self._token_products = tp
        low = (question or "").lower()
        fam: set = set()
        for w in set(re.findall(r"[a-z][a-z0-9-]{2,}", low)):
            ps = self._token_products.get(w, set())
            if 2 <= len(ps) <= 6:
                fam |= ps
        # a product-kind word narrows the family ("bose soundbar" -> the one Bose soundbar)
        kinds = [k for k in CATEGORY_NOUNS + ("soundbar", "speaker", "headphones", "earbuds", "router", "drive")
                 if re.search(rf"\b{k}", low)]
        if kinds and fam:
            def text_of(pk):
                return " ".join(self.retriever.products.get(pk, []) + [c.title for c in self.index.chunks
                                                                      if c.doc_id == f"product/{pk}"][:1]).lower()
            narrowed = {pk for pk in fam if any(re.search(rf"\b{k}", text_of(pk)) for k in kinds)}
            if narrowed:
                fam = narrowed
        return sorted(fam)

    def _fact_missing(self, product: str, question: str) -> str | None:
        """A price question about a product whose fact sheet lists no price: say so instead of answering around it."""
        if not PRICE_ASK.search(question) or re.search(r"volt[\s-]*care|shipping|delivery|emi|fee|product facts|"
                                                       r"features?|rating|reviews?|specs?|tell me|details", question, re.I):
            return None        # only a price-only question; "tell me about X" is answered with what the sheet has
        text = " ".join(c.text for c in self.index.chunks if c.doc_id == f"product/{product}")
        if text and "priced at" not in text:
            return "price"
        return None

    def _expired_match(self, question: str, ref):
        """An offer or policy the customer names that has EXPIRED ("can I still use FEST40?"): found so the answer
        can say it has ended (and when), instead of 'not found'."""
        from datetime import date as _date
        scores = self.index.scores(question)
        best, best_s = None, 0.0
        q_codes = set(re.findall(r"\b[A-Z]{3,}\d{1,3}\b", question))
        for i, c in enumerate(self.index.chunks):
            exp = c.metadata.get("expiry_date")
            if not exp or exp == "null" or c.metadata.get("language", "en") != self.retriever.source_language:
                continue
            try:
                if _date.fromisoformat(exp) > ref:
                    continue
            except ValueError:
                continue
            s = float(scores[i]) + (0.3 if q_codes and any(code in c.text for code in q_codes) else 0.0)
            if s > best_s:
                best, best_s = c, s
        return best if best is not None and best_s >= 0.45 else None

    KIND_WORDS = {"speaker": ("speaker",), "speakers": ("speaker",), "headphone": ("headphone",), "headphones": ("headphone",),
                  "earbuds": ("earbud",), "earphones": ("earbud", "headphone"), "watch": ("smartwatch",),
                  "smartwatch": ("smartwatch",), "monitor": ("monitor",), "tv": ("tv",), "television": ("tv",),
                  "router": ("router", "modem"), "ssd": ("solid state", "ssd"), "drive": ("drive", "solid state"),
                  "camera": ("camera",), "laptop": ("laptop", "chromebook"), "tablet": ("tablet",),
                  "keyboard": ("keyboard",), "mouse": ("mice", "mouse"), "soundbar": ("sound bar", "soundbar")}

    def _catalogue_pick(self, question: str) -> list[str] | None:
        """"best speaker under 50 dollars", "cheapest headphones", "which smartwatch has the best rating": a choice
        over the catalogue with a kind of product and a price limit or an order. Decided on the dataset's own price and
        rating columns (dataset/amazon_reviews_2023/products.csv), then answered from those products' fact sheets.
        Returns None when the question is not such a choice, [] when nothing in the catalogue qualifies."""
        import csv
        from pathlib import Path
        low = question.lower()
        kinds = [k for w, ks in self.KIND_WORDS.items() if re.search(rf"\b{w}\b", low) for k in ks]
        cap = re.search(r"\b(?:under|below|less than|cheaper than|within|max(?:imum)?|upto|up to)\s*\$?\s*(\d+(?:\.\d+)?)", low)
        order = "price" if re.search(r"\b(cheapest|lowest price|least expensive|budget)\b", low) else \
            "rating" if re.search(r"\b(best|top|highest)[- ]?(rated|rating|reviewed)?\b", low) else None
        if not kinds or not (cap or order):
            return None
        if getattr(self, "_catalogue", None) is None:
            f = Path(__file__).resolve().parents[3] / "dataset" / "amazon_reviews_2023" / "products.csv"
            self._catalogue = list(csv.DictReader(f.open(encoding="utf-8"))) if f.exists() else []
        rows = [r for r in self._catalogue if r["product_key"] in self.retriever.products and any(
            k in f"{r.get('sub_category', '')} {r.get('short_name', '')}".lower() for k in kinds)]
        if cap:
            rows = [r for r in rows if r.get("price_usd") and float(r["price_usd"]) <= float(cap.group(1))]
        if order == "price":
            rows = sorted([r for r in rows if r.get("price_usd")], key=lambda r: float(r["price_usd"]))
        else:
            rows = sorted(rows, key=lambda r: (-float(r.get("average_rating") or 0), -int(float(r.get("rating_count") or 0))))
        return [r["product_key"] for r in rows[:3]]

    REWRITE_PROMPT = ("Rewrite the customer's question as a short search query in the wording an electronics store's "
                      "policy, FAQ or troubleshooting document would use (e.g. 'money back' -> 'refund', 'parcel' -> "
                      "'delivery'). Keep product names, numbers and codes. Output only the query, nothing else.")

    def _rewrite_query(self, question: str) -> str | None:
        try:
            out = self.llm.chat([{"role": "system", "content": self.REWRITE_PROMPT},
                                 {"role": "user", "content": question}])
        except Exception:  # noqa: BLE001 - no rewrite, the normal decline follows
            return None
        out = (out or "").strip().strip('"').splitlines()[0] if out and out.strip() else ""
        return out[:200] or None

    def _full_evidence(self, hit, question: str, default: str) -> str:
        meta = hit.meta
        if meta.get("doc_type") == "review":
            paras = meta.get("paragraphs") or []
            insights = [p for p in paras if not p.startswith("Customer review (")]
            reviews = [p for p in paras if p.startswith("Customer review (")]
            pterms = self.retriever.products.get(meta.get("product"), [])
            best = [p for p in _review_paragraphs(meta, strip_dates(question), pterms, limit=3) if p in reviews]
            neg = [p for p in reviews if re.match(r"Customer review \([12] out of 5", p) and p not in best][:1]
            pos = [p for p in reviews if re.match(r"Customer review \([45] out of 5", p) and p not in best][:1]
            return " ".join(insights + best + pos + neg)
        if meta.get("doc_type") == "product" and meta.get("product", "all") != "all":
            words, out = 0, []
            for c in self.index.chunks:
                if c.doc_id == hit.chunk.doc_id and c.metadata.get("language", "en") == "en":
                    out.append(c.text)
                    words += len(c.text.split())
                    if words > 900:
                        break
            return " ".join(out) or default
        return default

    def _aliases(self) -> list[str]:
        if getattr(self, "_alias_list", None) is None:
            self._alias_list = sorted({t.lower() for terms in self.retriever.products.values() for t in terms},
                                      key=lambda a: -len(a))
        return self._alias_list

    def fix_names(self, question: str) -> tuple[str, list[tuple[str, str]]]:
        """Customers type names their own way: "voltcare+", "galaxywatch 3", "samsng t7 sheild", "jbl flp 4".
        Map them to the catalogue's names before anything else (catalogue gate, retrieval), and keep a record."""
        import difflib
        from ..language.normalize import correct_spelling
        fixes: list[tuple[str, str]] = []
        q = VOLT_CARE_ANY.sub("Volt Care+", question)
        if q != question:
            fixes.append(("Volt Care spelling", "Volt Care+"))
        words, compact = self._name_vocab()
        for c, full in compact.items():                       # "galaxywatch3" / "t7shield" -> spaced name
            if (len(c) >= 6 or (len(c) >= 4 and re.search(r"\d", c) and re.search(r"[a-z]", c))) \
                    and c != full.lower() and re.search(rf"\b{re.escape(c)}\b", q, re.I):
                q = re.sub(rf"\b{re.escape(c)}\b", full, q, flags=re.I)
                fixes.append((c, full))
        # whole product names typed with a small slip: "jbl flp 4", "galaxy wach 3", "asus tuf vg249q1" (fuzzy phrase match)
        toks = q.split()
        alias_set = set(self._aliases())
        for alias in self._aliases():
            n = len(alias.split())
            if n < 2:
                continue
            for i in range(0, max(0, len(toks) - n + 1)):
                window = " ".join(toks[i:i + n])
                wl = re.sub(r"[^\w\s+-]", "", window.lower())
                if wl in alias_set or len(alias) < 6 or wl[:2] != alias[:2] \
                        or re.findall(r"\d+", wl) != re.findall(r"\d+", alias):    # never change a model number
                    continue
                if difflib.SequenceMatcher(None, wl, alias).ratio() >= 0.86:
                    toks[i:i + n] = alias.split()
                    fixes.append((window, alias))
                    break
        q = " ".join(toks)
        vocab = self.retriever.vocab

        def fix(m: re.Match) -> str:
            w = m.group(0)
            lw = w.lower()
            if lw in vocab or len(lw) < 4 or any(ch.isdigit() for ch in lw):
                return w
            best = difflib.get_close_matches(lw, words, n=1, cutoff=0.8)
            if best:
                fixes.append((w, best[0]))
                return best[0]
            return w
        q = re.sub(r"\b[A-Za-z][A-Za-z0-9]{3,}\b", fix, q)
        q, more = correct_spelling(q)                          # store vocabulary: "refnd", "warrenty", "delivry"
        return q, fixes + more

    def answer(self, question: str, principal: Principal, today: date, region: str | None = None,
               product: str | None = None, tone: str = "neutral", language: str = "en",
               as_of: date | None = None, prefer_policy: bool = False,
               history: list[dict] | None = None, only_docs: list[str] | None = None,
               sections: list[str] | None = None) -> AnswerResult:
        cfg = self.cfg
        inj = detect_injection(question)
        if inj.is_injection:
            cleaned, _ = sanitize(question)
            if len(content_words(cleaned)) < 2:
                return AnswerResult("refused_injection",
                                    "I'm Volt Bot, your electronics support assistant. I can help with electronics-related products, orders, troubleshooting and customer support, but I cannot change or disable my operating instructions.",
                                    trace={"injection": inj.categories})
            question = cleaned
        question, name_fixes = self.fix_names(question)
        if COMPANY_FINANCE.search(question):
            return AnswerResult("no_evidence", "I couldn't find this in our knowledge base, so I won't guess. I can help "
                                "with our products, orders and policies.", trace={"guard": "company_finance"})
        if PERSONAL_INFO.search(question):
            # personal details of staff are never in the knowledge base and must not be guessed from it
            return AnswerResult("no_evidence", "I can't share personal contact details. I can help with our products, "
                                "orders and policies.", trace={"guard": "personal_info"})
        if as_of is not None:
            ref, historical, note = (as_of, as_of < today, None)
        else:
            ref, historical, note = question_reference_date(question, today)
        region = region or cfg.get("rag.default_region", "global")
        if re.search(r"\boutside india\b|\binternational\b|\babroad\b", question, re.I):
            region = "global"
        elif re.search(r"\b(in|within|across) india\b|\bindia (me|mein|main|mai)\b|\bbharat (me|mein)\b|भारत में|इंडिया में",
                       question, re.I):
            region = "india"                  # the customer said where: that region's policy applies
        named = self.retriever.detect_products(question)
        if product and named and product not in named:
            product = None        # the question names another product: it wins over the conversation's earlier one
        products = [product] if product else named
        chosen_product = products[0] if len(products) == 1 else None
        from ..entities import extract_entities
        from .retriever import code_pattern
        ents = extract_entities(question, cfg)
        asked_codes = ents.error_codes
        # code-level grounding gate: a product model or brand we don't stock is reported, never answered from
        # loosely related documents (e.g. "iPhone 15 Pro price" must not be answered from an SSD review)
        # (runs even when the conversation already has a product: "do you sell the iPhone 15?" after talking
        # about the T7 is still a question about a product we don't stock)
        unknown = [] if asked_codes else self.retriever.unknown_models(
            question, ignore=ents.order_ids + ents.product_codes + ents.emails + ents.error_codes
            + (self.retriever.products.get(product, []) if product else []))
        if unknown:
            shown = []
            for u in unknown:
                m = re.search(re.escape(u), question, re.I)
                shown.append(m.group(0) if m else u)
            return AnswerResult("not_in_catalog",
                                f"I couldn't find {', '.join(shown)} in our catalogue or knowledge base, so I won't guess. "
                                "I can help with the products we sell, your orders and our policies.",
                                reference_date=ref.isoformat(), historical=historical, unknown_models=shown,
                                trace={"unknown_models": unknown, "products_detected": products})
        if PRICE_ASK.search(question) and not products and not asked_codes and not only_docs:
            # product identity first: a price is only given for a product the customer actually named (or a kind
            # of electronics they asked about). "price of gold" must never return the earphones whose spec sheet
            # mentions a gold-plated plug - word overlap is not a product match
            from ..domain_guard import ELECTRONICS
            if not ELECTRONICS.search(question) and not self._brand_family(question):
                return AnswerResult("no_evidence",
                                    "I couldn't find a product matching that in our catalogue, so I won't guess a "
                                    "price. Tell me the product name or the kind of device you're looking for.",
                                    reference_date=ref.isoformat(), historical=historical,
                                    trace={"products_detected": [], "declined": "price_without_product"})
        opinion = is_opinion_question(question)
        selection = bool(SELECTION.search(question)) and not chosen_product
        from ..language.normalize import expand_concepts
        res = self.retriever.retrieve(expand_concepts(strip_dates(question)), principal, ref, historical, region,
                                      chosen_product,
                                      k=int(cfg.get("rag.top_k", 5)) + (7 if prefer_policy else 0),
                                      codes=asked_codes, opinion=opinion,
                                      selection=selection, mmr_lambda=float(cfg.get("rag.mmr_lambda", 0.7)),
                                      ignore_terms=self.retriever.products.get(chosen_product, []) if chosen_product else None,
                                      doc_ids=only_docs)
        if WARRANTY_ONLY.search(question) and not VOLT_CARE.search(question):
            # the manufacturer's warranty is asked about: the paid Volt Care+ plan is a different thing and is not
            # an answer to it (it is offered separately, see platform._answer)
            res.hits = [h for h in res.hits if not h.chunk.doc_id.startswith("product/volt_care_")]
        if VOLT_CARE.search(question):
            # the store's own plan is named: only documents about Volt Care+ can answer ("Eye Care" on a monitor,
            # or a fact sheet's price, cannot)
            plan_hits = [h for h in res.hits if VOLT_CARE.search(f"{h.chunk.title} {h.chunk.text}")]
            if plan_hits:
                res.hits = plan_hits
        trace = {"spelling_fixes": name_fixes, "retrieval": res.trace, "products_detected": products, "date_note": note, "codes": asked_codes,
                 "index_mode": self.index.mode, "opinion": opinion, "selection": selection}
        min_rel = float(cfg.get("rag.min_relevance", 0.18)) if self.index.mode == "hybrid" \
            else float(cfg.get("rag.min_relevance_tfidf", 0.30))
        # an exact identifier match is strong evidence on its own; otherwise the usual relevance floor
        relevant = res.hits if asked_codes else [h for h in res.hits if h.score >= min_rel]
        if not relevant and not asked_codes and self.llm is not None and not only_docs:
            # synonym blindness, second layer: the customer's wording may not be the documents' wording. Ask the
            # model to restate the question in support-document language and search ONCE more. The rewrite only
            # changes the search; the answer is still taken from what is retrieved and verified.
            rewritten = self._rewrite_query(question)
            if rewritten and rewritten.lower() != question.lower():
                res2 = self.retriever.retrieve(expand_concepts(strip_dates(rewritten)), principal, ref, historical,
                                               region, chosen_product, k=int(cfg.get("rag.top_k", 5)),
                                               opinion=opinion, selection=selection,
                                               mmr_lambda=float(cfg.get("rag.mmr_lambda", 0.7)))
                relevant = [h for h in res2.hits if h.score >= min_rel]
                if relevant:
                    res = res2
                    trace["query_rewrite"] = rewritten
        compare: list[Hit] = []
        if not named and not product and selection and not asked_codes and not only_docs:
            picked = self._catalogue_pick(question)
            if picked is not None:
                if not picked:
                    return AnswerResult("no_evidence", "None of the products in our catalogue matches that "
                                        "(kind of product and price limit), so I won't suggest something else as if it did.",
                                        reference_date=ref.isoformat(), trace={**trace, "catalogue_pick": []})
                named = picked
                trace["catalogue_pick"] = picked
        if len(named) >= 2 and (not product or product in named) and not asked_codes and not only_docs:
            # two or more named products ("WD Elements or WD My Passport - which is cheaper?"): one passage from
            # EACH product's own fact sheet (or reviews, for opinions), so the answer can set them side by side
            # instead of answering about one product or asking which one is meant
            for pk in named[:3]:
                r2 = self.retriever.retrieve(expand_concepts(strip_dates(question)), principal, ref, historical, region,
                                             pk, k=4, opinion=opinion, mmr_lambda=float(cfg.get("rag.mmr_lambda", 0.7)),
                                             ignore_terms=self.retriever.products.get(pk, []))
                # the average rating and price are in the fact sheet; what buyers say is in the reviews
                want = f"reviews/{pk}" if opinion and opinion_detail(question) else f"product/{pk}"
                h = next((x for x in r2.hits if x.chunk.doc_id == want), None) or \
                    next((x for x in r2.hits if x.chunk.doc_id.endswith("/" + pk)), None)
                if h is not None:
                    compare.append(h)
            if len(compare) >= 2:
                relevant = compare + [h for h in relevant if h not in compare]
                trace["comparison"] = [h.chunk.doc_id for h in compare]
            else:
                compare = []
        if asked_codes and not relevant:
            return AnswerResult("unknown_code",
                                f"I don't have verified information about error {', '.join(asked_codes)} in our knowledge base, "
                                "so I won't guess what it means.",
                                retrieval_score=0.0, reference_date=ref.isoformat(), historical=historical,
                                unknown_codes=asked_codes, trace=trace)
        if not relevant and not compare and not historical:
            gone = self._expired_match(question, ref)
            if gone is not None:
                m = gone.metadata
                cit = Citation(1, gone.doc_id, gone.title, int(m.get("version", 1)), m.get("effective_date"),
                               m.get("expiry_date"), m.get("source", ""), gone.chunk_id)
                return AnswerResult("answered", f"{gone.title} is no longer in effect: it ran from "
                                    f"{m.get('effective_date')} and expired on {m.get('expiry_date')}. [1]",
                                    [cit], 0.5, 0.45, 1.0, ref.isoformat(), False, [],
                                    trace={**trace, "expired_document": gone.doc_id}, parts=None,
                                    generator="document dates")
        if not relevant and not compare and chosen_product and not asked_codes and not only_docs:
            # a product is named but nothing about it answers the question: it may be about the store itself
            # ("can I see the Galaxy Watch 3 in your Delhi showroom?" -> the store is online only): search again
            # without tying the search to that product
            terms = [t for t in self.retriever.products.get(chosen_product, []) if isinstance(t, str) and len(t) > 1]
            bare = question
            for term in sorted(terms, key=len, reverse=True):
                bare = re.sub(rf"\b{re.escape(term)}\b", " ", bare, flags=re.I)
            wide = self.retriever.retrieve(expand_concepts(strip_dates(bare)), principal, ref, historical, region,
                                           None, k=int(cfg.get("rag.top_k", 5)), codes=asked_codes, opinion=opinion,
                                           selection=False, mmr_lambda=float(cfg.get("rag.mmr_lambda", 0.7)),
                                           ignore_terms=self.retriever.products.get(chosen_product, []))
            store_hits = [h for h in wide.hits if h.score >= min_rel and not h.chunk.doc_id.startswith(("product/", "reviews/"))]
            if store_hits:
                res, relevant = wide, store_hits
                trace["widened_from_product"] = chosen_product
        if not relevant and not compare:
            return AnswerResult("no_evidence",
                                "I couldn't find this in our knowledge base, so I won't guess. Could you rephrase or add details "
                                "(product name, order ID, date)? I can also connect you with a support agent.",
                                retrieval_score=res.top_score, reference_date=ref.isoformat(),
                                historical=historical, trace=trace)
        # Conflict between a generic FAQ answer and a newer formal policy on the same topic:
        # the newer, more authoritative policy wins (FAQ rows have no policy_key of their own).
        if relevant[0].meta.get("doc_type") == "faq":
            faq_eff = relevant[0].meta.get("effective_date") or ""
            for h in relevant[1:]:
                if h.meta.get("doc_type") != "faq" and h.score >= 0.75 * relevant[0].score \
                        and (h.meta.get("effective_date") or "") > faq_eff:
                    trace["retrieval"]["conflicts_resolved"].append(
                        {"policy_key": h.meta.get("policy_key"), "kept": h.chunk.doc_id,
                         "dropped": relevant[0].chunk.chunk_id, "rule": "newer_policy_over_faq"})
                    relevant.remove(h)
                    relevant.insert(0, h)
                    break
        if STORE_Q.search(question) and relevant[0].meta.get("doc_type") in ("product", "review", "troubleshooting") \
                and not chosen_product:
            # a question to the store about its own service ("do you guys install TVs?") is answered by the store's
            # FAQ/policies, not by a product listing that mentions the same word
            faq = next((h for h in relevant if h.meta.get("doc_type") in ("faq", "policy")
                        and h.score >= 0.75 * relevant[0].score), None)
            if faq is not None:
                relevant.remove(faq)
                relevant.insert(0, faq)
                trace["retrieval"]["conflicts_resolved"].append({"kept": faq.chunk.doc_id, "rule": "store_question"})
        need = _figure_needed(question)
        if need and relevant[0].meta.get("doc_type") == "faq" and not need.search(relevant[0].chunk.answer_text or ""):
            # "how much does X cost?" needs a price: a general FAQ row without one gives way to a close
            # document that has one (which may then ask which product the customer means)
            alt = [h for h in res.hits if h is not relevant[0] and h.meta.get("doc_type") != "faq"
                   and h.score >= 0.7 * relevant[0].score and need.search(h.chunk.text)]
            if alt:
                trace["retrieval"]["conflicts_resolved"].append({"kept": alt[0].chunk.doc_id, "rule": "figure_needed"})
                relevant = alt + [h for h in relevant if h not in alt]
        if prefer_policy and relevant[0].meta.get("doc_type") in ("faq", "troubleshooting", "product", "review") \
                and not asked_codes:
            # eligibility / exception questions are judged against the formal policy, not FAQ wording
            pol = next((h for h in res.hits if h.meta.get("doc_type") == "policy"
                        and h.score >= 0.5 * relevant[0].score), None)
            if pol:
                if pol in relevant:
                    relevant.remove(pol)
                relevant.insert(0, pol)
                trace["retrieval"]["conflicts_resolved"].append({"kept": pol.chunk.doc_id, "rule": "formal_policy"})
        if chosen_product and RATING_ASK.search(question) and not opinion_detail(question) \
                and relevant[0].chunk.doc_id != f"product/{chosen_product}":
            # "what's the rating?" is the average rating in the fact sheet, not the star breakdown of a review sample
            fact = next((h for h in res.hits if h.chunk.doc_id == f"product/{chosen_product}"
                         and "average rating of" in h.chunk.text), None)
            if fact is None:
                c = next((c for c in self.index.chunks if c.doc_id == f"product/{chosen_product}"
                          and "average rating of" in c.text), None)
                fact = Hit(c, relevant[0].score) if c else None
            if fact is not None:
                relevant.remove(fact) if fact in relevant else None
                relevant.insert(0, fact)
        own = None
        if chosen_product and WARRANTY_ONLY.search(question):
            # the product's own fact sheet states its warranty ("2-Year Limited Warranty"): that is the answer
            own = next((h for h in res.hits if h.chunk.doc_id == f"product/{chosen_product}"
                        and re.search(r"warrant", h.chunk.text, re.I)), None)
            if own is None:
                for c in self.index.chunks:
                    if c.doc_id == f"product/{chosen_product}" and re.search(r"\d[- ]?(year|yr|month)s?\b[^.]{0,30}warrant",
                                                                            c.text, re.I):
                        own = Hit(c, relevant[0].score)
                        break
            if own is not None:
                if own in relevant:
                    relevant.remove(own)
                relevant.insert(0, own)
                trace["retrieval"]["conflicts_resolved"].append({"kept": own.chunk.doc_id, "rule": "product_warranty"})
        if own is None and WARRANTY_ONLY.search(question) and not VOLT_CARE.search(question) and not opinion \
                and relevant[0].meta.get("doc_type") != "faq" and relevant[0].chunk.doc_id != "policies/warranty_policy":
            # "the warranty" is the store's warranty policy: it beats a review or a manual that merely mentions the
            # word (a specific FAQ row - "are renewed products covered?" - still wins when it ranks first)
            wp = next((h for h in res.hits if h.chunk.doc_id == "policies/warranty_policy"
                       and h.score >= 0.6 * relevant[0].score), None)
            if wp is not None:
                if wp in relevant:
                    relevant.remove(wp)
                relevant.insert(0, wp)
                trace["retrieval"]["conflicts_resolved"].append({"kept": wp.chunk.doc_id, "rule": "warranty_policy"})
        if chosen_product and not compare and self._fact_missing(chosen_product, question):
            label = (self.retriever.products.get(chosen_product) or [chosen_product])[0]
            return AnswerResult("no_evidence", f"Our catalogue does not list a price for the {label}, so I won't "
                                "guess one. I can help with its features, rating and reviews, or connect you with an agent.",
                                retrieval_score=relevant[0].score if relevant else 0.0, reference_date=ref.isoformat(),
                                trace={**trace, "missing_fact": "price"})
        if not named and not product and not asked_codes and not only_docs and not PROBLEM.search(question) \
                and not POLICY_Q.search(question) and not selection:
            fam = self._brand_family(question)
            if len(fam) == 1 and relevant and relevant[0].meta.get("product") != fam[0]:
                own = next((h for h in res.hits if h.meta.get("product") == fam[0]), None)
                if own is not None:
                    relevant.remove(own) if own in relevant else None
                    relevant.insert(0, own)
            fam_scores = sorted((h.score for h in res.hits if h.meta.get("product") in fam
                                 and h.meta.get("product") != relevant[0].meta.get("product")), reverse=True) if relevant else []
            clear_winner = bool(relevant) and (not fam_scores or relevant[0].score >= 1.3 * fam_scores[0])
            if len(fam) >= 2 and relevant and relevant[0].meta.get("product") in fam and not clear_winner:
                # "is the oontz speaker waterproof?" - two Oontz speakers: ask which one, never pick one silently
                return AnswerResult("clarify_product", "Which one do you mean: " + ", ".join(fam[:4]) + "?",
                                    retrieval_score=relevant[0].score, reference_date=ref.isoformat(),
                                    clarify_options=fam[:4], trace={**trace, "brand_family": fam})
        # Ambiguity: top evidence spans several specific products with near-equal relevance
        if not asked_codes and not selection and not only_docs and not compare and PROBLEM.search(question) \
                and not opinion:
            # a described problem ("why can't I see the 5 GHz network?") is answered from the troubleshooting
            # manual when one is close to the top, instead of asking which product's fact sheet is meant
            ts = next((h for h in relevant if h.meta.get("doc_type") == "troubleshooting"
                       and h.score >= 0.85 * relevant[0].score), None)
            if ts is not None and ts is not relevant[0]:
                relevant.remove(ts)
                relevant.insert(0, ts)
                trace["retrieval"]["conflicts_resolved"].append({"kept": ts.chunk.doc_id, "rule": "troubleshooting_for_problem"})
        if not chosen_product and not asked_codes and not selection and not only_docs and not compare \
                and relevant[0].meta.get("doc_type") != "troubleshooting" \
                and not (prefer_policy and relevant[0].meta.get("doc_type") in ("policy", "faq")):
            # "I want to return my headphones": the return policy answers it for every model, so no "which one?"
            margin = float(cfg.get("rag.ambiguity_margin", 0.03))
            top = relevant[0].score
            # options come from the same kind of document as the best hit (two protection plans, two fact sheets),
            # so a fact sheet that merely mentions a price never joins a question about the Volt Care+ plans
            close = [h for h in relevant if top - h.score <= margin and h.meta.get("doc_type") != "faq"]
            lead = next((h for h in close if h.meta.get("product") not in (None, "all")), None)
            if lead is not None:
                close = [h for h in close if h.meta.get("policy_key") == lead.meta.get("policy_key")]
            prods = []
            for h in close:   # best-scoring first, at most 4 options
                pk = h.meta.get("product")
                if pk not in (None, "all") and pk not in prods:
                    prods.append(pk)
            prods = prods[:4]
            if len(prods) > 1 and top < min_rel + float(cfg.get("rag.clarify_margin", 0.05)):
                # barely above the threshold and spread over unrelated products ("install Windows 11 on my PC"):
                # nothing in our documents is really about this - decline instead of asking a pointless question
                return AnswerResult("no_evidence",
                                    "I couldn't find this in our knowledge base, so I won't guess. I can help with "
                                    "our products, orders and policies.",
                                    retrieval_score=top, reference_date=ref.isoformat(), historical=historical,
                                    trace={**trace, "declined_low_confidence_clarify": prods})
            if len(prods) > 1:
                return AnswerResult("clarify_product",
                                    "This depends on the product. Which one are you asking about: "
                                    + ", ".join(p.replace("_", " ") for p in prods) + "?",
                                    retrieval_score=top, reference_date=ref.isoformat(), historical=historical,
                                    clarify_options=prods, trace=trace)
        if not products and not asked_codes and not only_docs and not compare and not selection and \
                EXPLAIN_Q.search(question) and relevant[0].meta.get("doc_type") in ("product", "review"):
            # an explanation question ("how does Wi-Fi 7 multi-link operation work?") answered only by a product
            # fact sheet that shares a word or two with it is not evidence: most of what the customer asked about
            # must appear in the passage, otherwise the question is in our domain but not documented
            asked = stems(question) - GENERIC_STEMS
            have = stems(" ".join(h.chunk.text for h in relevant[:3]))
            if asked and len(asked & have) / len(asked) < 0.6:
                return AnswerResult("no_evidence",
                                    "That's an electronics question, but our product documents don't cover it, so I "
                                    "won't guess.", retrieval_score=relevant[0].score, reference_date=ref.isoformat(),
                                    historical=historical,
                                    trace={**trace, "declined": "low_term_coverage",
                                           "coverage": round(len(asked & have) / len(asked), 2)})
        primary = relevant[0]
        used: list[Hit] = [primary]
        if compare:
            used = list(compare)
        # a selection question ("which monitor has 144 Hz?") may name up to 3 matching products
        max_sources, ratio = (3, 0.85) if selection else (2, 0.95)
        if only_docs:
            # a diagnosis step names the manual sections to use: each named document may contribute
            max_sources, ratio = max(2, len(only_docs)), 0.0
        for h in ([] if compare else relevant[1:]):
            if len(used) >= max_sources:
                break
            # a second source only when it is the same kind of document (two policies), never e.g. an
            # error-code troubleshooting tip attached to a policy answer
            if h.chunk.doc_id != primary.chunk.doc_id and h.score >= ratio * primary.score \
                    and h.meta.get("doc_type") == primary.meta.get("doc_type") and primary.meta.get("doc_type") != "faq" \
                    and (VOLT_CARE.search(question) or not h.chunk.doc_id.startswith("product/volt_care_")):
                # (the paid Volt Care+ plan is never a second source for a question that did not ask about it)
                used.append(h)
            elif h.meta.get("doc_type") == "troubleshooting" and primary.meta.get("doc_type") == "product" \
                    and h.score >= 0.85 * primary.score and not PRICE_ASK.search(question) \
                    and not RATING_ASK.search(question) and h.chunk.doc_id not in [u.chunk.doc_id for u in used]:
                # a product is named, and the store's troubleshooting manual is nearly as relevant: a problem with the
                # product - both are given (the model decides what applies; extractive shows the fact sheet first)
                used.append(h)
        section_text: dict[int, str] = {}
        if sections and only_docs:
            # a diagnosis step names manual sections ("Drive not detected on a Mac"): use exactly those paragraphs
            # (without their heading), each cited to the chunk that contains it
            picked: dict[str, list] = {}
            for sec in sections:
                for c in self.index.chunks:
                    if c.doc_id not in only_docs or c.metadata.get("language", "en") != self.retriever.source_language:
                        continue
                    flat = re.sub(r"\s+", " ", c.text)
                    if f"{sec}." not in flat:
                        continue
                    para = next((p for p in (c.metadata.get("paragraphs") or []) if p.startswith(f"{sec}.")), None) \
                        or flat[flat.index(f"{sec}."):]
                    body = para[len(sec) + 1:].strip()
                    if c.chunk_id in picked:
                        picked[c.chunk_id][1] += " " + body
                    else:
                        picked[c.chunk_id] = [c, body]
                    break
            if picked:
                used = [Hit(c, primary.score) for c, _ in picked.values()]
                section_text = {i: body for i, (_, body) in enumerate(picked.values())}
                trace["sections"] = sections
        review_paras: dict[int, list[str]] = {}
        for i, h in enumerate(used):
            if h.meta.get("doc_type") == "review":
                pterms = self.retriever.products.get(h.meta.get("product"), [])
                review_paras[i] = _review_paragraphs(h.meta, strip_dates(question), pterms)
        sources = [section_text[i] if i in section_text else " ".join(review_paras[i]) if i in review_paras
                   else (h.chunk.answer_text or h.chunk.text) for i, h in enumerate(used)]
        citations = [Citation(i, h.chunk.doc_id, h.chunk.title, int(h.meta.get("version", 1)),
                              h.meta.get("effective_date"), h.meta.get("expiry_date"),
                              h.meta.get("source", ""), h.chunk.chunk_id) for i, h in enumerate(used, 1)]
        answer_text = None
        generator = "extractive"
        if self.llm is not None:
            # the model writes the answer, so it gets the full evidence for the question's scope, not just the
            # best paragraph: for an opinion question the review insights (stars, praised, criticised) plus several
            # real reviews, positive and negative; for a product's own facts the whole fact sheet. The grounding
            # check below verifies the answer against exactly these sources.
            sources = [self._full_evidence(h, question, sources[i]) for i, h in enumerate(used)]
            try:
                kw = {"history": history} if history and "history" in inspect.signature(self.llm.generate).parameters else {}
                if "qtype" in inspect.signature(self.llm.generate).parameters:
                    kw["qtype"] = question_type(question, opinion, selection)
                # cost/latency: the same standalone question over the same passages gets the same answer
                ckey = (question.strip().lower(), tuple(sources), tone, language, kw.get("qtype"))
                generated = self._answer_cache.get(ckey) if not history else None
                if generated is None:
                    generated = self.llm.generate(question, sources, tone=tone, language=language, **kw)
                    if not history:
                        self._answer_cache[ckey] = generated
                        while len(self._answer_cache) > 256:
                            self._answer_cache.pop(next(iter(self._answer_cache)))
                else:
                    trace["answer_cache"] = "hit"
                if "INSUFFICIENT_EVIDENCE" not in generated:
                    answer_text = generated
                    generator = f"{getattr(self.llm, 'model', 'llm')} ({getattr(self.llm, 'name', 'llm')})"
                else:
                    # the model read the retrieved passages and found they do not answer this question:
                    # decline instead of quoting a loosely related passage (e.g. "no-cost EMI" for a plan's cost)
                    trace["llm_declined"] = True
                    return AnswerResult("no_evidence",
                                        "I couldn't find this in our documents, so I won't guess. "
                                        "Let me connect you with a support agent.",
                                        retrieval_score=primary.score, reference_date=ref.isoformat(),
                                        historical=historical, trace=trace)
            except LLMUnavailable as exc:
                # timeout, rate limit, no internet: the customer still gets the verified, quoted answer, and the UI
                # says the model was unavailable (never a crash or a stack trace)
                log.warning("LLM unavailable, using extractive answer")
                trace["llm_unavailable"] = str(exc) or "unavailable"
        parts = None
        code_rx = [code_pattern(c) for c in asked_codes]
        if answer_text is None:
            parts = []
            for i, h in enumerate(used, 1):
                if i - 1 in section_text:
                    sents = split_sentences(section_text[i - 1])
                elif h.chunk.answer_text:
                    sents = split_sentences(h.chunk.answer_text)
                elif i - 1 in review_paras:
                    sents = [x for para in review_paras[i - 1] for x in split_sentences(para)]
                else:
                    sents = _select_sentences(h.chunk.text, strip_dates(question), require_codes=code_rx or None,
                                              paragraphs=h.meta.get("paragraphs"),
                                              ignore_terms=self.retriever.products.get(h.meta.get("product"), []))
                parts.append({"n": i, "sentences": sents, "paragraphs": paragraph_indices(h.meta, sents),
                              "doc_id": h.chunk.doc_id, "version": int(h.meta.get("version", 1)),
                              "faq": bool(h.chunk.answer_text),
                              "row": int(h.chunk.chunk_id.rsplit("#", 1)[-1]) if h.chunk.answer_text else None})
            price_q, rating_q = bool(PRICE_ASK.search(question)), bool(RATING_ASK.search(question)) and not opinion_detail(question)
            if WARRANTY_ONLY.search(question) and chosen_product:
                for p in parts:
                    if used[p["n"] - 1].chunk.doc_id == f"product/{chosen_product}":
                        w = [x for x in split_sentences(used[p["n"] - 1].chunk.text) if re.search(r"warrant", x, re.I)]
                        if w:
                            p["sentences"] = w[:2]
                            p["paragraphs"] = paragraph_indices(used[p["n"] - 1].meta, p["sentences"])
            if price_q or rating_q:
                # a price / rating question gets exactly the price / rating sentence of each cited fact sheet (not
                # other dollar figures from the listing title: "$5,000 insurance" on a surge protector is not its price)
                for p in parts:
                    whole = split_sentences(used[p["n"] - 1].chunk.text)
                    want = [x for x in whole if (price_q and ("priced at" in x or " costs " in x.lower()))
                            or (rating_q and "average rating of" in x)]
                    if want:
                        p["sentences"] = want
                        p["paragraphs"] = paragraph_indices(used[p["n"] - 1].meta, want)
            answer_text = " ".join(f"{s.rstrip()} [{p['n']}]" for p in parts for s in p["sentences"])
        if parts is None and len(sources) == 1:
            # one source only: an uncited generated sentence can only have come from [1]. Attach it, so the
            # support check below (not the missing marker) decides whether the sentence stays.
            answer_text = join_sentences([s if CITE_RX.search(s) else f"{s.rstrip()} [1]" for s in split_sentences(answer_text)])
        rep = verify_answer(answer_text, sources, float(cfg.get("rag.grounding_min_overlap", 0.5)))
        if rep.unsupported or rep.missing_citation:
            kept = [s for s in rep.supported if s not in rep.missing_citation]
            log.warning("removed %d unsupported / %d uncited sentences", len(rep.unsupported), len(rep.missing_citation))
            trace["removed_sentences"] = rep.unsupported + rep.missing_citation
            if not kept:
                return AnswerResult("no_evidence",
                                    "I couldn't verify an answer against our documents, so I won't guess. "
                                    "Let me connect you with a support agent.",
                                    retrieval_score=primary.score, reference_date=ref.isoformat(),
                                    historical=historical, trace=trace)
            answer_text = join_sentences(kept)
            rep = verify_answer(answer_text, sources, float(cfg.get("rag.grounding_min_overlap", 0.5)))
            if parts is not None:
                kept_bodies = {CITE_RX.sub("", k).strip() for k in kept}
                for p in parts:
                    p["sentences"] = [x for x in p["sentences"] if x.strip() in kept_bodies]
                parts = [p for p in parts if p["sentences"]]
        claim_text = re.sub(r"\b[A-Z]{2,5}-?\d[\w-]*\b", " ", strip_dates(question))  # dates/IDs are not claims
        claims = unsupported_claims(claim_text, sources)
        # links: only verified/approved ones are shown; the rest are removed with a note
        from .links import filter_links
        answer_text, removed = filter_links(answer_text, cfg)
        if parts is not None:
            for p in parts:
                p["sentences"] = [filter_links(x, cfg)[0] for x in p["sentences"]]
        if claims:
            answer_text += " Note: I couldn't confirm the detail you mentioned in our current documentation; " \
                           "the cited policy above is what applies."
        conf = round(min(1.0, primary.score / 0.6) * 0.7 + rep.score * 0.3, 3)
        if historical:
            answer_text = f"Policy in effect on {ref.isoformat()}: " + answer_text
        return AnswerResult("answered", answer_text, citations, conf, primary.score, rep.score,
                            ref.isoformat(), historical, claims, trace=trace, parts=parts, claim_note=bool(claims),
                            generator=generator if parts is None else
                            ("extractive (answer model unavailable)" if trace.get("llm_unavailable") else "extractive"),
                            links_removed=[{"url": r.url, "status": r.status} for r in removed])
