"""Domain guardrail: is this message inside Volt's business (consumer electronics support) at all?

Runs in the backend before retrieval, conversation memory, escalation and ticket creation, so neither the LLM
nor customer instructions can switch it off. It judges the whole message, not single keywords:

    in_scope      - names an electronics product, device part or support topic (order, refund, warranty...)
    mixed         - an electronics request *and* an unrelated one: the electronics part is served, the rest declined
    out_of_scope  - clearly about another subject (maths/statistics, homework, programming, politics,
                    entertainment, general knowledge, personal assistance) with no electronics angle
    unknown       - no signal either way: the knowledge-base relevance check after retrieval decides

How it decides (no per-message rules):
1. Semantic: the message (each clause of it) is embedded with the same MiniLM model the retriever uses and
   compared with labelled example messages (config/domain_exemplars.yaml) - a nearest-neighbour vote on meaning,
   so unfamiliar wording, typos and new products are judged by what they are about, not by matching words.
2. Evidence from the conversation: a product of ours, an order ID or a support intent keeps a clause in scope.
3. Lexicon fallback: only when the embedding model is unavailable (or the vote is a tie) the broad electronics
   vocabulary and subject lists below decide.

"What is electricity?" or "how does a television circuit work?" stay in scope (electronics); "what is
hypothesis testing?" or "explain Python programming" do not.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ELECTRONICS = re.compile(
    r"\b(electr\w*|device\w*|gadget\w*|appliance\w*|tv|tvs|television\w*|smart ?tv|phone\w*|smartphone\w*|mobile\w*|"
    r"iphone|android|laptop\w*|notebook pc|computer\w*|pc|desktop|tablet\w*|ipad|camera\w*|lens|headphone\w*|"
    r"headset\w*|earbud\w*|earphone\w*|airpods|speaker\w*|soundbar\w*|audio|router\w*|modem\w*|wi-?fi|wifi|"
    r"bluetooth|charg\w*|batter\w*|power ?bank|cable\w*|hdmi|usb|type-?c|adapter\w*|plug\w*|socket|monitor\w*|"
    r"screen\w*|display\w*|keyboard\w*|mouse|printer\w*|smart ?watch\w*|watch\w*|wearable\w*|fitness band|console\w*|"
    r"playstation|xbox|ssd\w*|hard ?drive|hard ?disk|memory card|pen ?drive|storage|firmware|remote\w*|projector\w*|"
    r"drone\w*|gimbal|microphone|mic|circuit\w*|volt(age|s)?|amp(s|ere)?|watt\w*|wattage|resistor\w*|capacitor\w*|"
    r"transistor\w*|semiconductor\w*|chip ?set|processor|cpu|gpu|ram|refrigerator|fridge|washing machine|microwave|"
    r"air ?conditioner|\bac\b|inverter|ups|led|oled|qled|lcd|pixel\w*|resolution|refresh rate|hz|mah|gb|tb|"
    r"specs?|specification\w*|model number|serial number|warrant\w*|repair\w*|replace\w*|refund\w*|return\w*|"
    r"order\w*|deliver\w*|shipping|shipment|courier|track(ing)?|invoice\w*|payment\w*|paid|charged|emi|"
    r"cancel\w*|ticket\w*|complain\w*|support|agent|human|catalog\w*|product\w*|"
    r"install\w*|set ?up|setup|pair(ing)?|reset|reboot|restart|update\w*|"
    r"troubleshoot\w*|not working|stopped working|won'?t (turn|switch|charge|connect|pair)|doesn'?t (turn|work|"
    r"charge|connect)|broken|damaged|defect\w*|overheat\w*|volt|store|shop|account|login|sign ?in|password)\b",
    re.I)

# subjects outside Volt's business, matched as topics (several words of context), not as stray words
OFF_TOPIC = [
    ("maths_statistics", r"\b(hypothes[ie]s testing|null hypothes[ie]s|p-?values?|t-?tests?|chi-?squared?|anova|"
                         r"standard deviation|variance of|regression (analysis|model|line)|linear regression|"
                         r"confidence interval|probability (of|distribution|theory)|bayes(ian)?( theorem)?|"
                         r"normal distribution|central limit|correlation coefficient|mean,? median|median and mode|"
                         r"calculus|derivative of|integral of|algebra\w*|quadratic|"
                         r"equation\w*|theorem|pythagor\w*|trigonometr\w*|logarithm\w*|matri(x|ces)|prime numbers?|"
                         r"factorial|fibonacci|solve (for )?x|statistic(s|al)? )\b|\bsolve\b[^.?!]{0,30}=|\b\d*[a-z]\s*[\+\-]\s*\d+\s*=\s*\d+|(?<![\w-])\d{1,6} ?[\+\*/×] ?\d{1,6} ?(=|\?|$)"),
    # prices that are not about electronics: commodities, markets, currencies, property ("price of gold")
    ("markets_commodities", r"\b((price|rate|cost|value|prices|rates)\s+(of\s+)?(today'?s?\s+)?(gold|silver|platinum|"
                            r"diamonds?|crude|oil|petrol|diesel|gas|onions?|tomatoes|vegetables|land|property|houses?|"
                            r"flats?|bitcoin|ethereum|crypto\w*|shares?|stocks?|dollars?|euros?|rupees?|usd|inr)|"
                            r"(gold|silver|platinum|petrol|diesel|crude oil|bitcoin|crypto|dollar|rupee|euro|share|"
                            r"stock|sensex|nifty)\s+(price|rate|value)s?|stock market|share market|sensex|nifty|"
                            r"nasdaq|dow jones|forex|exchange rate|currency rate|mutual funds?|fixed deposit|"
                            r"real estate|property (price|rate)s?|"
                            r"precio del (oro|plata|petr[oó]leo|d[oó]lar)|prix de l'?(or|argent)|prix du (p[ée]trole|"
                            r"dollar)|sone (ka|ki) (bhav|bhaav|rate|daam|keemat|price)|chandi (ka|ki) (bhav|rate|"
                            r"daam|keemat|price)|सोने (का|की) (भाव|दाम|कीमत)|चांदी (का|की) (भाव|दाम|कीमत))\b"),
    ("academic", r"\b(homework|assignment|essay|thesis|dissertation|exam (question|answer)s?|syllabus|"
                 r"photosynthesis|mitochondria|cell division|dna|evolution|periodic table|chemical (reaction|"
                 r"formula)|organic chemistry|newton'?s laws?|gravity|black holes?|big bang|world war|french "
                 r"revolution|history of (india|rome|the world|europe|america)|economics|supply and demand|"
                 r"inflation rate|gdp|accounting|balance sheet|marketing mix|swot analysis|psychology|philosophy|"
                 r"shakespeare|poem about|literature|grammar rule|synonym|antonym|meaning of the word)\b"),
    ("general_knowledge", r"\b(capital (city )?of|population of|largest (country|ocean|planet|animal)|tallest "
                          r"(building|mountain|man)|longest river|who (invented|discovered|founded|painted|wrote)|"
                          r"who is the (president|prime minister|ceo|king|queen|richest)|who won|national (animal|"
                          r"bird|flower|anthem)|how far is the (moon|sun)|distance (from|between) .{1,30} (and|to) "
                          r".{1,30}(city|country|planet)|currency of|time zone of|weather (in|today|tomorrow)|"
                          r"temperature in|news today|stock market|share price of|bitcoin|crypto\w*)\b"),
    ("programming", r"\b(python|java(script)?|typescript|c\+\+|c#|golang|rust lang\w*|ruby|php|kotlin|swift "
                    r"(code|language)|sql|html|css|react(js)?|node\.?js|django|flask|programming|coding|code (for|in|"
                    r"to)|write (a |me )?(program|function|script|code)|algorithm\w*|data structure\w*|leetcode|"
                    r"linked list|binary (search|tree)|recursion|machine learning|deep learning|neural network\w*|"
                    r"compile (my|this)|debug (my|this) code|stack ?overflow|git(hub)? (repo|commit))\b"),
    ("politics_current_affairs", r"\b(election\w*|politic\w*|government|parliament|congress|senate|bjp|"
                                 r"democrat\w*|republican\w*|prime minister|president of|minister|war in|"
                                 r"israel|ukraine|russia|china (and|vs)|modi|trump|biden|policy of the government|"
                                 r"protest\w*|referendum|vote for)\b"),
    ("entertainment", r"\b(movie\w*|film recommendation|tv series|web series|watch next|song\w*|lyrics|singer|"
                      r"actor|actress|celebrity|bollywood|hollywood|netflix (series|show)|anime|cricket score|"
                      r"ipl|football|fifa|nba|match (result|score)|tell me a joke|joke\w*|riddle\w*|"
                      r"story about|write a (story|poem|song)|play a game|tic tac toe|horoscope|zodiac|"
                      r"astrolog\w*)\b"),
    ("personal_assistance", r"\b(recipe\w*|how (to|do i) cook|diet plan|weight loss|workout|gym|yoga|"
                            r"medical advice|symptoms? of|diagnos\w+ (my|me)|relationship advice|girlfriend|"
                            r"boyfriend|plan (a|my) trip|travel plan|itinerary|hotel booking|book (a )?flights?|flights? to|"
                            r"write (an |a )?(email|letter|cover letter|resume|cv|application)|cover letter|"
                            r"resume|translate (this|the) (sentence|paragraph|text)|career advice|"
                            r"investment advice|tax (return|filing)|legal advice about (my|a) (divorce|case))\b"),
]
_OFF = [(k, re.compile(p, re.I)) for k, p in OFF_TOPIC]

# words that look like electronics but are part of an unrelated subject ("power of a test", "a series")
_FALSE_FRIENDS = re.compile(r"\b(statistical power|power of (a|the) (test|hypothesis)|power analysis|"
                            r"order of operations|return(s)? on investment|series and sequences?|"
                            r"code (for|in|to)|programming)\b", re.I)


@dataclass
class ScopeVerdict:
    verdict: str           # in_scope | mixed | out_of_scope | unknown
    topics: list[str]      # the unrelated subjects found
    electronics: bool      # an electronics / support signal is present


@lru_cache(maxsize=1)
def _brands() -> re.Pattern | None:
    """Brand and product-family names from the catalogue: "is the oontz waterproof" is in scope."""
    try:
        import csv
        root = Path(__file__).resolve().parents[2]
        path = next(iter((root / "knowledge_base").rglob("products.csv")), None)
        if not path:
            return None
        names = set()
        with open(path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                for key in ("brand", "product_name", "name"):
                    v = (row.get(key) or "").strip().lower()
                    if key == "brand" and 2 < len(v) < 25:
                        names.add(re.escape(v))
        return re.compile(r"\b(" + "|".join(sorted(names, key=len, reverse=True)) + r")\b", re.I) if names else None
    except Exception:  # noqa: BLE001 - the guard still works on the generic electronics words
        return None


EXEMPLARS = Path(__file__).resolve().parents[2] / "config" / "domain_exemplars.yaml"
_CLAUSES = re.compile(r"(?<=[?.!;।])\s+|\s+\b(?:and also|also|plus|but also|aur|y también|et aussi)\b\s+", re.I)


@lru_cache(maxsize=1)
def _bank():
    """(model, vectors, labels) for the labelled examples, or None when no embedding model is available."""
    try:
        import numpy as np
        import yaml
        from .rag.embeddings import DEFAULT_DENSE_MODEL, load_dense_model
        model = load_dense_model(DEFAULT_DENSE_MODEL)
        if model is None:
            return None
        data = yaml.safe_load(EXEMPLARS.read_text(encoding="utf-8"))
        texts = list(data["in_domain"]) + list(data["out_of_domain"])
        labels = np.array([1] * len(data["in_domain"]) + [-1] * len(data["out_of_domain"]))
        vecs = np.asarray(model.encode(texts, normalize_embeddings=True), dtype="float32")
        return model, vecs, labels
    except Exception:  # noqa: BLE001 - the lexicon fallback still works
        return None


def semantic_margin(text: str) -> float | None:
    """> 0: closer in meaning to electronics support; < 0: closer to unrelated subjects; None: no model."""
    bank = _bank()
    if bank is None or not (text or "").strip():
        return None
    import numpy as np
    model, vecs, labels = bank
    q = np.asarray(model.encode([text], normalize_embeddings=True), dtype="float32")[0]
    sims = vecs @ q
    top_in = np.sort(sims[labels == 1])[-3:].mean()
    top_out = np.sort(sims[labels == -1])[-3:].mean()
    return float(top_in - top_out)


MARGIN = 0.04


def _clause_verdict(clause: str, names_product: bool) -> tuple[str, list[str], bool]:
    scrubbed = _FALSE_FRIENDS.sub(" ", clause)
    brands = _brands()
    lex_elec = bool(ELECTRONICS.search(scrubbed)) or bool(brands and brands.search(scrubbed))
    topics = [k for k, rx in _OFF if rx.search(clause)]
    if names_product:
        return "in_scope", [], True
    m = semantic_margin(clause)
    if m is not None and len(clause.split()) < 3 and not topics and m > -0.15:
        m = None              # "hmm", "the second": too short to judge by meaning - the conversation decides
    if m is not None:
        if m >= MARGIN:
            return "in_scope", [], True
        if m <= -MARGIN:
            return "out_of_scope", topics or ["unrelated"], False
    # no model, or too close to call: the electronics vocabulary and the subject lists decide
    if lex_elec and not topics:
        return "in_scope", [], True
    if topics and not lex_elec:
        return "out_of_scope", topics, False
    if lex_elec and topics:
        return "mixed", topics, True
    return "unknown", [], False


def classify_scope(text: str, names_product: bool = False) -> ScopeVerdict:
    """Judge each clause of the message, then the whole: some clauses in scope and some not -> mixed."""
    t = (text or "").strip()
    clauses = [c.strip() for c in _CLAUSES.split(t) if c and len(c.strip().split()) >= 2] or [t]
    if len(clauses) > 1:
        parts = [_clause_verdict(c, False) for c in clauses]
        kinds = {p[0] for p in parts}
        topics = sorted({x for p in parts for x in p[1]})
        if names_product:
            kinds = (kinds - {"unknown"}) | {"in_scope"}
        if "out_of_scope" in kinds and ("in_scope" in kinds or "mixed" in kinds):
            return ScopeVerdict("mixed", topics, True)
        if kinds == {"out_of_scope"}:
            return ScopeVerdict("out_of_scope", topics, False)
        if "in_scope" in kinds or "mixed" in kinds:
            return ScopeVerdict("in_scope" if "mixed" not in kinds else "mixed", topics, True)
        if "out_of_scope" in kinds:
            return ScopeVerdict("out_of_scope", topics, False)
        return ScopeVerdict("unknown", [], False)
    v, topics, elec = _clause_verdict(t, names_product)
    return ScopeVerdict(v, topics, elec)


def classify_scope_lexical(text: str, names_product: bool = False) -> ScopeVerdict:
    t = (text or "").strip()
    scrubbed = _FALSE_FRIENDS.sub(" ", t)
    brands = _brands()
    elec = bool(ELECTRONICS.search(scrubbed)) or names_product or bool(brands and brands.search(scrubbed))
    topics = [k for k, rx in _OFF if rx.search(t)]
    if elec and topics:
        return ScopeVerdict("mixed", topics, True)
    if elec:
        return ScopeVerdict("in_scope", [], True)
    if topics:
        return ScopeVerdict("out_of_scope", topics, False)
    return ScopeVerdict("unknown", [], False)


def is_out_of_scope(text: str, names_product: bool = False) -> bool:
    return classify_scope(text, names_product).verdict == "out_of_scope"
