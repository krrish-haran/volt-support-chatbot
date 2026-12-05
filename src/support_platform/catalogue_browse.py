"""Catalogue browsing: "products in the electronics section", "show me all products", "do you have headphones?".

A browsing request is answered from the product catalogue (dataset/amazon_reviews_2023/products.csv) - the
category and its products with verified price and rating - or, when no category is clear, with the list of
categories and a clarifying question. It is never a support issue: it does not create, update or attach to a
ticket (the platform returns before any escalation step).
"""
from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path

PRODUCTS_CSV = Path(__file__).resolve().parents[2] / "dataset" / "amazon_reviews_2023" / "products.csv"

# shopper words -> the catalogue's own category / sub-category names
GROUPS: list[tuple[str, str, str]] = [
    ("Headphones & earbuds", r"head ?phones?|ear ?buds?|earphones?|headsets?|airpods",
     r"Headphone|Earbud|Over-Ear"),
    ("Speakers & sound bars", r"speakers?|sound ?bars?|subwoofers?|bluetooth speakers?|audio",
     r"Speaker|Sound Bar|Subwoofer|Amplifier"),
    ("TVs & TV accessories", r"tvs?|televisions?|smart tv|tv mounts?|remotes?",
     r"TV|Television|Remote"),
    ("Monitors", r"monitors?|displays?|screens?", r"Monitor"),
    ("Laptops & tablets", r"laptops?|notebooks?|chromebooks?|tablets?|ipads?|computers?",
     r"Laptop|Tablet"),
    ("Cameras", r"cameras?|webcams?|dash ?cams?|security cams?|cctv",
     r"Camera"),
    ("Smartwatches & wearables", r"smart ?watch(es)?|watch(es)?|wearables?|fitness bands?|trackers?",
     r"Smartwatch|Wearable"),
    ("Storage", r"storage|ssds?|hard ?drives?|hdds?|pen ?drives?|usb drives?|flash drives?|memory cards?|sd cards?|ram|memory",
     r"Drive|Solid State|Memory|Flash|SD Card"),
    ("Networking", r"routers?|modems?|wi-?fi|network(ing)?|switch(es)?|mesh", r"Router|Modem|Switch|Network"),
    ("Power & charging", r"chargers?|power strips?|surge protectors?|power banks?|batteries|charging",
     r"Power Strip|Surge|Charger|Batter"),
    ("Computer accessories", r"keyboards?|mice|mouse|docking stations?|docks?|cables?|accessories|peripherals",
     r"Keyboard|Mice|Docking|Cable|Accessor|Cooling|Internal"),
    ("Radios", r"radios?", r"Radio"),
    ("Car electronics", r"car (electronics|accessories|cameras?)|dash ?cams?|backup cameras?", r"On-Dash|Vehicle|Car"),
]
BROWSE = re.compile(
    r"\b(show|list|browse|see|view|display|give)\b.{0,25}\b(products?|items?|catalog(ue)?|categor(y|ies)|range|"
    r"collection|everything|all)\b|"
    r"\b(products?|items?|catalog(ue)?|categor(y|ies))\b.{0,20}\b(in|from|under|of)\b.{0,25}\b(section|category|range|"
    r"electronics|department)\b|"
    r"\b(what|which) (products?|items?|things|categories|brands?) (do you|does volt|are) "
    r"(have|sell|stock|carry|offer|available)\b|"
    r"\bdo you (have|sell|stock|carry|offer)\b|\b(all|available) (products|items)\b|"
    r"\b(electronics|product) (section|catalog(ue)?|range|category)\b", re.I)
# a specific choice ("cheapest", "under $50", "best rated") is answered by the product-question path instead
CHOOSING = re.compile(r"\b(under|below|less than|cheapest|cheaper|best|top|highest|rated|compare|vs|versus|"
                      r"recommend|which (one|is))\b|\$\s?\d", re.I)


@lru_cache(maxsize=1)
def _rows(path: str = str(PRODUCTS_CSV)) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


GENERIC = re.compile(r"\b(products?|items?|catalog(ue)?|categor(y|ies)|section|range|collection|everything|"
                     r"electronics|gadgets|devices|inventory)\b", re.I)


@lru_cache(maxsize=1)
def _brands() -> frozenset:
    out = set()
    for r in _rows():
        for w in re.split(r"[\s/&,]+", (r.get("brand_store") or "").lower()):
            if len(w) > 2 and w not in {"store", "the", "and", "basics", "electronics", "inc", "llc", "official"}:
                out.add(w)
        first = (r.get("short_name") or "").split()[:1]
        if first and len(first[0]) > 2:
            out.add(first[0].lower())
    return frozenset(out)


def is_browse(text: str) -> bool:
    """A browsing request: a browse form AND either a category we sell or a generic catalogue word. A brand
    ("do you sell Sony headphones?"), an unknown kind of product ("do you sell drones?") or a specific choice
    ("cheapest speaker under $50") goes to the product-question path, which checks the catalogue properly."""
    t = text or ""
    if not BROWSE.search(t) or CHOOSING.search(t):
        return False
    if any(re.search(rf"\b{re.escape(b)}\b", t, re.I) for b in _brands()):
        return False
    return bool(group_of(t) or GENERIC.search(t))


def group_of(text: str) -> tuple[str, str] | None:
    for label, words, cats in GROUPS:
        if re.search(rf"\b({words})\b", text or "", re.I):
            return label, cats
    return None


def _fmt(row: dict) -> str:
    price = f"${float(row['price_usd']):,.2f}" if row.get("price_usd") else "price not listed"
    rating = f"★ {float(row['average_rating']):.1f} ({int(float(row['rating_count'])):,} ratings)" \
        if row.get("average_rating") else ""
    return f"- **{row['short_name']}** - {price} · {rating}".rstrip(" ·")


def browse_reply(text: str, limit: int = 8) -> dict:
    """{"kind": "category"|"overview", "text": markdown, "products": [...keys]} for a browsing request."""
    rows = _rows()
    g = group_of(text)
    if g:
        label, cats = g
        hits = [r for r in rows if re.search(cats, f"{r.get('category', '')} | {r.get('sub_category', '')}", re.I)]
        if hits:
            hits.sort(key=lambda r: -float(r.get("rating_count") or 0))
            more = f" Here are the {limit} most reviewed:" if len(hits) > limit else ""
            body = "\n".join(_fmt(r) for r in hits[:limit])
            return {"kind": "category", "products": [r["product_key"] for r in hits[:limit]],
                    "text": f"**{label}** - we have **{len(hits)}** products in this category.{more}\n\n{body}\n\n"
                            "Ask me about any of them (price, features, what customers say), or open **Catalogue** "
                            "at the top to browse everything."}
    counts: list[tuple[str, int]] = []
    for label, _words, cats in GROUPS:
        n = sum(1 for r in rows if re.search(cats, f"{r.get('category', '')} | {r.get('sub_category', '')}", re.I))
        if n:
            counts.append((label, n))
    body = "\n".join(f"- **{label}** ({n})" for label, n in counts)
    return {"kind": "overview", "products": [],
            "text": f"Volt sells **{len(rows)}** consumer-electronics products in these categories:\n\n{body}\n\n"
                    "Which category would you like to see? You can also open **Catalogue** at the top to browse "
                    "all products with ratings and reviews."}


# ---------------------------------------------------------------- structured catalogue queries
# A shopper's requirement ("top rated product", "best headphones", "cheapest earbuds under $30", "a waterproof
# speaker for travel") is turned into a query over the catalogue's own fields - category, price, rating, review
# count, brand and listed features - and answered only from those rows. Nothing is invented: every name, price
# and rating shown comes from products.csv, and the price is labelled as the catalogue snapshot price.
RANK_BEST = re.compile(r"\b(top|best|highest|most) ?(-| )?(rated|reviewed|popular|selling|liked|loved)?\b|"
                       r"\bbest\b|\brecommend\w*|\bsuggest\w*|\bgood\b|\bwhich (one|is) (better|best|good)\b|"
                       r"\bsabse acch\w*|\bbadhiya\b|\bmejor\w*|\bmeilleur\w*", re.I)
RANK_CHEAP = re.compile(r"\b(cheap\w*|lowest[- ]priced?|budget|affordable|inexpensive|low[- ](cost|price)|"
                        r"least expensive|sasta|saste|sabse sasta|barato|pas cher)\b", re.I)
RANK_PRICEY = re.compile(r"\b(most expensive|premium|high[- ]end|costliest|priciest|luxury)\b", re.I)
RANK_POPULAR = re.compile(r"\b(most (popular|reviewed|bought|sold)|best ?sell\w*|popular)\b", re.I)
BUDGET = re.compile(r"\b(?:under|below|less than|within|upto|up to|max(?:imum)?|cheaper than|tak|se kam)\s*"
                    r"(?P<cur>\$|usd|rs\.?|inr|₹)?\s*(?P<num>\d[\d,]*(?:\.\d+)?)\s*(?P<cur2>\$|dollars?|usd|bucks|rs|"
                    r"rupees?|inr)?", re.I)
_STOP = set("""a an the is are was what which who show me give list find any some for with and or of in on to my i
we you your our do does have has can could would should please tell want need looking look product products item
items thing things one ones top best highest most rated reviewed popular good better cheap cheapest budget
affordable under below less than within upto up max price priced cost costs dollar dollars usd rs inr section
category categories volt store electronics available sell buy get recommend suggest suggestion me about that this
these those it its like really very much more""".split())


# words that start some product names but are kinds of technology, not brands
_NOT_BRANDS = {"bluetooth", "wireless", "wired", "smart", "portable", "usb", "hdmi", "gaming", "noise", "mini",
               "digital", "led", "ultra", "pro", "mesh", "car", "home", "power", "solid", "external", "internal"}


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _score(r: dict) -> float:
    """Rating weighted by how many people rated it (Bayesian average): 4.9 from 12 ratings does not beat
    4.7 from 50,000."""
    n, avg = _num(r.get("rating_count")), _num(r.get("average_rating"))
    prior_n, prior = 200.0, 4.0
    return (avg * n + prior * prior_n) / (n + prior_n)


def is_catalogue_query(text: str) -> bool:
    t = text or ""
    ranked = RANK_BEST.search(t) or RANK_CHEAP.search(t) or RANK_PRICEY.search(t) or RANK_POPULAR.search(t) \
        or BUDGET.search(t)
    scope = group_of(t) or GENERIC.search(t) or re.search(r"\b(products?|items?|gadgets?|devices?|options?|"
                                                          r"buy|purchase)\b", t, re.I)
    return bool(ranked and scope)


def catalogue_query(text: str, limit: int = 5) -> dict | None:
    """Answer a shopper's requirement from the catalogue, or None when nothing in it matches."""
    rows = _rows()
    t = text or ""
    g = group_of(t)
    pool = [r for r in rows if not g or re.search(g[1], f"{r.get('category', '')} | {r.get('sub_category', '')}", re.I)]
    used = []
    if g:
        # the kind the customer named, not everything filed under the same department ("top rated tv" means TV
        # sets, not the HDMI cable listed under Television & Video)
        said = re.search(rf"\b({[x for x in GROUPS if x[0] == g[0]][0][1]})\b", t, re.I).group(0).lower()
        stem = re.sub(r"(es|s)$", "", said.replace(" ", ""))
        alias = {"tv": r"TVs$", "television": r"TVs$", "headphone": "headphone",
                 "earbud": "earbud", "speaker": "speaker", "laptop": "laptop|notebook", "watch": "watch",
                 "smartwatch": "watch", "camera": "camera", "monitor": "monitor", "router": "router"}.get(stem, stem)
        exact = [r for r in pool if re.search(alias, r.get("sub_category", ""), re.I)] or \
            [r for r in pool if re.search(alias, r.get("short_name", ""), re.I)]
        if exact:
            pool = exact
    brand = next((b for b in sorted(_brands(), key=len, reverse=True) if b not in _NOT_BRANDS
                  and re.search(rf"\b{re.escape(b)}\b", t, re.I)), None)
    note = ""
    if brand:
        hit = [r for r in pool if brand in (f"{r.get('brand_store', '')} {r.get('short_name', '')}").lower()]
        if hit:
            pool, used = hit, used + [f"brand {brand.title()}"]
        else:
            note = f"We don't stock {brand.title()} {(g[0].lower() if g else 'products')} right now, so here are the " \
                   "best alternatives we do have.\n\n"
    m = BUDGET.search(t)
    if m:
        cap = _num(m.group("num").replace(",", ""))
        if re.search(r"\b(rs\.?|inr|rupees?)(?=\W|$)|₹", m.group(0), re.I):
            return {"kind": "currency", "products": [], "text":
                    "Our catalogue lists prices in US dollars (the Amazon catalogue snapshot), so I can't filter by "
                    "a rupee budget exactly. Tell me the budget in dollars, or I can show the cheapest options."}
        priced = [r for r in pool if 0 < _num(r.get("price_usd")) <= cap]
        pool, used = priced, used + [f"price up to ${cap:,.0f}"]
    # requirement words that the catalogue can check ("waterproof", "noise cancelling", "wireless", "gaming")
    words = [w for w in re.findall(r"[a-z][a-z\-]{3,}", t.lower()) if w not in _STOP
             and not (g and re.search(rf"\b({[x for x in GROUPS if x[0] == g[0]][0][1]})\b", w, re.I))
             and not (brand and w == brand)]
    feats = []
    for w in words:
        stem = w[:-1] if w.endswith("s") else w
        match = [r for r in pool if stem in f"{r.get('amazon_title', '')} {r.get('features', '')} "
                                          f"{r.get('top_praised', '')}".lower()]
        if match and len(match) < len(pool):
            pool, feats = match, feats + [w]
    if feats:
        used.append("listed features: " + ", ".join(feats))
    if not pool:
        what = g[0].lower() if g else "products"
        return {"kind": "none", "products": [], "text":
                f"I couldn't find {what} in our catalogue that match " + (", ".join(used) or "that") +
                ". Want me to loosen the requirement - for example a higher budget or another category?"}
    if RANK_CHEAP.search(t):
        pool = sorted([r for r in pool if _num(r.get("price_usd")) > 0], key=lambda r: (_num(r["price_usd"]), -_score(r)))
        how = "lowest catalogue price first"
    elif RANK_PRICEY.search(t):
        pool = sorted(pool, key=lambda r: -_num(r.get("price_usd")))
        how = "highest catalogue price first"
    elif RANK_POPULAR.search(t):
        pool = sorted(pool, key=lambda r: -_num(r.get("rating_count")))
        how = "most customer ratings first"
    else:
        pool = sorted(pool, key=lambda r: -_score(r))
        how = "customer rating, weighted by how many people rated it"
    top = pool[:limit]
    lines = []
    for i, r in enumerate(top, 1):
        line = _fmt(r).replace("- **", f"{i}. **", 1)
        praised = (r.get("top_praised") or "").split(";")[0].strip()
        if praised:
            line += f" · customers praise its {praised}"
        lines.append(line)
    scope = g[0] if g else "all categories"
    filt = f" ({'; '.join(used)})" if used else ""
    head = note + f"**{'Top picks' if not RANK_CHEAP.search(t) else 'Cheapest options'} - {scope}**{filt}, ranked by {how}:"
    return {"kind": "query", "products": [r["product_key"] for r in top], "text":
            f"{head}\n\n" + "\n".join(lines) + "\n\nPrices are from our catalogue snapshot, so check the current "
            "price before you buy. Ask me about any of these - features, what customers say, or a comparison."}
