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
