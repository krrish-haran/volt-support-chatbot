"""Cross-checks of the expanded product dataset against the raw files (no LLM, no network).

Every number a customer can be told about a product must trace back to the dataset: the fact sheets, review
documents and products.csv are re-derived here from selected_products_meta.parquet and selected_reviews.jsonl."""
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_catalog_kb import CATALOG, _clean, review_insights  # noqa: E402

RAW = ROOT / "dataset" / "amazon_reviews_2023"
KB = ROOT / "knowledge_base" / "incoming"


@pytest.fixture(scope="module")
def meta():
    return pd.read_parquet(RAW / "selected_products_meta.parquet").set_index("parent_asin")


@pytest.fixture(scope="module")
def reviews():
    out: dict[str, list[dict]] = {}
    with open(RAW / "selected_reviews.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            out.setdefault(r["parent_asin"], []).append(r)
    return out


@pytest.fixture(scope="module")
def products():
    return pd.read_csv(RAW / "products.csv", encoding="utf-8-sig")


def test_catalogue_size_and_unique_ids(meta, products):
    assert len(CATALOG) >= 100 and len(products) == len(CATALOG) == len(meta)
    assert products.volt_sku.is_unique and products.product_key.is_unique and products.parent_asin.is_unique
    aliases = [a for v in CATALOG.values() for a in v[2]]
    assert len(aliases) == len(set(aliases)), "an alias may point to one product only"


def test_every_product_has_both_documents():
    for key, *_ in CATALOG.values():
        assert (KB / "product" / f"{key}.md").exists(), key
        assert (KB / "reviews" / f"{key}.md").exists(), key


def test_star_breakdown_sums_to_100_and_matches_the_reviews(products, reviews):
    for r in products.itertuples():
        total = r.star_5_pct + r.star_4_pct + r.star_3_pct + r.star_2_pct + r.star_1_pct
        assert abs(total - 100) < 0.6, (r.product_key, total)
        ins = review_insights(reviews[r.parent_asin])
        assert ins["n"] == r.sample_reviews
        assert abs(100 * ins["stars"][5] / ins["n"] - r.star_5_pct) < 0.06


def test_fact_sheet_numbers_equal_the_dataset(meta):
    for asin, (key, name, _, sku) in CATALOG.items():
        text = (KB / "product" / f"{key}.md").read_text(encoding="utf-8")
        row = meta.loc[asin]
        assert f"(Volt SKU {sku})" in text
        assert f"{float(row['average_rating']):.1f} out of 5 from {int(row['rating_number']):,} customer ratings" in text
        price = row["price"]
        if price not in (None, "", "None") and str(price).replace(".", "", 1).isdigit():
            assert f"${float(price):.2f}" in text


def test_every_quoted_review_exists_in_the_raw_reviews(reviews):
    """Review documents quote real reviews only (trimmed at a sentence boundary, never rewritten)."""
    for asin, (key, *_rest) in CATALOG.items():
        raw = " ".join(_clean(r.get("text", "")) for r in reviews[asin])
        doc = (KB / "reviews" / f"{key}.md").read_text(encoding="utf-8")
        for para in doc.split("\n\n"):
            if not para.startswith("Customer review ("):
                continue
            body = para.split(": ", 1)[1]
            first = re.split(r"(?<=[.!?])\s+", body)
            # title sentence may precede the text; at least one full sentence must be verbatim from the raw text
            assert any(s.rstrip(".") in raw for s in first if len(s.split()) >= 4), (key, body[:80])


def test_insight_sentences_are_counts_not_generated_text(products):
    doc = (KB / "reviews" / "jbl_flip_4.md").read_text(encoding="utf-8")
    row = products.set_index("product_key").loc["jbl_flip_4"]
    assert f"5 stars: {row.star_5_pct:.0f}%" in doc or f"5 stars: {round(row.star_5_pct)}%" in doc
    assert "customers most often praise" in doc and "of positive reviews" in doc
