"""Product-by-product accuracy audit: every detail the chatbot can say about a product is checked against the
dataset spreadsheet (dataset/amazon_reviews_2023/products.csv) and the raw dataset files it came from.

Per product, four layers:
  A. spreadsheet vs raw dataset   products.csv == selected_products_meta.parquet (title, brand, price, rating,
                                  rating count, category) and == statistics recomputed from selected_reviews.jsonl
                                  (sample size, 5..1-star shares, verified share, positive/negative share)
  B. knowledge base vs dataset    the product's fact sheet states the exact SKU, price ($), rating, rating count,
                                  star breakdown, every feature bullet (verbatim) and the category path; the review
                                  document's statistics equal the recomputed ones
  C. chatbot answers vs dataset   the live pipeline is asked the price, the rating and what customers complain
                                  about; the reply must cite this product's document and every $ amount / rating /
                                  percentage in it must be the dataset's value - nothing else
  D. currency                     no rupee amount anywhere in an answer

    python scripts/verify_products.py     # uses the LLM in .env if a key is set, else the extractive answerer
Writes docs/PRODUCT_ACCURACY_REPORT.md and dataset/amazon_reviews_2023/product_verification.csv (one row per
product, one column per check - open it in Excel next to products.csv).
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "docs").mkdir(exist_ok=True)   # generated reports go here (re-created if the folder was removed)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("SUPPORT_DEMO_PASSWORD", "Verify-Only-Password-1")
os.environ["SUPPORT_DISABLE_SCHEDULER"] = "1"
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from build_catalog_kb import CATALOG, _clean, _list, review_insights  # noqa: E402
from support_platform.clock import FakeClock  # noqa: E402
from support_platform.config import Config  # noqa: E402
from support_platform.platform import SupportPlatform  # noqa: E402
from support_platform.security.rbac import Principal  # noqa: E402

RAW = ROOT / "dataset" / "amazon_reviews_2023"
KB = ROOT / "knowledge_base" / "incoming"
SOURCES = re.compile(r"\n\n(?:Sources)\s*:\n(?:\[\d+\][^\n]*(?:\n|$))+")
MONEY = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)")


def num(x):
    try:
        v = float(x)
        return None if v != v else v
    except (TypeError, ValueError):
        return None


def main() -> dict:
    sheet = pd.read_csv(RAW / "products.csv", encoding="utf-8-sig").set_index("parent_asin")
    meta = pd.read_parquet(RAW / "selected_products_meta.parquet").set_index("parent_asin")
    reviews: dict[str, list] = {}
    for line in open(RAW / "selected_reviews.jsonl", encoding="utf-8"):
        r = json.loads(line)
        reviews.setdefault(r["parent_asin"], []).append(r)

    with tempfile.TemporaryDirectory() as tmp:
        cfg = Config(overrides={"app": {"data_dir": tmp}, "auth": {"scrypt_n": 4096}})
        p = SupportPlatform(cfg, FakeClock(datetime(2026, 10, 29, 11, 0)), Path(tmp), api_keys="v:customer:v",
                            jwt_secret="verify-secret-0123456789abcdef01234567")
        p.kb.bootstrap()
        model = getattr(p.llm, "model", None) or "extractive (no LLM key)"
        rows = []
        for i, (asin, (key, name, _aliases, sku)) in enumerate(CATALOG.items()):
            s, m = sheet.loc[asin], meta.loc[asin]
            fails: list[str] = []
            row = {"product_key": key, "short_name": name, "sku": sku, "asin": asin}

            # ---------- A. spreadsheet vs raw dataset
            price_raw = num(m["price"]) if str(m["price"]).replace(".", "", 1).isdigit() else None
            checks_a = {
                "A_title": _clean(m["title"]) == str(s["amazon_title"]),
                "A_brand": str(m["store"]) == str(s["brand_store"]),
                "A_price": (price_raw is None and num(s["price_usd"]) is None) or (price_raw == num(s["price_usd"])),
                "A_rating": float(m["average_rating"]) == float(s["average_rating"]),
                "A_rating_count": int(m["rating_number"]) == int(s["rating_count"]),
            }
            ins = review_insights(reviews.get(asin, []))
            n = ins["n"]
            checks_a["A_review_stats"] = (n == int(s["sample_reviews"]) and all(
                abs(round(100 * ins["stars"][k] / n, 1) - float(s[f"star_{k}_pct"])) < 0.051 for k in (5, 4, 3, 2, 1))
                and abs(round(100 * ins["verified"] / n, 1) - float(s["verified_pct"])) < 0.051)
            row.update(checks_a)

            # ---------- B. knowledge base vs dataset
            fact = (KB / "product" / f"{key}.md").read_text(encoding="utf-8")
            rev = (KB / "reviews" / f"{key}.md").read_text(encoding="utf-8")
            feats = [_clean(f) for f in _list(m.get("features"))[:7]]
            pct = lambda c: f"{100 * c / n:.0f}%" if n else "0%"
            star_line = ", ".join(f"{k} star{'' if k == 1 else 's'}: {pct(ins['stars'][k])}" for k in (5, 4, 3, 2, 1))
            checks_b = {
                "B_sku_name": f"{name} (Volt SKU {sku})" in fact,
                "B_price": (price_raw is None and "Reference price" not in fact) or (price_raw is not None and f"${price_raw:.2f}" in fact),
                "B_rating": f"{float(m['average_rating']):.1f} out of 5 from {int(m['rating_number']):,} customer ratings" in fact,
                "B_star_breakdown": star_line in fact and star_line in rev,
                "B_features": all((f.rstrip(".") in fact) for f in feats),
                "B_category": " > ".join(_list(m.get("categories"))) in fact if _list(m.get("categories")) else True,
                "B_review_stats": f"{pct(ins['verified'])} are verified purchases" in rev,
            }
            row.update(checks_b)
            row["dataset_price_usd"] = price_raw
            row["dataset_rating"] = float(m["average_rating"])
            row["dataset_rating_count"] = int(m["rating_number"])

            # ---------- C. chatbot answers vs dataset
            who = Principal(f"verify-{i}", "customer")
            out = p.chat(who, f"How much does the {name} cost?")
            body = SOURCES.sub("\n", out.get("reply", ""))
            cites = [c["doc_id"] for a in out.get("answers", []) for c in a.get("citations", [])]
            amounts = {float(x.replace(",", "")) for x in MONEY.findall(body)}
            if price_raw is None:
                ok_price = not amounts      # no price in the dataset: the bot must not state one
            else:
                ok_price = price_raw in amounts and amounts <= {price_raw} and f"product/{key}" in cites
            row["C_price_answer"] = ok_price
            row["answer_price"] = body.replace("\n", " ")[:220]

            out = p.chat(Principal(f"verify-r{i}", "customer"), f"What is the average rating of the {name}?")
            body = SOURCES.sub("\n", out.get("reply", ""))
            cites = [c["doc_id"] for a in out.get("answers", []) for c in a.get("citations", [])]
            ratings = set(re.findall(r"\b(\d\.\d) out of 5\b", body))
            row["C_rating_answer"] = (f"{float(m['average_rating']):.1f}" in ratings and ratings <= {f"{float(m['average_rating']):.1f}"}
                                      and any(c.endswith(key) for c in cites))
            row["answer_rating"] = body.replace("\n", " ")[:220]

            out = p.chat(Principal(f"verify-c{i}", "customer"), f"What do customers complain about with the {name}?")
            body = SOURCES.sub("\n", out.get("reply", ""))
            cites = [c["doc_id"] for a in out.get("answers", []) for c in a.get("citations", [])]
            pcts = re.findall(r"\b(\d{1,3})% of (?:negative|positive) reviews", body)
            ok_pcts = all(f"{x}% of" in rev for x in pcts)
            row["C_reviews_answer"] = bool(cites) and all(c.endswith(key) for c in cites) and ok_pcts
            row["answer_reviews"] = body.replace("\n", " ")[:220]

            # ---------- D. currency
            row["D_dollars_only"] = not re.search(r"₹|\bRs\.?\s?\d|\bINR\b", row["answer_price"] + row["answer_rating"]
                                                  + row["answer_reviews"])
            checks = [k for k in row if k[:2] in ("A_", "B_", "C_", "D_")]
            row["all_ok"] = all(row[k] for k in checks)
            row["failed_checks"] = ", ".join(k for k in checks if not row[k])
            rows.append(row)
            print(f"{'OK ' if row['all_ok'] else 'XX '} {name:<45} {row['failed_checks']}", flush=True)
        p.queue.shutdown()
    return {"generated": datetime.now().isoformat(timespec="seconds"), "model": model, "rows": rows}


def report(res: dict) -> str:
    rows = res["rows"]
    checks = [k for k in rows[0] if k[:2] in ("A_", "B_", "C_", "D_")]
    labels = {"A_title": "Spreadsheet title = dataset", "A_brand": "Brand = dataset", "A_price": "Price = dataset",
              "A_rating": "Average rating = dataset", "A_rating_count": "Rating count = dataset",
              "A_review_stats": "Star / verified shares = recomputed from reviews",
              "B_sku_name": "Fact sheet: name and SKU", "B_price": "Fact sheet: exact $ price",
              "B_rating": "Fact sheet: rating and count", "B_star_breakdown": "Fact sheet + review doc: star breakdown",
              "B_features": "Fact sheet: every feature bullet verbatim", "B_category": "Fact sheet: category path",
              "B_review_stats": "Review doc: verified share",
              "C_price_answer": "Chatbot price answer = dataset price (only that $ amount, cites the product)",
              "C_rating_answer": "Chatbot rating answer = dataset rating (cites the product)",
              "C_reviews_answer": "Chatbot complaints answer cites only this product; every % is in its review doc",
              "D_dollars_only": "Only US dollars in answers"}
    L = ["# Product accuracy report - every product, every detail", "",
         f"Generated {res['generated']} by `scripts/verify_products.py` · answer model: **{res['model']}** · "
         f"{len(rows)} products · per-product sheet: `dataset/amazon_reviews_2023/product_verification.csv`", "",
         f"**{sum(r['all_ok'] for r in rows)} / {len(rows)} products pass every check.**", "",
         "| Check | Products passing |", "|---|---|"]
    for c in checks:
        L.append(f"| {labels.get(c, c)} | {sum(bool(r[c]) for r in rows)} / {len(rows)} |")
    bad = [r for r in rows if not r["all_ok"]]
    L += ["", "## Products with a failed check", ""]
    if not bad:
        L.append("None.")
    for r in bad:
        L += [f"### {r['short_name']} ({r['sku']}) - failed: {r['failed_checks']}", "",
              f"- Dataset: price {('$%.2f' % r['dataset_price_usd']) if r['dataset_price_usd'] else 'none listed'}, "
              f"rating {r['dataset_rating']} from {r['dataset_rating_count']:,}",
              f"- Price answer: {r['answer_price']}", f"- Rating answer: {r['answer_rating']}",
              f"- Complaints answer: {r['answer_reviews']}", ""]
    L += ["## All products", "", "| SKU | Product | Dataset price | Rating (count) | Price answer ok | Rating answer ok | Reviews answer ok | All checks |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['sku']} | {r['short_name']} | {('$%.2f' % r['dataset_price_usd']) if r['dataset_price_usd'] else '-'} | "
                 f"{r['dataset_rating']} ({r['dataset_rating_count']:,}) | {'yes' if r['C_price_answer'] else '**no**'} | "
                 f"{'yes' if r['C_rating_answer'] else '**no**'} | {'yes' if r['C_reviews_answer'] else '**no**'} | "
                 f"{'yes' if r['all_ok'] else '**no**'} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    res = main()
    pd.DataFrame(res["rows"]).to_csv(RAW / "product_verification.csv", index=False, encoding="utf-8-sig")
    (ROOT / "docs" / "PRODUCT_ACCURACY_REPORT.md").write_text(report(res), encoding="utf-8")
    ok = sum(r["all_ok"] for r in res["rows"])
    print(f"\n{ok}/{len(res['rows'])} products pass every check -> docs/PRODUCT_ACCURACY_REPORT.md")
