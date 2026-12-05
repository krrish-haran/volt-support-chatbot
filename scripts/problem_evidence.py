"""Evidence for the problem statement, computed from the dataset itself (dataset/amazon_reviews_2023/reviews.csv):
how often real electronics buyers write about the things a support assistant has to handle.
Keyword matching, so the shares are approximate. Run: python scripts/problem_evidence.py"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TOPICS = [("returns / refunds", r"\breturn(?:ed|ing)?\b|\brefund"),
          ("stopped working / defective", r"stopped working|defective|\bdied\b|dead on arrival|\bdoa\b|\bbroke"),
          ("setup / instructions", r"instruction|set ?up|manual"),
          ("compatibility (works with, Mac, iPhone, Android)", r"compatib|work(?:s|ed)? with|\bmac\b|iphone|android"),
          ("customer service / support", r"customer service|support team|tech support|contact(?:ed)? (?:the )?(?:seller|support)"),
          ("warranty", r"warrant")]

if __name__ == "__main__":
    r = pd.read_csv(ROOT / "dataset" / "amazon_reviews_2023" / "reviews.csv", encoding="utf-8-sig")
    text, neg = r.text.fillna("").str.lower(), r.rating <= 2
    print(f"{len(r):,} reviews of {r.parent_asin.nunique()} products; {neg.sum():,} are 1-2 stars\n")
    print(f"{'topic':<50}{'all reviews':>12}{'1-2 star':>10}")
    for name, rx in TOPICS:
        m = text.str.contains(rx, regex=True)
        print(f"{name:<50}{m.mean():>11.1%}{(m & neg).sum() / max(neg.sum(), 1):>10.1%}")
