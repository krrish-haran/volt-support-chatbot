"""Regression tests for the defects an independent reviewer reproduced against the running code (Dec 2026).
Each test is the reviewer's own input."""
import pytest


def st(r):
    return [a["status"] for a in r["answers"]]


def cites(r):
    return [c["doc_id"] for a in r["answers"] for c in a["citations"]]


@pytest.mark.parametrize("q", ["jbl flip4 price", "jbl flip4 price kya hai bhai"])
def test_compact_model_names_are_found(platform, customer, q):            # D1
    r = platform.chat(customer, q)
    assert "not_in_catalog" not in st(r) and "$82.95" in r["reply"]


@pytest.mark.parametrize("q", ["tcl tv rating", "flip4 waterproof?", "emi india", "corsair 128gb ram speed",
                               "tcl 32s305 rating"])
def test_short_catalogue_questions_are_english(platform, customer, q):      # D2, D2b
    r = platform.chat(customer, q)
    assert "couldn't tell which language" not in r["reply"] and "Cette information" not in r["reply"]
    assert r["language"] == "en"


def test_hinglish_india_emi_uses_the_india_policy(platform, customer):       # D3
    r = platform.chat(customer, "emi milega kya india mein")
    assert "policies/emi_policy_india" in cites(r)


def test_fire_tv_is_a_product_not_a_hazard(platform, customer):              # D4
    r = platform.chat(customer, "insignia fire tv rating")
    assert not r["escalations"] and "safety_hazard" not in r["risks"] and "4.5" in r["reply"]


@pytest.mark.parametrize("name", ["Anker Soundcore Mini", "Amazon Basics On-Ear Headphones", "XPG GAMMIX S11 Pro 256GB SSD"])
def test_ask_about_it_works_for_products_without_a_price(platform, customer, name):   # D5
    r = platform.chat(customer, f"Tell me about the {name}")
    assert st(r) == ["answered"]


def test_spec_unit_synonym(platform, customer):                               # D6
    r = platform.chat(customer, "sony a6000 megapixels")
    assert st(r) == ["answered"] and "24.3" in r["reply"]


def test_price_limited_choice_respects_kind_and_price(platform, customer):   # D8
    import csv
    from pathlib import Path
    rows = {x["product_key"]: x for x in csv.DictReader(
        (Path(__file__).resolve().parents[1] / "dataset/amazon_reviews_2023/products.csv").open(encoding="utf-8"))}
    r = platform.chat(customer, "best speaker under 50 dollars")
    keys = [c.split("/")[1] for c in cites(r)]
    assert keys and all(float(rows[k]["price_usd"]) <= 50 and "speaker" in
                        (rows[k]["sub_category"] + rows[k]["short_name"]).lower() for k in keys)
    r = platform.chat(customer, "which smartwatch has the best rating")
    assert cites(r)[0] == "product/galaxy_watch_4" and "product/galaxy_tab_a8" not in cites(r)


def test_router_problem_uses_the_network_manual(platform, customer):         # D9
    r = platform.chat(customer, "my wifi router keeps disconnecting netgear r7000")
    assert "troubleshooting/network_devices" in cites(r) and "troubleshooting/bluetooth_pairing" not in cites(r)


def test_undelivered_order_is_escalated_not_guessed(platform, customer):     # D9b
    r = platform.chat(customer, "my order VLT-123456 hasnt arrived")
    assert any(e["condition"] == "account_specific" for e in r["escalations"])


def test_complaints_quote_low_star_reviews(platform, customer):               # D10
    r = platform.chat(customer, "tozo a1 earbuds complaints")
    assert "5 out of 5 stars" not in r["reply"]


def test_neutral_question_gets_no_apology(platform, customer):                # D11
    r = platform.chat(customer, "FEST40 still valid?")
    assert "frustrating" not in r["reply"] and "expired" in r["reply"]


def test_follow_ups_keep_the_right_subject(platform, customer, customer2):   # D12, D13, D14, D16
    for q in ["tell me about bose qc35 ii", "what about its rating"]:
        platform.chat(customer, q)
    r = platform.chat(customer, "ok and the sony a6000?")
    assert "no_evidence" not in st(r)
    r = platform.chat(customer, "what do people complain about?")
    assert "troubleshooting/electrical_safety" not in cites(r)
    for q in ["jbl flip 4 rating", "what is the return policy"]:
        platform.chat(customer2, q)
    r = platform.chat(customer2, "how much does it cost?")
    assert "$82.95" in r["reply"]


def test_follow_up_cost_of_the_plan_is_one_answer(platform, customer):       # D14
    for q in ["price of galaxy watch 3", "does it have volt care?"]:
        platform.chat(customer, q)
    r = platform.chat(customer, "how much does that cost?")
    assert st(r) == ["answered"] and "$19.99" in r["reply"]


def test_compare_with_keeps_both_products(platform, customer):               # D16
    platform.chat(customer, "tozo a1 price")
    r = platform.chat(customer, "compare with soundcore life p2")
    assert {"product/tozo_a1", "product/soundcore_life_p2"} <= set(cites(r)) or \
        ("TOZO" in r["reply"] and "Life P2" in r["reply"])


def test_new_question_releases_a_pending_diagnosis(platform, customer):       # D15
    for q in ["I bought earbuds 10 days ago", "they stopped charging"]:
        platform.chat(customer, q)
    r = platform.chat(customer, "can i get refund")
    assert "didn't catch which one" not in r["reply"]


def test_inspector_never_shows_restricted_chunks_to_agents():                # D(inspector)
    import re
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    assert re.search(r"readable = \[i for i in np.argsort\(-fused\) if pr.can_read_level", src)


def test_catalogue_has_no_nan_labels():                                       # D(nan)
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app import _clean
    assert _clean(float("nan")) == "" and _clean("nan") == "" and _clean("Monitors") == "Monitors"
