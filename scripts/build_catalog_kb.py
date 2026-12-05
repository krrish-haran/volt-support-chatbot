"""Build the product-catalogue part of the knowledge base from the real dataset.

Source (exact): McAuley-Lab/Amazon-Reviews-2023 on the Hugging Face Hub, Electronics category
  - raw_meta_Electronics/full-00000-of-00010.parquet  -> 104 selected products
    (saved here as dataset/amazon_reviews_2023/selected_products_meta.parquet)
  - raw/review_categories/Electronics.jsonl            -> reviews of those products (first ~7.4M lines streamed; up to 150 kept per product)
    (saved here as dataset/amazon_reviews_2023/selected_reviews.jsonl)

Output, one pair of documents per product:
  knowledge_base/incoming/product/<key>.md   doc_type product  (title, brand, rating, price, features, specs)
  knowledge_base/incoming/reviews/<key>.md   doc_type review   (up to 30 verified reviews, most helpful first)

Every sentence in these documents comes from the dataset; nothing is generated. Reviewer IDs are
dropped (not needed, and they identify people). Run again after changing the product list:

    python scripts/build_catalog_kb.py
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "dataset" / "amazon_reviews_2023"
OUT = ROOT / "knowledge_base" / "incoming"
SOURCE = "McAuley-Lab/Amazon-Reviews-2023 (Hugging Face), Electronics category"

# parent_asin -> (product key, display name, aliases customers use, Volt SKU)
CATALOG: dict[str, tuple[str, str, list[str], str]] = {
    "B08HHSFT21": ("galaxy_watch_3", "Samsung Galaxy Watch 3", ["galaxy watch 3", "galaxy watch3"], "GW3-101"),
    "B0B797SJXQ": ("t7_shield", "Samsung T7 Shield SSD", ["t7 shield", "samsung t7", "t7 ssd", "t7"], "T7S-201"),
    "B01HTH8F3K": ("soundcore_mini", "Anker Soundcore Mini", ["soundcore mini", "anker soundcore mini"], "AUD-301"),
    "B07GHY6CT1": ("bose_home_speaker_500", "Bose Home Speaker 500", ["bose home speaker 500", "bose home speaker", "bose 500"], "AUD-302"),
    "B07Z45N5VB": ("oontz_pro", "OontZ Pro Bluetooth Speaker", ["oontz pro"], "AUD-303"),
    "B08CK7237M": ("bugani_speaker", "BUGANI 70W Bluetooth Speaker", ["bugani"], "AUD-304"),
    "B01C6EY9WW": ("logitech_z506", "Logitech Z506 Surround Sound System", ["logitech z506", "z506"], "AUD-305"),
    "B01N322FR3": ("mi_in_ear_basic", "Mi In-Ear Headphones Basic", ["mi in-ear headphones", "mi in ear headphones", "mi earphones", "mi headphones"], "AUD-306"),
    "B07SW82DSW": ("mee_m6_pro", "MEE audio M6 PRO", ["mee audio m6 pro", "m6 pro", "mee audio"], "AUD-307"),
    "B0BFKDZPB8": ("bt52_led_earbuds", "Bluetooth 5.2 LED Display Earbuds", ["bluetooth 5.2 earbuds", "led display earbuds", "led earbuds"], "AUD-308"),
    "B00NBEWB4U": ("amazon_basics_on_ear", "Amazon Basics On-Ear Headphones", ["amazon basics headphones", "amazon basics on-ear", "amazonbasics headphones"], "AUD-309"),
    "B00005N9D3": ("koss_ur20", "Koss UR20 Over-Ear Headphones", ["koss ur20", "ur20", "koss"], "AUD-310"),
    "B08TBYS1CT": ("jvc_gumy_plus", "JVC Gumy Plus HA-FX5R", ["jvc gumy", "gumy plus", "ha-fx5r", "jvc"], "AUD-311"),
    "B07H8P9QX2": ("sceptre_24_curved", "Sceptre 24-inch Curved Monitor", ["sceptre curved", "sceptre 24 curved", "sceptre c248w"], "MON-401"),
    "B0BSJ6JHP1": ("viewsonic_vx2452mh", "ViewSonic VX2452MH Monitor", ["viewsonic vx2452mh", "vx2452mh", "viewsonic"], "MON-402"),
    "B0B9HW61MV": ("asus_tuf_vg279q1r", "ASUS TUF Gaming VG279Q1R Monitor", ["asus tuf vg279q1r", "vg279q1r", "tuf 27"], "MON-403"),
    "B09GQFL8KT": ("xpg_s11_pro", "XPG GAMMIX S11 Pro 256GB SSD", ["xpg gammix", "gammix s11", "s11 pro", "xpg"], "STO-502"),
    "B0B5L6V646": ("fideco_dock", "FIDECO Dual-Bay Hard Drive Dock", ["fideco", "hard drive dock", "docking station"], "STO-503"),
    "B0BWYY5H5M": ("amazfit_gts_3", "Amazfit GTS 3", ["amazfit gts 3", "amazfit gts3"], "WEA-602"),
    "B08CSHM6L3": ("hp_chromebook_14", "HP Chromebook 14", ["hp chromebook 14", "hp chromebook", "chromebook"], "CMP-701"),
    "B00J65WQHU": ("netgear_c6300", "NETGEAR C6300 Modem Router", ["netgear c6300", "c6300"], "NET-801"),
    "B0BM9DQHF6": ("rii_rt518s", "Rii RT518S Backlit Keyboard", ["rii rt518s", "rt518s", "rii keyboard"], "KEY-901"),
    "B07VFN58CC": ("magegee_gk980", "MageGee GK980 Keyboard and Mouse Combo", ["magegee", "gk980"], "KEY-902"),
    "B0C6FN7MB4": ("duracell_ion_speed_4000", "Duracell Ion Speed 4000 Charger", ["duracell ion speed", "ion speed 4000", "duracell charger", "duracell"], "PWR-951"),
    "B09WV1JKF9": ("gopro_dual_charger", "GoPro Dual Battery Charger (HERO9/10)", ["gopro dual battery charger", "gopro charger", "dual battery charger"], "PWR-952"),
    # --- catalogue expansion (Dec 2026): 79 more products from the same meta shard, chosen by review volume per category
    "B07S764D9V": ("panasonic_ergofit", "Panasonic ErgoFit Wired Earbuds", ["panasonic ergofit", "ergofit", "panasonic earbuds"], "AUD-312"),
    "B08PFW1S1V": ("soundcore_life_q20", "Soundcore Life Q20 ANC Headphones", ["life q20", "soundcore q20", "anker q20"], "AUD-313"),
    "B091K4WYD1": ("oneodio_over_ear", "OneOdio Over-Ear Wired Headphones", ["oneodio"], "AUD-314"),
    "B09KQC7Z4S": ("bose_qc35_ii", "Bose QuietComfort 35 II", ["quietcomfort 35", "qc35", "qc 35", "bose qc35"], "AUD-315"),
    "B09PRC3WC5": ("tozo_a1", "TOZO A1 Mini Wireless Earbuds", ["tozo a1", "tozo"], "AUD-316"),
    "B08TMJFSV3": ("soundcore_life_p2", "Soundcore Life P2 Earbuds", ["life p2", "soundcore p2", "anker p2"], "AUD-317"),
    "B08J83TR22": ("iluv_mybuds", "iLuv myBuds Wireless Earbuds", ["iluv mybuds", "mybuds", "iluv"], "AUD-318"),
    "B0BW4PFM58": ("oontz_angle_3", "OontZ Angle 3 Bluetooth Speaker", ["oontz angle 3", "oontz angle"], "AUD-319"),
    "B08YF1VBYD": ("doss_soundbox_touch", "DOSS SoundBox Touch Speaker", ["doss soundbox", "soundbox touch", "doss"], "AUD-320"),
    "B099V8GPR4": ("jbl_flip_4", "JBL Flip 4 Speaker", ["jbl flip 4", "flip 4"], "AUD-321"),
    "B08CS391BR": ("jbl_charge_3", "JBL Charge 3 Speaker", ["jbl charge 3", "charge 3"], "AUD-322"),
    "B092JDKT8F": ("tribit_xsound_go", "Tribit XSound Go Speaker", ["tribit xsound go", "xsound go", "tribit"], "AUD-323"),
    "B09HRD9X5P": ("bose_soundlink_color_ii", "Bose SoundLink Color II", ["soundlink color ii", "soundlink color 2", "soundlink color"], "AUD-324"),
    "B00MJ1YR8Y": ("klipsch_r12sw", "Klipsch R-12SW Subwoofer", ["klipsch r-12sw", "r-12sw", "r12sw", "klipsch"], "AUD-325"),
    "B01FNAFLZA": ("bose_solo_5", "Bose Solo 5 TV Soundbar", ["bose solo 5", "solo 5"], "AUD-326"),
    "B07D4734HR": ("sonos_beam", "Sonos Beam Soundbar", ["sonos beam", "sonos"], "AUD-327"),
    "B0BHYBC8NM": ("polk_atrium_4", "Polk Audio Atrium 4 Outdoor Speakers", ["polk atrium 4", "atrium 4", "polk"], "AUD-328"),
    "B0BLD1HN66": ("galaxy_watch_4", "Samsung Galaxy Watch 4 (44mm)", ["galaxy watch 4", "galaxy watch4"], "WEA-603"),
    "B0BJW6R4YX": ("amazfit_bip_u_pro", "Amazfit Bip U Pro", ["amazfit bip u pro", "bip u pro", "bip u"], "WEA-604"),
    "B0C59KGT61": ("amazfit_gts_2_mini", "Amazfit GTS 2 Mini", ["amazfit gts 2 mini", "gts 2 mini"], "WEA-605"),
    "B08L4V3PNJ": ("garmin_vivoactive_4s", "Garmin Vivoactive 4S", ["vivoactive 4s", "vivoactive", "garmin"], "WEA-606"),
    "B00Q1RL64U": ("samsung_gear_fit", "Samsung Gear Fit", ["gear fit"], "WEA-607"),
    "B0C2WWCBSG": ("acer_sb242y", "Acer SB242Y 23.8-inch Monitor", ["acer sb242y", "sb242y"], "MON-404"),
    "B072M34RQC": ("hp_vh240a", "HP VH240a 23.8-inch Monitor", ["hp vh240a", "vh240a"], "MON-405"),
    "B09SJ9192T": ("samsung_cf396", "Samsung CF396 23.5-inch Curved Monitor", ["samsung cf396", "cf396"], "MON-406"),
    "B0B9J2JWSX": ("asus_tuf_vg249q1r", "ASUS TUF Gaming VG249Q1R Monitor", ["asus tuf vg249q1r", "vg249q1r", "tuf 24"], "MON-407"),
    "B017OJEAL4": ("dell_u2412m", "Dell UltraSharp U2412M Monitor", ["dell u2412m", "u2412m", "ultrasharp u2412m"], "MON-408"),
    "B097QFQ8X3": ("asus_vp348qgl", "ASUS VP348QGL 34-inch Ultrawide Monitor", ["asus vp348qgl", "vp348qgl"], "MON-409"),
    "B00JO6RO8C": ("sandisk_cruzer_fit", "SanDisk Cruzer Fit 32GB Flash Drive", ["cruzer fit", "sandisk cruzer fit"], "STO-504"),
    "B08KG14KCT": ("samsung_860_evo", "Samsung 860 EVO 4TB SSD", ["860 evo", "samsung 860 evo"], "STO-505"),
    "B09ZQ4GHM8": ("wd_elements_2tb", "WD Elements 2TB Portable Drive", ["wd elements", "western digital elements"], "STO-506"),
    "B007TISRBK": ("wd_my_passport_1tb", "WD My Passport 1TB Portable Drive", ["my passport", "wd my passport"], "STO-507"),
    "B0BJW2XLMR": ("sandisk_ultra_usb_64gb", "SanDisk Ultra 64GB USB 3.0 Flash Drive", ["sandisk ultra usb", "sandisk ultra flash drive"], "STO-508"),
    "B09M3BZYVP": ("seagate_barracuda_4tb", "Seagate BarraCuda 4TB Hard Drive", ["barracuda", "seagate barracuda", "seagate"], "STO-509"),
    "B008J0Z9TA": ("sandisk_ultra_microsd_64gb", "SanDisk Ultra 64GB microSDXC Card", ["sandisk microsd", "sandisk ultra microsd", "microsdxc"], "STO-510"),
    "B09G3MBH6V": ("netgear_r6700", "NETGEAR Nighthawk R6700 Router", ["r6700", "nighthawk r6700"], "NET-802"),
    "B00AJHDZSI": ("arris_sb6141", "ARRIS SURFboard SB6141 Cable Modem", ["sb6141", "arris sb6141", "surfboard sb6141"], "NET-803"),
    "B0BZJZKYST": ("tplink_archer_a7", "TP-Link Archer A7 Router", ["archer a7", "tp-link a7"], "NET-804"),
    "B00F0DD0I6": ("netgear_r7000", "NETGEAR Nighthawk R7000 Router", ["r7000", "nighthawk r7000"], "NET-805"),
    "B0C1J8RZ46": ("tplink_tl_sg108", "TP-Link TL-SG108 8-Port Switch", ["tl-sg108", "sg108", "tp-link switch"], "NET-806"),
    "B0C7M5161K": ("tplink_archer_t2u_plus", "TP-Link Archer T2U Plus Wi-Fi Adapter", ["archer t2u plus", "t2u plus", "t2u"], "NET-807"),
    "B0C2ZMJW53": ("acer_aspire_3", "Acer Aspire 3 A314 Laptop", ["acer aspire 3", "aspire 3", "a314"], "CMP-702"),
    "B09P29VXG1": ("galaxy_tab_a8", "Samsung Galaxy Tab A8", ["galaxy tab a8", "tab a8"], "CMP-703"),
    "B0728GY2VR": ("ipad_2017", "Apple iPad 32GB (2017)", ["ipad 2017", "ipad 5th generation", "ipad"], "CMP-704"),
    "B09HTM917T": ("galaxy_tab_s7_plus", "Samsung Galaxy Tab S7+", ["galaxy tab s7+", "galaxy tab s7 plus", "tab s7+", "tab s7"], "CMP-705"),
    "B09JRV9PP4": ("meta_portal", "Meta Portal 10-inch", ["meta portal", "facebook portal"], "CMP-706"),
    "B01A756PA6": ("canon_elph_180", "Canon PowerShot ELPH 180", ["elph 180", "powershot elph 180", "canon elph"], "CAM-751"),
    "B077PSDB4X": ("sony_a6000", "Sony Alpha a6000", ["a6000", "sony a6000", "alpha a6000"], "CAM-752"),
    "B0BXM4RTZ4": ("kodak_printomatic", "KODAK Printomatic Instant Camera", ["printomatic", "kodak printomatic"], "CAM-753"),
    "B00O0ADQYS": ("canon_eos_70d", "Canon EOS 70D DSLR", ["eos 70d", "canon 70d"], "CAM-754"),
    "B09V28P31X": ("wyze_cam_outdoor", "Wyze Cam Outdoor Starter Bundle", ["wyze cam outdoor", "wyze outdoor"], "CAM-755"),
    "B0C1VP1GGK": ("wyze_cam_v3", "WYZE Cam v3", ["wyze cam v3", "wyze v3"], "CAM-756"),
    "B07GXDLJP9": ("amcrest_prohd", "Amcrest ProHD 1080P Indoor Camera", ["amcrest prohd", "amcrest"], "CAM-757"),
    "B01MY48T0O": ("tcl_32s305", "TCL 32S305 32-inch Roku TV", ["tcl 32s305", "32s305", "tcl roku tv"], "TV-851"),
    "B0973STTP8": ("samsung_au8000_50", "Samsung 50-inch AU8000 4K TV", ["au8000", "samsung au8000"], "TV-852"),
    "B09GQJ1RR7": ("lg_oled_c1_55", "LG OLED C1 55-inch TV", ["lg c1", "oled c1", "lg oled c1"], "TV-853"),
    "B0BTPBBL52": ("samsung_n5300_32", "Samsung 32-inch N5300 Smart TV", ["n5300", "un32n5300"], "TV-854"),
    "B099P2JF9Y": ("insignia_f30_43", "Insignia 43-inch F30 Fire TV", ["insignia f30", "insignia fire tv", "insignia"], "TV-855"),
    "B0BHHVS86S": ("vizio_v75", "VIZIO 75-inch V-Series 4K TV", ["vizio v-series", "vizio 75", "vizio"], "TV-856"),
    "B074JT3698": ("rove_r2_4k", "Rove R2-4K Dash Cam", ["rove r2-4k", "rove r2", "rove dash cam"], "CAR-901"),
    "B06XKPQ6YZ": ("leekooluu_backup_camera", "LeeKooLuu Backup Camera Kit", ["leekooluu", "backup camera"], "CAR-902"),
    "B09ZF4LT72": ("boss_r1100m", "BOSS Audio R1100M Amplifier", ["boss r1100m", "r1100m"], "CAR-903"),
    "B0BB6R89VF": ("belkin_power_cube", "Belkin Surge Protector Power Cube", ["belkin power cube", "belkin cube", "belkin surge"], "PWR-953"),
    "B07G95FFN3": ("kasa_hs300", "Kasa Smart Power Strip HS300", ["kasa hs300", "hs300", "kasa power strip"], "PWR-954"),
    "B09XYMSZLL": ("ge_6_outlet_surge", "GE 6-Outlet Surge Protector (15 ft)", ["ge 6-outlet", "ge surge protector"], "PWR-955"),
    "B08KFRTLHC": ("apc_p11vt3", "APC P11VT3 Surge Protector", ["apc p11vt3", "p11vt3", "apc surge"], "PWR-956"),
    "B079ZNSHDN": ("tripp_lite_3_outlet", "Tripp Lite 3-Outlet Travel Surge Protector", ["tripp lite"], "PWR-957"),
    "B003NR57BY": ("logitech_m510", "Logitech M510 Wireless Mouse", ["logitech m510", "m510"], "KEY-903"),
    "B00E0ISVLI": ("kaito_ka500", "Kaito KA500 Emergency Radio", ["kaito ka500", "ka500", "kaito"], "RAD-961"),
    "B07DQCDY9M": ("sony_icf_p26", "Sony ICF-P26 Portable Radio", ["icf-p26", "icfp26", "sony radio"], "RAD-962"),
    "B08J2KF138": ("midland_er40", "Midland ER40 Emergency Weather Radio", ["midland er40", "er40", "midland"], "RAD-963"),
    "B0BV93KQZR": ("cooler_master_212_evo_v2", "Cooler Master Hyper 212 EVO V2", ["hyper 212", "212 evo", "cooler master"], "CMP-707"),
    "B097KBF8JK": ("corsair_lpx_128gb", "Corsair Vengeance LPX 128GB DDR4", ["vengeance lpx", "corsair lpx", "corsair ram"], "CMP-708"),
    "B07TRZNXVF": ("crucial_16gb_ddr3_mac", "Crucial 16GB DDR3 Mac Memory Kit", ["crucial ram", "crucial ddr3", "crucial"], "CMP-709"),
    "B0BGNG1294": ("amazon_basics_hdmi", "Amazon Basics 10 ft HDMI Cable", ["amazon basics hdmi", "hdmi cable"], "ACC-971"),
    "B00KXTZ3BE": ("mounting_dream_mount", "Mounting Dream Full-Motion TV Wall Mount", ["mounting dream", "tv wall mount"], "ACC-972"),
    "B0BV3NWX67": ("ge_universal_remote", "GE 6-Device Universal Remote", ["ge universal remote", "universal remote"], "ACC-973"),
    "B0B3BDWF9J": ("aura_carver", "Aura Carver Digital Photo Frame", ["aura carver", "aura frame"], "ACC-974"),
    "B0BNXXNBB4": ("nixplay_8", "Nixplay 8-inch Digital Photo Frame", ["nixplay"], "ACC-975"),

}
NOISE_DETAILS = {"Best Sellers Rank", "Customer Reviews", "Is Discontinued By Manufacturer", "Language", "Units",
                 "Number Of Items", "Other display features"}
MAX_REVIEWS = 20
MAX_REVIEW_WORDS = 90


def _list(x) -> list:
    if x is None:
        return []
    try:
        return [str(v) for v in list(x) if str(v).strip()]
    except TypeError:
        return [str(x)]


def _clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = text.replace("‎", "").replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def _sentence(text: str) -> str:
    text = _clean(text).rstrip()
    return text if text.endswith((".", "!", "?")) else text + "."


def _trim(text: str, words: int) -> str:
    """Cut long reviews at a sentence boundary near the word limit (never mid-sentence)."""
    sents = re.split(r"(?<=[.!?])\s+", _clean(text))
    out, n = [], 0
    for s in sents:
        if out and n + len(s.split()) > words:
            break
        out.append(s)
        n += len(s.split())
    return _sentence(" ".join(out))


# Aspects customers talk about. Each is a set of plain keywords searched in the review text.
ASPECTS: dict[str, tuple[str, ...]] = {
    "battery life": ("battery", "charge lasts", "hours of play", "battery life"),
    "sound quality": ("sound quality", "bass", "audio quality", "treble", "sounds great", "sound is"),
    "connectivity": ("bluetooth", "pairing", "pair ", "connection", "disconnect", "wifi", "wi-fi", "signal"),
    "build quality": ("build quality", "cheap", "flimsy", "sturdy", "well made", "plastic"),
    "comfort and fit": ("comfortable", "comfort", "fit ", "fits ", "ears hurt", "lightweight"),
    "display and picture": ("screen", "display", "picture quality", "brightness", "colors", "resolution"),
    "setup and ease of use": ("easy to set up", "setup", "set up", "install", "easy to use", "instructions"),
    "value for money": ("price", "value", "worth", "money", "cheap"),
    "reliability": ("stopped working", "died", "broke", "defective", "dead", "failed", "quit working"),
    "speed and performance": ("fast", "slow", "speed", "lag", "performance", "transfer"),
    "noise and heat": ("noise", "loud", "hot", "heat", "fan", "quiet"),
    "app and software": ("app ", "the app", "software", "firmware", "update"),
}
MIN_ASPECT_MENTIONS = 5


def review_insights(reviews: list[dict]) -> dict:
    """Counts computed over the whole review sample (not just the reviews printed in the document)."""
    n = len(reviews)
    if not n:
        return {"n": 0}
    stars = {k: sum(1 for r in reviews if int(float(r.get("rating") or 0)) == k) for k in range(1, 6)}
    pos = [r for r in reviews if float(r.get("rating") or 0) >= 4]
    neg = [r for r in reviews if float(r.get("rating") or 0) <= 2]
    aspects = []
    for name, keys in ASPECTS.items():
        p = sum(1 for r in pos if any(k in _clean(r.get("text", "")).lower() for k in keys))
        q = sum(1 for r in neg if any(k in _clean(r.get("text", "")).lower() for k in keys))
        aspects.append((name, p, q))
    praised = sorted([a for a in aspects if a[1] >= MIN_ASPECT_MENTIONS], key=lambda a: -a[1] / max(len(pos), 1))[:3]
    complained = sorted([a for a in aspects if a[2] >= MIN_ASPECT_MENTIONS], key=lambda a: -a[2] / max(len(neg), 1))[:3]
    returned = sum(1 for r in reviews if re.search(r"\breturn(ed|ing)?\b", _clean(r.get("text", "")).lower()))
    return {"n": n, "stars": stars, "pos": len(pos), "neg": len(neg),
            "verified": sum(1 for r in reviews if str(r.get("verified_purchase")).lower() == "true"),
            "helpful": sum(int(r.get("helpful_vote") or 0) for r in reviews), "returned": returned,
            "praised": praised, "complained": complained}


def _pct(a: int, b: int) -> str:
    return f"{100 * a / b:.0f}%" if b else "0%"


def insight_paragraphs(name: str, ins: dict) -> list[str]:
    if not ins.get("n"):
        return []
    n, st = ins["n"], ins["stars"]
    out = [f"In a sample of {n:,} customer reviews of the {name} in the dataset, the star ratings are: "
           + ", ".join(f"{k} star{'' if k == 1 else 's'}: {_pct(st[k], n)}" for k in (5, 4, 3, 2, 1)) + ".",
           f"Of the {n:,} sampled reviews of the {name}, {_pct(ins['verified'], n)} are verified purchases, "
           f"{_pct(ins['pos'], n)} are positive (4-5 stars) and {_pct(ins['neg'], n)} are negative (1-2 stars); "
           f"{_pct(ins['returned'], n)} mention returning the product."]
    if ins["praised"]:
        out.append(f"In positive reviews of the {name}, customers most often praise "
                   + ", ".join(f"{a} ({_pct(p, ins['pos'])} of positive reviews)" for a, p, _ in ins["praised"]) + ".")
    if ins["complained"]:
        out.append(f"In negative reviews of the {name}, customers most often complain about "
                   + ", ".join(f"{a} ({_pct(q, ins['neg'])} of negative reviews)" for a, _, q in ins["complained"]) + ".")
    return out


def front_matter(meta: dict) -> str:
    lines = ["---"]
    for k, v in meta.items():
        lines.append(f"{k}: {json.dumps(v, ensure_ascii=False) if isinstance(v, (list, str)) else v}")
    lines.append("---")
    return "\n".join(lines)


def product_doc(row, key: str, name: str, aliases: list[str], sku: str, ins: dict | None = None) -> str:
    asin = row["parent_asin"]
    meta = {"doc_id": f"product/{key}", "title": f"{name} - Product Facts", "doc_type": "product",
            "policy_key": "product_overview", "version": 1, "product": key, "aliases": aliases, "sku": sku,
            "region": "global", "access_level": "public", "effective_date": "2024-01-01", "expiry_date": "null",
            "source_dataset": SOURCE, "source_url": f"https://www.amazon.com/dp/{asin}"}
    paras = [f"Product. {name} (Volt SKU {sku}) is listed in the catalogue as: {_sentence(row['title'])}"]
    if row.get("store"):
        paras.append(f"Brand. Sold under the brand or store {_sentence(row['store'])}")
    if row.get("average_rating") is not None and row.get("rating_number"):
        paras.append(f"Customer rating. The {name} has an average rating of {float(row['average_rating']):.1f} out of 5 "
                     f"from {int(row['rating_number']):,} customer ratings.")
    price = row.get("price")
    if price not in (None, "", "None") and str(price).replace(".", "", 1).isdigit():
        paras.append(f"Reference price. The {name} is priced at ${float(price):.2f}, its listed price in the Amazon "
                     "catalogue snapshot.")
    if ins and ins.get("n"):
        paras.append(insight_paragraphs(name, ins)[0])
    for f in _list(row.get("features"))[:7]:
        paras.append(f"Feature. {_sentence(f)}")
    desc = " ".join(_list(row.get("description")))
    if desc:
        paras.append(f"Description. {_trim(desc, 80)}")
    details = row.get("details")
    if isinstance(details, str):
        try:
            details = json.loads(details)
        except ValueError:
            details = ast.literal_eval(details)
    specs = [f"{k}: {_clean(v)}" for k, v in (details or {}).items() if k not in NOISE_DETAILS and _clean(v)]
    for i in range(0, len(specs), 6):
        paras.append(f"Specifications. {name}: " + "; ".join(specs[i:i + 6]) + ".")
    cats = _list(row.get("categories"))
    if cats:
        paras.append("Category. " + " > ".join(cats) + ".")
    return front_matter(meta) + "\n" + "\n\n".join(paras) + "\n"


def review_doc(reviews: list[dict], key: str, name: str, aliases: list[str], asin: str) -> str:
    meta = {"doc_id": f"reviews/{key}", "title": f"{name} - Customer Reviews", "doc_type": "review",
            "policy_key": "customer_reviews", "version": 1, "product": key, "aliases": aliases,
            "region": "global", "access_level": "public", "effective_date": "2024-01-01", "expiry_date": "null",
            "source_dataset": SOURCE, "source_url": f"https://www.amazon.com/dp/{asin}"}
    paras = insight_paragraphs(name, review_insights(reviews))
    reviews = [r for r in reviews if _clean(r.get("text", "")) and len(_clean(r["text"]).split()) >= 8]
    reviews.sort(key=lambda r: (-int(r.get("helpful_vote") or 0), -len(r.get("text", ""))))
    # keep the printed sample balanced: mostly most-helpful, plus the most helpful critical reviews
    crit = [r for r in reviews if float(r.get("rating") or 0) <= 2][:5]
    reviews = crit + [r for r in reviews if r not in crit]
    for r in reviews[:MAX_REVIEWS]:
        stars = int(float(r.get("rating") or 0))
        verified = "verified purchase" if str(r.get("verified_purchase")).lower() == "true" else "unverified"
        title = _clean(r.get("title") or "").rstrip(".!?")
        paras.append(f"Customer review ({stars} out of 5 stars, {verified}) of the {name}: "
                     + (f"{title}. " if title else "") + _trim(r["text"], MAX_REVIEW_WORDS))
    return front_matter(meta) + "\n" + "\n\n".join(paras) + "\n"


def csv_row(row, key: str, name: str, sku: str, ins: dict) -> dict:
    price = row.get("price")
    cats = _list(row.get("categories"))
    n = ins.get("n", 0)
    st = ins.get("stars", {})
    return {"volt_sku": sku, "product_key": key, "short_name": name, "parent_asin": row["parent_asin"],
            "brand_store": row.get("store"), "category": cats[1] if len(cats) > 1 else (cats[0] if cats else ""),
            "sub_category": cats[-1] if cats else "",
            "price_usd": float(price) if price not in (None, "", "None") and str(price).replace(".", "", 1).isdigit() else None,
            "average_rating": row.get("average_rating"), "rating_count": row.get("rating_number"),
            "sample_reviews": n, **{f"star_{k}_pct": round(100 * st.get(k, 0) / n, 1) if n else None for k in (5, 4, 3, 2, 1)},
            "positive_pct": round(100 * ins["pos"] / n, 1) if n else None,
            "negative_pct": round(100 * ins["neg"] / n, 1) if n else None,
            "verified_pct": round(100 * ins["verified"] / n, 1) if n else None,
            "mentions_return_pct": round(100 * ins["returned"] / n, 1) if n else None,
            "helpful_votes_total": ins.get("helpful", 0),
            "top_praised": "; ".join(a for a, _, _ in ins.get("praised", [])),
            "top_complaints": "; ".join(a for a, _, _ in ins.get("complained", [])),
            "feature_count": len(_list(row.get("features"))), "amazon_title": _clean(row.get("title") or ""),
            "features": " | ".join(_clean(f) for f in _list(row.get("features"))),
            "source_url": f"https://www.amazon.com/dp/{row['parent_asin']}"}


def main() -> int:
    meta = pd.read_parquet(RAW / "selected_products_meta.parquet")
    reviews: dict[str, list[dict]] = {}
    with open(RAW / "selected_reviews.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            reviews.setdefault(r["parent_asin"], []).append(r)
    (OUT / "product").mkdir(parents=True, exist_ok=True)
    (OUT / "reviews").mkdir(parents=True, exist_ok=True)
    n, rows = 0, []
    for _, row in meta.iterrows():
        asin = row["parent_asin"]
        if asin not in CATALOG:
            continue
        key, name, aliases, sku = CATALOG[asin]
        ins = review_insights(reviews.get(asin, []))
        (OUT / "product" / f"{key}.md").write_text(product_doc(row, key, name, aliases, sku, ins), encoding="utf-8")
        rows.append(csv_row(row, key, name, sku, ins))
        (OUT / "reviews" / f"{key}.md").write_text(review_doc(reviews.get(asin, []), key, name, aliases, asin),
                                                  encoding="utf-8")
        n += 1
    pd.DataFrame(rows).sort_values("volt_sku").to_csv(RAW / "products.csv", index=False, encoding="utf-8-sig")
    rev_rows = [{"product": CATALOG[a][1], "product_key": CATALOG[a][0], "parent_asin": a, "rating": r.get("rating"),
                 "verified_purchase": r.get("verified_purchase"), "helpful_votes": r.get("helpful_vote"),
                 "date": pd.to_datetime(r.get("timestamp"), unit="ms").date().isoformat() if r.get("timestamp") else "",
                 "title": _clean(r.get("title") or ""), "text": _clean(r.get("text") or "")}
                for a, rs in reviews.items() if a in CATALOG for r in rs]
    pd.DataFrame(rev_rows).to_csv(RAW / "reviews.csv", index=False, encoding="utf-8-sig")
    print(f"wrote {n} product fact sheets and {n} review documents to {OUT}")
    return 0 if n == len(CATALOG) else 1


if __name__ == "__main__":
    sys.exit(main())
