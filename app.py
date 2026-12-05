"""Volt Electronics Support - Streamlit interface.

One app for every role, each seeing only what its permissions allow (enforced again on the server side
by the platform, not just hidden in the UI):
  customer   Assistant chat (multilingual, cited answers, invoice/screenshot upload), My tickets, Catalogue
  agent      Ticket queue (SLA bars, masked handoff summary, assign / reply / resolve), RAG inspector, Evaluation
  kb_editor  Knowledge base (documents, versions, quality gate, upload + update), RAG inspector, Evaluation
  admin      Monitoring, Time & checks, Users & audit, plus everything staff can see

Run:  START_HERE.bat   (or)   python -m streamlit run app.py
"""
from __future__ import annotations

import base64
import html
import json
import time
import os
# a customer waiting in the chat should not sit through minutes of rate-limit back-off (evaluation scripts keep
# the longer defaults): at most 2 retries, 10 s apart, then the answer falls back to the quoted source
os.environ.setdefault("LLM_MAX_RETRIES", "2")
os.environ.setdefault("LLM_MAX_WAIT", "10")
import re
import sys
import uuid
from datetime import timedelta
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.chdir(ROOT)

# local demo defaults; anything set in the environment or .env wins
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:  # pragma: no cover
    pass
# PUBLIC MODE (a shared link for friends / the teacher): set SUPPORT_PUBLIC_MODE=true in the host's secrets. The
# sample accounts (one per role, password SUPPORT_DEMO_PASSWORD, default sample2026) are not listed on the sign-in
# page, every account has a question limit (protects the Groq quota), and the token secret is never the built-in one.
PUBLIC_MODE = os.environ.get("SUPPORT_PUBLIC_MODE", "").strip().lower() in ("1", "true", "yes", "on")
_defaults = [("SUPPORT__APP__SIMULATED_CLOCK", "false" if PUBLIC_MODE else "true")]
if PUBLIC_MODE:
    import secrets as _secrets
    # demo accounts get an internal random password (only the access-code buttons use it); signing tokens get a
    # random secret unless the host sets one
    # signing tokens get a random secret unless the host sets one
    _defaults += [("SUPPORT_DEMO_PASSWORD", "sample2026"), ("SUPPORT_JWT_SECRET", _secrets.token_urlsafe(48))]
else:
    _defaults += [("SUPPORT_DEMO_PASSWORD", "sample2026"),
                  ("SUPPORT_JWT_SECRET", "local-demo-only-secret-change-me-0123456789")]
for _k, _v in _defaults:
    if _k not in os.environ:          # an explicit empty value is respected (SUPPORT_DEMO_PASSWORD= turns demos off)
        os.environ[_k] = _v
RATE_LIMIT = int(os.environ.get("SUPPORT_QUESTIONS_PER_10_MIN", "20" if PUBLIC_MODE else "0") or 0)

from support_platform.platform import SupportPlatform  # noqa: E402
from support_platform.responses import customer_safe, public_view, product_label  # noqa: E402
from support_platform.security.accounts import ValidationError  # noqa: E402
from support_platform.security.rbac import AuthError, Principal  # noqa: E402
from support_platform.language.templates import t  # noqa: E402
from support_platform import voice  # noqa: E402

st.set_page_config(page_title="Volt Electronics Support", page_icon="⚡", layout="wide",
                   initial_sidebar_state="expanded")

DEMO_PASSWORD = os.environ.get("SUPPORT_DEMO_PASSWORD", "")
LANG_NAMES = {"en": "English", "hi": "हिंदी", "hi-Latn": "Hinglish", "es": "Español", "fr": "Français"}
DOC_BADGES = {"faq": ("FAQ", "#fafafa"), "policies": ("Policy", "#fafafa"), "product": ("Product facts", "#fafafa"),
              "reviews": ("Customer reviews", "#d4d4d8"), "troubleshooting": ("Guide", "#fafafa"),
              "translations": ("Translation", "#a1a1aa")}
SAMPLE_ACCOUNTS = [                    # one sample account per role (config/settings.yaml), password sample2026
    ("🛍️", "Customer", "customer@volt.example"),
    ("🎧", "Support agent", "agent@volt.example"),
    ("📚", "Knowledge-base editor", "editor@volt.example"),
    ("🛡️", "Administrator", "admin@volt.example"),
]
SUGGESTIONS = [
    "What is the return window?",
    "How much does Volt Care+ cost?",
    "What do customers complain about with the WYZE Cam v3?",
    "मेरा रिफंड कब आएगा?",
]
SUGGESTION_ICONS = ["↩️", "🛡️", "⭐", "💸"]
CATEGORY_ICONS = [(("headphone", "earbud", "in-ear", "earphone", "gumy", "ur20", "m6"), "🎧"),
                  (("soundbar", "sound bar", "subwoofer"), "🔈"), (("speaker", "z506", "soundcore", "oontz", "bugani"), "🔊"),
                  (("television", " tv", "televisions"), "📺"), (("monitor",), "🖥️"),
                  (("ssd", "dock", "t7", "drive", "flash", "memory card", "microsd", "hard"), "💾"),
                  (("router", "modem", "switch", "network", "adapter"), "📡"), (("laptop", "chromebook", "tablet", "ipad", "portal"), "💻"),
                  (("keyboard", "mouse"), "⌨️"), (("watch", "amazfit", "fitness"), "⌚"),
                  (("camera", "cam", "dash"), "📷"), (("radio",), "📻"), (("surge", "power strip", "outlet"), "🔌"),
                  (("charger", "duracell", "battery"), "🔋"), (("ram", "cooler", "cpu", "component"), "🧩"),
                  (("frame",), "🖼️"), (("amplifier", "car"), "🚗"), (("hdmi", "cable", "remote", "mount"), "🔗")]


# ======================================================================================= platform
@st.cache_resource(show_spinner=False)
def get_platform() -> SupportPlatform:
    p = SupportPlatform()
    if p.store.active_id() is None:
        p.kb.bootstrap()
    if os.environ.get("SUPPORT_DISABLE_SCHEDULER") != "1":
        p.start_background()       # SLA warnings, session expiry, KB jobs, upload retention
    return p


@st.cache_data(show_spinner=False)
def _clean(v) -> str:
    """A spreadsheet cell as text; empty cells (NaN from pandas) become "" - never the word "nan"."""
    s = "" if v is None else str(v).strip()
    return "" if s.lower() in ("nan", "none") else s


def catalogue() -> list[dict]:
    """Catalogue cards, straight from dataset/amazon_reviews_2023/products.csv (built by scripts/build_catalog_kb.py)."""
    import pandas as pd
    df = pd.read_csv(ROOT / "dataset" / "amazon_reviews_2023" / "products.csv", encoding="utf-8-sig")
    rows = []
    for r in df.to_dict("records"):
        num = lambda k: float(r[k]) if r.get(k) == r.get(k) and r.get(k) is not None else None  # NaN-safe
        rows.append({"key": r["product_key"], "name": r["short_name"], "sku": r["volt_sku"], "asin": r["parent_asin"],
                     "title": str(r.get("amazon_title") or ""), "rating": num("average_rating") or 0.0,
                     "ratings": int(num("rating_count") or 0), "price": num("price_usd"),
                     "brand": _clean(r.get("brand_store")), "category": _clean(r.get("sub_category")) or "Electronics",
                     "group": _clean(r.get("category")), "sample": int(num("sample_reviews") or 0),
                     "stars": {k: num(f"star_{k}_pct") or 0.0 for k in (5, 4, 3, 2, 1)},
                     "verified": num("verified_pct"), "returns": num("mentions_return_pct"),
                     "praised": [x for x in str(r.get("top_praised") or "").split("; ") if x and x != "nan"],
                     "complaints": [x for x in str(r.get("top_complaints") or "").split("; ") if x and x != "nan"]})
    return sorted(rows, key=lambda x: x["name"])


def icon_for(text: str) -> str:
    low = text.lower()
    return next((i for keys, i in CATEGORY_ICONS if any(k in low for k in keys)), "🔌")


# ======================================================================================= styling
def css() -> None:
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root { --bg:#0f0f0f; --side:#171717; --panel:#1c1c1c; --panel2:#262626; --line:#2c2c2c; --line2:#3a3a3a;
        --ink:#ececec; --mute:#a3a3a3; --dim:#7a7a7a; --accent:#facc15; --accent-ink:#141414;
        --good:#22c55e; --mid:#eab308; --low:#f97316; --col:760px; }
html, body, [class*="css"], .stMarkdown, button, input, textarea { font-family:'Inter',system-ui,sans-serif; }
.stApp { background: var(--bg); color: var(--ink); }
/* the host's toolbar (Share, star, GitHub) lives in this header: give it its own strip so it never sits on top
   of the page bar, and let clicks pass through the empty part of it */
header[data-testid="stHeader"] { background: var(--bg); height: 3rem; pointer-events: none; z-index: 5; }
header[data-testid="stHeader"] [data-testid="stToolbar"], header[data-testid="stHeader"] button,
header[data-testid="stHeader"] a { pointer-events: auto; }
.block-container { padding: 3.4rem 2.2rem 7rem 2.2rem !important; max-width: 1120px; }
.st-key-topnav { position: relative; z-index: 6; }
.st-key-topnav label, .st-key-topnav [data-testid="stRadioOption"] { cursor: pointer; pointer-events: auto; }
p, li { line-height: 1.7; }
.stMarkdown p { margin-bottom: .6rem; }
[data-testid="stElementContainer"]:has(> .stMarkdown style:only-child) { display: none; }

/* ---------- side panel */
section[data-testid="stSidebar"] { background: var(--side); border-right: 1px solid #222; }
section[data-testid="stSidebar"] > div { padding-top: 0; }
[data-testid="stSidebarHeader"] { height: 2.6rem; padding: .5rem .8rem 0; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding: .4rem .75rem 7rem .75rem; }
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .12rem; }
section[data-testid="stSidebar"] .stButton>button { width:100%; justify-content:flex-start; text-align:left; background:transparent;
   border:none; color:var(--mute); font-size:.88rem; font-weight:400; padding:.48rem .75rem; min-height:0; border-radius:10px; }
section[data-testid="stSidebar"] .stButton>button > div, section[data-testid="stSidebar"] .stButton>button [data-testid="stMarkdownContainer"] { justify-content: flex-start; text-align: left; width: 100%; }
section[data-testid="stSidebar"] .stButton>button p { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; text-align: left; }
section[data-testid="stSidebar"] .stButton>button:hover { background: var(--panel2); color:#fff; }
section[data-testid="stSidebar"] .st-key-newchat .stButton>button { font-weight:500; color: var(--ink); border: 1px solid var(--line); margin-bottom: .2rem; }
section[data-testid="stSidebar"] .st-key-newchat .stButton>button:hover { border-color: var(--line2); }
section[data-testid="stSidebar"] .st-key-chat_active .stButton>button { background: var(--panel2); color:#fff; }
.v-brand { font-size:1.12rem; font-weight:600; letter-spacing:-.01em; display:flex; align-items:center; gap:.6rem; padding:.5rem .75rem 1.2rem; color:#fff; }
.st-key-newchat { margin-bottom: .3rem; }
.v-brand .dot { width:30px; height:30px; border-radius:9px; background: #262626; border: 1px solid #3a3a3a; color: var(--accent); display:inline-flex;
   align-items:center; justify-content:center; font-size:.9rem; }
.v-section { display: block; color: var(--dim); font-size:.72rem; line-height: 1.2; font-weight:600; text-transform: uppercase;
   letter-spacing:.07em; margin: 1.4rem 0 0 .75rem; padding: 0 0 .25rem 0; }
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.v-section) { margin-bottom: .55rem; overflow: visible; }
.st-key-recents { max-height: calc(100vh - 300px); overflow-y: auto; padding-top: .1rem; }

/* profile: one full-width button - avatar, name and role share one centred row */
.st-key-profile { position: fixed; bottom: 0; left: 0; width: var(--sidebar-width, 300px); max-width: 300px; padding: .6rem .75rem .8rem;
   background: var(--side); border-top: 1px solid #222; z-index: 10; }
.st-key-profile [data-testid="stPopover"] { width: 100%; }
.st-key-profile [data-testid="stPopover"] > div > button, .st-key-profile [data-testid="stPopoverButton"] {
   width: 100%; display: flex !important; align-items: center !important; gap: .7rem; border: none !important;
   background: transparent !important; padding: .45rem .55rem !important; border-radius: 12px !important; min-height: 0 !important; }
.st-key-profile [data-testid="stPopover"] button:hover { background: var(--panel2) !important; }
.st-key-profile [data-testid="stPopover"] button::before { width: 32px; height: 32px; flex: 0 0 32px; border-radius: 50%;
   background: linear-gradient(135deg,#f59e0b,#ea580c); color: #fff; font-weight: 600; font-size: .78rem; letter-spacing: .02em;
   display: inline-flex; align-items: center; justify-content: center; }
.st-key-profile [data-testid="stPopover"] button > div { flex: 1; justify-content: space-between; align-items: center; display: flex; }
.st-key-profile [data-testid="stPopover"] button p { margin: 0; font-size: .86rem; color: var(--mute); text-align: left;
   white-space: nowrap; overflow: hidden; text-overflow: ellipsis; line-height: 1.3; }
.st-key-profile [data-testid="stPopover"] button p strong { color: #fff; font-weight: 500; }

/* ---------- top page bar */
.st-key-topnav { margin: 0 0 1.6rem 0; padding-bottom: .6rem; border-bottom: 1px solid #1f1f1f; }
.st-key-topnav div[role="radiogroup"] { gap: .3rem; flex-wrap: wrap; justify-content: center; }
.st-key-topnav [data-testid="stElementContainer"], .st-key-topnav [data-testid="stRadio"] { width: 100% !important; }
.st-key-topnav [data-testid="stRadioOption"] { padding: .4rem .95rem; border-radius: 999px; margin: 0; cursor: pointer; transition: background .15s; }
.st-key-topnav [data-testid="stRadioOption"]:hover { background: var(--panel); }
.st-key-topnav [data-testid="stRadioOption"][data-selected="true"] { background: var(--panel2); }
.st-key-topnav [data-testid="stRadioOption"][data-selected="true"] p { color:#fff; font-weight:600; }
.st-key-topnav [data-testid="stRadioOption"] p { color: var(--mute); font-size: .9rem; }
.st-key-topnav [data-testid="stRadioOption"] > div > div:first-child { display: none; }

/* ---------- page titles */
.v-hero { margin: .2rem 0 1.4rem 0; }
.v-badge { display:inline-block; font-size:.7rem; font-weight:600; color: var(--accent); margin-bottom:.4rem; text-transform:uppercase; letter-spacing:.08em; }
.v-title { font-size:1.8rem; font-weight:600; margin:0; line-height:1.2; color:#fff; letter-spacing:-.02em; }
.v-sub { color: var(--mute); font-size:.95rem; margin-top:.5rem; max-width:760px; line-height:1.65; }
.v-stats { display:flex; gap:12px; flex-wrap:wrap; margin:.2rem 0 1.6rem 0; }
.v-stat { flex:1; min-width:140px; background: var(--panel); border: 1px solid var(--line); border-radius:14px; padding:14px 18px; }
.v-stat .n { font-size:1.3rem; font-weight:600; color:#fff; }
.v-stat .l { font-size:.75rem; color: var(--dim); margin-top: 2px; }

/* ---------- conversation */
.st-key-chatcol { max-width: var(--col); margin: 0 auto; }
.st-key-chatcol > div > [data-testid="stVerticalBlock"] { gap: 0; }
div[data-testid="stChatMessage"] { background: transparent; border: none; padding: 0 !important; gap: 0; margin: 0; }
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"],
div[data-testid="stChatMessage"] > [data-testid="stChatMessageAvatarCustom"] { display: none; }
div[data-testid="stChatMessage"]:not(:has([data-testid="stChatMessageAvatarUser"])) > div:first-child:not([data-testid="stChatMessageContent"]) { display: none; }

/* your message: a bubble on the right */
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { justify-content: flex-end; margin: 1.6rem 0 1.1rem; }
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
   background: var(--panel2); border-radius: 20px; padding: .7rem 1.15rem !important; max-width: 78%; width: fit-content !important;
   height: auto !important; min-height: 0 !important; flex: 0 1 auto !important; margin-left: auto !important; margin-right: 0 !important; }
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] * { margin: 0 !important; line-height: 1.55; }
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p { font-size: 1rem; color: #f4f4f4; }

/* the answer: plain text with a small mark, ending in its footer (chips, sources, actions) */
div[data-testid="stChatMessage"]:not(:has([data-testid="stChatMessageAvatarUser"])) [data-testid="stChatMessageContent"] {
   position: relative; padding: 0 0 0 2.4rem !important; }
div[data-testid="stChatMessage"]:not(:has([data-testid="stChatMessageAvatarUser"])) [data-testid="stChatMessageContent"]::before {
   content: "⚡"; position: absolute; left: 0; top: .15rem; width: 26px; height: 26px; border-radius: 8px; background: #262626;
   border: 1px solid #3a3a3a; font-size: .78rem; display: flex; align-items: center; justify-content: center; }
div[data-testid="stChatMessage"]:has(.v-done) { padding-bottom: 1.4rem !important; border-bottom: 1px solid #1d1d1d; }
[data-testid="stChatMessageContent"] [data-testid="stVerticalBlock"] { gap: .55rem; }
[data-testid="stChatMessageContent"] p, [data-testid="stChatMessageContent"] li { font-size: 1rem; line-height: 1.75; color: #e6e6e6; }
[data-testid="stChatMessageContent"] p { margin: 0 0 .75rem 0; }
[data-testid="stChatMessageContent"] strong { color: #fff; font-weight: 600; }
[data-testid="stChatMessageContent"] ul, [data-testid="stChatMessageContent"] ol { margin: .2rem 0 .9rem 0; padding-left: 1.3rem; }
[data-testid="stChatMessageContent"] li { margin-bottom: .4rem; padding-left: .2rem; }
[data-testid="stChatMessageContent"] li::marker { color: var(--dim); }
[data-testid="stChatMessageContent"] li p { margin: 0; }
[data-testid="stChatMessageContent"] h1, [data-testid="stChatMessageContent"] h2, [data-testid="stChatMessageContent"] h3 {
   font-size: 1.05rem; font-weight: 600; color: #fff; margin: 1rem 0 .4rem; padding: 0; }
[data-testid="stChatMessageContent"] blockquote { margin: .4rem 0 .9rem 0; padding: .75rem 1rem; background: var(--panel);
   border: 1px solid var(--line); border-left: 3px solid var(--accent); border-radius: 12px; }
[data-testid="stChatMessageContent"] blockquote p { margin: 0 0 .35rem 0; font-size: .95rem; color: #d4d4d4; }
[data-testid="stChatMessageContent"] blockquote p:first-child { font-size: .78rem; color: var(--dim); }
[data-testid="stChatMessageContent"] blockquote p:first-child { letter-spacing: 1px; }
[data-testid="stChatMessageContent"] blockquote p:first-child strong { color: var(--accent); font-weight: 500; }
[data-testid="stChatMessageContent"] blockquote p:last-child { margin: 0; font-style: italic; }
[data-testid="stChatMessageContent"] code { background: var(--panel2); border-radius: 6px; padding: .1rem .35rem; font-size: .88em; }

/* footer: meta chips */
[data-testid="stChatMessageContent"] [data-testid="stCaptionContainer"] { margin: .1rem 0 0 0; }
.v-chips { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.v-chip { display: inline-flex; align-items: center; gap: 6px; font-size: .72rem; line-height: 1; padding: 5px 10px; border-radius: 999px;
   background: var(--panel); border: 1px solid var(--line); color: var(--mute); white-space: nowrap; }
.v-chip.ev::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: var(--dim); }
.v-chip.ev-strong::before { background: var(--good); } .v-chip.ev-moderate::before { background: var(--mid); }
.v-chip.ev-limited::before { background: var(--low); }
.v-chip.warn { color: #fcd34d; border-color: #4a3b10; background: #1f1a0a; }
/* footer: sources, folded */
[data-testid="stChatMessageContent"] [data-testid="stExpander"] details { border: 1px solid var(--line); border-radius: 10px; background: transparent; }
[data-testid="stChatMessageContent"] [data-testid="stExpander"] details:not([open]) { width: fit-content; }
[data-testid="stChatMessageContent"] [data-testid="stExpander"] summary { padding: .35rem .8rem; min-height: 0; }
[data-testid="stChatMessageContent"] [data-testid="stExpander"] summary p { font-size: .8rem; color: var(--mute); margin: 0; }
[data-testid="stChatMessageContent"] [data-testid="stExpander"] summary:hover p { color: #fff; }
/* footer: action bar of the latest answer */
.v-ask { color: var(--dim); font-size: .82rem; margin-right: .2rem; }
[class*="st-key-fbrow_"] { align-items: center; margin-top: .1rem; }
[class*="st-key-fbrow_"] [data-testid="stElementContainer"]:has(.v-ask) { margin-right: .2rem; }
[class*="st-key-fbrow_"] .stButton>button[kind="tertiary"], [class*="st-key-fbrow_"] .stButton>button[data-testid="stBaseButton-tertiary"] {
   color: var(--mute); padding: .3rem .55rem; min-height: 0; border-radius: 8px; font-size: .82rem; }
[class*="st-key-fbrow_"] .stButton>button[data-testid="stBaseButton-tertiary"]:hover { background: var(--panel2); color: #fff; }
[class*="st-key-fbrow_"] .stButton>button[data-testid="stBaseButton-secondary"], [class*="st-key-qrrow_"] .stButton>button {
   border-radius: 999px; padding: .38rem .95rem; font-size: .86rem; min-height: 0; background: transparent; border: 1px solid var(--line2); }
[class*="st-key-qrrow_"] .stButton>button:hover, [class*="st-key-fbrow_"] .stButton>button[data-testid="stBaseButton-secondary"]:hover {
   background: var(--panel); border-color: var(--accent); color: #fff; }
.v-issue { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem; background: var(--panel); border: 1px solid var(--line);
   border-radius: 12px; padding: .55rem .9rem; font-size: .84rem; color: var(--ink); }
.v-issue .k { font-size: .66rem; font-weight: 700; text-transform: uppercase; letter-spacing: .07em; color: var(--accent); }
.v-issue .k2 { color: var(--dim); font-size: .78rem; margin-left: auto; }
.v-ticket { display: flex; gap: .8rem; align-items: center; background: var(--panel); border: 1px solid var(--line);
   border-left: 3px solid var(--accent); border-radius: 12px; padding: .7rem 1rem; }
.v-ticket .tk-ico { font-size: 1.2rem; } .v-ticket .tk-id { font-weight: 600; color: #fff; font-size: .92rem; margin-bottom: .35rem; }
.v-ticket .tk-meta { display: flex; gap: 6px; flex-wrap: wrap; }
[data-testid="stElementContainer"]:has(.v-ticket) { margin-bottom: .7rem; }
[data-testid="stElementContainer"]:has(.v-chips) { margin-top: .2rem; }

/* ---------- input */
div[data-testid="stBottom"] > div { background: var(--bg); }
div[data-testid="stBottomBlockContainer"] { padding-bottom: 1.2rem; }
div[data-testid="stChatInput"] { max-width: var(--col); margin: 0 auto; }
div[data-testid="stChatInput"] > div { background: var(--panel) !important; border: 1px solid var(--line2) !important; border-radius: 22px !important;
   padding: .3rem .55rem; box-shadow: 0 6px 24px rgba(0,0,0,.35); }
div[data-testid="stChatInput"] > div:focus-within { border-color: #4a4a4a !important; }
div[data-testid="stChatInput"] textarea { font-size: .98rem; }
div[data-testid="stChatInput"] button { border-radius: 10px; }
div[data-testid="stChatInputSubmitButton"], div[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"] { background: var(--accent); color: var(--accent-ink); }

/* ---------- empty state */
.v-empty { text-align:center; padding: 16vh 1rem 1.8rem; }
.v-empty .mark { width:50px; height:50px; border-radius:14px; background: #232323; border: 1px solid #3a3a3a; display:inline-flex;
   align-items:center; justify-content:center; font-size:1.35rem; margin-bottom:1.1rem; box-shadow: 0 0 40px rgba(250,204,21,.18); }
.v-empty h2 { color:#fff; font-size: 1.9rem; font-weight: 500; letter-spacing:-.02em; margin: 0 0 .6rem 0; padding: 0; }
.v-empty div.s { color: var(--mute); max-width: 560px; margin: 0 auto; line-height: 1.65; font-size: .95rem; }
.st-key-suggest { max-width: var(--col); margin: 0 auto 1rem; }
.st-key-suggest .stButton>button { background: var(--panel); border: 1px solid var(--line); border-radius: 14px; color: var(--ink);
   font-size: .88rem; padding: .8rem 1rem; min-height: 3.4rem; justify-content: flex-start; text-align: left; transition: border-color .15s, background .15s; }
.st-key-suggest .stButton>button > div { justify-content: flex-start; }
.st-key-suggest .stButton>button p { text-align: left; }
.st-key-suggest .stButton>button:hover { background: var(--panel2); border-color: var(--line2); color: #fff; }
.st-key-suggest [data-testid="stHorizontalBlock"] { gap: .7rem; }

/* ---------- sources, cards, misc */
.v-src { background: var(--panel); border: 1px solid var(--line); border-radius:12px; padding:12px 16px; margin:8px 0; font-size:.86rem; color: var(--mute); }
.v-src b { color:#fff; font-weight: 500; }
.v-quote { color: var(--dim); font-size:.82rem; margin-top:8px; border-left:2px solid var(--line2); padding-left:10px; line-height:1.55; }
.v-pill { display:inline-block; font-size:.66rem; font-weight:500; padding:2px 9px; border-radius:999px; margin-right:8px; color:#ddd; background: var(--panel2); }
.v-meta { color: var(--dim); font-size:.76rem; margin-top:5px; }
.v-card { background: var(--panel); border: 1px solid var(--line); border-radius:16px; padding:18px 18px 16px; min-height:262px; margin-bottom:10px; transition: border-color .15s, background .15s; }
.v-card:hover { background: #202020; border-color: var(--line2); }
.v-card h4 { margin:.5rem 0 .35rem 0; font-size:1rem; font-weight:600; color:#fff; line-height:1.35; }
.v-card .p { color:#fff; font-weight:600; font-size:1rem; }
.v-card .m { color: var(--dim); font-size:.78rem; }
.v-stars { color: var(--accent); letter-spacing:1px; }
.v-bar { display:flex; align-items:center; gap:8px; font-size:.7rem; color: var(--dim); margin: 3px 0; }
.v-bar .t { flex:1; height:5px; background:#2a2a2a; border-radius:3px; overflow:hidden; }
.v-bar .f { height:100%; background: var(--accent); opacity: .85; }
.v-tag { display:inline-block; font-size:.68rem; padding:2px 9px; border-radius:999px; margin:6px 4px 0 0; background: var(--panel2); color:#d4d4d4; }
.v-tag.neg { color: var(--dim); }
.v-warn { background: var(--panel); border-radius:10px; padding:10px 14px; font-size:.86rem; }
[data-testid="stHorizontalBlock"] { gap: 1.1rem; }
.stButton>button { border-radius:10px; border:1px solid var(--line); background: var(--panel); color: var(--ink); padding: .45rem .9rem; }
.stButton>button:hover { border-color: var(--line2); color:#fff; }
.stButton>button[kind="primary"], .stFormSubmitButton>button[kind="primaryFormSubmit"] { background: var(--accent); color: var(--accent-ink); border-color: var(--accent); font-weight: 600; }
.stButton>button[kind="primary"]:hover, .stFormSubmitButton>button[kind="primaryFormSubmit"]:hover { background:#fde047; color: var(--accent-ink); border-color:#fde047; }
div[data-testid="stExpander"] details { background: transparent; border:1px solid var(--line); border-radius: 12px; }
div[data-testid="stForm"] { background: var(--panel); border:1px solid var(--line); border-radius: 16px; padding: 1.2rem 1.3rem; }
input, textarea, [data-baseweb="select"] > div { border-radius: 10px !important; }
.v-accounts { display: flex; flex-direction: column; gap: 8px; }
.v-acc { display: flex; align-items: center; gap: .7rem; background: var(--panel); border: 1px solid var(--line);
   border-radius: 12px; padding: .65rem .9rem; }
.v-acc .i { font-size: 1.05rem; } .v-acc .r { flex: 1; color: var(--ink); font-size: .9rem; }
.v-acc code { background: var(--panel2); color: var(--accent); border-radius: 6px; padding: .15rem .45rem; font-size: .82rem; }
</style>""", unsafe_allow_html=True)


def hero(title: str, subtitle: str, badge: str = "Consumer Electronics · RAG support assistant") -> None:
    st.markdown(f'<div class="v-hero"><div class="v-badge">{html.escape(badge)}</div>'
                f'<div class="v-title">{html.escape(title)}</div><div class="v-sub">{html.escape(subtitle)}</div></div>',
                unsafe_allow_html=True)


def stats(items: list[tuple[str, str]]) -> None:
    st.markdown('<div class="v-stats">' + "".join(
        f'<div class="v-stat"><div class="n">{html.escape(str(n))}</div><div class="l">{html.escape(l)}</div></div>'
        for n, l in items) + "</div>", unsafe_allow_html=True)


def md_safe(text: str) -> str:
    """Streamlit markdown treats $...$ as LaTeX: prices like $82.97 must stay text."""
    return (text or "").replace("$", "\\$")


def source_card(c: dict, staff: bool) -> str:
    prefix = (c.get("doc_id") or "").split("/", 1)[0]
    label, colour = DOC_BADGES.get(prefix, ("Source", "#94a3b8"))
    cid = c.get("chunk_id") or ""
    num = cid.rsplit("#", 1)[-1]
    part = (f"row {int(num) + 1} · " if prefix == "faq" else f"chunk {int(num) + 1} · ") if num.isdigit() else ""
    file = c.get("source") or c.get("doc_id") or ""
    meta = f"📄 {html.escape(file)} · {part}version {c.get('version')} · effective {c.get('effective_date') or '-'}"
    if c.get("expiry_date"):
        meta += f" · expires {c['expiry_date']}"
    if staff:
        meta += f" · <code>{html.escape(cid)}</code>"
    dataset = ""
    if prefix in ("product", "reviews") and not (c.get("doc_id") or "").startswith("product/volt_care"):
        dataset = " · from the Amazon Reviews 2023 dataset (McAuley Lab)"
    snippet = chunk_text(c.get("chunk_id") or "")
    quote = f'<div class="v-quote">{html.escape(snippet[:700])}{"..." if len(snippet) > 700 else ""}</div>' if snippet else ""
    return (f'<div class="v-src"><span class="v-pill">{label}</span>'
            f'<b>[{c.get("n")}] {html.escape(c.get("title") or "")}</b><div class="v-meta">{meta}{dataset}</div>{quote}</div>')


def chunk_text(chunk_id: str) -> str:
    """The retrieved passage behind a citation (what the answer was grounded in)."""
    try:
        idx = get_platform().assistant().index
        lookup = st.session_state.get("_chunk_lookup")
        if lookup is None or lookup[0] != id(idx):
            lookup = (id(idx), {c.chunk_id: c.text for c in idx.chunks})
            st.session_state["_chunk_lookup"] = lookup
        text = lookup[1].get(chunk_id, "")
        return re.sub(r"\s+", " ", text).strip()
    except Exception:  # noqa: BLE001 - the passage is a convenience; the citation itself is always shown
        return ""


# ======================================================================================= session
def principal() -> Principal | None:
    p = st.session_state.get("principal")
    return Principal(*p) if p else None


def sign_in(pr: Principal) -> None:
    st.session_state.principal = (pr.id, pr.role)
    st.session_state.nav = None
    st.rerun()


def login_page(platform: SupportPlatform) -> None:
    hero("Volt Electronics Support",
         f"Ask about orders, returns, warranty, EMI and the {len(catalogue())} products in our catalogue - in English, हिंदी, "
         "Hinglish, Español or Français. Every answer is grounded in our knowledge base and cites its source; "
         "anything it can't verify, it says so instead of guessing.")
    cat = catalogue()
    stats([(len(cat), "products in catalogue"), (f"{sum(c['sample'] for c in cat):,}", "real customer reviews (dataset)"),
           ("5", "languages"), ("FAISS + MiniLM", "vector search"), (getattr(platform.llm, "model", "LLM") if platform.llm else "extractive", "answer model")])
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.subheader("Sign in")
        tab_in, tab_up = st.tabs(["Sign in", "Create account"])
        with tab_in:
            with st.form("login", border=False):
                email = st.text_input("Email", key="login_email")
                pw = st.text_input("Password", type="password", key="login_pw")
                ok = st.form_submit_button("Sign in", type="primary", width="stretch")
            if ok:
                try:
                    res = platform.accounts.login(email, pw, "streamlit")
                    sign_in(Principal(res.account["user_id"], res.account["role"]))
                except AuthError as exc:
                    st.error(str(exc))
        with tab_up:
            with st.form("register", border=False):
                name = st.text_input("Full name")
                r_email = st.text_input("Email address")
                r_pw = st.text_input("Password (10+ characters, a letter and a number)", type="password")
                r_pw2 = st.text_input("Confirm password", type="password")
                region = st.radio("Where do you shop from?", ["India", "Outside India"], horizontal=True)
                lang = st.selectbox("Reply language", ["auto", "en", "hi", "hi-Latn", "es", "fr"],
                                    format_func=lambda x: "Automatic" if x == "auto" else LANG_NAMES[x])
                terms = st.checkbox("I agree to the terms of use and the privacy notice.")
                created = st.form_submit_button("Create account", width="stretch")
            if created:
                try:
                    acc = platform.accounts.register({"name": name, "email": r_email, "password": r_pw,
                                                      "confirm_password": r_pw2, "accept_terms": terms,
                                                      "region": "india" if region == "India" else "global",
                                                      "language_pref": lang}, "streamlit")
                    sign_in(Principal(acc["user_id"], acc["role"]))
                except ValidationError as exc:
                    for field, msg in exc.errors.items():
                        st.error(f"{field.replace('_', ' ').capitalize()}: {msg}")
    with right:
        st.subheader("Sample accounts")
        if PUBLIC_MODE:
            st.caption("Sign in with the sample account you were given, or create your own customer account.")
        else:
            st.caption(f"One account per role - password **{DEMO_PASSWORD or 'not set'}**. Each role sees different "
                       "pages; permissions are also checked by the platform.")
            st.markdown('<div class="v-accounts">' + "".join(
                f'<div class="v-acc"><span class="i">{icon}</span><span class="r">{html.escape(role)}</span>'
                f'<code>{html.escape(email)}</code></div>' for icon, role, email in SAMPLE_ACCOUNTS) + "</div>",
                unsafe_allow_html=True)


# ======================================================================================= customer
# ---------------------------------------------------------------- recent chats (saved per user, like ChatGPT/Claude)
def _chat_file(platform: SupportPlatform, uid: str) -> Path:
    return Path(platform.data_dir) / "chats" / (re.sub(r"[^A-Za-z0-9_.-]", "_", uid) + ".json")


def load_chats(platform: SupportPlatform, uid: str) -> list[dict]:
    f = _chat_file(platform, uid)
    try:
        data = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
    except (OSError, ValueError):
        data = []
    return sorted(data, key=lambda c: c.get("updated", ""), reverse=True)


def save_chat(platform: SupportPlatform, uid: str, conv: dict) -> None:
    chats = [c for c in load_chats(platform, uid) if c["id"] != conv["id"]]
    if conv.get("turns"):
        chats.insert(0, conv)
    f = _chat_file(platform, uid)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(chats[:50], ensure_ascii=False), encoding="utf-8")


def delete_chat(platform: SupportPlatform, uid: str, chat_id: str) -> None:
    f = _chat_file(platform, uid)
    chats = [c for c in load_chats(platform, uid) if c["id"] != chat_id]
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(chats, ensure_ascii=False), encoding="utf-8")


def current_chat(platform: SupportPlatform, uid: str) -> dict:
    conv = st.session_state.get("conv")
    if not conv or conv.get("uid") != uid:
        conv = {"id": uuid.uuid4().hex[:12], "uid": uid, "title": "New chat", "updated": "", "turns": []}
        st.session_state.conv = conv
    return conv


def new_chat(platform: SupportPlatform, pr: Principal) -> None:
    st.session_state.conv = {"id": uuid.uuid4().hex[:12], "uid": pr.id, "title": "New chat", "updated": "", "turns": []}
    # end the server-side session too, so the next question starts without the previous conversation's context
    row = platform.db.one("SELECT session_id FROM sessions WHERE customer_id=? AND status='active' "
                          "ORDER BY last_activity DESC LIMIT 1", (pr.id,))
    if row:
        platform.sessions.end_session(row["session_id"], "new_chat")
    st.session_state.nav = PAGES["customer"][0][0] if pr.role == "customer" else st.session_state.get("nav")


def open_chat(conv: dict) -> None:
    st.session_state.conv = conv
    st.session_state.nav = "💬 Assistant"


def _live_footer(turn: dict, n: int) -> None:
    """The latest answer ends with its own action bar (and the open issue, if any), so it is clear where the
    response stops and the next message starts."""
    iss = turn.get("issue")
    if iss and iss.get("status") == "open":
        checked = ", ".join(iss.get("causes_checked") or []) or "nothing yet"
        st.markdown(f'<div class="v-issue"><span class="k">Current issue</span> {html.escape(iss.get("product") or "your device")}'
                    f' - {html.escape(iss.get("symptom") or "")}<span class="k2">checked: {html.escape(checked)}</span></div>',
                    unsafe_allow_html=True)
    action_row(turn, n)


@st.cache_resource(show_spinner=False)
def _question_log() -> dict:
    return {}


def _within_limit(uid: str) -> bool:
    """Public link only: at most RATE_LIMIT questions per account in any 10 minutes (shared Groq free tier)."""
    if RATE_LIMIT <= 0:
        return True
    import threading
    now = time.time()
    book = _question_log()
    lock = book.setdefault("_lock", threading.Lock())
    with lock:
        recent = [t_ for t_ in book.get(uid, []) if now - t_ < 600]
        if len(recent) >= RATE_LIMIT:
            book[uid] = recent
            return False
        book[uid] = recent + [now]
    return True


def assistant_page(platform: SupportPlatform, pr: Principal) -> None:
    acc = platform.accounts.get(pr.id) or {}
    first = (acc.get("name") or "").split(" ")[0]
    conv = current_chat(platform, pr.id)
    log = conv["turns"]
    queued = st.session_state.pop("queued_prompt", None)
    queued_fb = st.session_state.pop("queued_feedback", None)

    col = st.container(key="chatcol")
    with col:
        if not log and not queued:
            st.markdown(f'<div class="v-empty"><div class="mark">⚡</div><h2>How can I help{", " + html.escape(first) if first else ""}?</h2>'
                        f'<div class="s">Orders, returns, refunds, EMI, warranty, Volt Care+, device errors and {len(catalogue())} '
                        'products - answered from our knowledge base, with sources. '
                        'English, हिंदी, Hinglish, Español or Français.</div></div>', unsafe_allow_html=True)
            with st.container(key="suggest"):
                cols = st.columns(2)
                for i, sug in enumerate(SUGGESTIONS):
                    if cols[i % 2].button(sug, key=f"sugg_{i}", width="stretch", icon=SUGGESTION_ICONS[i % 4]):
                        st.session_state.queued_prompt = sug
                        st.rerun()

        for i, turn in enumerate(log):
            live = i == len(log) - 1 and turn["role"] == "assistant" and queued is None and queued_fb is None
            render_turn(turn, staff=False, footer=(lambda tr=turn: _live_footer(tr, len(log))) if live else None)

    # one input like a chat app: type, attach an invoice / screenshot / PDF (📎) or record a question (🎙️)
    raw = st.chat_input("Message Volt Support - English, हिंदी, Hinglish, Español, Français", key=f"msg_{conv['id']}",
                        accept_file=True, file_type=["png", "jpg", "jpeg", "webp", "pdf"],
                        accept_audio=True)
    msg, up, rec = None, None, None
    if isinstance(raw, str):
        msg = raw
    elif raw is not None:
        msg = (raw.text or "").strip() or None
        files = list(getattr(raw, "files", None) or [])
        up = files[0] if files else None
        rec = getattr(raw, "audio", None)
    text, upload, spoken = None, None, None
    if queued_fb is not None:
        lang = (log[-1].get("language") if log else None) or "en"
        log.append({"role": "user", "text": ("👍 " if queued_fb else "👎 ") + t(lang, "fb_yes" if queued_fb else "fb_no")})
        if log[-2:-1]:
            log[-2]["feedback_given"] = True
        with col, st.spinner("Noting that..."):
            res = platform.feedback(pr, bool(queued_fb))
        _append_reply(platform, pr, conv, log, res)
        return
    resume = None
    if log and log[-1]["role"] == "user" and log[-1].get("pending") is not None and queued is None:
        # the last question never got its answer (the page reran or the connection dropped mid-answer, which left
        # the chat stuck on the question): answer it now instead of making the customer type it again
        resume = log[-1]
    if resume is not None and raw is None:
        resume["attempts"] = resume.get("attempts", 0) + 1
        if resume["attempts"] > 2 or not resume["pending"]:
            resume.pop("pending", None)
            log.append({"role": "assistant", "text": "Sorry, that message didn't go through. Please send it again.",
                        "error": True})
            save_chat(platform, pr.id, conv)
            st.rerun()
        text = resume["pending"]
        if not _within_limit(pr.id):
            st.warning(f"This shared demo allows {RATE_LIMIT} questions per 10 minutes per account. Please try "
                       "again in a few minutes.")
            return
        with col, st.spinner("Searching the knowledge base and writing a grounded answer..."):
            res = platform.chat(pr, text)
        _append_reply(platform, pr, conv, log, res)
        return
    if resume is not None:
        resume.pop("pending", None)          # a new message was sent: the old one is left as it was
    if queued:
        text = queued
    elif rec is not None and rec.getvalue():
        try:
            with col, st.spinner("Transcribing your voice message..."):
                out = voice.transcribe(rec.getvalue(), getattr(rec, "name", None) or "question.wav")
        except voice.VoiceUnavailable as exc:
            st.warning(f"Voice input isn't available: {exc}")
            return
        if not out["text"]:
            st.warning("I couldn't hear a question in that recording - please try again or type it.")
            return
        text, spoken = out["text"], out
    elif up is not None:
        text, upload = msg or "", {"filename": up.name, "data": up.getvalue()}
    elif msg:
        text = msg
    if text is None:
        return
    if not text.strip() and upload is None:
        st.warning("Type a question first.")
        return
    shown = ("🎙️ " + text) if spoken else text
    if upload is not None:
        shown = (shown + "\n\n" if shown else "") + f"📎 {upload['filename']}"
    if not _within_limit(pr.id):
        st.warning(f"This shared demo allows {RATE_LIMIT} questions per 10 minutes per account, so everyone gets a "
                   "turn. Please try again in a few minutes.")
        return
    # saved as "pending" first, so a rerun or dropped connection while the answer is written resumes it
    log.append({"role": "user", "text": shown, "pending": text if upload is None else ""})
    save_chat(platform, pr.id, conv)
    with col, st.spinner("Searching the knowledge base and writing a grounded answer..."):
        res = platform.chat(pr, text, upload=upload)
    _append_reply(platform, pr, conv, log, res)


def _append_reply(platform: SupportPlatform, pr: Principal, conv: dict, log: list, res: dict) -> None:
    for x in reversed(log):              # the question has its answer now
        if x["role"] == "user":
            x.pop("pending", None)
            x.pop("attempts", None)
            break
    view = public_view(res)
    reply = view["reply"]
    lang = view.get("language") or "en"
    body, sources = split_reply(reply, t(lang, "sources_heading"), res.get("answers", []))
    log.append({"role": "assistant", "text": body, "sources": sources, "language": lang,
                "notifications": view.get("notifications") or [], "ticket": view.get("ticket"),
                "error": bool(res.get("error_reference")),
                "statuses": [a.get("status") for a in res.get("answers", [])],
                "generators": sorted({a.get("generator") for a in res.get("answers", []) if a.get("status") == "answered"}),
                "evidence": view.get("evidence") or [], "issue": view.get("issue"),
                "quick_replies": view.get("quick_replies") or [], "awaiting": view.get("awaiting")})
    if conv["title"] == "New chat":
        first_q = next((x["text"] for x in log if x["role"] == "user"), "New chat")
        conv["title"] = (first_q[:42] + "…") if len(first_q) > 42 else first_q
    conv["updated"] = platform.clock.now().isoformat()
    save_chat(platform, pr.id, conv)
    st.rerun()


TTS_LANG = {"en": "en-US", "hi": "hi-IN", "hi-Latn": "en-IN", "es": "es-ES", "fr": "fr-FR"}


def speak_button(turn: dict, n: int) -> None:
    """Read the answer aloud in the browser (Web Speech API) - no audio leaves the customer's computer."""
    if st.button("", key=f"tts_{n}", icon=":material/volume_up:", type="tertiary", help="Read aloud"):
        plain = re.sub(r"\[\d+\]|\*\*|[#>`]", "", turn["text"])
        import streamlit.components.v1 as components
        components.html(f"""<script>const u=new SpeechSynthesisUtterance({json.dumps(plain[:3000])});
u.lang={json.dumps(TTS_LANG.get(turn.get("language") or "en", "en-US"))};
window.parent.speechSynthesis.cancel();window.parent.speechSynthesis.speak(u);</script>""", height=0)


def _queue(prompt: str | None = None, feedback: bool | None = None) -> None:
    if prompt is not None:
        st.session_state.queued_prompt = prompt
    if feedback is not None:
        st.session_state.queued_feedback = feedback


def action_row(turn: dict, n: int) -> None:
    """Under the latest answer: tap-to-answer options for a diagnosis question, "did this fix it?" buttons, or
    the feedback thumbs; plus read-aloud - laid out as one tidy row of small buttons."""
    qr = turn.get("quick_replies") or []
    answered = "answered" in (turn.get("statuses") or [])
    with st.container(key=f"actions_{n}"):
        if qr:
            with st.container(horizontal=True, gap="small", key=f"qrrow_{n}"):
                for i, o in enumerate(qr):
                    st.button(o, key=f"qr_{n}_{i}", on_click=_queue, args=(o,))
        with st.container(horizontal=True, gap="small", vertical_alignment="center", key=f"fbrow_{n}"):
            if not qr and turn.get("awaiting") == "diagnose_check":
                st.button("Yes, that fixed it", key=f"fbok_{n}", icon="✅", on_click=_queue, args=(None, True))
                st.button("No, still not working", key=f"fbno_{n}", icon="❌", on_click=_queue, args=(None, False))
            elif not qr and turn.get("awaiting") == "confirm":
                st.button("Yes", key=f"cy_{n}", on_click=_queue, args=("yes",))
                st.button("No", key=f"cn_{n}", on_click=_queue, args=("no",))
            elif not qr and answered and not turn.get("feedback_given"):
                st.markdown('<span class="v-ask">Did this solve your problem?</span>', unsafe_allow_html=True,
                            width="content")
                st.button("👍", key=f"up_fb_{n}", help="Yes, solved", type="tertiary", on_click=_queue, args=(None, True))
                st.button("👎", key=f"down_fb_{n}", help="No, not solved", type="tertiary", on_click=_queue,
                          args=(None, False))
            if answered:
                speak_button(turn, n)


def split_reply(reply: str, heading: str, answers: list[dict]) -> tuple[str, list[dict]]:
    """Remove every "Sources:" block from the reply text (one per answer: "both" gives two answers) and number the
    citations of all answers in one sequence, so the second answer's [1] becomes [2] and matches its source card."""
    block = re.compile(r"\n*" + re.escape(heading) + r"\n(?:\[\d+\][^\n]*(?:\n|$))+")
    parts = block.split(reply)
    cited = [a.get("citations") or [] for a in answers if a.get("citations")]
    out, sources, offset = [], [], 0
    for i, part in enumerate(parts):
        cits = cited[i] if i < len(cited) and i < len(parts) - 1 else []
        if offset and cits:
            part = re.sub(r"\[(\d+)\]", lambda m: f"[{int(m.group(1)) + offset}]", part)
        part = part.strip()
        first, _, rest = part.partition("\n")
        if rest and first.endswith(":") and len(first) < 90:      # "For the Samsung T7 Shield SSD:" -> a heading
            part = f"**{first}**\n\n{rest.strip()}"
        out.append(part)
        for c in cits:
            sources.append({**c, "n": int(c.get("n", 1)) + offset})
        offset += len(cits)
    # any citations not matched to a Sources block (e.g. a single answer) are still listed
    if not sources:
        sources = [c for a in answers for c in a.get("citations", [])]
    return "\n\n".join(x for x in out if x), sources


SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
KEY_FIGURE = re.compile(r"(?<![\w*])((?:Rs\.?|₹|\$|€)\s?\d[\d,]*(?:\.\d+)?|\d+(?:\.\d+)?(?:%|\s?(?:business days|days?|hours?|"
                        r"minutes?|months?|years?|out of 5|Hz|GB|TB|W)\b))")


REVIEW_HEAD = re.compile(r"Customer review \((\d) out of 5 stars?(, verified purchase)?\)(?: of [^:]{2,90})?:\s*")


def _review_block(head: re.Match, body: str) -> str:
    """One customer review as a quote card: star row, verified tag, then the customer's own words."""
    n = int(head.group(1))
    tag = " · verified purchase" if head.group(2) else ""
    words = body.strip()
    cite = ""
    m = re.search(r"((?:\s*\[\d+\])+)\s*$", words)
    if m:
        words, cite = words[:m.start()].rstrip(), m.group(1).strip()
    words = re.sub(r"\s*\[\d+\]\s*", " ", words).strip()
    return f"> **{'★' * n}**{'☆' * (5 - n)} &nbsp;{n}/5{tag}\n>\n> “{words}” {cite}".rstrip()


def _group_reviews(text: str) -> str:
    """Extractive review answers arrive as one bullet per sentence ("- Customer review (1 out of 5 stars...): ...",
    "- next sentence"): put each review's sentences back together as one quote; the summary stays as text."""
    lines = text.split("\n")
    out, review, rhead = [], None, None

    def flush():
        nonlocal review, rhead
        if rhead is not None:
            out.append("")
            out.append(_review_block(rhead, " ".join(review)))
            out.append("")
        review, rhead = None, None

    for ln in lines:
        body = ln[2:] if ln.startswith(("- ", "* ")) else ln
        m = REVIEW_HEAD.search(body)
        if m:
            flush()
            before = body[:m.start()].strip()
            if before:
                out.append(("- " if body is not ln else "") + before)
            rhead, review = m, [body[m.end():]]
        elif rhead is not None and ln.startswith(("- ", "* ")):
            review.append(body)
        else:
            flush()
            out.append(ln)
    flush()
    bullets = [x for x in out if x.startswith("- ")]
    if len(bullets) == 1:                     # a one-item list reads better as a sentence
        out = [x[2:] if x.startswith("- ") else x for x in out]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def pretty(text: str) -> str:
    """Answer text for display: reviews as quote cards, citations as small superscripts, key figures in bold
    (unless the model already used bold), a blank line before lists. Display only - the stored answer and the
    grounding check are unchanged."""
    text = "\n".join(x for x in (text or "").split("\n") if x.strip() not in ("-", "*", "•"))   # no empty bullets
    model_bold = "**" in text
    if "Customer review (" in text:
        text = _group_reviews(text)
    if not model_bold:                        # bold key figures in the answer itself, not inside customers' quotes
        text = "\n".join(x if x.startswith(">") else KEY_FIGURE.sub(lambda m: f"**{m.group(1)}**", x)
                          for x in text.split("\n"))
    # one citation per run of sentences from the same source (not after every sentence)
    text = re.sub(r"\s*\[(\d+)\](?=([^\[\n]*?)\s*\[\1\])", "", text)
    text = re.sub(r"[ \t]*\[(\d+)\]", lambda m: " " + m.group(1).translate(SUP), text)
    text = re.sub(r"([^\n])\n- ", r"\1\n\n- ", text, count=1)
    return text


def render_turn(turn: dict, staff: bool, footer=None) -> None:
    with st.chat_message(turn["role"], avatar=None if turn["role"] == "user" else "⚡"):
        for n in turn.get("notifications") or []:
            st.info(n, icon="🔔")
        st.markdown(md_safe(pretty(turn["text"]) if turn["role"] == "assistant" else turn["text"]))
        if turn["role"] != "assistant":
            return
        tk = turn.get("ticket")
        if tk:
            st.markdown(f'<div class="v-ticket"><div class="tk-ico">🎫</div><div><div class="tk-id">Ticket '
                        f'{html.escape(tk.get("ticket_id") or "")}</div><div class="tk-meta">'
                        f'<span class="v-chip">{html.escape(str(tk.get("status")))}</span>'
                        f'<span class="v-chip">priority {html.escape(str(tk.get("priority")))}</span>'
                        f'<span class="v-chip">team {html.escape(str(tk.get("team")))}</span></div></div></div>',
                        unsafe_allow_html=True)
        chips = []

        def chip(text: str, cls: str = "", tip: str = "") -> None:
            title = f' title="{html.escape(tip)}"' if tip else ""
            chips.append(f'<span class="v-chip {cls}"{title}>{html.escape(text)}</span>')

        if turn.get("language"):
            chip(LANG_NAMES.get(turn["language"], turn["language"]), "lang")
        statuses = [s for s in turn.get("statuses") or [] if s]
        if any(s in ("no_evidence", "not_in_catalog", "unknown_code") for s in statuses):
            chip("Declined to guess - not in the knowledge base", "warn")
        elif turn.get("sources"):
            chip(f"{len(turn['sources'])} source{'s' if len(turn['sources']) > 1 else ''}", "src")
        ev = [e for e in turn.get("evidence") or [] if e.get("level") != "none"]
        if ev:
            order = {"strong": 3, "moderate": 2, "limited": 1}
            weakest = min(ev, key=lambda e: order.get(e["level"], 0))
            chip(weakest["label"], f"ev ev-{weakest['level']}",
                 f"retrieval score {weakest.get('score', 0):.2f} · grounding {weakest.get('grounding', 0):.0%}")
            docs = {d for e in ev for d in e.get("documents", [])}
            if len(docs) > 1:
                chip(f"Combined from {len(docs)} documents", "src")
        for g in turn.get("generators") or []:
            if g == "extractive":
                chip("Quoted from the source", "gen", "No LLM configured - sentences are taken from the documents")
            elif g.startswith("extractive"):
                chip("Quoted from the source - answer model unavailable", "gen warn",
                     "Offline, timeout or rate limit; the answer is still checked against the documents")
            else:
                chip("Written by " + g, "gen", "LLM answer, every sentence checked against the retrieved documents")
        if turn.get("error"):
            st.error("Something went wrong on our side - your message was logged. Please try again.", icon="⚠️")
        if chips:
            st.caption('<div class="v-chips">' + "".join(chips) + "</div>", unsafe_allow_html=True)
        if turn.get("sources"):
            with st.expander("Sources", expanded=False):
                st.markdown("".join(source_card(c, staff) for c in turn["sources"]), unsafe_allow_html=True)
        if footer is not None:
            footer()
        else:
            st.markdown('<div class="v-done"></div>', unsafe_allow_html=True)


def my_tickets_page(platform: SupportPlatform, pr: Principal) -> None:
    hero("My tickets", "Follow your requests, reply to our team, attach evidence or raise a new ticket.")
    mine = platform.tickets.for_customer(pr.id)
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        with st.expander("➕ Raise a new ticket", expanded=not mine):
            with st.form("raise_ticket", clear_on_submit=True):
                subject = st.text_input("Subject", placeholder="e.g. Charged twice for my headphones")
                category = st.selectbox("What is it about?", ["billing", "orders", "technical", "safety", "security", "general"],
                                        format_func=lambda c: {"billing": "Payment, refund or invoice",
                                                               "orders": "Order, delivery or account",
                                                               "technical": "Device problem or warranty",
                                                               "safety": "Product safety (heat, smoke, swollen battery)",
                                                               "security": "Account security", "general": "Something else"}[c])
                order = st.text_input("Order ID (if any)", placeholder="VLT-2026-10452")
                desc = st.text_area("Describe the problem", height=120)
                go = st.form_submit_button("Raise ticket", type="primary")
            if go:
                try:
                    out = platform.raise_ticket(pr, {"subject": subject, "category": category, "order_id": order,
                                                     "description": desc})
                    st.success(f"Ticket {out['ticket']['ticket_id']} {out['status']} "
                               f"(priority {out['ticket']['priority']}).")
                except ValidationError as exc:
                    for f, m in exc.errors.items():
                        st.error(m)
        if not mine:
            st.info("You have no tickets yet.")
            return
        st.markdown("**Your tickets**")
        options = {f"{x['ticket_id']} · {x['status']} · {x['priority']}": x["ticket_id"] for x in mine}
        pick = st.radio("Ticket", list(options), label_visibility="collapsed")
    if not mine:
        return
    with right:
        d = platform.ticket_detail_for_customer(pr, options[pick])
        st.markdown(f"### {html.escape(d.get('subject') or d['ticket_id'])}")
        st.caption(f"{d['ticket_id']} · {d['status']} · priority {d['priority']} · team: {d.get('team_label')}")
        if d.get("description"):
            st.markdown(f"> {md_safe(d['description'])}")
        for ev in d.get("timeline", []):
            who = {"agent_reply": "🎧 Support", "customer_message": "🧑 You", "attachment": "📎 File"}.get(ev.get("kind"), "•")
            st.markdown(f"**{who}** · {str(ev.get('ts', ''))[:16].replace('T', ' ')} - {md_safe(ev.get('text') or ev.get('kind', ''))}")
        if d.get("can_reply"):
            with st.form(f"reply_{d['ticket_id']}", clear_on_submit=True):
                m = st.text_area("Reply to support", height=80)
                if st.form_submit_button("Send reply") and m.strip():
                    platform.ticket_message_from_customer(pr, d["ticket_id"], m)
                    st.rerun()
        cols = st.columns(max(1, len(d.get("actions", []))))
        for i, a in enumerate(d.get("actions", [])):
            if cols[i].button({"resolve": "✅ Mark solved", "reopen": "↩️ Reopen", "close": "🗂️ Close"}[a],
                              key=f"act_{a}_{d['ticket_id']}"):
                platform.ticket_action_from_customer(pr, d["ticket_id"], a)
                st.rerun()


def _ask_about(name: str) -> None:
    # runs before the next script run, so the navigation widget can still be switched
    st.session_state.queued_prompt = f"Tell me about the {name}"
    st.session_state.nav = "💬 Assistant"


def _stars(r: float) -> str:
    full = int(r)
    half = 1 if r - full >= 0.5 else 0
    return "★" * full + ("⯪" if half else "") + "☆" * (5 - full - half)


def catalogue_page(platform: SupportPlatform, pr: Principal) -> None:
    cat = catalogue()
    hero("Product catalogue", f"{len(cat)} consumer-electronics products with specs, star breakdowns and what customers "
         "praise or complain about - all from the Amazon Reviews 2023 dataset (McAuley Lab, UCSD). "
         "Every catalogue answer the assistant gives cites these documents.")
    groups = sorted({c["group"] for c in cat if c["group"]})
    c1, c2, c3 = st.columns([2, 1.3, 1])
    q = c1.text_input("Search", placeholder="speaker, monitor, SSD, Samsung...", label_visibility="collapsed")
    grp = c2.selectbox("Category", ["All categories"] + groups, label_visibility="collapsed")
    sort = c3.selectbox("Sort", ["Name", "Top rated", "Most reviewed", "Price: low to high"], label_visibility="collapsed")
    rows = [c for c in cat if (not q or q.lower() in (c["name"] + c["title"] + c["category"] + c["brand"]).lower())
            and (grp == "All categories" or c["group"] == grp)]
    key = {"Top rated": lambda c: -c["rating"], "Most reviewed": lambda c: -c["ratings"],
           "Price: low to high": lambda c: c["price"] if c["price"] is not None else 1e9}.get(sort, lambda c: c["name"])
    rows.sort(key=key)
    stats([(len(rows), "products shown"), (f"{sum(c['ratings'] for c in rows):,}", "Amazon ratings"),
           (f"{(sum(c['rating'] for c in rows) / len(rows)) if rows else 0:.2f}", "average stars"),
           (f"{sum(c['sample'] for c in rows):,}", "reviews in our sample")])
    if not rows:
        st.info("No product matches that search. Try a brand (Samsung, JBL) or a type (monitor, router).")
        return
    cols = st.columns(3)
    for i, c in enumerate(rows):
        with cols[i % 3]:
            price = f'${c["price"]:.2f}' if c["price"] else "price on request"
            bars = "".join(f'<div class="v-bar">{k}★<div class="t"><div class="f" style="width:{c["stars"][k]:.0f}%"></div></div>'
                           f'{c["stars"][k]:.0f}%</div>' for k in (5, 4, 3, 2, 1)) if c["sample"] else ""
            tags = "".join(f'<span class="v-tag">+ {html.escape(a)}</span>' for a in c["praised"][:2]) + \
                "".join(f'<span class="v-tag neg">− {html.escape(a)}</span>' for a in c["complaints"][:2])
            st.markdown(f'<div class="v-card"><div style="display:flex;justify-content:space-between;align-items:center">'
                        f'<span style="font-size:1.5rem">{icon_for(c["category"] + " " + c["name"])}</span>'
                        f'<span class="p">{price}</span></div>'
                        f'<h4>{html.escape(c["name"])}</h4><div class="m">{html.escape(c["category"])} · SKU {c["sku"]}</div>'
                        f'<div style="margin:.3rem 0"><span class="v-stars">{_stars(c["rating"])}</span> '
                        f'<span class="m">{c["rating"]:.1f} · {c["ratings"]:,} ratings</span></div>{bars}'
                        f'<div style="margin-top:4px">{tags}</div></div>', unsafe_allow_html=True)
            st.button("Ask about it", key=f"ask_{c['key']}", width="stretch", on_click=_ask_about, args=(c["name"],))


def settings_page(platform: SupportPlatform, pr: Principal) -> None:
    hero("Account settings", "Your reply language and region decide which policies apply (e.g. EMI is India-only).")
    acc = platform.accounts.get(pr.id) or {}
    with st.form("settings"):
        langs = ["auto", "en", "hi", "hi-Latn", "es", "fr"]
        cur = acc.get("language_pref") or "auto"
        lang = st.selectbox("Reply language", langs, index=langs.index(cur) if cur in langs else 0,
                            format_func=lambda x: "Automatic (the language I write in)" if x == "auto" else LANG_NAMES[x])
        region = st.radio("Region", ["india", "global"], index=0 if acc.get("region") == "india" else 1,
                          format_func=lambda r: "India" if r == "india" else "Outside India", horizontal=True)
        if st.form_submit_button("Save", type="primary"):
            try:
                platform.accounts.update_self(pr.id, {"language_pref": lang, "region": region})
                st.success("Saved.")
            except ValidationError as exc:
                st.error("; ".join(exc.errors.values()))


# ======================================================================================= staff
def queue_page(platform: SupportPlatform, pr: Principal) -> None:
    hero("Ticket queue", "Priority, SLA tracking (support is open 24/7), masked handoff summaries. Contact details "
         "stay masked; risk flags decide the team.", badge="Support agent")
    rows = platform.tickets.list()
    by_status = {}
    for r in rows:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    stats([(len(rows), "tickets"), (by_status.get("open", 0) + by_status.get("assigned", 0), "open / assigned"),
           (sum(1 for r in rows if r["sla_breached"]), "SLA breached"), (sum(1 for r in rows if r["priority"] == "P1"), "P1")])
    if not rows:
        st.info("No tickets yet. Sign in as a customer and report a problem (for example: \"I was charged twice for "
                "order VLT-2026-10452\") to see one arrive here.")
        return
    me_agent = (platform.users.get(pr.id) or {}).get("agent_id")
    flt = st.segmented_control("Show", ["All", "Mine", "Open", "Resolved"], default="All") or "All"
    if flt == "Mine":
        rows = [r for r in rows if r["assigned_to"] == me_agent]
    elif flt == "Open":
        rows = [r for r in rows if r["status"] in ("open", "assigned", "escalated", "pending_customer")]
    elif flt == "Resolved":
        rows = [r for r in rows if r["status"] in ("resolved", "closed")]
    now = platform.clock.now()
    import pandas as pd
    table = []
    for r in rows:
        hours = float(r.get("sla_hours") or 0) or 1.0
        from datetime import datetime
        start = datetime.fromisoformat(((r["data"].get("routing") or {}).get("scheduled_for")) or r["created_at"])
        used = min(1.5, platform.calendar.business_hours_between(start, now) / hours)
        table.append({"Ticket": r["ticket_id"], "Priority": r["priority"], "Status": r["status"], "Team": r["category"],
                      "Assigned": r["assigned_to"] or "-", "SLA used": used,
                      "Customer": (r["data"].get("customer") or {}).get("name") or "",
                      "Issue": customer_safe((r["data"].get("issue") or {}).get("description", ""))[:90]})
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch",
                 column_config={"SLA used": st.column_config.ProgressColumn("SLA used", min_value=0, max_value=1.0,
                                                                            format="percent")})
    if not rows:
        return
    pick = st.selectbox("Open ticket", [r["ticket_id"] for r in rows])
    tk = platform.tickets.get(pick)
    from support_platform.security.masking import mask_text
    c1, c2 = st.columns([1.3, 1], gap="large")
    with c1:
        st.markdown(f"#### {pick} · {tk['priority']} · {tk['status']}")
        st.markdown("**Handoff summary (masked)**")
        st.code(tk.get("summary") or "-", language=None, wrap_lines=True)
        risks = (tk["data"].get("issue") or {}).get("risks", [])
        if risks:
            st.markdown(f'<div class="v-warn">⚠️ Risk flags: {", ".join(risks)}</div>', unsafe_allow_html=True)
        conv = platform.db.query("SELECT ts, role, text FROM messages WHERE session_id=? ORDER BY id DESC LIMIT 20",
                                 (tk["session_id"],))[::-1] if tk.get("session_id") else []
        if conv:
            with st.expander(f"Conversation ({len(conv)} messages, masked)"):
                for m in conv:
                    st.markdown(f"**{m['role']}** · {m['ts'][:16]} - {md_safe(mask_text(m['text'] or ''))[:500]}")
    with c2:
        if me_agent and tk["assigned_to"] != me_agent and st.button("🙋 Assign to me", width="stretch"):
            platform.tickets.assign(pick, me_agent, pr.id)
            st.rerun()
        with st.form(f"agent_reply_{pick}", clear_on_submit=True):
            m = st.text_area("Reply to the customer", height=110)
            if st.form_submit_button("Send reply", type="primary") and m.strip():
                platform.tickets.reply(pick, pr.id, m[:1000], platform.notify_customer)
                st.rerun()
        new = st.selectbox("Set status", ["open", "assigned", "pending_customer", "resolved", "closed", "escalated"],
                           index=["open", "assigned", "pending_customer", "resolved", "closed", "escalated"].index(tk["status"])
                           if tk["status"] in ("open", "assigned", "pending_customer", "resolved", "closed", "escalated") else 0)
        if st.button("Update status", width="stretch") and new != tk["status"]:
            platform.tickets.set_status(pick, new, actor=pr.id, notify=platform.notify_customer)
            st.rerun()
        esc = platform.db.query("SELECT ts, condition, reason, queue FROM escalations WHERE ticket_id=? ORDER BY id", (pick,))
        if esc:
            st.markdown("**Escalations**")
            for e in esc:
                st.caption(f"{e['ts'][:16]} · {e['condition']} · {e['queue']} - {e['reason']}")


def kb_page(platform: SupportPlatform, pr: Principal) -> None:
    hero("Knowledge base", "Versioned, quality-gated knowledge base: only new or changed files are processed, "
         "duplicates and injected text are quarantined, and a version goes live only if it passes the golden "
         "questions in config/eval_set.yaml.", badge="Knowledge-base editor")
    import pandas as pd
    docs = platform.kb.documents()
    idx = platform.assistant().index
    src = [d for d in docs if not d.get("translation_of")]
    stats([(f"v{platform.store.active_id()}", "active version"), (len(src), "source documents"),
           (len(docs) - len(src), "approved translations"), (len(idx.chunks), "chunks indexed"),
           (idx.mode, "retrieval mode")])
    t1, t2, t3, t4 = st.tabs(["Documents", "Versions & quality gate", "Add or replace a document", "Jobs & quarantine"])
    with t1:
        types = sorted({d.get("doc_type") or "" for d in docs})
        pick = st.multiselect("Type", types, default=[x for x in types if x != ""])
        show_tr = st.toggle("Show translations", value=False)
        rows = [{k: d.get(k) for k in ("doc_id", "title", "doc_type", "version", "product", "region", "access_level",
                                       "effective_date", "expiry_date", "language")}
                for d in docs if d.get("doc_type") in pick and (show_tr or not d.get("translation_of"))]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=420)
    with t2:
        vers = platform.store.list()
        st.dataframe(pd.DataFrame([{"version": v["version_id"], "status": v["status"], "created": v.get("created_at"),
                                    "accuracy": ((v.get("quality") or {}).get("candidate") or {}).get("accuracy"),
                                    "grounding": ((v.get("quality") or {}).get("candidate") or {}).get("grounding")}
                                   for v in vers]), hide_index=True, width="stretch")
        if pr.can("kb:update:run") and st.button("Run a knowledge-base update now"):
            platform.kb.request_update(pr)
            st.write(platform.kb.tick())
            st.rerun()
    with t3:
        if not pr.can("kb:submit"):
            st.info("Your role can view the knowledge base but not change it.")
        else:
            folder = st.selectbox("Folder", ["policies", "troubleshooting", "product", "reviews", "faq",
                                             "translations/hi", "translations/hi-Latn", "translations/es", "translations/fr"])
            f = st.file_uploader("Document (.md with front matter, .csv FAQ, .json, .pdf, .txt)",
                                 type=["md", "csv", "json", "pdf", "txt"])
            run = st.checkbox("Run the update now (activation still waits for the maintenance window)", value=True)
            if st.button("Submit document", type="primary", disabled=f is None):
                try:
                    out = platform.kb.submit_document(pr, folder, f.name, f.getvalue())
                    if run:
                        platform.kb.request_update(pr)
                        out["events"] = platform.kb.tick()
                    st.success("Submitted.")
                    st.json(out)
                except (ValueError, PermissionError, AuthError) as exc:
                    st.error(str(exc))
            st.caption("Example front matter: doc_id, title, doc_type (faq/policy/product/review/troubleshooting), "
                       "policy_key, version, product, region, access_level (public/internal/restricted), "
                       "effective_date, expiry_date.")
    with t4:
        st.dataframe(pd.DataFrame(platform.kb.jobs()), hide_index=True, width="stretch")
        q = platform.db.query("SELECT * FROM kb_quarantine ORDER BY id DESC LIMIT 100")
        st.markdown("**Quarantine**")
        st.dataframe(pd.DataFrame(q) if q else pd.DataFrame([{"info": "nothing quarantined"}]), hide_index=True,
                     width="stretch")


def inspector_page(platform: SupportPlatform, pr: Principal) -> None:
    hero("RAG inspector", "See every step of the pipeline for one question: language and pivot query, guardrail gates, "
         "dense (MiniLM + FAISS) and sparse (TF-IDF) scores per chunk, the relevance threshold, and the grounded, "
         "cited answer.", badge="Staff · retrieval-augmented generation")
    import numpy as np
    import pandas as pd
    from support_platform.language.choice import explicit_language, response_language
    from support_platform.language.detect import detect_language
    from support_platform.language.normalize import to_pivot
    from support_platform.rag.index import search_text
    from support_platform.rag.retriever import is_opinion_question, lexical_coverage
    from support_platform.security.injection import detect_injection
    assistant = platform.assistant()
    idx = assistant.index
    emb = idx.embedder
    dim = emb.dense.dim if hasattr(emb, "dense") and idx.mode == "hybrid" else "-"
    stats([(len(idx.chunks), "chunks"), (idx.faiss_index.ntotal if idx.faiss_index is not None else 0, "FAISS vectors"),
           (dim, "embedding dimensions"), (idx.mode, "mode"),
           (platform.cfg.get("rag.min_relevance") if idx.mode == "hybrid" else platform.cfg.get("rag.min_relevance_tfidf"),
            "relevance threshold")])
    q = st.text_input("Question", value=st.session_state.get("insp_q", "Is the Samsung T7 Shield compatible with Mac?"))
    c1, c2 = st.columns(2)
    region = c1.radio("Region", ["india", "global"], horizontal=True)
    role = c2.radio("Ask as", ["customer", pr.role] if pr.role != "customer" else ["customer"], horizontal=True)
    if not q.strip():
        return
    st.session_state.insp_q = q
    lr = detect_language(q, platform.cfg.get("languages.supported", ["en"]))
    lang = response_language(lr.language, lr.confidence, lr.script, supported=platform.cfg.get("languages.supported"),
                             min_conf=0.45, prev=None, directive=explicit_language(q))[0]
    pivot, info = to_pivot(q, platform.cfg)
    inj = detect_injection(q)
    retr = assistant.retriever
    st.markdown("#### 1 · Understand the question")
    st.write({"detected language": f"{lr.language} ({lr.confidence:.2f})", "reply language": lang,
              "English pivot query": pivot, "spelling fixes": info["spelling_fixes"],
              "products named": retr.detect_products(pivot), "opinion question (reviews allowed)": is_opinion_question(pivot),
              "prompt injection": inj.categories if inj.is_injection else "none",
              "catalogue gate (models/brands we don't stock)": retr.unknown_models(pivot) or "none"})
    st.markdown("#### 2 · Retrieve (hybrid vector search)")
    ch = idx.channel_scores(pivot)
    fused = idx.scores(pivot)
    # only chunks this staff member may read (restricted documents are admin-only, internal ones staff-only)
    readable = [i for i in np.argsort(-fused) if pr.can_read_level(idx.chunks[i].metadata.get("access_level", "public"))]
    order = readable[:12]
    rows = []
    for i in order:
        c = idx.chunks[i]
        lex = lexical_coverage(pivot, search_text(c))
        rows.append({"chunk": c.chunk_id, "type": c.metadata.get("doc_type"), "dense (FAISS)": float(ch.get("dense", fused)[i]),
                     "sparse (TF-IDF)": float(ch["sparse"][i]), "fused": float(fused[i]), "lexical": lex,
                     "relevance": 0.55 * float(fused[i]) + 0.45 * lex, "text": c.text[:140]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={k: st.column_config.NumberColumn(format="%.3f") for k in
                                ("dense (FAISS)", "sparse (TF-IDF)", "fused", "lexical", "relevance")})
    st.caption("relevance = 0.55 × fused vector score + 0.45 × lexical coverage. The retriever then applies "
               "access level, region, effective/expiry dates and conflict rules (latest applicable policy wins); "
               "customer reviews are down-weighted unless the question asks for opinions.")
    st.markdown("#### 3 · Generate a grounded answer")
    res = assistant.answer(q if lang == "en" else pivot, Principal("inspector", role), platform.clock.now().date(), region=region)
    colour = {"answered": "🟢", "clarify_product": "🟡"}.get(res.status, "🔴")
    st.markdown(f"**Status:** {colour} `{res.status}` · retrieval score {res.retrieval_score:.3f} · "
                f"confidence {res.confidence:.2f} · grounding {res.grounding:.0%}")
    st.markdown(md_safe(res.answer))
    if res.citations:
        st.markdown("".join(source_card(c.__dict__, staff=True) for c in res.citations), unsafe_allow_html=True)
    with st.expander("Full trace (JSON)"):
        st.json(res.trace)


def evaluation_page(platform: SupportPlatform, pr: Principal) -> None:
    hero("Evaluation", "Answer-vs-decline accuracy, retrieval hit rate, groundedness and every miss, on the "
         "evaluation set in tests/eval/eval_queries.json.", badge="Testing & error analysis")
    path = ROOT / "tests" / "eval" / "eval_report.json"
    if st.button("Run the evaluation now (about a minute)"):
        with st.spinner("Running every evaluation question through the pipeline..."):
            import run_eval
            rep = run_eval.run()
            path.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
            (ROOT / "docs").mkdir(exist_ok=True)
            (ROOT / "docs" / "EVALUATION_REPORT.md").write_text(run_eval.write_markdown(rep), encoding="utf-8")
    if not path.exists():
        st.info("No report yet. Run the evaluation.")
        return
    import pandas as pd
    rep = json.loads(path.read_text(encoding="utf-8"))
    stats([(f"{rep['decision_accuracy']:.0%}", "answer/decline accuracy"), (f"{rep['retrieval_hit_rate']:.0%}", "retrieval hit rate"),
           (f"{rep['content_accuracy']:.0%}", "required facts present"), (f"{rep['mean_groundedness']:.0%}", "groundedness"),
           (f"{rep['mean_latency_ms']:.0f} ms", "mean latency")])
    c1, c2 = st.columns(2, gap="large")
    with c1:
        cm = rep["confusion"]
        st.markdown("**Confusion matrix**")
        st.dataframe(pd.DataFrame({"Assistant answered": [cm["answered_supported"], cm["answered_unsupported"]],
                                   "Assistant declined": [cm["declined_supported"], cm["declined_unsupported"]]},
                                  index=[f"Should answer ({rep['n_supported']})", f"Should decline ({rep['n_unsupported']})"]),
                     width="stretch")
        st.caption(f"Generated {rep['generated']} · index mode {rep['index_mode']} · threshold {rep['min_relevance']}")
    with c2:
        st.markdown("**Threshold sweep**")
        sw = pd.DataFrame(rep["threshold_sweep"]).set_index("threshold")
        st.line_chart(sw, height=220)
    st.markdown("**Misses (error analysis)**")
    if rep["failures"]:
        st.dataframe(pd.DataFrame([{"question": f["question"], "kind": f["kind"], "status": f["status"], "score": f["score"],
                                    "cited": ", ".join(f["cited"][:2]), "expected": str(f.get("expected_doc") or "decline")}
                                   for f in rep["failures"]]), hide_index=True, width="stretch")
    with st.expander("All questions"):
        st.dataframe(pd.DataFrame([{k: r[k] for k in ("kind", "question", "status", "score")} | {"first source": (r["cited"] or ["-"])[0]}
                                   for r in rep["rows"]]), hide_index=True, width="stretch")


def monitoring_page(platform: SupportPlatform, pr: Principal) -> None:
    hero("Monitoring", "Latency, failures, retrieval confidence and escalations over the last hour; alerts fire when "
         "a threshold in config/settings.yaml is crossed.", badge="Administrator")
    m = platform.monitoring(60)
    stats([(m["requests"], "requests (60 min)"), (f"{m['latency_ms']['p95']:.0f} ms", "p95 latency"),
           (f"{m['failure_rate']:.0%}", "failure rate"),
           (f"{(m['retrieval_confidence']['mean'] or 0):.2f}", "mean retrieval confidence"),
           (f"{m['escalation_rate']:.0%}", "escalation rate")])
    if m["alerts"]:
        st.warning("Alerts: " + ", ".join(m["alerts"]))
    import pandas as pd
    rows = platform.tickets.list()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Tickets by priority**")
        st.bar_chart(pd.Series([r["priority"] for r in rows]).value_counts().sort_index() if rows else pd.Series(dtype=int))
    with c2:
        st.markdown("**Tickets by team**")
        st.bar_chart(pd.Series([r["category"] for r in rows]).value_counts() if rows else pd.Series(dtype=int))
    st.markdown("**Recent escalations**")
    st.dataframe(pd.DataFrame(platform.escalations.list()[:50]), hide_index=True, width="stretch")
    st.markdown("**Unanswered questions** - what customers asked that the knowledge base couldn't support "
                "(the roadmap for new documents)")
    un = platform.db.query("SELECT ts, status, question, language, top_score, detail FROM unanswered ORDER BY id DESC LIMIT 200")
    if un:
        st.dataframe(pd.DataFrame(un), hide_index=True, width="stretch")
    else:
        st.caption("None yet.")
    st.markdown("**Customer feedback** - \"Did this fix it?\" and 👍/👎. Each 👎 is shown with the logged question, "
                "what was retrieved and what was answered, so the knowledge base or the retrieval rules can be fixed "
                "(`python scripts/review_feedback.py` writes the weekly review).")
    fb = platform.db.query("SELECT f.ts, f.solved, f.flow, f.cause, f.sources, q.question, q.retrieved, q.answer "
                           "FROM feedback f LEFT JOIN qa_log q ON q.id = (SELECT MAX(id) FROM qa_log WHERE "
                           "session_id = f.session_id AND ts <= f.ts) ORDER BY f.id DESC LIMIT 200")
    if fb:
        solved = sum(1 for r in fb if r["solved"])
        st.caption(f"{solved} of {len(fb)} marked solved ({solved / len(fb):.0%}).")
        st.dataframe(pd.DataFrame(fb), hide_index=True, width="stretch")
    else:
        st.caption("No feedback yet.")


def time_page(platform: SupportPlatform, pr: Principal) -> None:
    hero("Time & checks", "Move the demo clock forward to see SLA warnings (75%) and breaches, the 15-minute "
         "unresolved rule, session expiry, upload deletion and the KB maintenance window happen live.",
         badge="Administrator · demo clock")
    from support_platform.kb.manager import in_window
    clock = platform.clock
    now = clock.now()
    window = platform.cfg.get("knowledge_base.maintenance_window")
    stats([(now.strftime("%a %d %b %Y, %H:%M"), "platform time"),
           ("open" if platform.calendar.is_business_time(now) else "closed", "business hours"),
           ("open" if in_window(now, window) else "closed", "KB maintenance window")])
    if not getattr(clock, "adjustable", False):
        st.info("The demo clock is off (set SUPPORT__APP__SIMULATED_CLOCK=true).")
        return
    cols = st.columns(6)
    moves = [("+15 min", timedelta(minutes=15)), ("+1 hour", timedelta(hours=1)), ("+4 hours", timedelta(hours=4)),
             ("+1 day", timedelta(days=1))]
    for i, (label, delta) in enumerate(moves):
        if cols[i].button(label, width="stretch"):
            clock.advance(minutes=delta.total_seconds() / 60)
            st.session_state.checks = platform.periodic()
            platform.access.audit(pr.id, "admin:clock", True, label)
            st.rerun()
    if cols[4].button("Next business open", width="stretch"):
        clock.set(platform.calendar.next_business_start(now + timedelta(minutes=1)))
        st.session_state.checks = platform.periodic()
        st.rerun()
    if cols[5].button("Next maintenance window", width="stretch"):
        probe = now.replace(second=0, microsecond=0)
        for _ in range(8 * 24 * 4):
            probe += timedelta(minutes=15)
            if in_window(probe, window):
                clock.set(probe)
                break
        st.session_state.checks = platform.periodic()
        st.rerun()
    c1, c2 = st.columns([1, 3])
    if c1.button("Run checks now"):
        st.session_state.checks = platform.periodic()
    if hasattr(clock, "reset") and c2.button("Reset to real time"):
        clock.reset()
        st.session_state.checks = platform.periodic()
        st.rerun()
    if st.session_state.get("checks"):
        st.markdown("**What the last check did**")
        st.json(st.session_state.checks)


def model_page(platform: SupportPlatform, pr: Principal) -> None:
    hero("Answer model", "Answers are written by an open-weight model from the retrieved sources, then every sentence is "
         "checked against its cited source. Without a model (or if it fails) the assistant quotes the sources "
         "directly, so it never stops working.", badge="Administrator · generation")
    from support_platform.rag.llm import make_llm
    cur = platform.llm
    stats([(getattr(cur, "model", "none - extractive") if cur else "none - extractive", "current generator"),
           (getattr(cur, "name", "-") if cur else "-", "provider"),
           (platform.cfg.get("llm.temperature", 0.1), "temperature")])
    provider = st.radio("Provider", ["aicredits", "groq", "ollama", "extractive"], horizontal=True,
                        format_func=lambda x: {"aicredits": "AICredits (paid key, fastest)",
                                               "groq": "Groq (free API key, open-weight models)",
                                               "ollama": "Ollama (local, no key)", "extractive": "No model"}[x])
    key, model = None, None
    if provider == "aicredits":
        st.caption("Paid key from aicredits.in. It is saved only in this computer's .env file.")
        key = st.text_input("AICREDITS_API_KEY", type="password", value="")
        model = st.selectbox("Model", ["anthropic/claude-haiku-4.5", "anthropic/claude-haiku-5.5",
                                       "google/gemini-2.5-flash", "google/gemini-2.5-flash-lite"])
    elif provider == "groq":
        st.caption("Get a free key at console.groq.com/keys. It is saved only in this computer's .env file.")
        key = st.text_input("GROQ_API_KEY", type="password", value="")
        model = st.selectbox("Model", ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.6-27b"])
    elif provider == "ollama":
        model = st.text_input("Ollama model", value=platform.cfg.get("llm.ollama_model", "llama3.2"))
    if st.button("Save and test", type="primary"):
        env = ROOT / ".env"
        lines = env.read_text(encoding="utf-8").splitlines() if env.exists() else []
        def put(k, v):
            nonlocal lines
            lines = [ln for ln in lines if not ln.startswith(k + "=")] + [f"{k}={v}"]
            os.environ[k] = v
        if key:
            put("AICREDITS_API_KEY" if provider == "aicredits" else "GROQ_API_KEY", key.strip())
        put("SUPPORT__LLM__PROVIDER", provider)
        if provider == "aicredits" and model:
            put("AICREDITS_MODEL", model)
        if provider == "groq" and model:
            put("SUPPORT__LLM__GROQ_MODEL", model)
        if provider == "ollama" and model:
            put("SUPPORT__LLM__OLLAMA_MODEL", model)
        env.write_text("\n".join(lines) + "\n", encoding="utf-8")
        platform.cfg.update("llm.provider", provider)
        if provider == "groq" and model:
            platform.cfg.update("llm.groq_model", model)
        if provider == "ollama" and model:
            platform.cfg.update("llm.ollama_model", model)
        llm = make_llm(platform.cfg)
        platform.set_llm(llm)
        platform.access.audit(pr.id, "admin:llm", True, provider)
        if provider != "extractive" and llm is None:
            st.error("The model could not be set up (missing key?). Answers stay extractive.")
        elif llm is not None:
            from support_platform.rag.llm import LLMUnavailable
            try:
                out = llm.generate("What is the return window?", ["Return window. Customers can return a product for a "
                                   "full refund within 14 days of delivery."])
                st.success(f"Working. Test answer: {out}")
            except LLMUnavailable as exc:
                st.error(f"Saved, but the test call failed ({exc}). Check the key and your internet; answers stay "
                         "extractive until it works.")
                platform.set_llm(None)
        else:
            st.info("Answers are extractive (quoted from the sources).")
    with st.expander("The prompt (final version; earlier versions and results in docs/PROMPT_ITERATION.md)"):
        from support_platform.rag.prompts import SYSTEM_PROMPT
        st.code(SYSTEM_PROMPT, language=None, wrap_lines=True)


def users_page(platform: SupportPlatform, pr: Principal) -> None:
    hero("Users & audit", "Accounts and roles (changed only by an administrator) and the audit log of sign-ins, "
         "denied attempts and admin actions.", badge="Administrator")
    import pandas as pd
    from support_platform.security.masking import mask_text
    accs = [platform.accounts.public(a) for a in platform.accounts.all()]
    st.dataframe(pd.DataFrame([{k: a.get(k) for k in ("name", "email", "role", "region", "language_pref", "status")}
                               for a in accs if a]), hide_index=True, width="stretch")
    st.markdown("**Audit log (latest 100)**")
    st.dataframe(pd.DataFrame([{**r, "detail": mask_text(str(r.get("detail") or ""))} for r in platform.access.audit_log(100)]),
                 hide_index=True, width="stretch")


# ======================================================================================= navigation
PAGES = {
    "customer": [("💬 Assistant", assistant_page), ("🎫 My tickets", my_tickets_page), ("🛍️ Catalogue", catalogue_page),
                 ("⚙️ Settings", settings_page)],
    "agent": [("🎫 Ticket queue", queue_page), ("🔬 RAG inspector", inspector_page), ("📊 Evaluation", evaluation_page)],
    "kb_editor": [("📚 Knowledge base", kb_page), ("🔬 RAG inspector", inspector_page), ("📊 Evaluation", evaluation_page)],
    "admin": [("📈 Monitoring", monitoring_page), ("🤖 Answer model", model_page), ("⏱️ Time & checks", time_page),
              ("👥 Users & audit", users_page),
              ("🎫 Ticket queue", queue_page), ("📚 Knowledge base", kb_page), ("🔬 RAG inspector", inspector_page),
              ("📊 Evaluation", evaluation_page)],
}


HIDDEN_FROM_TOPNAV = {"⚙️ Settings"}          # opened from the profile menu, like Claude's settings


def _go(page: str) -> None:
    st.session_state.nav = page


def _topnav_changed() -> None:
    if st.session_state.get("topnav_val"):
        st.session_state.nav = st.session_state.topnav_val


def sign_out(platform: SupportPlatform, pr: Principal) -> None:
    platform.access.audit(pr.id, "auth:logout", True, "streamlit")
    for k in list(st.session_state.keys()):
        if k != "platform_ready":
            del st.session_state[k]


def sidebar(platform: SupportPlatform, pr: Principal, names: list[str]) -> None:
    acc = platform.accounts.get(pr.id) or {}
    name = acc.get("name") or pr.id
    initials = "".join(w[0] for w in name.split()[:2]).upper() or "U"
    with st.sidebar:
        st.markdown('<div class="v-brand"><span class="dot">⚡</span>Volt Support</div>', unsafe_allow_html=True)
        if "💬 Assistant" in names:
            with st.container(key="newchat"):
                if st.button("＋  New chat", width="stretch"):
                    new_chat(platform, pr)
                    st.rerun()
            chats = load_chats(platform, pr.id)
            st.markdown('<div class="v-section">Recent chats</div>', unsafe_allow_html=True)
            cur = (st.session_state.get("conv") or {}).get("id")
            with st.container(key="recents"):
                if not chats:
                    st.caption("No chats yet - your conversations will appear here.")
                for c in chats[:30]:
                    label = c.get("title", "Chat")
                    if c["id"] == cur:
                        with st.container(key="chat_active"):
                            st.button(label, key=f"chat_{c['id']}", width="stretch", on_click=open_chat, args=(c,))
                    else:
                        st.button(label, key=f"chat_{c['id']}", width="stretch", on_click=open_chat, args=(c,))
        else:
            st.markdown('<div class="v-section">Workspace</div>', unsafe_allow_html=True)
            st.caption(f"{pr.role.replace('_', ' ').title()} tools are in the bar at the top.")
        with st.container(key="profile"):
            # one button: avatar (drawn by CSS from the initials), name and role on one centred line
            safe = re.sub(r"[^A-Z0-9]", "", initials)[:2] or "U"
            st.markdown(f'<style>.st-key-profile [data-testid="stPopover"] button::before {{ content: "{safe}"; }}</style>',
                        unsafe_allow_html=True)
            with st.popover(f"**{name}** · {pr.role.replace('_', ' ')}", width="stretch"):
                st.caption(acc.get("email") or pr.id)
                if pr.role == "customer":
                    st.button("⚙️  Settings", width="stretch", on_click=_go, args=("⚙️ Settings",))
                    if st.button("🗑️  Clear chat history", width="stretch"):
                        for c in load_chats(platform, pr.id):
                            delete_chat(platform, pr.id, c["id"])
                        new_chat(platform, pr)
                        st.rerun()
                llm = platform.llm
                st.caption("Answer model: " + (f"{getattr(llm, 'model', 'LLM')}" if llm else "none (quotes the sources)"))
                st.caption("Data: Amazon Reviews 2023 (Electronics) + Volt policies · MiniLM embeddings · FAISS · "
                           f"{platform.clock.now():%d %b %H:%M}")
                if st.button("Sign out", width="stretch"):
                    sign_out(platform, pr)
                    st.rerun()


def main() -> None:
    css()
    if "platform_ready" not in st.session_state:
        with st.spinner("Starting Volt Support - loading the knowledge base and the embedding model..."):
            get_platform()
        st.session_state.platform_ready = True
    platform = get_platform()
    pr = principal()
    if pr is None:
        login_page(platform)
        return
    pages = PAGES.get(pr.role, PAGES["customer"])
    names = [n for n, _ in pages]
    if st.session_state.get("nav") not in names:
        st.session_state.nav = names[0]
    sidebar(platform, pr, names)
    top = [n for n in names if n not in HIDDEN_FROM_TOPNAV]
    st.session_state.topnav_val = st.session_state.nav if st.session_state.nav in top else None
    with st.container(key="topnav"):
        st.radio("Go to", top, key="topnav_val", horizontal=True, label_visibility="collapsed",
                 on_change=_topnav_changed)
    dict(pages)[st.session_state.nav](platform, pr)


main()
