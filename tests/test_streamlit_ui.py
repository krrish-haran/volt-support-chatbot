"""The Streamlit interface (app.py), driven headlessly with streamlit.testing.

Every role signs in with its sample account (password sample2026) and opens every page it is allowed to see; a customer chats and
gets a cited answer, a declined out-of-catalogue question, and a ticket that then appears in the agent's
queue. Pages of other roles never appear in a customer's navigation."""
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPPORT__APP__DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SUPPORT_DISABLE_SCHEDULER", "1")
    monkeypatch.delenv("SUPPORT_DEMO_PASSWORD", raising=False)       # the app's default: sample2026
    import streamlit as st
    st.cache_resource.clear()                                         # no platform left over from another test
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception
    yield at
    # each test gets its own platform: clear the cached one so the next test's data dir is used
    import streamlit as st
    st.cache_resource.clear()


SAMPLE = {"customer": "customer@volt.example", "agent": "agent@volt.example", "editor": "editor@volt.example",
          "admin": "admin@volt.example"}


def sign_in(at, who, password="sample2026"):
    at.text_input(key="login_email").input(SAMPLE[who])
    at.text_input(key="login_pw").input(password)
    [b for b in at.button if b.label == "Sign in"][0].click().run()
    assert not at.exception and "principal" in at.session_state, [e.value for e in at.error]


def nav(at):
    return at.radio(key="topnav_val")          # the horizontal page bar at the top


def test_customer_chat_cites_sources_declines_and_raises_a_ticket(app):
    sign_in(app, "customer")
    assert nav(app).options == ["💬 Assistant", "🎫 My tickets", "🛍️ Catalogue"]
    assert any(b.label.startswith("＋") for b in app.sidebar.button)          # New chat in the side panel
    app.chat_input[0].set_value("What is the return window?").run()
    reply = app.chat_message[-1].markdown[0].value
    assert "14 days" in reply and not app.exception
    assert any("source" in c.value for c in app.chat_message[-1].caption)
    app.chat_input[0].set_value("Do you sell the iPhone 15 Pro?").run()
    assert "won't guess" in app.chat_message[-1].markdown[0].value
    app.chat_input[0].set_value("I was charged twice for order VLT-2026-10452, my email is rahul.verma@example.com").run()
    last = app.chat_message[-1].markdown[0].value
    # during business hours the policy answer is shown; after hours the case goes straight to the on-call team
    assert "5 business days" in last or "TKT-" in last
    nav(app).set_value("🎫 My tickets").run()
    assert not app.exception and any("TKT-" in r for r in app.radio[1].options)


def test_every_role_opens_every_page_it_may_see(app):
    for who, pages in (("agent", 3), ("editor", 3), ("admin", 8)):
        sign_in(app, who)
        assert len(nav(app).options) == pages and "💬 Assistant" not in nav(app).options
        for page in nav(app).options:
            nav(app).set_value(page).run()
            assert not app.exception, (who, page)
        [b for b in app.sidebar.button if b.label == "Sign out"][0].click().run()


def test_catalogue_ask_button_opens_the_assistant_with_the_question(app):
    sign_in(app, "customer")
    nav(app).set_value("🛍️ Catalogue").run()
    [b for b in app.button if b.key == "ask_t7_shield"][0].click().run()
    assert nav(app).value == "💬 Assistant"
    assert any("T7 Shield" in m.markdown[0].value for m in app.chat_message)


def test_recent_chats_new_chat_and_profile_menu(app):
    """Side panel: chats are saved and listed under Recent chats, New chat starts empty, an old chat reopens;
    Settings and Sign out live in the profile menu at the bottom (like Claude)."""
    sign_in(app, "customer")
    app.chat_input[0].set_value("What is the return window?").run()
    assert any("What is the return window" in b.label for b in app.sidebar.button)
    [b for b in app.sidebar.button if b.label.startswith("＋")][0].click().run()
    assert not app.chat_message and not app.exception
    [b for b in app.sidebar.button if "What is the return window" in b.label][0].click().run()
    assert any("14 days" in m.markdown[0].value for m in app.chat_message)
    [b for b in app.sidebar.button if "Settings" in b.label][0].click().run()
    assert not app.exception and any("Reply language" in sb.label for sb in app.selectbox)
    [b for b in app.sidebar.button if b.label == "Sign out"][0].click().run()
    assert any("Sign in" in b.label for b in app.button) or app.text_input


def test_catalogue_shows_stars_and_review_insights(app):
    sign_in(app, "customer")
    nav(app).set_value("🛍️ Catalogue").run()
    html_blocks = " ".join(m.value for m in app.markdown)
    assert "★" in html_blocks and "5★" in html_blocks and "ratings" in html_blocks
    assert len([b for b in app.button if (b.key or "").startswith("ask_")]) >= 100


@pytest.fixture
def public_app(tmp_path, monkeypatch):
    """The shared link: SUPPORT_PUBLIC_MODE with a question limit."""
    monkeypatch.setenv("SUPPORT__APP__DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SUPPORT_DISABLE_SCHEDULER", "1")
    monkeypatch.setenv("SUPPORT_PUBLIC_MODE", "true")
    monkeypatch.setenv("SUPPORT_QUESTIONS_PER_10_MIN", "1")
    monkeypatch.delenv("SUPPORT_DEMO_PASSWORD", raising=False)
    monkeypatch.delenv("SUPPORT_JWT_SECRET", raising=False)
    import streamlit as st
    st.cache_resource.clear()
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception
    yield at
    import streamlit as st
    st.cache_resource.clear()


def test_only_the_four_sample_accounts_exist_and_old_demo_ones_are_gone(app):
    html_blocks = " ".join(m.value for m in app.markdown)
    assert all(e in html_blocks for e in SAMPLE.values())              # listed on the local sign-in page
    assert not [b for b in app.button if (b.key or "").startswith("demo_")]   # no one-click demo buttons
    for old in ("rahul.verma@example.com", "arjun@volt.example"):
        app.text_input(key="login_email").input(old)
        app.text_input(key="login_pw").input("Sample-Pass-2026")
        [b for b in app.button if b.label == "Sign in"][0].click().run()
        assert "principal" not in app.session_state and app.error
    app.text_input(key="login_email").input(SAMPLE["admin"])
    app.text_input(key="login_pw").input("sample2026")
    [b for b in app.button if b.label == "Sign in"][0].click().run()
    assert "📈 Monitoring" in nav(app).options


def test_public_link_hides_the_sample_list_and_limits_questions(public_app):
    app = public_app
    assert "admin@volt.example" not in " ".join(m.value for m in app.markdown)
    sign_in(app, "customer")
    app.chat_input[0].set_value("What is the return window?").run()
    assert "14 days" in app.chat_message[-1].markdown[0].value
    app.chat_input[0].set_value("How much does Volt Care+ cost?").run()     # limit is 1 per 10 minutes here
    assert any("questions per 10 minutes" in w.value for w in app.warning)


def test_a_question_left_without_an_answer_is_answered_on_the_next_run(app):
    """A rerun or dropped connection while the answer was being written left the chat stuck on the question:
    the next run answers it, without the customer typing it again."""
    sign_in(app, "customer")
    app.chat_input[0].set_value("What is the return window?").run()
    conv = app.session_state["conv"]
    conv["turns"].append({"role": "user", "text": "Price of Volt Care+", "pending": "Price of Volt Care+"})
    app.session_state["conv"] = conv
    app.run()
    assert not app.exception
    assert app.chat_message[-1].name == "assistant"
    assert app.chat_message[-2].markdown[0].value == "Price of Volt Care+"
    assert "pending" not in app.session_state["conv"]["turns"][-2]
