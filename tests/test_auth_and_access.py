"""Registration, sign-in, password reset, sign-out and role-based access, tested
through the real HTTP API (uvicorn on a free port). These are the test cases in the
security brief, Phase 4, plus the attacks they imply."""
import re
import socket
import threading
import time

import jwt
import pytest
import requests
import uvicorn
from conftest import DEMO_PASSWORD

from support_platform.api import create_app
from support_platform.security.accounts import hash_password, password_problems, verify_password


@pytest.fixture
def server(platform):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(create_app(platform, start_background=False), host="127.0.0.1", port=port,
                                        log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    sess = requests.Session()
    sess.trust_env = False
    yield f"http://127.0.0.1:{port}", sess
    srv.should_exit = True
    th.join(timeout=5)


NEW = {"name": "Kavya Iyer", "email": "kavya.iyer@example.com", "password": "Learn-Data-2026",
       "confirm_password": "Learn-Data-2026", "region": "india", "language_pref": "auto", "accept_terms": True}


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


def login(s, base, email, password=DEMO_PASSWORD):
    return s.post(f"{base}/auth/login", json={"email": email, "password": password})


# ------------------------------------------------------------ registration
def test_new_user_registration_creates_a_customer_account(server, platform):
    base, s = server
    r = s.post(f"{base}/auth/register", json=NEW)
    assert r.status_code == 201
    body = r.json()
    assert body["role"] == "customer" and body["profile"]["email"] == "kavya.iyer@example.com"
    me = s.get(f"{base}/me", headers=bearer(body["access_token"])).json()
    assert me["profile"]["name"] == "Kavya Iyer" and me["profile"]["onboarded"] is False
    row = platform.db.one("SELECT * FROM accounts WHERE email=?", ("kavya.iyer@example.com",))
    # the password is stored only as a salted scrypt hash
    assert row["password_hash"].startswith("scrypt$") and "Learn-Data-2026" not in row["password_hash"]
    assert "Learn-Data-2026" not in str(platform.db.query("SELECT * FROM audit_log"))


def test_duplicate_registration_is_rejected(server):
    base, s = server
    assert s.post(f"{base}/auth/register", json=NEW).status_code == 201
    dup = s.post(f"{base}/auth/register", json=dict(NEW, email="KAVYA.IYER@example.com "))   # case and spaces ignored
    assert dup.status_code == 422
    assert "already exists" in dup.json()["fields"]["email"]


@pytest.mark.parametrize("change,field", [
    ({"email": "not-an-email"}, "email"),
    ({"name": "K4vya!!"}, "name"),
    ({"password": "short1", "confirm_password": "short1"}, "password"),
    ({"password": "onlyletters", "confirm_password": "onlyletters"}, "password"),
    ({"password": "password123", "confirm_password": "password123"}, "password"),
    ({"confirm_password": "Different-2026"}, "confirm_password"),
    ({"accept_terms": False}, "accept_terms"),
    ({"region": "mars"}, "region"),
    ({"language_pref": "klingon"}, "language_pref"),
])
def test_registration_is_validated(server, change, field):
    base, s = server
    r = s.post(f"{base}/auth/register", json=dict(NEW, **change))
    assert r.status_code == 422 and field in r.json()["fields"]


def test_registration_cannot_choose_a_role(server, platform):
    base, s = server
    r = s.post(f"{base}/auth/register", json=dict(NEW, role="admin"))
    assert r.status_code == 403
    assert platform.accounts.by_email(NEW["email"]) is None
    assert any(a["action"] == "auth:register:privilege_escalation" for a in platform.access.audit_log())


# ------------------------------------------------------------ sign-in
def test_existing_user_login(server):
    base, s = server
    s.post(f"{base}/auth/register", json=NEW)
    r = login(s, base, "kavya.iyer@example.com", "Learn-Data-2026")
    assert r.status_code == 200 and r.json()["role"] == "customer"
    assert s.get(f"{base}/me", headers=bearer(r.json()["access_token"])).status_code == 200


def test_incorrect_password_is_denied_with_the_same_message_as_an_unknown_email(server):
    base, s = server
    wrong = login(s, base, "emma.wilson@example.com", "Wrong-Pass-2026")
    unknown = login(s, base, "nobody@example.com", "Wrong-Pass-2026")
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json()["error"] == unknown.json()["error"] == "Incorrect email or password."
    assert "access_token" not in wrong.json()


def test_repeated_failures_lock_the_account(server):
    base, s = server
    for _ in range(5):
        assert login(s, base, "emma.wilson@example.com", "Wrong-Pass-2026").status_code == 401
    locked = login(s, base, "emma.wilson@example.com")          # even the right password, while locked
    assert locked.status_code == 429 and "Too many failed attempts" in locked.json()["error"]


def test_sign_in_endpoints_are_rate_limited(server, platform):
    base, s = server
    platform.cfg.update("auth.rate_limit_per_minute", 3)
    codes = [login(s, base, "x@example.com", "Whatever-2026").status_code for _ in range(5)]
    assert codes[:3] == [401, 401, 401] and codes[3:] == [429, 429]


# ------------------------------------------------------------ unauthenticated access
@pytest.mark.parametrize("method,path", [
    ("get", "/me"), ("post", "/chat"), ("get", "/my/tickets"), ("get", "/my/history"), ("get", "/tickets"),
    ("get", "/kb/versions"), ("get", "/admin/users"), ("get", "/admin/config"), ("post", "/upload"), ("post", "/ask"),
    ("patch", "/me"), ("post", "/me/password"),
])
def test_unauthenticated_access_is_refused(server, method, path):
    base, s = server
    r = getattr(s, method)(f"{base}{path}", json={})
    assert r.status_code == 401


def test_password_less_demo_sign_in_no_longer_exists(server):
    base, s = server
    assert s.post(f"{base}/auth/demo", json={"user_id": "admin-arjun"}).status_code in (404, 405)
    assert s.get(f"{base}/auth/demo-users").status_code == 404


# ------------------------------------------------------------ role permissions (backend, not just menus)
@pytest.mark.parametrize("email,method,path", [
    ("emma.wilson@example.com", "get", "/tickets"),               # customer -> agent feature
    ("emma.wilson@example.com", "get", "/kb/versions"),           # customer -> editor feature
    ("emma.wilson@example.com", "get", "/admin/users"),           # customer -> admin feature
    ("emma.wilson@example.com", "post", "/kb/update"),
    ("asha@volt.example", "get", "/admin/config"),           # agent -> admin feature
    ("asha@volt.example", "post", "/kb/update"),             # agent -> editor feature
    ("asha@volt.example", "get", "/admin/users"),
    ("neha@volt.example", "get", "/tickets"),                # editor -> agent feature
    ("neha@volt.example", "post", "/kb/rollback"),           # editor -> admin-only action
    ("neha@volt.example", "patch", "/admin/config"),
])
def test_restricted_role_cannot_use_protected_features(server, email, method, path):
    base, s = server
    tok = login(s, base, email).json()["access_token"]
    r = getattr(s, method)(f"{base}{path}", headers=bearer(tok), json={"key": "tickets.sla_hours.P2", "value": 1})
    assert r.status_code == 403


def test_each_role_reaches_its_own_features(server):
    base, s = server
    for email, path in [("asha@volt.example", "/tickets"), ("neha@volt.example", "/kb/versions"),
                        ("arjun@volt.example", "/admin/users"), ("emma.wilson@example.com", "/my/tickets")]:
        tok = login(s, base, email).json()["access_token"]
        assert s.get(f"{base}{path}", headers=bearer(tok)).status_code == 200, (email, path)


# ------------------------------------------------------------ privilege escalation
def test_user_cannot_change_their_own_role(server, platform):
    base, s = server
    tok = login(s, base, "emma.wilson@example.com").json()["access_token"]
    for body in ({"role": "admin"}, {"agent_id": "A1"}, {"status": "active", "name": "Emma W"}, {"email": "x@y.com"}):
        assert s.patch(f"{base}/me", headers=bearer(tok), json=body).status_code == 403
    assert platform.accounts.get("cust-emma")["role"] == "customer"
    assert s.get(f"{base}/admin/users", headers=bearer(tok)).status_code == 403


def test_forged_or_tampered_tokens_are_rejected(server, platform):
    base, s = server
    tok = login(s, base, "emma.wilson@example.com").json()["access_token"]
    claims = jwt.decode(tok, options={"verify_signature": False})
    forged = jwt.encode(dict(claims, role="admin"), "a-guessed-secret-that-is-long-enough-123", algorithm="HS256")
    assert s.get(f"{base}/admin/users", headers=bearer(forged)).status_code == 401
    none_alg = jwt.encode(dict(claims, role="admin"), None, algorithm="none")
    assert s.get(f"{base}/me", headers=bearer(none_alg)).status_code == 401
    # even a correctly signed token cannot carry more rights than the account has now
    signed = platform.access.issue_token(platform.users.principal("cust-emma"), 60,
                                         extra=dict(kind="user", ver=claims["ver"], jti="x1", role="admin"))
    assert s.get(f"{base}/admin/users", headers=bearer(signed)).status_code == 403


def test_admin_role_changes_apply_immediately_and_cannot_target_self(server, platform):
    base, s = server
    admin = login(s, base, "arjun@volt.example").json()["access_token"]
    agent = login(s, base, "ravi@volt.example").json()["access_token"]
    assert s.get(f"{base}/tickets", headers=bearer(agent)).status_code == 200
    r = s.patch(f"{base}/admin/users/agent-ravi", headers=bearer(admin), json={"role": "customer"})
    assert r.status_code == 200 and r.json()["role"] == "customer"
    assert s.get(f"{base}/tickets", headers=bearer(agent)).status_code == 401      # old session ended
    assert s.patch(f"{base}/admin/users/admin-arjun", headers=bearer(admin), json={"role": "customer"}).status_code == 403
    assert s.patch(f"{base}/admin/users/admin-arjun", headers=bearer(admin), json={"status": "disabled"}).status_code == 403


def test_disabled_account_cannot_sign_in(server):
    base, s = server
    admin = login(s, base, "arjun@volt.example").json()["access_token"]
    s.patch(f"{base}/admin/users/cust-diego", headers=bearer(admin), json={"status": "disabled"})
    assert login(s, base, "diego.ruiz@example.com").status_code == 403


def test_admin_creates_staff_with_an_invite_link(server, platform):
    base, s = server
    admin = login(s, base, "arjun@volt.example").json()["access_token"]
    r = s.post(f"{base}/admin/users", headers=bearer(admin),
               json={"name": "Meera Nair", "email": "meera@volt.example", "role": "kb_editor"})
    assert r.status_code == 201 and r.json()["role"] == "kb_editor" and not r.json()["has_password"]
    mail = platform.accounts.mail.latest("meera@volt.example")[0]
    token = re.search(r"#reset=([\w-]+)", mail["body"]).group(1)
    assert s.post(f"{base}/auth/reset", json={"token": token, "password": "Editor-Pass-2026",
                                               "confirm_password": "Editor-Pass-2026"}).status_code == 200
    tok = login(s, base, "meera@volt.example", "Editor-Pass-2026").json()["access_token"]
    assert s.get(f"{base}/kb/versions", headers=bearer(tok)).status_code == 200


# ------------------------------------------------------------ sessions, sign-out, passwords
def test_logout_revokes_the_token(server):
    base, s = server
    tok = login(s, base, "emma.wilson@example.com").json()["access_token"]
    assert s.post(f"{base}/auth/logout", headers=bearer(tok)).json()["signed_out"]
    assert s.get(f"{base}/me", headers=bearer(tok)).status_code == 401


def test_password_reset_flow(server, platform):
    base, s = server
    old_session = login(s, base, "emma.wilson@example.com").json()["access_token"]
    generic = s.post(f"{base}/auth/forgot", json={"email": "nobody@example.com"}).json()["message"]
    assert s.post(f"{base}/auth/forgot", json={"email": "emma.wilson@example.com"}).json()["message"] == generic
    assert platform.accounts.mail.latest("nobody@example.com") == []      # no mail, but no hint either
    body = platform.accounts.mail.latest("emma.wilson@example.com")[0]["body"]
    token = re.search(r"#reset=([\w-]+)", body).group(1)
    assert platform.db.one("SELECT 1 FROM password_resets WHERE token_hash=?", (token,)) is None   # stored hashed
    weak = s.post(f"{base}/auth/reset", json={"token": token, "password": "abc", "confirm_password": "abc"})
    assert weak.status_code == 422
    ok = s.post(f"{base}/auth/reset", json={"token": token, "password": "Brand-New-2026", "confirm_password": "Brand-New-2026"})
    assert ok.status_code == 200
    assert s.post(f"{base}/auth/reset", json={"token": token, "password": "Again-New-2026",
                                               "confirm_password": "Again-New-2026"}).status_code == 422   # single use
    assert login(s, base, "emma.wilson@example.com").status_code == 401                 # old password gone
    assert login(s, base, "emma.wilson@example.com", "Brand-New-2026").status_code == 200
    assert s.get(f"{base}/me", headers=bearer(old_session)).status_code == 401           # signed out everywhere


def test_reset_links_expire(server, platform, clock):
    base, s = server
    s.post(f"{base}/auth/forgot", json={"email": "emma.wilson@example.com"})
    token = re.search(r"#reset=([\w-]+)", platform.accounts.mail.latest("emma.wilson@example.com")[0]["body"]).group(1)
    clock.advance(minutes=31)
    r = s.post(f"{base}/auth/reset", json={"token": token, "password": "Brand-New-2026", "confirm_password": "Brand-New-2026"})
    assert r.status_code == 422 and "expired" in r.json()["fields"]["token"]


def test_change_password_requires_the_current_one(server):
    base, s = server
    tok = login(s, base, "emma.wilson@example.com").json()["access_token"]
    bad = s.post(f"{base}/me/password", headers=bearer(tok),
                 json={"current_password": "nope", "password": "Next-Pass-2026", "confirm_password": "Next-Pass-2026"})
    assert bad.status_code == 422 and "current_password" in bad.json()["fields"]
    ok = s.post(f"{base}/me/password", headers=bearer(tok), json={"current_password": DEMO_PASSWORD,
                                                                  "password": "Next-Pass-2026", "confirm_password": "Next-Pass-2026"})
    assert ok.status_code == 200
    assert s.get(f"{base}/me", headers=bearer(tok)).status_code == 401                  # old token ended
    assert s.get(f"{base}/me", headers=bearer(ok.json()["access_token"])).status_code == 200


# ------------------------------------------------------------ language preference
def test_language_preference_is_saved_and_used(server):
    base, s = server
    tok = login(s, base, "emma.wilson@example.com").json()["access_token"]
    me = s.patch(f"{base}/me", headers=bearer(tok), json={"language_pref": "es"}).json()
    assert me["profile"]["language_pref"] == "es"
    again = login(s, base, "emma.wilson@example.com").json()["access_token"]           # kept across sign-ins
    assert s.get(f"{base}/me", headers=bearer(again)).json()["profile"]["language_pref"] == "es"
    r = s.post(f"{base}/chat", headers=bearer(again), json={"message": "What is the refund window?"}).json()
    assert r["language"] == "es" and "14 días" in r["reply"]
    s.patch(f"{base}/me", headers=bearer(again), json={"language_pref": "auto"})
    r = s.post(f"{base}/chat", headers=bearer(again), json={"message": "What is the refund window?"}).json()
    assert r["language"] == "en"


# ------------------------------------------------------------ hashing and headers
def test_password_hashing_is_salted_and_verifiable():
    a, b = hash_password("Same-Pass-2026", n=4096), hash_password("Same-Pass-2026", n=4096)
    assert a != b and verify_password("Same-Pass-2026", a) and not verify_password("same-pass-2026", a)
    assert not verify_password("anything", "plain-text-password") and not verify_password("x", None)
    assert password_problems("Kavya-2026x", "Kavya-2026x", "kavya@example.com", "Kavya Iyer")  # contains the name


def test_old_hashes_are_upgraded_at_sign_in(server, platform):
    base, s = server
    weak = hash_password(DEMO_PASSWORD, n=1024)
    platform.db.execute("UPDATE accounts SET password_hash=? WHERE user_id='cust-emma'", (weak,))
    assert login(s, base, "emma.wilson@example.com").status_code == 200
    assert platform.accounts.get("cust-emma")["password_hash"].split("$")[1] == "4096"


def test_security_headers(server):
    base, s = server
    h = s.get(f"{base}/").headers
    assert "script-src 'self'" in h["Content-Security-Policy"] and "frame-ancestors 'none'" in h["Content-Security-Policy"]
    assert h["X-Frame-Options"] == "DENY" and h["X-Content-Type-Options"] == "nosniff"
    assert s.post(f"{base}/auth/login", json={}).headers["Cache-Control"] == "no-store"


def test_old_demo_accounts_are_retired_and_sample_accounts_sign_in(tmp_path, clock, kb_dir, monkeypatch):
    """settings.yaml now seeds one sample account per role (password from SUPPORT_DEMO_PASSWORD, sample2026 in the
    app) and removes the earlier demo accounts from an existing database."""
    from conftest import TEST_USERS
    from support_platform.config import Config
    from support_platform.platform import SupportPlatform
    monkeypatch.setenv("SUPPORT_DEMO_PASSWORD", "sample2026")
    base = {"app": {"data_dir": str(tmp_path / "data")}, "knowledge_base": {"incoming_dir": str(kb_dir)},
            "auth": {"scrypt_n": 4096, "rate_limit_per_minute": 1000}}
    old = SupportPlatform(Config(overrides={**base, "users": TEST_USERS, "retired_users": []}), clock, tmp_path / "data")
    assert old.accounts.by_email("arjun@volt.example")
    old.queue.shutdown()
    new = SupportPlatform(Config(overrides=base), clock, tmp_path / "data")     # the real settings.yaml lists
    try:
        assert new.accounts.by_email("arjun@volt.example") is None and new.accounts.get("cust-rahul") is None
        for email, role in (("customer@volt.example", "customer"), ("agent@volt.example", "agent"),
                            ("editor@volt.example", "kb_editor"), ("admin@volt.example", "admin")):
            assert new.accounts.login(email, "sample2026", "test").account["role"] == role
    finally:
        new.queue.shutdown()
