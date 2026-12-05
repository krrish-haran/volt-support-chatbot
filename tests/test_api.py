"""HTTP API: authentication, role checks (unauthorised access), chat, upload, KB
admin and runtime configuration. Runs a real uvicorn server on a free port."""
import socket
import threading
import time

import pytest
import requests
import uvicorn
from fixtures_media import invoice_png

from conftest import DEMO_PASSWORD

from support_platform.api import create_app


@pytest.fixture
def server(platform):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    app = create_app(platform, start_background=False)
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    base = f"http://127.0.0.1:{port}"
    sess = requests.Session()
    sess.trust_env = False  # never route localhost through a proxy
    yield base, sess
    srv.should_exit = True
    th.join(timeout=5)


def H(key):
    return {"X-API-Key": key}


def test_health(server):
    base, s = server
    assert s.get(f"{base}/health").json() == {"status": "ok", "kb_version": 1}


def test_unauthenticated_and_invalid_credentials(server):
    base, s = server
    assert s.post(f"{base}/chat", json={"message": "hi"}).status_code == 401
    assert s.post(f"{base}/chat", json={"message": "hi"}, headers=H("wrong")).status_code == 401
    assert s.post(f"{base}/chat", json={"message": "hi"}, headers={"Authorization": "Bearer forged.token.x"}).status_code == 401


@pytest.mark.parametrize("method,path,key", [
    ("post", "/kb/update", "cust-key"), ("post", "/kb/update", "agent-key"),
    ("post", "/kb/rollback", "editor-key"), ("post", "/kb/versions/1/activate", "editor-key"),
    ("get", "/tickets", "cust-key"), ("get", "/admin/config", "agent-key"), ("get", "/monitoring", "cust-key"),
])
def test_unauthorised_roles_are_forbidden(server, method, path, key):
    base, s = server
    r = getattr(s, method)(f"{base}{path}", headers=H(key))
    assert r.status_code == 403


def test_token_flow_and_chat(server):
    base, s = server
    tok = s.post(f"{base}/auth/token", json={"api_key": "cust-key"}).json()
    assert tok["role"] == "customer"
    r = s.post(f"{base}/chat", json={"message": "What is the return window for a product?"},
               headers={"Authorization": f"Bearer {tok['access_token']}"})
    body = r.json()
    assert r.status_code == 200 and "14 days" in body["reply"] and body["sources"][0]["title"] == "Return and Refund Policy"
    # customers get the customer-safe view: no diagnostics, file paths or internal labels
    for internal in ("answers", "sentiment", "guardrails", "pivot", "language_detection", "escalations"):
        assert internal not in body
    assert ".md" not in body["reply"] and "policies/" not in body["reply"]


def test_session_hijack_blocked(server):
    base, s = server
    sid = s.post(f"{base}/chat", json={"message": "hello"}, headers=H("cust-key")).json()["session_id"]
    r = s.post(f"{base}/chat", json={"message": "hello", "session_id": sid}, headers=H("cust2-key"))
    assert r.status_code == 403


def test_upload_endpoint(server):
    base, s = server
    r = s.post(f"{base}/upload", headers=H("cust-key"), files={"file": ("invoice.png", invoice_png(), "image/png")},
               data={"message": "order VLT-2026-10452, paid Rs 4,999"})
    assert r.status_code == 200 and r.json()["upload"]["status"] == "consistent"
    bad = s.post(f"{base}/upload", headers=H("cust-key"), files={"file": ("x.png", b"MZ\x90\x00evil", "image/png")})
    assert bad.json()["upload"]["status"] == "rejected"


def test_ask_historical(server):
    base, s = server
    r = s.post(f"{base}/ask", headers=H("cust-key"), json={"question": "What is the refund window?", "as_of": "2025-03-10"})
    assert r.json()["citations"][0]["doc_id"] == "policies/refund_policy_2024"


def test_kb_admin_flow(server):
    base, s = server
    r = s.post(f"{base}/kb/update", headers=H("editor-key"))
    assert r.status_code == 200 and "no changes" in r.json()["events"][0]
    assert s.get(f"{base}/kb/versions", headers=H("editor-key")).json()["active"] == 1
    # activation outside the maintenance window is refused even for admins
    assert s.post(f"{base}/kb/versions/1/activate", headers=H("admin-key")).status_code in (400, 409)


def test_runtime_config_change_via_api(server, platform):
    base, s = server
    r = s.patch(f"{base}/admin/config", headers=H("admin-key"), json={"key": "tickets.sla_hours.P2", "value": 6})
    assert r.status_code == 200 and platform.cfg.get("tickets.sla_hours.P2") == 6
    bad = s.patch(f"{base}/admin/config", headers=H("admin-key"), json={"key": "sessions.context_messages", "value": 3})
    assert bad.status_code == 400   # validation keeps the >=10 message context guarantee


def test_monitoring_endpoint(server):
    base, s = server
    s.post(f"{base}/chat", json={"message": "What is the return window for a product?"}, headers=H("cust-key"))
    m = s.get(f"{base}/monitoring", headers=H("agent-key")).json()
    assert m["requests"] >= 1 and m["latency_ms"]["p95"] > 0
    assert m["retrieval_confidence"]["mean"] is not None and "escalation_rate" in m


def test_agent_ticket_access(server):
    base, s = server
    s.post(f"{base}/chat", headers=H("cust-key"),
           json={"message": "I was charged twice for order VLT-2026-40404. I'm Tara Singh, tara@example.com"})
    tickets = s.get(f"{base}/tickets", headers=H("agent-key")).json()["tickets"]
    assert tickets and tickets[0]["category"] == "billing"
    t = s.get(f"{base}/tickets/{tickets[0]['ticket_id']}", headers=H("agent-key")).json()
    assert "tara@example.com" not in t["summary"]


# ---------------------------------------------------------------- web UI + users
def test_api_root_points_to_the_streamlit_interface(server):
    base, s = server
    page = s.get(f"{base}/")
    assert page.status_code == 200 and page.json()["status"] == "ok" and "streamlit" in page.json()["ui"]
    assert "Content-Security-Policy" in page.headers


def login(s, base, email, password=DEMO_PASSWORD):
    r = s.post(f"{base}/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["access_token"]}


def test_sample_accounts_sign_in_with_their_password(server, platform):
    base, s = server
    priya = login(s, base, "priya.sharma@example.com")
    me = s.get(f"{base}/me", headers=priya).json()
    assert me["profile"]["language"] == "hi" and me["role"] == "customer"
    assert s.post(f"{base}/auth/demo", json={"user_id": "cust-priya"}).status_code in (404, 405)   # no password-less sign-in
    assert s.get(f"{base}/auth/demo-users").status_code == 404


def test_agent_ticket_actions_and_customer_view(server):
    base, s = server
    cust = login(s, base, "emma.wilson@example.com")
    agent = login(s, base, "asha@volt.example")
    r = s.post(f"{base}/chat", headers=cust, json={"message": "I was charged twice for order VLT-2026-70707"}).json()
    tid = r["ticket"]["ticket_id"]
    assert set(r["ticket"]) <= {"ticket_id", "status", "priority", "team"}
    assert s.post(f"{base}/tickets/{tid}/assign", headers=cust, json={}).status_code == 403   # customers can't act on tickets
    assert s.post(f"{base}/tickets/{tid}/assign", headers=agent, json={}).json()["assigned_to"] == "A1"
    s.post(f"{base}/tickets/{tid}/reply", headers=agent, json={"message": "Refund started."})
    notes = s.get(f"{base}/my/notifications", headers=cust).json()["notifications"]
    assert any("Refund started." in n for n in notes)
    mine = s.get(f"{base}/my/tickets", headers=cust).json()["tickets"]
    assert mine[0]["ticket_id"] == tid and mine[0]["status"] == "pending_customer"
    detail = s.get(f"{base}/tickets/{tid}", headers=agent).json()
    assert "emma.wilson@example.com" not in str(detail["data"]["customer"]) and detail["conversation"]
    assert s.post(f"{base}/tickets/{tid}/status", headers=agent, json={"status": "closed"}).status_code == 400
    assert s.get(f"{base}/tickets/TKT-NOPE", headers=agent).status_code == 404
