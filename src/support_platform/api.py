"""HTTP API (Starlette + uvicorn).

Starlette is used directly (FastAPI is built on it) to keep dependencies minimal.
Auth: ``X-API-Key: <key>`` or ``Authorization: Bearer <token>`` (POST /auth/token).
Run:  uvicorn support_platform.api:app --app-dir src --port 8000
"""
from __future__ import annotations

import contextlib
import os
import threading
import time
from collections import defaultdict, deque
from datetime import date, datetime, timedelta

from starlette.applications import Starlette
from starlette.requests import Request
from pathlib import Path

from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse
from starlette.routing import Route

from .language.choice import RESPONSE_LANGUAGES, explicit_language, response_language
from .language.detect import detect_language
from .multimodal.processor import UploadExpired
from .platform import SupportPlatform
from .responses import customer_safe, public_view, render_answer
from .security.logging_setup import get_logger
from .security.masking import mask_text as mask
from .security.accounts import ValidationError
from .security.rbac import AuthError, Principal

log = get_logger("api")
MAX_BODY = 12 * 1024 * 1024


CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
       "font-src 'self' https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; "
       "base-uri 'none'; form-action 'self'; object-src 'none'")


class SecurityHeaders(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        resp = await call_next(request)
        resp.headers.setdefault("Content-Security-Policy", CSP)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        resp.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        if request.url.path.startswith(("/auth", "/me", "/admin")):
            resp.headers.setdefault("Cache-Control", "no-store")
        return resp


class RateLimiter:
    """Sliding one-minute window per client address for the sign-in endpoints."""

    def __init__(self):
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, key: str, limit: int, window: float = 60) -> bool:
        now = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > window:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            return True


def create_app(platform: SupportPlatform | None = None, start_background: bool = True) -> Starlette:
    state = {"platform": platform}

    def P() -> SupportPlatform:
        if state["platform"] is None:
            state["platform"] = SupportPlatform()
        return state["platform"]

    limiter = RateLimiter()

    def principal(request: Request) -> Principal:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            return P().access.authenticate_token(auth[7:].strip())
        return P().access.authenticate_key(request.headers.get("x-api-key"))

    def guarded(permission: str | None):
        def deco(fn):
            async def endpoint(request: Request):
                try:
                    who = principal(request)
                    if permission:
                        P().access.require(who, permission, f"{request.method} {request.url.path}")
                    return await fn(request, who)
                except AuthError as exc:
                    return JSONResponse({"error": str(exc)}, status_code=exc.status)
                except UploadExpired as exc:
                    return JSONResponse({"error": str(exc)}, status_code=410)
                except ValidationError as exc:
                    return JSONResponse({"error": "Please correct the highlighted fields.", "fields": exc.errors},
                                        status_code=422)
                except KeyError as exc:
                    if "unknown" in str(exc):
                        return JSONResponse({"error": str(exc).strip("'")}, status_code=404)
                    return JSONResponse({"error": f"Missing field {exc}."}, status_code=400)
                except ValueError as exc:
                    msg = str(exc)
                    return JSONResponse({"error": (msg[:1].upper() + msg[1:]).rstrip(".") + "."}, status_code=400)
                except PermissionError as exc:
                    return JSONResponse({"error": str(exc)}, status_code=409)
                except Exception:
                    log.exception("unhandled API error")
                    return JSONResponse({"error": "internal error"}, status_code=500)
            return endpoint
        return deco

    async def json_body(request: Request) -> dict:
        if int(request.headers.get("content-length") or 0) > MAX_BODY:
            raise ValueError("request too large")
        try:
            body = await request.json()
        except Exception as exc:
            raise ValueError("invalid JSON body") from exc
        if not isinstance(body, dict):
            raise ValueError("JSON object expected")
        return body

    async def health(request: Request):
        p = P()
        return JSONResponse({"status": "ok", "kb_version": p.store.active_id()})

    async def token(request: Request):
        if not limiter.allow(f"token:{request.client.host if request.client else 'unknown'}",
                             int(P().cfg.get("auth.rate_limit_per_minute", 30))):
            return JSONResponse({"error": "Too many attempts. Wait a minute and try again."}, status_code=429)
        try:
            body = await json_body(request)
            who = P().access.authenticate_key(body.get("api_key"))
        except AuthError as exc:
            return JSONResponse({"error": str(exc)}, status_code=exc.status)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        ttl = int(P().cfg.get("security.token_ttl_minutes", 480))
        return JSONResponse({"access_token": P().access.issue_token(who, ttl), "token_type": "bearer",
                             "role": who.role, "expires_in_minutes": ttl})

    def shaped(who: Principal, res: dict) -> dict:
        """Customers get the customer-safe view only; staff also see the diagnostics."""
        return public_view(res) if who.role == "customer" else res

    def chat_allowed(who: Principal) -> bool:
        return limiter.allow(f"chat:{who.id}", int(P().cfg.get("security.chat_rate_limit_per_minute", 30)))

    @guarded("chat")
    async def chat(request: Request, who: Principal):
        if not chat_allowed(who):
            return JSONResponse({"error": "You're sending messages very quickly. Please wait a moment and try again."},
                                status_code=429)
        body = await json_body(request)
        msg = str(body.get("message", ""))[:4000]
        res = P().chat(who, msg, region=body.get("region"), session_id=body.get("session_id"))
        return JSONResponse(shaped(who, res))

    @guarded("upload")
    async def upload(request: Request, who: Principal):
        if not chat_allowed(who):
            return JSONResponse({"error": "You're sending messages very quickly. Please wait a moment and try again."},
                                status_code=429)
        if int(request.headers.get("content-length") or 0) > MAX_BODY:
            raise ValueError("file too large")
        form = await request.form()
        f = form.get("file")
        if f is None or not hasattr(f, "read"):
            raise ValueError("multipart field 'file' is required")
        data = await f.read()
        res = P().upload(who, f.filename or "upload", data, str(form.get("message", "")))
        return JSONResponse(shaped(who, res))

    @guarded("kb:read:public")
    async def ask(request: Request, who: Principal):
        if not chat_allowed(who):
            return JSONResponse({"error": "You're sending questions very quickly. Please wait a moment and try again."},
                                status_code=429)
        body = await json_body(request)
        as_of = date.fromisoformat(body["as_of"]) if body.get("as_of") else None
        res = P().ask(str(body["question"]), who, region=body.get("region"), as_of=as_of)
        audience = "customer" if who.role == "customer" else "staff"
        lang = body.get("language")
        if lang not in RESPONSE_LANGUAGES:     # not given: answer in the language the question is written in
            q = str(body["question"])
            d = explicit_language(q)
            lr = detect_language(q, P().cfg.get("languages.supported", ["en"]))
            lang = response_language(lr.language, lr.confidence, lr.script, supported=P().cfg.get("languages.supported"),
                                     min_conf=float(P().cfg.get("languages.min_language_confidence", 0.45)),
                                     prev=None, directive=d)[0]
        rendered = render_answer(res, lang, P().assistant().retriever, audience, cfg=P().cfg)[0] \
            if res.status == "answered" \
            else res.answer
        cites = [{k: v for k, v in c.__dict__.items() if audience == "staff" or k not in ("source", "chunk_id")}
                 for c in res.citations]
        return JSONResponse({"status": res.status, "answer": customer_safe(res.answer) if audience == "customer"
                             else res.answer, "rendered": customer_safe(rendered) if audience == "customer" else rendered,
                             "citations": cites, "confidence": res.confidence,
                             "reference_date": res.reference_date, "historical": res.historical, "language": lang})

    @guarded("kb:update:run")
    async def kb_update(request: Request, who: Principal):
        job = P().kb.request_update(who)
        events = P().kb.tick()
        return JSONResponse({"job_id": job, "events": events})

    @guarded("kb:versions:read")
    async def kb_versions(request: Request, who: Principal):
        return JSONResponse({"active": P().store.active_id(), "versions": P().store.list()})

    @guarded("kb:versions:read")
    async def kb_jobs(request: Request, who: Principal):
        return JSONResponse({"jobs": P().kb.jobs(),
                             "quarantine": P().db.query("SELECT * FROM kb_quarantine ORDER BY id DESC LIMIT 100")})

    @guarded(None)
    async def kb_activate(request: Request, who: Principal):
        P().kb.activate(who, int(request.path_params["vid"]))
        return JSONResponse({"active": P().store.active_id()})

    @guarded(None)
    async def kb_rollback(request: Request, who: Principal):
        body = await json_body(request) if int(request.headers.get("content-length") or 0) else {}
        restored = P().kb.rollback(who, body.get("reason", "manual rollback"))
        return JSONResponse({"active": restored})

    def ticket_row(t: dict) -> dict:
        """Agent queue row: no raw contact data, SLA consumption for the bar."""
        p = P()
        hours = float(t.get("sla_hours") or 0) or 1.0
        start = datetime.fromisoformat(((t["data"].get("routing") or {}).get("scheduled_for")) or t["created_at"])
        used = p.calendar.business_hours_between(start, p.clock.now()) / hours
        return {"ticket_id": t["ticket_id"], "status": t["status"], "priority": t["priority"], "category": t["category"],
                "queue": t["queue"], "assigned_to": t["assigned_to"], "group_id": t["group_id"],
                "created_at": t["created_at"], "updated_at": t["updated_at"], "sla_due": t["sla_due"],
                "sla_used": round(used, 3), "sla_warned": bool(t["sla_warned"]), "sla_breached": bool(t["sla_breached"]),
                "customer": (t["data"].get("customer") or {}).get("name") or "", "language": t["data"].get("language"),
                "issue": customer_safe((t["data"].get("issue") or {}).get("description", ""))[:160],
                "subject": mask((t["data"].get("subject") or ""))[:120], "source": t["data"].get("source", "conversation"),
                "risks": (t["data"].get("issue") or {}).get("risks", [])}

    @guarded("tickets:read")
    async def tickets(request: Request, who: Principal):
        rows = P().tickets.list(request.query_params.get("status"))
        if request.query_params.get("mine") == "1":
            agent_id = (P().users.get(who.id) or {}).get("agent_id")
            rows = [r for r in rows if r["assigned_to"] == agent_id]
        return JSONResponse({"tickets": [ticket_row(r) for r in rows]})

    @guarded("tickets:read")
    async def ticket(request: Request, who: Principal):
        t = P().tickets.get(request.path_params["tid"])
        if not t:
            return JSONResponse({"error": "not found"}, status_code=404)
        t["row"] = ticket_row(t)
        t["conversation"] = P().db.query("SELECT ts, role, text, language, sentiment FROM messages WHERE session_id=? "
                                         "ORDER BY id DESC LIMIT 30", (t["session_id"],))[::-1] if t["session_id"] else []
        t["escalations"] = P().db.query("SELECT ts, condition, reason, queue, scheduled_for FROM escalations "
                                        "WHERE ticket_id=? ORDER BY id", (t["ticket_id"],))
        t["data"]["customer"]["contact"] = {k: (v and mask(v)) for k, v in t["data"]["customer"]["contact"].items()}
        return JSONResponse(t)

    @guarded("tickets:write")
    async def ticket_status(request: Request, who: Principal):
        body = await json_body(request)
        if body.get("status") not in ("open", "assigned", "pending_customer", "resolved", "closed", "escalated"):
            raise ValueError("invalid status")
        P().tickets.set_status(request.path_params["tid"], body["status"], actor=who.id, notify=P().notify_customer)
        return JSONResponse(P().tickets.get(request.path_params["tid"]))

    @guarded("tickets:write")
    async def ticket_assign(request: Request, who: Principal):
        body = await json_body(request)
        agent_id = body.get("agent_id") or (P().users.get(who.id) or {}).get("agent_id")
        if not agent_id:
            raise ValueError("agent_id required")
        return JSONResponse(ticket_row(P().tickets.assign(request.path_params["tid"], agent_id, who.id)))

    @guarded("tickets:write")
    async def ticket_reply(request: Request, who: Principal):
        body = await json_body(request)
        t = P().tickets.reply(request.path_params["tid"], who.id, str(body.get("message", ""))[:1000],
                              P().notify_customer)
        return JSONResponse(ticket_row(t))

    # ---- signed-in user ----------------------------------------------------
    @guarded(None)
    async def me(request: Request, who: Principal):
        return JSONResponse(me_payload(who))

    @guarded("chat")
    async def my_tickets(request: Request, who: Principal):
        return JSONResponse({"tickets": [P().tickets.public(t) for t in P().tickets.for_customer(who.id)]})

    @guarded("chat")
    async def my_notifications(request: Request, who: Principal):
        return JSONResponse({"notifications": [customer_safe(n) for n in P()._collect_notifications(who.id)]})

    @guarded("chat")
    async def my_history(request: Request, who: Principal):
        row = P().db.one("SELECT session_id, status FROM sessions WHERE customer_id=? ORDER BY last_activity DESC LIMIT 1",
                         (who.id,))
        if not row or row["status"] != "active":
            return JSONResponse({"messages": []})
        msgs = P().db.query("SELECT ts, role, text FROM messages WHERE session_id=? ORDER BY id DESC LIMIT 40",
                            (row["session_id"],))[::-1]
        return JSONResponse({"session_id": row["session_id"], "messages": msgs})

    # ---- accounts: registration, sign-in, password reset, sign-out ------------------

    def client(request: Request) -> str:
        return request.client.host if request.client else "unknown"

    def public_endpoint(bucket: str):
        """Unauthenticated account endpoints: rate limited, validation errors shown per field."""
        def deco(fn):
            async def endpoint(request: Request):
                limit = int(P().cfg.get("auth.rate_limit_per_minute", 30))
                if not limiter.allow(f"{bucket}:{client(request)}", limit):
                    return JSONResponse({"error": "Too many attempts. Wait a minute and try again."}, status_code=429)
                try:
                    return await fn(request)
                except ValidationError as exc:
                    return JSONResponse({"error": "Please correct the highlighted fields.", "fields": exc.errors},
                                        status_code=422)
                except AuthError as exc:
                    return JSONResponse({"error": str(exc)}, status_code=exc.status)
                except ValueError as exc:
                    return JSONResponse({"error": str(exc)}, status_code=400)
                except Exception:
                    log.exception("unhandled auth error")
                    return JSONResponse({"error": "Something went wrong. Please try again."}, status_code=500)
            return endpoint
        return deco

    def public_base(request: Request) -> str:
        """Links in emails use app.public_url when it is set, so a forged Host header can't redirect
        a password-reset link to another site."""
        return str(P().cfg.get("app.public_url") or request.base_url)

    def me_payload(who: Principal) -> dict:
        p = P()
        acc = p.accounts.get(who.id)
        perms = sorted(x for x in ("chat", "upload", "tickets:read", "tickets:write", "kb:versions:read", "kb:update:run",
                                   "kb:rollback", "kb:activate", "kb:submit", "config:write", "monitoring:read", "users:manage",
                                   "tickets:self") if who.can(x))
        return {"id": who.id, "role": who.role, "profile": p.accounts.public(acc) if acc else None,
                "permissions": perms}

    async def auth_config(request: Request):
        cfg = P().cfg
        return JSONResponse({"title": cfg.get("ui.title", "Volt Electronics Support"),
                             "registration_open": bool(cfg.get("auth.allow_registration", True)),
                             "min_password_length": int(cfg.get("auth.min_password_length", 10)),
                             "reset_delivery": "email" if (cfg.get("auth.smtp", {}) or {}).get("host") else "outbox"})

    @public_endpoint("register")
    async def register(request: Request):
        if not P().cfg.get("auth.allow_registration", True):
            return JSONResponse({"error": "Registration is closed. Contact support."}, status_code=403)
        body = await json_body(request)
        acc = P().accounts.register(body, client(request))
        token = P().accounts.issue(acc["user_id"])
        return JSONResponse({"access_token": token, "token_type": "bearer", "role": acc["role"],
                             "profile": P().accounts.public(acc)}, status_code=201)

    @public_endpoint("login")
    async def login(request: Request):
        body = await json_body(request)
        res = P().accounts.login(str(body.get("email") or body.get("login") or ""), str(body.get("password") or ""),
                                 client(request))
        return JSONResponse({"access_token": res.token, "token_type": "bearer", "role": res.account["role"],
                             "profile": P().accounts.public(res.account)})

    @public_endpoint("forgot")
    async def forgot(request: Request):
        body = await json_body(request)
        P().accounts.request_reset(str(body.get("email") or ""), public_base(request), client(request))
        return JSONResponse({"message": "If an account exists for that email, we've sent a link to reset the "
                                        "password. It works for 30 minutes."})

    @public_endpoint("reset")
    async def reset(request: Request):
        body = await json_body(request)
        P().accounts.reset_password(str(body.get("token") or ""), str(body.get("password") or ""),
                                    str(body.get("confirm_password") or ""))
        return JSONResponse({"message": "Your password has been changed. Sign in with your new password."})

    async def logout(request: Request):
        auth = request.headers.get("authorization", "")
        if not auth.lower().startswith("bearer "):
            return JSONResponse({"error": "authentication required"}, status_code=401)
        try:
            claims = P().access.token_claims(auth[7:].strip())
        except AuthError as exc:
            return JSONResponse({"error": str(exc)}, status_code=exc.status)
        P().accounts.logout(claims)
        return JSONResponse({"signed_out": True})

    @guarded(None)
    async def me_update(request: Request, who: Principal):
        body = await json_body(request)
        if not P().accounts.get(who.id):
            raise AuthError("This sign-in has no editable profile.", 403)
        P().accounts.update_self(who.id, body)
        return JSONResponse(me_payload(who))

    @guarded(None)
    async def me_password(request: Request, who: Principal):
        body = await json_body(request)
        token = P().accounts.change_password(who.id, str(body.get("current_password") or ""),
                                             str(body.get("password") or ""), str(body.get("confirm_password") or ""))
        return JSONResponse({"access_token": token, "message": "Password changed. Other devices were signed out."})

    @guarded("users:manage")
    async def admin_users(request: Request, who: Principal):
        return JSONResponse({"users": [P().accounts.public(a) for a in P().accounts.all()]})

    @guarded("users:manage")
    async def admin_user_create(request: Request, who: Principal):
        body = await json_body(request)
        acc = P().accounts.admin_create(who.id, body, public_base(request))
        return JSONResponse(P().accounts.public(acc), status_code=201)

    @guarded("users:manage")
    async def admin_user_update(request: Request, who: Principal):
        body = await json_body(request)
        acc = P().accounts.admin_update(who.id, request.path_params["uid"], body)
        return JSONResponse(P().accounts.public(acc))

    # ---- customer self-service tickets --------------------------------------------
    async def read_upload(request: Request):
        if int(request.headers.get("content-length") or 0) > MAX_BODY:
            raise ValueError("file too large")
        form = await request.form()
        f = form.get("file")
        if f is None or not hasattr(f, "read"):
            raise ValueError("multipart field 'file' is required")
        return form, f.filename or "upload", await f.read()

    @guarded("tickets:self")
    async def my_ticket_create(request: Request, who: Principal):
        if not limiter.allow(f"ticket:{who.id}", int(P().cfg.get("security.ticket_rate_limit_per_hour", 10)), 3600):
            return JSONResponse({"error": "You've raised several tickets in a short time. Please wait a little."},
                                status_code=429)
        body = await json_body(request)
        out = P().raise_ticket(who, body)
        return JSONResponse(out, status_code=201 if out["status"] == "created" else 200)

    @guarded("tickets:self")
    async def my_ticket(request: Request, who: Principal):
        return JSONResponse(P().ticket_detail_for_customer(who, request.path_params["tid"]))

    @guarded("tickets:self")
    async def my_ticket_message(request: Request, who: Principal):
        body = await json_body(request)
        return JSONResponse(P().ticket_message_from_customer(who, request.path_params["tid"],
                                                             str(body.get("message", ""))[:2000]))

    @guarded("tickets:self")
    async def my_ticket_status(request: Request, who: Principal):
        body = await json_body(request)
        return JSONResponse(P().ticket_action_from_customer(who, request.path_params["tid"], str(body.get("action", ""))))

    @guarded("tickets:self")
    async def my_ticket_attachment(request: Request, who: Principal):
        if not chat_allowed(who):
            return JSONResponse({"error": "You're sending files very quickly. Please wait a moment and try again."},
                                status_code=429)
        form, name, data = await read_upload(request)
        return JSONResponse(P().attach_to_ticket(who, request.path_params["tid"], name, data,
                                                 str(form.get("note", ""))[:2000]))

    # ---- knowledge base documents ----------------------------------------------
    @guarded("kb:submit")
    async def kb_document_upload(request: Request, who: Principal):
        form, name, data = await read_upload(request)
        out = P().kb.submit_document(who, str(form.get("folder", "")), name, data)
        if str(form.get("run_update", "")).lower() in ("1", "true", "yes", "on"):
            out["job_id"] = P().kb.request_update(who)
            out["events"] = P().kb.tick()
        return JSONResponse(out, status_code=201)

    @guarded("kb:versions:read")
    async def kb_documents(request: Request, who: Principal):
        vid = request.query_params.get("version")
        return JSONResponse({"version": int(vid) if vid else P().store.active_id(),
                             "documents": P().kb.documents(int(vid) if vid else None)})

    # ---- time simulation and scheduled checks (administrators) -------------------
    def clock_state() -> dict:
        p = P()
        now = p.clock.now()
        from .kb.manager import in_window
        window = p.cfg.get("knowledge_base.maintenance_window")
        return {"now": now.isoformat(), "simulated": bool(getattr(p.clock, "adjustable", False)),
                "offset_minutes": round(getattr(p.clock, "offset", timedelta(0)).total_seconds() / 60, 1)
                if hasattr(p.clock, "offset") else None,
                "business_hours_open": p.calendar.is_business_time(now),
                "next_business_open": p.calendar.next_business_start(now).isoformat(),
                "maintenance_window_open": in_window(now, window), "maintenance_window": window}

    def next_window(now):
        from .kb.manager import in_window
        window = P().cfg.get("knowledge_base.maintenance_window")
        probe = now.replace(second=0, microsecond=0)
        for _ in range(8 * 24 * 4):
            probe += timedelta(minutes=15)
            if in_window(probe, window):
                return probe
        raise ValueError("no maintenance window in the next 8 days")

    @guarded("users:manage")
    async def admin_clock(request: Request, who: Principal):
        return JSONResponse(clock_state())

    @guarded("users:manage")
    async def admin_clock_move(request: Request, who: Principal):
        p = P()
        if not getattr(p.clock, "adjustable", False):
            raise PermissionError("time simulation is off; set app.simulated_clock: true (demo installs only)")
        body = await json_body(request)
        before = p.clock.now()
        if body.get("reset"):
            if not hasattr(p.clock, "reset"):
                raise ValueError("this clock cannot be reset")
            p.clock.reset()
        elif body.get("to") == "next_business_open":
            p.clock.set(p.calendar.next_business_start(before + timedelta(minutes=1)))
        elif body.get("to") == "next_maintenance_window":
            p.clock.set(next_window(before))
        else:
            minutes = float(body.get("minutes", 0)) + 60 * float(body.get("hours", 0)) + 1440 * float(body.get("days", 0))
            if not 0 < minutes <= 14 * 1440:
                raise ValueError("move forward between 1 minute and 14 days")
            p.clock.advance(minutes=minutes)
        p.access.audit(who.id, "admin:clock", True, f"{before.isoformat()} -> {p.clock.now().isoformat()}")
        report = p.periodic()            # apply every time-based rule at the new time
        return JSONResponse({**clock_state(), "checks": report})

    @guarded("users:manage")
    async def admin_run_checks(request: Request, who: Principal):
        return JSONResponse({**clock_state(), "checks": P().periodic()})

    @guarded("config:read")
    async def audit(request: Request, who: Principal):
        return JSONResponse({"audit": P().access.audit_log(int(request.query_params.get("limit", 100)))})

    async def index(request: Request):
        # the customer and staff front end is the Streamlit app (app.py); this API serves integrations
        return JSONResponse({"service": P().cfg.get("ui.title", "Volt Electronics Support"), "status": "ok",
                             "ui": "Run START_HERE.bat (or: python -m streamlit run app.py) for the web interface.",
                             "docs": "docs/API.md"})

    @guarded("tickets:read")
    async def escalations(request: Request, who: Principal):
        return JSONResponse({"escalations": P().escalations.list(request.query_params.get("session_id"))})

    @guarded("monitoring:read")
    async def monitoring(request: Request, who: Principal):
        return JSONResponse(P().monitoring(int(request.query_params.get("window", 60))))

    @guarded("config:read")
    async def config_get(request: Request, who: Principal):
        return JSONResponse(P().cfg.as_dict())

    @guarded("config:write")
    async def config_patch(request: Request, who: Principal):
        body = await json_body(request)
        P().cfg.update(str(body["key"]), body["value"])
        P().access.audit(who.id, "config:write", True, f"{body['key']}")
        return JSONResponse({"key": body["key"], "value": P().cfg.get(str(body["key"]))})

    @guarded("config:write")
    async def config_reload(request: Request, who: Principal):
        P().cfg.reload()
        return JSONResponse({"reloaded": True})

    @guarded("upload")
    async def job(request: Request, who: Principal):
        j = P().queue.job(request.path_params["jid"])
        if not j:
            return JSONResponse({"error": "not found"}, status_code=404)
        owner = P().sessions.get(j["session_id"]) if j["session_id"] else None
        if who.role == "customer" and (not owner or owner["customer_id"] != who.id):
            raise AuthError("not your job", 403)
        return JSONResponse(j)

    routes = [
        Route("/health", health), Route("/auth/token", token, methods=["POST"]),
        Route("/chat", chat, methods=["POST"]), Route("/upload", upload, methods=["POST"]),
        Route("/ask", ask, methods=["POST"]), Route("/jobs/{jid}", job),
        Route("/kb/update", kb_update, methods=["POST"]), Route("/kb/versions", kb_versions),
        Route("/kb/jobs", kb_jobs), Route("/kb/versions/{vid:int}/activate", kb_activate, methods=["POST"]),
        Route("/kb/rollback", kb_rollback, methods=["POST"]),
        Route("/tickets", tickets), Route("/tickets/{tid}", ticket),
        Route("/tickets/{tid}/status", ticket_status, methods=["POST"]),
        Route("/tickets/{tid}/assign", ticket_assign, methods=["POST"]),
        Route("/tickets/{tid}/reply", ticket_reply, methods=["POST"]),
        Route("/me", me), Route("/me", me_update, methods=["PATCH"]), Route("/me/password", me_password, methods=["POST"]),
        Route("/my/tickets", my_tickets), Route("/my/tickets", my_ticket_create, methods=["POST"]),
        Route("/my/tickets/{tid}", my_ticket), Route("/my/tickets/{tid}/messages", my_ticket_message, methods=["POST"]),
        Route("/my/tickets/{tid}/status", my_ticket_status, methods=["POST"]),
        Route("/my/tickets/{tid}/attachments", my_ticket_attachment, methods=["POST"]),
        Route("/my/notifications", my_notifications), Route("/my/history", my_history),
        Route("/kb/documents", kb_documents), Route("/kb/documents", kb_document_upload, methods=["POST"]),
        Route("/admin/clock", admin_clock), Route("/admin/clock", admin_clock_move, methods=["POST"]),
        Route("/admin/run-checks", admin_run_checks, methods=["POST"]),
        Route("/auth/config", auth_config), Route("/auth/register", register, methods=["POST"]),
        Route("/auth/login", login, methods=["POST"]), Route("/auth/logout", logout, methods=["POST"]),
        Route("/auth/forgot", forgot, methods=["POST"]), Route("/auth/reset", reset, methods=["POST"]),
        Route("/admin/users", admin_users), Route("/admin/users", admin_user_create, methods=["POST"]),
        Route("/admin/users/{uid}", admin_user_update, methods=["PATCH"]), Route("/admin/audit", audit),
        Route("/", index),
        Route("/escalations", escalations), Route("/monitoring", monitoring),
        Route("/admin/config", config_get), Route("/admin/config", config_patch, methods=["PATCH"]),
        Route("/admin/config/reload", config_reload, methods=["POST"]),
    ]

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        if not os.environ.get("SUPPORT_JWT_SECRET"):
            log.warning("SUPPORT_JWT_SECRET is not set: a random secret is used and everyone is signed out on restart")
        if P().cfg.get("app.simulated_clock"):
            log.warning("app.simulated_clock is ON: administrators can move time forward (demo installs only)")
        try:
            P().assistant()  # build/activate the initial KB version on first start
        except RuntimeError as exc:
            log.error("knowledge base not ready: %s", exc)
        if start_background and os.environ.get("SUPPORT_DISABLE_SCHEDULER") != "1":
            state["stop"] = P().start_background()
        try:
            yield
        finally:
            if state.get("stop"):
                state["stop"].set()
            if state["platform"]:
                state["platform"].queue.shutdown()

    return Starlette(routes=routes, lifespan=lifespan, max_body_size=MAX_BODY, middleware=[Middleware(SecurityHeaders)])


app = create_app()  # platform is built lazily on first request
