"""User accounts: registration, password sign-in, password reset, sign-out and
role management.

Security decisions (see docs/SECURITY_AND_UX_UPGRADE.md):

* Passwords are hashed with **scrypt** (``hashlib.scrypt``, a memory-hard KDF
  recommended by OWASP), with a random 16-byte salt per password. The stored
  string carries its own parameters (``scrypt$n$r$p$salt$hash``), so the cost can
  be raised later and old hashes are upgraded at the next successful sign-in.
  Plain-text passwords are never stored or logged.
* Sign-in failures always return the same message, and unknown accounts are
  checked against a dummy hash so response time doesn't reveal which emails exist.
  Repeated failures lock the account for a while.
* Public registration can only create **customer** accounts. Staff roles are
  given by an administrator, never chosen by the user, and nobody can change
  their own role.
* Reset tokens are random (256 bits), stored only as SHA-256 hashes, single use
  and short-lived. Resetting or changing a password signs the account out
  everywhere (``token_version`` is bumped).
* Sign-out revokes the current token (its ``jti``) until it would have expired.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
import smtplib
import unicodedata
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from email.message import EmailMessage
from pathlib import Path

from ..clock import Clock
from ..db import Database
from ..security.logging_setup import get_logger
from .rbac import ROLE_PERMISSIONS, AuthError

log = get_logger("accounts")

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    user_id TEXT PRIMARY KEY, email TEXT UNIQUE, name TEXT NOT NULL, phone TEXT,
    role TEXT NOT NULL, region TEXT NOT NULL DEFAULT 'global', language TEXT NOT NULL DEFAULT 'en',
    language_pref TEXT NOT NULL DEFAULT 'auto', agent_id TEXT, password_hash TEXT,
    status TEXT NOT NULL DEFAULT 'active', token_version INTEGER NOT NULL DEFAULT 0,
    failed_attempts INTEGER NOT NULL DEFAULT 0, locked_until TEXT, onboarded INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, last_login TEXT);
CREATE TABLE IF NOT EXISTS password_resets (
    token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL, used_at TEXT);
CREATE TABLE IF NOT EXISTS revoked_tokens (jti TEXT PRIMARY KEY, expires_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, to_addr TEXT NOT NULL,
    subject TEXT NOT NULL, body TEXT NOT NULL);
"""

LANG_PREFS = ("auto", "en", "hi", "hi-Latn", "es", "fr")
REGIONS = ("india", "global")
EMAIL_RX = re.compile(r"^[A-Za-z0-9._%+'-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}$")


def valid_name(name: str) -> bool:
    """Letters in any script (including combining marks such as Devanagari vowel signs),
    spaces and . ' - only."""
    if not (2 <= len(name) <= 80) or not any(ch.isalpha() for ch in name):
        return False
    return all(ch.isalpha() or unicodedata.category(ch).startswith("M") or ch in " .'-" for ch in name)

PHONE_RX = re.compile(r"^\+?[0-9][0-9 \-]{6,18}$")
COMMON_PASSWORDS = {"password123", "password1234", "1234567890", "qwerty12345", "iloveyou123", "welcome123",
                    "admin12345", "letmein123", "volt12345678", "abc1234567", "passw0rd123", "password@123"}
# fields a user may change about themselves; everything else (role, email, status, agent ID) is admin-only
SELF_EDITABLE = {"name", "phone", "region", "language_pref", "language", "onboarded"}
PROTECTED_FIELDS = {"role", "agent_id", "status", "user_id", "id", "email", "permissions", "token_version",
                    "password_hash", "is_admin", "admin"}


class ValidationError(ValueError):
    """Field-level problems, shown next to the form fields."""

    def __init__(self, errors: dict[str, str]):
        super().__init__("; ".join(f"{k}: {v}" for k, v in errors.items()))
        self.errors = errors


@dataclass
class LoginResult:
    account: dict
    token: str


# ------------------------------------------------------------------ hashing
def hash_password(password: str, n: int = 2 ** 15, r: int = 8, p: int = 1) -> str:
    salt = os.urandom(16)
    dk = hashlib.scrypt(password.encode(), salt=salt, n=n, r=r, p=p, maxmem=256 * 1024 * 1024, dklen=32)
    return "scrypt${}${}${}${}${}".format(n, r, p, base64.b64encode(salt).decode(), base64.b64encode(dk).decode())


def verify_password(password: str, stored: str | None) -> bool:
    try:
        algo, n, r, p, salt, expected = (stored or "").split("$")
        if algo != "scrypt":
            return False
        dk = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p),
                            maxmem=256 * 1024 * 1024, dklen=32)
        return hmac.compare_digest(dk, base64.b64decode(expected))
    except (ValueError, TypeError):
        return False


def _hash_cost(stored: str | None) -> int:
    try:
        return int((stored or "").split("$")[1])
    except (IndexError, ValueError):
        return 0


def password_problems(password: str, confirm: str | None = None, email: str = "", name: str = "",
                      min_length: int = 10) -> dict[str, str]:
    errors: dict[str, str] = {}
    pw = password or ""
    if len(pw) < min_length:
        errors["password"] = f"Use at least {min_length} characters."
    elif len(pw) > 128:
        errors["password"] = "Use at most 128 characters."
    elif not re.search(r"[^\W\d_]", pw) or not re.search(r"\d", pw):
        errors["password"] = "Use at least one letter and one number."
    elif pw.lower() in COMMON_PASSWORDS:
        errors["password"] = "This password is too common. Choose another."
    else:
        local = (email or "").split("@")[0].lower()
        parts = [w.lower() for w in (name or "").split() if len(w) >= 4]
        if (len(local) >= 4 and local in pw.lower()) or any(w in pw.lower() for w in parts):
            errors["password"] = "Don't use your name or email in your password."
    if confirm is not None and pw != confirm:
        errors["confirm_password"] = "The passwords don't match."
    return errors


# ------------------------------------------------------------------ mail
class Mailer:
    """Sends account emails. Uses SMTP when ``auth.smtp.host`` is configured;
    otherwise messages go to the outbox (database table + ``data/outbox.log``)
    so a local evaluator can read them with ``python scripts/accounts.py outbox``."""

    def __init__(self, db: Database, clock: Clock, cfg, data_dir: Path):
        self.db, self.clock, self.cfg, self.file = db, clock, cfg, Path(data_dir) / "outbox.log"

    def send(self, to: str, subject: str, body: str) -> None:
        smtp = self.cfg.get("auth.smtp", {}) or {}
        if smtp.get("host"):
            msg = EmailMessage()
            msg["From"], msg["To"], msg["Subject"] = smtp.get("sender", "no-reply@volt.example"), to, subject
            msg.set_content(body)
            try:
                with smtplib.SMTP(smtp["host"], int(smtp.get("port", 587)), timeout=15) as s:
                    if smtp.get("starttls", True):
                        s.starttls()
                    if os.environ.get("SUPPORT_SMTP_USER"):
                        s.login(os.environ["SUPPORT_SMTP_USER"], os.environ.get("SUPPORT_SMTP_PASSWORD", ""))
                    s.send_message(msg)
                return
            except (OSError, smtplib.SMTPException) as exc:
                log.error("SMTP send failed (%s); message kept in the outbox", exc.__class__.__name__)
        self.db.execute("INSERT INTO outbox(ts, to_addr, subject, body) VALUES (?,?,?,?)",
                        (self.clock.now().isoformat(), to, subject, body))
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            with self.file.open("a", encoding="utf-8") as f:
                f.write(f"--- {self.clock.now().isoformat()} to {to}\nSubject: {subject}\n\n{body}\n\n")
        except OSError:
            pass

    def latest(self, to: str | None = None, limit: int = 10) -> list[dict]:
        if to:
            return self.db.query("SELECT * FROM outbox WHERE to_addr=? ORDER BY id DESC LIMIT ?", (to.lower(), limit))
        return self.db.query("SELECT * FROM outbox ORDER BY id DESC LIMIT ?", (limit,))


# ------------------------------------------------------------------ accounts
class AccountService:
    def __init__(self, db: Database, clock: Clock, cfg, access, data_dir: Path):
        self.db, self.clock, self.cfg, self.access = db, clock, cfg, access
        with db.tx() as conn:
            conn.executescript(SCHEMA)
        self.mail = Mailer(db, clock, cfg, data_dir)
        self._dummy_hash = hash_password(secrets.token_hex(8), n=self._cost())
        access.token_validator = self.validate_token_claims

    def _cost(self) -> int:
        return int(self.cfg.get("auth.scrypt_n", 2 ** 15))

    def _now(self) -> datetime:
        return self.clock.now()

    # ---- reading ----
    def get(self, user_id: str) -> dict | None:
        return self.db.one("SELECT * FROM accounts WHERE user_id=?", (user_id,))

    def by_email(self, email: str) -> dict | None:
        return self.db.one("SELECT * FROM accounts WHERE email=?", ((email or "").strip().lower(),))

    def all(self) -> list[dict]:
        return self.db.query("SELECT * FROM accounts ORDER BY role, name")

    @staticmethod
    def public(a: dict | None) -> dict | None:
        """What the account owner, or an admin, may see. Never includes hashes or counters."""
        if not a:
            return None
        return {"id": a["user_id"], "name": a["name"], "email": a["email"] or "", "phone": a["phone"] or "",
                "role": a["role"], "region": a["region"], "language": a["language"],
                "language_pref": a["language_pref"], "agent_id": a["agent_id"], "status": a["status"],
                "onboarded": bool(a["onboarded"]), "created_at": a["created_at"], "last_login": a["last_login"],
                "has_password": bool(a["password_hash"])}

    # ---- seeding (config ``users``) ----
    def seed(self, users: list[dict]) -> int:
        """Create accounts for the sample users in settings.yaml if they don't exist yet.
        Their password comes from SUPPORT_DEMO_PASSWORD (hashed). Without it they have no
        password and must use "Forgot password" (or ``scripts/accounts.py set-password``)."""
        demo_pw = os.environ.get("SUPPORT_DEMO_PASSWORD")
        created = 0
        for u in users or []:
            if not u.get("id") or u.get("role") not in ROLE_PERMISSIONS:
                continue
            existing = self.get(u["id"])
            if existing:
                # a sample account first created without a password gets one once the variable is set
                if demo_pw and existing["email"] and not existing["password_hash"]:
                    self.db.execute("UPDATE accounts SET password_hash=? WHERE user_id=?",
                                    (hash_password(demo_pw, n=self._cost()), u["id"]))
                continue
            email = (u.get("email") or "").strip().lower() or None
            if email and self.by_email(email):
                continue
            now = self._now().isoformat()
            pw = hash_password(demo_pw, n=self._cost()) if demo_pw and email else None
            self.db.execute(
                "INSERT INTO accounts(user_id, email, name, phone, role, region, language, language_pref, agent_id, "
                "password_hash, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (u["id"], email, u.get("name") or "Guest customer", u.get("phone"), u["role"],
                 u.get("region") if u.get("region") in REGIONS else "global",
                 u.get("language") if u.get("language") in LANG_PREFS[1:] else "en", "auto",
                 u.get("agent_id"), pw, now, now))
            created += 1
        return created

    def retire(self, user_ids: list[str]) -> int:
        """Remove old sample accounts (config ``retired_users``) so nobody can sign in with them any more.
        Their tickets and logs stay; only the sign-in account goes."""
        keep = {u.get("id") for u in self.cfg.get("users", []) or []}
        gone = 0
        for uid in user_ids or []:
            if uid and uid not in keep and self.get(uid):
                self.db.execute("DELETE FROM accounts WHERE user_id=?", (uid,))
                self.access.audit("system", "account:retired", True, uid)
                gone += 1
        return gone

    # ---- registration ----
    def register(self, data: dict, actor_ip: str = "") -> dict:
        """Public sign-up. Always creates a customer account."""
        forbidden = sorted(k for k in data if k in PROTECTED_FIELDS - {"email"})
        if forbidden:
            self.access.audit("anonymous", "auth:register:privilege_escalation", False,
                              f"tried to set {', '.join(forbidden)} from {actor_ip}")
            raise AuthError("You can't choose a role or permissions when creating an account. "
                            "New accounts are customer accounts; staff access is given by an administrator.", 403)
        name = " ".join(str(data.get("name") or "").split())
        email = str(data.get("email") or "").strip().lower()
        phone = str(data.get("phone") or "").strip()
        region = str(data.get("region") or "global").lower()
        pref = str(data.get("language_pref") or "auto")
        errors: dict[str, str] = {}
        if not valid_name(name):
            errors["name"] = "Enter your full name using letters only."
        if not EMAIL_RX.match(email) or len(email) > 254:
            errors["email"] = "Enter a valid email address, like name@example.com."
        if phone and not PHONE_RX.match(phone):
            errors["phone"] = "Enter a phone number with 7 to 15 digits, or leave it empty."
        if region not in REGIONS:
            errors["region"] = "Choose India or Outside India."
        if pref not in LANG_PREFS:
            errors["language_pref"] = "Choose a language from the list."
        if not data.get("accept_terms"):
            errors["accept_terms"] = "Please accept the terms and privacy notice to continue."
        errors.update(password_problems(str(data.get("password") or ""), str(data.get("confirm_password") or ""),
                                        email, name, int(self.cfg.get("auth.min_password_length", 10))))
        if errors:
            raise ValidationError(errors)
        if self.by_email(email):
            raise ValidationError({"email": "An account with this email already exists. Sign in, or use "
                                            "\"Forgot password\" if you can't remember it."})
        uid = "u-" + uuid.uuid4().hex[:12]
        now = self._now().isoformat()
        ui_lang = pref if pref != "auto" else (data.get("ui_language") if data.get("ui_language") in LANG_PREFS[1:] else "en")
        try:
            self.db.execute(
                "INSERT INTO accounts(user_id, email, name, phone, role, region, language, language_pref, "
                "password_hash, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (uid, email, name, phone or None, "customer", region, ui_lang, pref,
                 hash_password(str(data["password"]), n=self._cost()), now, now))
        except Exception as exc:   # unique index race: two sign-ups with the same email at once
            if "UNIQUE" in str(exc):
                raise ValidationError({"email": "An account with this email already exists."}) from exc
            raise
        self.access.audit(uid, "auth:register", True, f"customer account from {actor_ip}")
        return self.get(uid)

    # ---- sign-in / sign-out ----
    def login(self, login: str, password: str, actor_ip: str = "") -> LoginResult:
        acc = self.by_email(login)
        generic = AuthError("Incorrect email or password.", 401)
        if not acc or not acc["password_hash"]:
            verify_password(password or "", self._dummy_hash)   # same work either way: no timing hint
            self.access.audit("anonymous", "auth:login", False, f"unknown or password-less account from {actor_ip}")
            raise generic
        now = self._now()
        if acc["locked_until"] and datetime.fromisoformat(acc["locked_until"]) > now:
            mins = max(1, int((datetime.fromisoformat(acc["locked_until"]) - now).total_seconds() // 60) + 1)
            self.access.audit(acc["user_id"], "auth:login", False, "account locked")
            raise AuthError(f"Too many failed attempts. Try again in {mins} minutes, or reset your password.", 429)
        if acc["status"] != "active":
            verify_password(password or "", self._dummy_hash)
            self.access.audit(acc["user_id"], "auth:login", False, "account disabled")
            raise AuthError("This account is disabled. Contact support.", 403)
        if not verify_password(password or "", acc["password_hash"]):
            fails = acc["failed_attempts"] + 1
            limit = int(self.cfg.get("auth.max_failed_logins", 5))
            locked = (now + timedelta(minutes=int(self.cfg.get("auth.lockout_minutes", 15)))).isoformat() \
                if fails >= limit else None
            self.db.execute("UPDATE accounts SET failed_attempts=?, locked_until=?, updated_at=? WHERE user_id=?",
                            (0 if locked else fails, locked, now.isoformat(), acc["user_id"]))
            self.access.audit(acc["user_id"], "auth:login", False, "wrong password" + (", account locked" if locked else ""))
            raise generic
        new_hash = hash_password(password, n=self._cost()) if _hash_cost(acc["password_hash"]) < self._cost() else None
        self.db.execute("UPDATE accounts SET failed_attempts=0, locked_until=NULL, last_login=?, updated_at=?"
                        + (", password_hash=?" if new_hash else "") + " WHERE user_id=?",
                        (now.isoformat(), now.isoformat()) + ((new_hash,) if new_hash else ()) + (acc["user_id"],))
        self.access.audit(acc["user_id"], "auth:login", True, f"from {actor_ip}")
        return LoginResult(self.get(acc["user_id"]), self.issue(acc["user_id"]))

    def issue(self, user_id: str) -> str:
        acc = self.get(user_id)
        from .rbac import Principal
        ttl = int(self.cfg.get("security.token_ttl_minutes", 480))
        return self.access.issue_token(Principal(acc["user_id"], acc["role"]), ttl,
                                       extra={"kind": "user", "ver": acc["token_version"], "jti": uuid.uuid4().hex})

    def logout(self, claims: dict) -> None:
        if claims.get("jti"):
            exp = datetime.fromtimestamp(int(claims.get("exp", 0))).isoformat()
            self.db.execute("INSERT OR IGNORE INTO revoked_tokens(jti, expires_at) VALUES (?,?)", (claims["jti"], exp))
        self.access.audit(claims.get("sub", "?"), "auth:logout", True, "")

    def validate_token_claims(self, claims: dict) -> str:
        """Called for every bearer token. Returns the account's *current* role from the
        database, so a role change or sign-out takes effect immediately."""
        if claims.get("jti") and self.db.one("SELECT 1 FROM revoked_tokens WHERE jti=?", (claims["jti"],)):
            raise AuthError("You have signed out. Please sign in again.", 401)
        if claims.get("kind") != "user":
            return claims.get("role")               # API-key tokens: role fixed by the key
        acc = self.get(claims.get("sub", ""))
        if not acc or acc["status"] != "active":
            raise AuthError("account not available", 401)
        if int(claims.get("ver", -1)) != int(acc["token_version"]):
            raise AuthError("Your session ended because your password changed. Please sign in again.", 401)
        return acc["role"]

    # ---- passwords ----
    def change_password(self, user_id: str, current: str, new: str, confirm: str) -> str:
        acc = self.get(user_id)
        if not acc or not verify_password(current or "", acc["password_hash"]):
            self.access.audit(user_id, "auth:change_password", False, "wrong current password")
            raise ValidationError({"current_password": "Your current password isn't correct."})
        errors = password_problems(new, confirm, acc["email"] or "", acc["name"],
                                   int(self.cfg.get("auth.min_password_length", 10)))
        if not errors and new == current:
            errors["password"] = "Choose a password you haven't used here before."
        if errors:
            raise ValidationError(errors)
        self._set_password(user_id, new)
        self.access.audit(user_id, "auth:change_password", True, "")
        return self.issue(user_id)

    def _set_password(self, user_id: str, new: str) -> None:
        self.db.execute("UPDATE accounts SET password_hash=?, token_version=token_version+1, failed_attempts=0, "
                        "locked_until=NULL, updated_at=? WHERE user_id=?",
                        (hash_password(new, n=self._cost()), self._now().isoformat(), user_id))

    def request_reset(self, email: str, base_url: str = "", actor_ip: str = "") -> None:
        """Always succeeds from the caller's point of view (no account enumeration)."""
        acc = self.by_email(email)
        if not acc or acc["status"] != "active":
            self.access.audit("anonymous", "auth:forgot_password", True, f"no matching account, from {actor_ip}")
            return
        token = secrets.token_urlsafe(32)
        now = self._now()
        ttl = int(self.cfg.get("auth.reset_token_minutes", 30))
        with self.db.tx() as conn:
            conn.execute("UPDATE password_resets SET used_at=? WHERE user_id=? AND used_at IS NULL",
                         (now.isoformat(), acc["user_id"]))     # only the newest link works
            conn.execute("INSERT INTO password_resets(token_hash, user_id, created_at, expires_at) VALUES (?,?,?,?)",
                         (hashlib.sha256(token.encode()).hexdigest(), acc["user_id"], now.isoformat(),
                          (now + timedelta(minutes=ttl)).isoformat()))
        link = f"{base_url.rstrip('/')}/#reset={token}"
        self.mail.send(acc["email"], "Reset your Volt Electronics Support password",
                       f"Hello {acc['name']},\n\nWe received a request to reset your password. Open this link within "
                       f"{ttl} minutes to choose a new one:\n\n{link}\n\nIf you didn't ask for this, ignore this email; "
                       f"your password stays the same.\n\nReset code (if the link doesn't open): {token}")
        self.access.audit(acc["user_id"], "auth:forgot_password", True, "reset link sent")

    def reset_password(self, token: str, new: str, confirm: str) -> dict:
        row = self.db.one("SELECT * FROM password_resets WHERE token_hash=?",
                          (hashlib.sha256((token or "").encode()).hexdigest(),))
        if not row or row["used_at"] or datetime.fromisoformat(row["expires_at"]) < self._now():
            raise ValidationError({"token": "This reset link is invalid or has expired. Request a new one."})
        acc = self.get(row["user_id"])
        errors = password_problems(new, confirm, acc["email"] or "", acc["name"],
                                   int(self.cfg.get("auth.min_password_length", 10)))
        if errors:
            raise ValidationError(errors)
        self._set_password(acc["user_id"], new)
        self.db.execute("UPDATE password_resets SET used_at=? WHERE token_hash=?",
                        (self._now().isoformat(), row["token_hash"]))
        self.access.audit(acc["user_id"], "auth:reset_password", True, "")
        return self.get(acc["user_id"])

    # ---- profile ----
    def update_self(self, user_id: str, changes: dict) -> dict:
        bad = sorted(k for k in changes if k in PROTECTED_FIELDS)
        if bad:
            self.access.audit(user_id, "account:privilege_escalation", False, f"tried to change {', '.join(bad)}")
            raise AuthError(f"You can't change {', '.join(bad)} yourself. An administrator manages roles and access.", 403)
        unknown = sorted(set(changes) - SELF_EDITABLE)
        if unknown:
            raise ValidationError({k: "This field can't be changed here." for k in unknown})
        acc = self.get(user_id)
        if not acc:
            raise KeyError("unknown user")
        errors, sets = {}, {}
        if "name" in changes:
            name = " ".join(str(changes["name"] or "").split())
            if not valid_name(name):
                errors["name"] = "Enter your full name using letters only."
            sets["name"] = name
        if "phone" in changes:
            phone = str(changes["phone"] or "").strip()
            if phone and not PHONE_RX.match(phone):
                errors["phone"] = "Enter a phone number with 7 to 15 digits, or leave it empty."
            sets["phone"] = phone or None
        if "region" in changes:
            if changes["region"] not in REGIONS:
                errors["region"] = "Choose India or Outside India."
            sets["region"] = changes["region"]
        if "language_pref" in changes:
            if changes["language_pref"] not in LANG_PREFS:
                errors["language_pref"] = "Choose a language from the list."
            sets["language_pref"] = changes["language_pref"]
            if changes["language_pref"] != "auto":
                sets["language"] = changes["language_pref"]
        if "language" in changes and "language_pref" not in changes:
            if changes["language"] not in LANG_PREFS[1:]:
                errors["language"] = "Choose a language from the list."
            sets["language"] = changes["language"]
        if "onboarded" in changes:
            sets["onboarded"] = 1 if changes["onboarded"] else 0
        if errors:
            raise ValidationError(errors)
        if sets:
            cols = ", ".join(f"{k}=?" for k in sets)
            self.db.execute(f"UPDATE accounts SET {cols}, updated_at=? WHERE user_id=?",
                            (*sets.values(), self._now().isoformat(), user_id))
            self.access.audit(user_id, "account:update_profile", True, ", ".join(sorted(sets)))
        return self.get(user_id)

    # ---- administration ----
    def admin_create(self, admin_id: str, data: dict, base_url: str = "") -> dict:
        role = data.get("role", "customer")
        if role not in ROLE_PERMISSIONS:
            raise ValidationError({"role": "Choose one of: " + ", ".join(ROLE_PERMISSIONS)})
        name = " ".join(str(data.get("name") or "").split())
        email = str(data.get("email") or "").strip().lower()
        errors = {}
        if not valid_name(name):
            errors["name"] = "Enter a full name using letters only."
        if not EMAIL_RX.match(email):
            errors["email"] = "Enter a valid email address."
        elif self.by_email(email):
            errors["email"] = "An account with this email already exists."
        if role == "agent" and not data.get("agent_id"):
            errors["agent_id"] = "Support agents need an agent ID from the routing settings (for example A1)."
        if errors:
            raise ValidationError(errors)
        uid = "u-" + uuid.uuid4().hex[:12]
        now = self._now().isoformat()
        self.db.execute(
            "INSERT INTO accounts(user_id, email, name, role, region, language, language_pref, agent_id, created_at, "
            "updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (uid, email, name, role, data.get("region") if data.get("region") in REGIONS else "global",
             data.get("language") if data.get("language") in LANG_PREFS[1:] else "en", "auto",
             data.get("agent_id"), now, now))
        self.access.audit(admin_id, "admin:create_user", True, f"{uid} as {role}")
        self.request_reset(email, base_url)          # the new user sets their own password from the email
        return self.get(uid)

    def admin_update(self, admin_id: str, user_id: str, changes: dict) -> dict:
        acc = self.get(user_id)
        if not acc:
            raise KeyError("unknown user")
        if user_id == admin_id and ("role" in changes or "status" in changes):
            self.access.audit(admin_id, "admin:update_user", False, "tried to change own role or status")
            raise AuthError("You can't change your own role or disable your own account. Ask another administrator.", 403)
        sets = {}
        if "role" in changes:
            if changes["role"] not in ROLE_PERMISSIONS:
                raise ValidationError({"role": "Choose one of: " + ", ".join(ROLE_PERMISSIONS)})
            if acc["role"] == "admin" and changes["role"] != "admin" and self._active_admins() <= 1:
                raise ValidationError({"role": "This is the last administrator account."})
            sets["role"] = changes["role"]
        if "status" in changes:
            if changes["status"] not in ("active", "disabled"):
                raise ValidationError({"status": "Use active or disabled."})
            sets["status"] = changes["status"]
        if "agent_id" in changes:
            sets["agent_id"] = changes["agent_id"] or None
        if not sets:
            return acc
        cols = ", ".join(f"{k}=?" for k in sets)
        # a role or status change ends the user's current sessions
        self.db.execute(f"UPDATE accounts SET {cols}, token_version=token_version+1, updated_at=? WHERE user_id=?",
                        (*sets.values(), self._now().isoformat(), user_id))
        self.access.audit(admin_id, "admin:update_user", True, f"{user_id}: " + ", ".join(f"{k}={v}" for k, v in sets.items()))
        return self.get(user_id)

    def _active_admins(self) -> int:
        return self.db.one("SELECT COUNT(*) AS n FROM accounts WHERE role='admin' AND status='active'")["n"]

    def purge_expired(self) -> None:
        now = self._now().isoformat()
        self.db.execute("DELETE FROM revoked_tokens WHERE expires_at < ?", (now,))
        self.db.execute("DELETE FROM password_resets WHERE expires_at < ?", (now,))
