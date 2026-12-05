"""Authentication + role-based access control + audit trail.

Roles (least privilege):
  customer   - chat, upload own files, read public KB
  agent      - + read internal KB, manage tickets
  kb_editor  - + submit KB documents, trigger KB updates
  admin      - + approve/activate/rollback KB versions, change config, read audit

API keys come from the SUPPORT_API_KEYS env var: "key1:role:principal,key2:role:principal".
Keys are kept only as SHA-256 hashes and compared in constant time. Signed
short-lived bearer tokens (HMAC via PyJWT) are issued from a valid key.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from dataclasses import dataclass
from datetime import timedelta

import jwt

from ..clock import Clock, FakeClock
from ..db import Database, dumps

ROLE_PERMISSIONS: dict[str, set[str]] = {
    "customer": {"chat", "upload", "kb:read:public", "tickets:self"},
    "agent": {"chat", "upload", "kb:read:public", "kb:read:internal", "tickets:read", "tickets:write", "monitoring:read"},
    "kb_editor": {"chat", "kb:read:public", "kb:read:internal", "kb:submit", "kb:update:run", "kb:versions:read",
                  "monitoring:read"},
    "admin": {"*"},
}
# document access levels -> which role may read them
ACCESS_LEVEL_ROLES = {
    "public": {"customer", "agent", "kb_editor", "admin"},
    "internal": {"agent", "kb_editor", "admin"},
    "restricted": {"admin"},
}


class AuthError(Exception):
    """Raised for unauthenticated (401) or unauthorised (403) requests."""

    def __init__(self, message: str, status: int = 403):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Principal:
    id: str
    role: str

    def can(self, permission: str) -> bool:
        perms = ROLE_PERMISSIONS.get(self.role, set())
        return "*" in perms or permission in perms

    def can_read_level(self, level: str) -> bool:
        return self.role in ACCESS_LEVEL_ROLES.get(level or "public", set())


SYSTEM = Principal("system-scheduler", "admin")


class AccessController:
    def __init__(self, db: Database, clock: Clock, keys_spec: str | None = None, secret: str | None = None):
        self.db, self.clock = db, clock
        # sign-in lifetimes follow wall-clock time, so moving the demo clock forward never signs people out;
        # tests that pass a FakeClock control both
        self.token_clock = clock if isinstance(clock, FakeClock) else Clock()
        self._keys: dict[str, Principal] = {}
        spec = keys_spec if keys_spec is not None else os.environ.get("SUPPORT_API_KEYS", "")
        for item in filter(None, (s.strip() for s in spec.split(","))):
            key, role, principal = (item.split(":") + ["", ""])[:3]
            if role not in ROLE_PERMISSIONS:
                raise ValueError(f"unknown role in SUPPORT_API_KEYS: {role}")
            self._keys[self._hash(key)] = Principal(principal or role, role)
        self.token_validator = None   # set by AccountService: checks revocation and returns the current role
        self._secret = secret or os.environ.get("SUPPORT_JWT_SECRET") or secrets.token_hex(32)
        if len(self._secret.encode()) < 32:
            raise ValueError("SUPPORT_JWT_SECRET must be at least 32 bytes")

    @staticmethod
    def _hash(key: str) -> str:
        return hashlib.sha256(key.encode()).hexdigest()

    def authenticate_key(self, api_key: str | None) -> Principal:
        if not api_key:
            raise AuthError("missing credentials", 401)
        h = self._hash(api_key)
        for stored, principal in self._keys.items():
            if hmac.compare_digest(stored, h):
                return principal
        self.audit("anonymous", "authenticate", False, "invalid api key")
        raise AuthError("invalid credentials", 401)

    def issue_token(self, principal: Principal, ttl_minutes: int = 480, extra: dict | None = None) -> str:
        now = self.token_clock.now()
        payload = {"sub": principal.id, "role": principal.role, "iat": int(now.timestamp()),
                   "exp": int((now + timedelta(minutes=ttl_minutes)).timestamp())}
        payload.update(extra or {"kind": "key"})
        return jwt.encode(payload, self._secret, algorithm="HS256")

    def token_claims(self, token: str) -> dict:
        try:
            payload = jwt.decode(token, self._secret, algorithms=["HS256"],
                                 # times are checked below against our own clock (simulated in tests and demos)
                                 options={"verify_exp": False, "verify_iat": False, "verify_nbf": False})
        except jwt.PyJWTError as exc:
            raise AuthError(f"invalid token: {exc.__class__.__name__}", 401) from exc
        if payload.get("exp", 0) < self.token_clock.now().timestamp():
            raise AuthError("Your sign-in has expired. Please sign in again.", 401)
        return payload

    def authenticate_token(self, token: str) -> Principal:
        payload = self.token_claims(token)
        # account tokens: the role is read from the database on every request, so a role
        # change, a disabled account or a sign-out applies immediately and a token can't
        # carry more rights than the account has now
        role = self.token_validator(payload) if self.token_validator else payload.get("role")
        if role not in ROLE_PERMISSIONS:
            raise AuthError("invalid role", 401)
        return Principal(payload["sub"], role)

    def require(self, principal: Principal | None, permission: str, detail: str = "") -> Principal:
        if principal is None:
            self.audit("anonymous", permission, False, detail)
            raise AuthError("authentication required", 401)
        allowed = principal.can(permission)
        self.audit(principal.id, permission, allowed, detail)
        if not allowed:
            raise AuthError(f"role '{principal.role}' may not perform '{permission}'", 403)
        return principal

    def audit(self, actor: str, action: str, allowed: bool, detail: str = "") -> None:
        from .masking import mask_text
        self.db.execute("INSERT INTO audit_log(ts, actor, action, allowed, detail) VALUES (?,?,?,?,?)",
                        (self.clock.now().isoformat(), actor, action, int(allowed), mask_text(detail)))

    def audit_log(self, limit: int = 100) -> list[dict]:
        return self.db.query("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,))


__all__ = ["AccessController", "AuthError", "Principal", "SYSTEM", "ROLE_PERMISSIONS", "dumps"]
