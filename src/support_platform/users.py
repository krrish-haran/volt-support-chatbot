"""User directory: profile data used to pre-fill tickets and choose the default
language and region. Profiles live in the ``accounts`` table (registration and the
admin user page); the sample ``users`` in settings.yaml are only seeds that are
created as accounts on first start."""
from __future__ import annotations

from .security.rbac import ROLE_PERMISSIONS, Principal


class UserDirectory:
    def __init__(self, cfg, accounts=None):
        self.cfg, self.accounts = cfg, accounts

    @staticmethod
    def _profile(a: dict) -> dict:
        return {"id": a["user_id"], "name": a["name"] if a["name"] != "Guest customer" else "",
                "email": a["email"] or "", "phone": a["phone"] or "", "role": a["role"], "region": a["region"],
                "language": a["language"], "language_pref": a["language_pref"], "agent_id": a["agent_id"],
                "status": a["status"], "onboarded": bool(a["onboarded"])}

    def all(self) -> list[dict]:
        if self.accounts is not None:
            return [self._profile(a) for a in self.accounts.all()]
        return [dict(u) for u in self.cfg.get("users", []) or [] if u.get("role") in ROLE_PERMISSIONS]

    def get(self, user_id: str) -> dict | None:
        if self.accounts is not None:
            a = self.accounts.get(user_id)
            return self._profile(a) if a else None
        return next((u for u in self.all() if u["id"] == user_id), None)

    def principal(self, user_id: str) -> Principal:
        u = self.get(user_id)
        if not u:
            raise KeyError("unknown user")
        return Principal(u["id"], u["role"])

    def public(self, u: dict) -> dict:
        keys = ("id", "name", "role", "region", "language", "language_pref", "agent_id", "onboarded")
        return {k: u.get(k) for k in keys if u.get(k) is not None} | {"email": u.get("email") or ""}
