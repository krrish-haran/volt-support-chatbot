"""Link validation for answers.

A URL taken from a source is shown to the customer only when it is
  verified  - an online check returned 2xx/3xx (when ``links.validate_online`` is on), or
  trusted   - its domain is on ``links.approved_domains`` (offline mode: not checked, but approved).
Everything else is removed from the answer and replaced with an honest note:
  restricted  - needs a sign-in / permission (Google Drive, Docs, private Discord threads ...)
  broken      - the online check failed
  unverified  - unknown domain, not checked
Results are cached for ``links.cache_hours``.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from urllib.parse import urlparse

URL_RX = re.compile(r"https?://[^\s<>\"')\]]+")
_cache: dict[str, tuple[float, str]] = {}
_lock = threading.Lock()


@dataclass
class LinkCheck:
    url: str
    status: str            # verified | trusted | restricted | broken | unverified

    @property
    def shown(self) -> bool:
        return self.status in ("verified", "trusted")


def _domain_match(host: str, domains: list[str]) -> bool:
    host = host.lower().split(":")[0]
    return any(host == d or host.endswith("." + d) for d in (x.lower() for x in domains))


def _online_check(url: str, timeout: float) -> bool:
    import requests
    try:
        r = requests.head(url, allow_redirects=True, timeout=timeout)
        if r.status_code in (405, 403):  # some hosts refuse HEAD
            r = requests.get(url, allow_redirects=True, timeout=timeout, stream=True)
        final = urlparse(r.url).netloc.lower()
        if "accounts.google.com" in final or "/login" in r.url:
            return False                  # redirected to a sign-in page: not accessible to the customer
        return r.status_code < 400
    except requests.RequestException:
        return False


def check(url: str, cfg) -> LinkCheck:
    url = url.rstrip(".,;:")
    lc = cfg.get("links", {}) or {}
    host = urlparse(url).netloc
    if any(re.search(p, url, re.I) for p in lc.get("restricted_patterns", [])):
        return LinkCheck(url, "restricted")
    ttl = float(lc.get("cache_hours", 24)) * 3600
    with _lock:
        hit = _cache.get(url)
        if hit and time.time() - hit[0] < ttl:
            return LinkCheck(url, hit[1])
    if lc.get("validate_online"):
        status = "verified" if _online_check(url, float(lc.get("timeout_seconds", 3))) else "broken"
    else:
        status = "trusted" if _domain_match(host, lc.get("approved_domains", [])) else "unverified"
    with _lock:
        _cache[url] = (time.time(), status)
    return LinkCheck(url, status)


def filter_links(text: str, cfg) -> tuple[str, list[LinkCheck]]:
    """Remove links that can't be shown; returns (text, checks of removed links)."""
    removed: list[LinkCheck] = []

    def repl(m: re.Match) -> str:
        c = check(m.group(0), cfg)
        if c.shown:
            return m.group(0)
        removed.append(c)
        return "[link removed]"

    out = URL_RX.sub(repl, text or "")
    out = re.sub(r"\(\s*\[link removed\]\s*\)", "[link removed]", out)
    return out, removed
