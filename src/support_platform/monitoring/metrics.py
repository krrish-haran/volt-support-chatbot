"""Monitoring: latency, failures, retrieval confidence, escalations.

Metrics are persisted to SQLite (``metrics`` table) so the dashboard, the KB
post-activation health check and alerting all read the same source.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from datetime import datetime, timedelta

from ..clock import Clock
from ..db import Database, dumps
from ..security.logging_setup import get_logger

log = get_logger("monitoring")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round(pct / 100 * (len(s) - 1)))))
    return s[k]


class Metrics:
    def __init__(self, db: Database, clock: Clock):
        self.db, self.clock = db, clock

    def record(self, name: str, value: float, **labels) -> None:
        self.db.execute("INSERT INTO metrics(ts, name, value, labels) VALUES (?,?,?,?)",
                        (self.clock.now().isoformat(), name, float(value), dumps(labels)))

    def incr(self, name: str, **labels) -> None:
        self.record(name, 1.0, **labels)

    @contextmanager
    def timer(self, name: str, **labels):
        start = time.perf_counter()
        ok = True
        try:
            yield
        except Exception:
            ok = False
            raise
        finally:
            self.record(name, (time.perf_counter() - start) * 1000.0, ok=ok, **labels)
            self.record("request_outcome", 1.0 if ok else 0.0, component=name)

    def values(self, name: str, since: datetime | None = None) -> list[float]:
        if since is None:
            rows = self.db.query("SELECT value FROM metrics WHERE name=?", (name,))
        else:
            rows = self.db.query("SELECT value FROM metrics WHERE name=? AND ts>=?", (name, since.isoformat()))
        return [r["value"] for r in rows]

    def summary(self, window_minutes: int = 60, thresholds: dict | None = None) -> dict:
        since = self.clock.now() - timedelta(minutes=window_minutes)
        lat = self.values("chat_latency_ms", since)
        outcomes = self.values("request_outcome", since)
        conf = self.values("retrieval_confidence", since)
        esc = self.values("escalation", since)
        conversations = self.values("chat_turn", since)
        failures = self.values("processing_failure", since)
        failure_rate = (outcomes.count(0.0) / len(outcomes)) if outcomes else 0.0
        low_conf_rate = (sum(1 for c in conf if c < 0.3) / len(conf)) if conf else 0.0
        esc_rate = (len(esc) / len(conversations)) if conversations else 0.0
        out = {
            "window_minutes": window_minutes,
            "requests": len(outcomes),
            "latency_ms": {"p50": round(_percentile(lat, 50), 1), "p95": round(_percentile(lat, 95), 1),
                           "max": round(max(lat), 1) if lat else 0.0},
            "failure_rate": round(failure_rate, 3),
            "processing_failures": len(failures),
            "retrieval_confidence": {"mean": round(sum(conf) / len(conf), 3) if conf else None,
                                     "low_confidence_rate": round(low_conf_rate, 3)},
            "escalations": len(esc),
            "escalation_rate": round(esc_rate, 3),
            "alerts": [],
        }
        t = thresholds or {}
        if out["failure_rate"] > t.get("alert_failure_rate", 1):
            out["alerts"].append("failure_rate_high")
        if out["latency_ms"]["p95"] > t.get("alert_p95_latency_ms", 1e12):
            out["alerts"].append("latency_p95_high")
        if conf and low_conf_rate > t.get("alert_low_confidence_rate", 1):
            out["alerts"].append("low_retrieval_confidence")
        if conversations and esc_rate > t.get("alert_escalation_rate", 1):
            out["alerts"].append("escalation_rate_high")
        for a in out["alerts"]:
            log.warning("ALERT %s", a)
        return out
