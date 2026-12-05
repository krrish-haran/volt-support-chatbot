"""KB update orchestration: scheduling, retries (15/30/60 min), quality gate,
maintenance-window activation, post-activation health watch and auto-rollback.

``tick()`` is idempotent and is called by a background loop (``run_forever``) every
``knowledge_base.health_check.interval_seconds``; tests call it directly with a
FakeClock to simulate time.
"""
from __future__ import annotations

import os
import re
import threading
from datetime import datetime, time, timedelta

from ..clock import Clock
from ..db import Database, dumps
from ..monitoring.metrics import Metrics, _percentile
from ..rag.assistant import KnowledgeAssistant
from ..security.logging_setup import get_logger
from ..security.rbac import SYSTEM, AccessController, Principal
from .pipeline import KBPipeline
from .quality import QualityReport, evaluate, gate, load_eval_set
from .store import KBStore

log = get_logger("kb.manager")
DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def _hm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def in_window(now: datetime, window: dict) -> bool:
    start, end = _hm(window["start"]), _hm(window["end"])
    days = [d.lower()[:3] for d in window.get("days", DAYS)]
    t = now.time()
    if start <= end:
        return DAYS[now.weekday()] in days and start <= t < end
    # window crosses midnight: the day listed is the day the window starts
    if t >= start:
        return DAYS[now.weekday()] in days
    if t < end:
        return DAYS[(now.weekday() - 1) % 7] in days
    return False


class KBUpdateManager:
    def __init__(self, db: Database, clock: Clock, cfg, store: KBStore, pipeline: KBPipeline,
                 metrics: Metrics, access: AccessController, eval_path, health_probe=None):
        self.db, self.clock, self.cfg = db, clock, cfg
        self.store, self.pipeline, self.metrics, self.access = store, pipeline, metrics, access
        self.eval_path = eval_path
        self.health_probe = health_probe or self.default_probe
        self._lock = threading.Lock()

    # --------------------------------------------------------------- public
    def bootstrap(self) -> int | None:
        """First start only: build and activate an initial version (there is nothing
        to protect yet, so the maintenance window does not apply). Quality minimums still do."""
        if self.store.active_id() is not None:
            return self.store.active_id()
        report = self.pipeline.build_candidate("bootstrap")
        if report.candidate_version is None:
            return None
        q = self._evaluate(report.candidate_version)
        ok, why = gate(q, None, self.cfg)
        if not ok:
            self.store.set_status(report.candidate_version, "rejected", quality=q.to_dict(), notes=why)
            raise RuntimeError(f"initial knowledge base failed quality gate: {why}")
        self.store.set_status(report.candidate_version, "approved", quality=q.to_dict())
        self.store.activate(report.candidate_version, None)
        return report.candidate_version

    def request_update(self, principal: Principal, run_at: datetime | None = None) -> int:
        self.access.require(principal, "kb:update:run", "request KB update")
        return self._enqueue("manual", run_at or self.clock.now())

    def activate(self, principal: Principal, version_id: int) -> None:
        self.access.require(principal, "kb:activate", f"activate v{version_id}")
        if not in_window(self.clock.now(), self.cfg.get("knowledge_base.maintenance_window")):
            raise PermissionError("activation is only allowed inside the maintenance window")
        row = self.store.get(version_id)
        if not row or row["status"] != "approved":
            raise ValueError("only approved versions can be activated")
        self._activate(version_id)

    def rollback(self, principal: Principal, reason: str = "manual rollback") -> int | None:
        self.access.require(principal, "kb:rollback", reason)
        restored = self.store.rollback(reason)
        if restored:
            self.metrics.incr("kb_rollback", reason="manual")
        return restored

    KB_FOLDERS = ("faq", "policies", "product", "troubleshooting")
    KB_EXTENSIONS = (".md", ".txt", ".json", ".csv", ".pdf")

    def submit_document(self, principal: Principal, folder: str, filename: str, data: bytes) -> dict:
        """Add or replace a source document from the web app (KB editors and admins). The file only lands
        in the incoming folder: the next update validates it, detects duplicates, quarantines it if it's
        invalid or injected, and runs the quality gate before anything goes live."""
        self.access.require(principal, "kb:submit", f"submit {filename}")
        if any(ch in (filename or "") for ch in "/\\") or (filename or "").startswith("."):
            raise ValueError("use a plain file name without folders")
        name = (filename or "").strip()
        stem, ext = os.path.splitext(name.lower())
        if folder not in self.KB_FOLDERS and not (folder.startswith("translations/") and
                                                    folder.split("/", 1)[1] in ("hi", "hi-Latn", "es", "fr")):
            raise ValueError("choose a folder: " + ", ".join(self.KB_FOLDERS))
        if ext not in self.KB_EXTENSIONS and not name.lower().endswith(".meta.yaml"):
            raise ValueError("supported document types: " + ", ".join(self.KB_EXTENSIONS) + " (and .meta.yaml sidecars)")
        if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,100}", name.lower()) or ".." in name:
            raise ValueError("use a simple file name: letters, numbers, - _ and . only")
        max_mb = float(self.cfg.get("knowledge_base.max_upload_mb", 5))
        if not data or len(data) > max_mb * 1024 * 1024:
            raise ValueError(f"the file is empty or larger than {max_mb:g} MB")
        root = self.cfg.path("knowledge_base.incoming_dir").resolve()
        target = (root / folder / name).resolve()
        if root not in target.parents:
            raise ValueError("invalid folder")
        target.parent.mkdir(parents=True, exist_ok=True)
        replaced = target.exists()
        tmp = target.with_suffix(target.suffix + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, target)
        self.access.audit(principal.id, "kb:submit", True, f"{folder}/{name} ({'replaced' if replaced else 'new'}, {len(data)} bytes)")
        return {"path": f"{folder}/{name}", "replaced": replaced}

    def documents(self, version_id: int | None = None) -> list[dict]:
        vid = version_id or self.store.active_id()
        docs = self.store.manifest(vid).get("documents", {})
        out = []
        for doc_id, d in sorted(docs.items()):
            m = d.get("metadata", d)
            out.append({k: m.get(k) for k in ("doc_id", "title", "doc_type", "version", "product", "region",
                                               "access_level", "effective_date", "expiry_date", "language",
                                               "translation_of")} | {"doc_id": doc_id, "path": d.get("path"),
                                                                      "title": d.get("title") or m.get("title")})
        return out

    def jobs(self) -> list[dict]:
        return self.db.query("SELECT * FROM kb_jobs ORDER BY job_id DESC")

    # ----------------------------------------------------------------- tick
    def tick(self) -> list[str]:
        if not self._lock.acquire(blocking=False):
            return ["tick already running"]
        try:
            events: list[str] = []
            events += self._run_due_jobs()
            events += self._schedule_daily()
            events += self._activate_approved()
            events += self._health_watch()
            return events
        finally:
            self._lock.release()

    def run_forever(self, stop: threading.Event) -> None:
        while not stop.is_set():
            try:
                self.tick()
            except Exception:  # never let the loop die
                log.exception("KB manager tick failed")
            stop.wait(float(self.cfg.get("knowledge_base.health_check.interval_seconds", 30)))

    # ------------------------------------------------------------- internals
    def _enqueue(self, kind: str, run_at: datetime) -> int:
        now = self.clock.now().isoformat()
        with self.db.tx() as conn:
            cur = conn.execute("INSERT INTO kb_jobs(kind, status, attempt, run_at, created_at, updated_at) "
                               "VALUES (?,?,?,?,?,?)", (kind, "pending", 0, run_at.isoformat(), now, now))
            return cur.lastrowid

    def _schedule_daily(self) -> list[str]:
        sched = self.cfg.get("knowledge_base.schedule", {}) or {}
        if not sched.get("enabled", True):
            return []
        now = self.clock.now()
        due = datetime.combine(now.date(), _hm(sched.get("daily_time", "02:00")), tzinfo=now.tzinfo)
        kind = f"scheduled:{now.date().isoformat()}"
        if now >= due and not self.db.one("SELECT job_id FROM kb_jobs WHERE kind=?", (kind,)):
            active = self.db.one("SELECT job_id FROM kb_jobs WHERE status IN ('pending','running','retry_scheduled')")
            if active:
                # an update is already in flight (it will pick up the same changes); don't run two builds
                ts = now.isoformat()
                self.db.execute("INSERT INTO kb_jobs(kind, status, attempt, run_at, last_error, created_at, updated_at) "
                                "VALUES (?,?,?,?,?,?,?)", (kind, "skipped", 0, due.isoformat(),
                                                           f"job {active['job_id']} already active", ts, ts))
                return []
            jid = self._enqueue(kind, due)
            return [f"scheduled job {jid}"]
        return []

    def _run_due_jobs(self) -> list[str]:
        events = []
        now = self.clock.now()
        due = self.db.query("SELECT * FROM kb_jobs WHERE status IN ('pending','retry_scheduled') AND run_at<=? "
                            "ORDER BY job_id", (now.isoformat(),))
        for job in due[:1]:  # one build per tick: candidates are built against the current active version
            events.append(self._run_job(job))
        return events

    def _run_job(self, job: dict) -> str:
        jid = job["job_id"]
        self._job(jid, status="running")
        try:
            report = self.pipeline.build_candidate(f"job:{jid}")
            if report.candidate_version is None:
                self._job(jid, status="done", last_error=dumps({"result": "no_changes", **report.to_dict()}))
                return f"job {jid}: no changes"
            vid = report.candidate_version
            cand_q = self._evaluate(vid)
            active_id = self.store.active_id()     # the quality gate compares against what customers use now
            act_q = self._evaluate(active_id) if active_id else None
            ok, why = gate(cand_q, act_q, self.cfg)
            quality = {"candidate": cand_q.to_dict(), "active": act_q.to_dict() if act_q else None,
                       "decision": why, "build": report.to_dict()}
            if not ok:
                self.store.set_status(vid, "rejected", quality=quality, notes=why)
                self.pipeline.forget_files_of(vid)
                self.metrics.incr("kb_update_rejected")
                self._job(jid, status="rejected", candidate_version=vid, last_error=why)
                log.warning("KB candidate v%s rejected: %s", vid, why)
                return f"job {jid}: candidate v{vid} rejected ({why})"
            self.store.set_status(vid, "approved", quality=quality)
            self._job(jid, status="approved", candidate_version=vid)
            return f"job {jid}: candidate v{vid} approved, waiting for maintenance window"
        except Exception as exc:
            return self._handle_failure(job, exc)

    def _handle_failure(self, job: dict, exc: Exception) -> str:
        jid = job["job_id"]
        attempt = int(job["attempt"]) + 1
        delays = [float(d) for d in self.cfg.get("knowledge_base.retry_delays_minutes", [15, 30, 60])]
        self.metrics.incr("processing_failure", component="kb_update")
        err = f"{exc.__class__.__name__}: {exc}"
        if attempt <= len(delays):
            run_at = self.clock.now() + timedelta(minutes=delays[attempt - 1])
            self._job(jid, status="retry_scheduled", attempt=attempt, run_at=run_at.isoformat(), last_error=err)
            log.warning("KB job %s failed (attempt %s), retry at %s: %s", jid, attempt, run_at.isoformat(), err)
            return f"job {jid}: failed, retry {attempt} in {delays[attempt - 1]:g} min"
        self._job(jid, status="failed", attempt=attempt, last_error=err)
        log.error("KB job %s failed permanently after %s attempts: %s", jid, attempt, err)
        self.metrics.incr("kb_update_failed")
        return f"job {jid}: failed permanently"

    def _job(self, jid: int, **fields) -> None:
        fields["updated_at"] = self.clock.now().isoformat()
        sets = ", ".join(f"{k}=?" for k in fields)
        self.db.execute(f"UPDATE kb_jobs SET {sets} WHERE job_id=?", (*fields.values(), jid))

    def _evaluate(self, version_id: int) -> QualityReport:
        index = self.store.load_index(version_id)
        return evaluate(index, self.cfg, load_eval_set(self.eval_path), self.clock.now().date())

    def _activate_approved(self) -> list[str]:
        approved = self.db.query("SELECT version_id FROM kb_versions WHERE status='approved' ORDER BY version_id DESC")
        if not approved:
            return []
        if not in_window(self.clock.now(), self.cfg.get("knowledge_base.maintenance_window")):
            return []
        newest = approved[0]["version_id"]
        for older in approved[1:]:
            self.store.set_status(older["version_id"], "skipped", notes=f"superseded by approved v{newest}")
        self._activate(newest)
        return [f"activated v{newest}"]

    def _activate(self, version_id: int) -> None:
        watch = float(self.cfg.get("knowledge_base.health_check.watch_minutes", 5))
        deadline = (self.clock.now() + timedelta(minutes=watch)).isoformat()
        self.store.activate(version_id, deadline)
        self.metrics.incr("kb_activation", version=version_id)
        self.access.audit(SYSTEM.id, "kb:activate", True, f"v{version_id}")

    def _health_watch(self) -> list[str]:
        row = self.db.one("SELECT * FROM kb_versions WHERE status='active' AND health_deadline IS NOT NULL")
        if not row:
            return []
        vid = row["version_id"]
        now = self.clock.now()
        ok, detail = self._health_ok(row)
        if not ok:
            restored = self.store.rollback(f"health check failed: {detail}")
            self.metrics.incr("kb_rollback", reason="health_check")
            self.access.audit(SYSTEM.id, "kb:rollback", True, f"v{vid} -> v{restored}: {detail}")
            return [f"health check failed for v{vid} ({detail}); rolled back to v{restored}"]
        if now >= datetime.fromisoformat(row["health_deadline"]):
            self.db.execute("UPDATE kb_versions SET health_deadline=NULL WHERE version_id=?", (vid,))
            return [f"v{vid} passed the health watch and is stable"]
        return []

    def _health_ok(self, row: dict) -> tuple[bool, str]:
        try:
            ok, detail = self.health_probe(row["version_id"])
        except Exception as exc:
            return False, f"probe error {exc.__class__.__name__}: {exc}"
        if not ok:
            return False, detail
        since = datetime.fromisoformat(row["activated_at"])
        outcomes = self.metrics.values("request_outcome", since)
        hc = self.cfg.get("knowledge_base.health_check", {})
        if len(outcomes) >= 5 and sum(outcomes) / len(outcomes) < float(hc.get("min_success_rate", 0.95)):
            return False, f"success rate {sum(outcomes) / len(outcomes):.2f} below minimum"
        lat = self.metrics.values("chat_latency_ms", since)
        if len(lat) >= 5 and _percentile(lat, 95) > float(hc.get("max_p95_latency_ms", 3000)):
            return False, f"p95 latency {_percentile(lat, 95):.0f}ms above maximum"
        return True, "ok"

    def default_probe(self, version_id: int) -> tuple[bool, str]:
        index = self.store.load_index(version_id)
        assistant = KnowledgeAssistant(index, self.cfg)
        cases = [c for c in load_eval_set(self.eval_path) if c.get("expect_doc")][:3]
        answered = 0
        for c in cases:
            res = assistant.answer(c["question"], Principal("health-probe", c.get("role", "customer")),
                                   self.clock.now().date(), region=c.get("region"))
            answered += res.status == "answered"
        if cases and answered == 0:
            return False, "probe questions returned no answers"
        return True, "ok"
