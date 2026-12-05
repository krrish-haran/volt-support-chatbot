"""KB version store. Every KB build is an immutable snapshot directory:

    data/kb_versions/v<N>/manifest.json   documents + metadata in this version
    data/kb_versions/v<N>/index/          chunks + embeddings

Version lifecycle:
    candidate -> rejected                (quality gate failed)
    candidate -> approved -> active      (activated in maintenance window)
    active    -> rolled_back             (health check failed / manual rollback)
    active    -> superseded              (a newer version became active)
    failed                               (build failed after all retries)
Exactly one version is ``active``. Rollback re-activates the most recent
previously-approved version (``superseded``), so it is O(1): no rebuild.
"""
from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path

from ..clock import Clock
from ..db import Database, dumps, loads
from ..rag.index import VectorIndex
from ..security.logging_setup import get_logger

log = get_logger("kb.store")


class KBStore:
    def __init__(self, db: Database, clock: Clock, root: Path):
        self.db, self.clock = db, clock
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._cache: dict[int, VectorIndex] = {}
        self._lock = threading.RLock()
        self._listeners: list = []

    def on_activate(self, fn) -> None:
        self._listeners.append(fn)

    def snapshot_dir(self, version_id: int) -> Path:
        return self.root / f"v{version_id}"

    def create_version(self, manifest: dict, index: VectorIndex, created_by: str,
                       parent: int | None, notes: str = "") -> int:
        with self.db.tx() as conn:
            cur = conn.execute(
                "INSERT INTO kb_versions(created_at, created_by, status, parent_version, snapshot_path, notes) "
                "VALUES (?,?,?,?,?,?)",
                (self.clock.now().isoformat(), created_by, "building", parent, "", notes))
            vid = cur.lastrowid
        d = self.snapshot_dir(vid)
        tmp = d.with_suffix(".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        try:
            index.save(tmp / "index")
            manifest = dict(manifest, version_id=vid, parent_version=parent)
            (tmp / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            tmp.rename(d)  # atomic publish of the snapshot
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            self.db.execute("UPDATE kb_versions SET status='failed', notes=? WHERE version_id=?",
                            ("snapshot write failed", vid))
            raise
        self.db.execute("UPDATE kb_versions SET status='candidate', snapshot_path=? WHERE version_id=?",
                        (str(d), vid))
        return vid

    def manifest(self, version_id: int | None) -> dict:
        if version_id is None:
            return {"documents": {}}
        return json.loads((self.snapshot_dir(version_id) / "manifest.json").read_text(encoding="utf-8"))

    def load_index(self, version_id: int) -> VectorIndex:
        with self._lock:
            if version_id not in self._cache:
                self._cache[version_id] = VectorIndex.load(self.snapshot_dir(version_id) / "index")
            return self._cache[version_id]

    def get(self, version_id: int) -> dict | None:
        row = self.db.one("SELECT * FROM kb_versions WHERE version_id=?", (version_id,))
        if row:
            row["quality"] = loads(row.get("quality"), None)
        return row

    def list(self) -> list[dict]:
        rows = self.db.query("SELECT * FROM kb_versions ORDER BY version_id DESC")
        for r in rows:
            r["quality"] = loads(r.get("quality"), None)
        return rows

    def active(self) -> dict | None:
        return self.db.one("SELECT * FROM kb_versions WHERE status='active' ORDER BY version_id DESC LIMIT 1")

    def active_id(self) -> int | None:
        row = self.active()
        return row["version_id"] if row else None

    def base_id(self) -> int | None:
        """The version a new candidate is built on: the newest version that is a candidate (built, being
        evaluated), approved (waiting for the maintenance window) or active. Building on the active version alone would drop an approved-but-not-yet-
        activated update when a second update is built before the window."""
        row = self.db.one("SELECT version_id FROM kb_versions WHERE status IN ('candidate','approved','active') "
                          "ORDER BY version_id DESC LIMIT 1")
        return row["version_id"] if row else None

    def set_status(self, version_id: int, status: str, **fields) -> None:
        sets = ["status=?"] + [f"{k}=?" for k in fields]
        vals = [status] + [dumps(v) if isinstance(v, (dict, list)) else v for v in fields.values()]
        self.db.execute(f"UPDATE kb_versions SET {', '.join(sets)} WHERE version_id=?", (*vals, version_id))

    def activate(self, version_id: int, health_deadline: str | None) -> None:
        row = self.get(version_id)
        if not row or row["status"] not in ("approved", "superseded", "rolled_back", "candidate"):
            raise ValueError(f"version {version_id} cannot be activated from status {row and row['status']}")
        self.load_index(version_id)  # fail before switching if the snapshot is unreadable
        now = self.clock.now().isoformat()
        with self.db.tx() as conn:
            conn.execute("UPDATE kb_versions SET status='superseded', health_deadline=NULL WHERE status='active'")
            conn.execute("UPDATE kb_versions SET status='active', activated_at=?, health_deadline=? WHERE version_id=?",
                         (now, health_deadline, version_id))
        log.info("KB version %s activated", version_id)
        for fn in self._listeners:
            fn(version_id)

    def rollback(self, reason: str) -> int | None:
        """Deactivate the active version and restore the previous good one."""
        current = self.active()
        if not current:
            return None
        prev = self.db.one("SELECT version_id FROM kb_versions WHERE status='superseded' AND version_id<? "
                           "ORDER BY version_id DESC LIMIT 1", (current["version_id"],))
        if not prev:
            log.error("rollback requested but no previous version exists")
            return None
        with self.db.tx() as conn:
            conn.execute("UPDATE kb_versions SET status='rolled_back', health_deadline=NULL, notes=? WHERE version_id=?",
                         (reason, current["version_id"]))
            conn.execute("UPDATE kb_versions SET status='active', activated_at=?, health_deadline=NULL WHERE version_id=?",
                         (self.clock.now().isoformat(), prev["version_id"]))
        log.warning("KB rolled back from v%s to v%s: %s", current["version_id"], prev["version_id"], reason)
        for fn in self._listeners:
            fn(prev["version_id"])
        return prev["version_id"]
