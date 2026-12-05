"""Incremental KB build: scan -> detect changes -> validate/quarantine ->
deduplicate -> chunk only changed docs -> build candidate snapshot."""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

from ..clock import Clock
from ..db import Database, dumps
from ..rag.embeddings import make_embedder
from ..rag.index import VectorIndex
from ..security.logging_setup import get_logger
from .documents import Chunk, chunk_document, recursive_chunk_document, file_sha256, jaccard, shingles
from .store import KBStore
from .validation import validate_file

log = get_logger("kb.pipeline")


@dataclass
class BuildReport:
    candidate_version: int | None = None
    parent_version: int | None = None
    added: list[str] = field(default_factory=list)
    modified: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    duplicates: list[dict] = field(default_factory=list)
    quarantined: list[dict] = field(default_factory=list)
    sanitized: list[dict] = field(default_factory=list)
    reprocessed_files: list[str] = field(default_factory=list)
    conflicts: list[dict] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.modified or self.removed)

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


class KBPipeline:
    def __init__(self, db: Database, clock: Clock, store: KBStore, cfg, quarantine_dir: Path):
        self.db, self.clock, self.store, self.cfg = db, clock, store, cfg
        self.quarantine_dir = quarantine_dir
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)
        # dense vectors are cached next to the quarantine folder (data dir), so a KB update re-embeds only
        # new or changed chunks
        self.embedder_factory = lambda: make_embedder(cfg.get("embeddings.provider", "hybrid"),
                                                      cfg.get("embeddings.model_name"),
                                                      float(cfg.get("embeddings.dense_weight", 0.65)),
                                                      quarantine_dir.parent / "embedding_cache.npz")

    # ------------------------------------------------------------------ scan
    def _scan(self, root: Path) -> dict[str, tuple[Path, str]]:
        files: dict[str, tuple[Path, str]] = {}
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.name.endswith(".meta.yaml") or p.name.startswith("."):
                continue
            data = p.read_bytes()
            side = p.with_name(p.name + ".meta.yaml")
            h = file_sha256(data + (side.read_bytes() if side.exists() else b""))
            files[p.relative_to(root).as_posix()] = (p, h)
        return files

    def _quarantine(self, rel: str, path: Path, reason: str) -> dict:
        ts = self.clock.now().strftime("%Y%m%dT%H%M%S")
        dest = self.quarantine_dir / f"{ts}__{rel.replace('/', '__')}"
        try:
            shutil.copy2(path, dest)
        except OSError:
            dest = Path("")
        self.db.execute("INSERT INTO kb_quarantine(path, reason, stored_path, created_at) VALUES (?,?,?,?)",
                        (rel, reason, str(dest), self.clock.now().isoformat()))
        log.warning("quarantined %s: %s", rel, reason)
        return {"path": rel, "reason": reason}

    # ----------------------------------------------------------------- build
    def build_candidate(self, created_by: str) -> BuildReport:
        """Build a candidate version from the incoming folder.

        Base version: the NEWEST approved-or-active version (``KBStore.base_id``), not just the active one - two
        approved updates before one maintenance window must both end up in the version that is activated.
        Unchanged files are judged against the files recorded in the BASE version's manifest (not a global table),
        so after a rollback the documents of the rolled-back version are seen as new and re-ingested.
        Two files claiming the same doc_id are a conflict: both are quarantined and reported; neither overwrites
        the other (the last approved content of that document, if any, stays as it was)."""
        cfg = self.cfg
        root = cfg.path("knowledge_base.incoming_dir")
        root.mkdir(parents=True, exist_ok=True)
        parent = self.store.base_id()
        parent_manifest = self.store.manifest(parent)
        parent_docs: dict = parent_manifest.get("documents", {})
        parent_files: dict = parent_manifest.get("files") or {
            d["path"]: {"hash": d.get("file_hash"), "status": "indexed", "doc_id": doc_id}
            for doc_id, d in parent_docs.items()}
        parent_chunks: dict[str, list[Chunk]] = {}
        if parent is not None:
            for c in self.store.load_index(parent).chunks:
                parent_chunks.setdefault(c.doc_id, []).append(c)

        known = {r["path"]: r for r in self.db.query("SELECT * FROM kb_files")}
        scanned = self._scan(root)
        report = BuildReport(parent_version=parent)
        new_docs = {k: dict(v) for k, v in parent_docs.items()}
        changed_chunks: dict[str, list[Chunk]] = {}
        file_updates: list[tuple] = []
        files_out: dict[str, dict] = {}
        now = self.clock.now().isoformat()
        hashes = {d["content_hash"]: doc_id for doc_id, d in parent_docs.items()}
        path_to_doc = {d["path"]: doc_id for doc_id, d in parent_docs.items()}

        # pass 1: decide which files changed, validate them
        claims: dict[str, list[str]] = {}            # doc_id -> files that claim it (unchanged + changed)
        changed: list[tuple] = []
        for rel, (path, fhash) in scanned.items():
            pf = parent_files.get(rel)
            if pf and pf.get("hash") == fhash:
                report.unchanged.append(rel)
                files_out[rel] = dict(pf)
                if pf.get("status") == "indexed" and pf.get("doc_id"):
                    claims.setdefault(pf["doc_id"], []).append(rel)
                continue  # incremental: untouched files are never re-parsed
            prev = known.get(rel)
            if not pf and prev and prev["file_hash"] == fhash and prev["status"] in ("rejected", "quarantined", "conflict"):
                # rejected by the quality gate or quarantined before, and not changed since: not retried every run
                report.unchanged.append(rel)
                files_out[rel] = {"hash": fhash, "status": prev["status"], "doc_id": prev["doc_id"]}
                continue
            report.reprocessed_files.append(rel)
            res = validate_file(path, root, cfg.get("knowledge_base.allowed_extensions"),
                                float(cfg.get("knowledge_base.max_file_mb", 20)),
                                float(cfg.get("knowledge_base.injection_quarantine_ratio", 0.5)))
            if not res.ok:
                report.quarantined.append(self._quarantine(rel, path, res.reason))
                file_updates.append((rel, fhash, path.stat().st_mtime, None, "quarantined", now))
                files_out[rel] = {"hash": fhash, "status": "quarantined", "doc_id": None}
                continue
            claims.setdefault(res.document.doc_id, []).append(rel)
            changed.append((rel, path, fhash, res))

        # same doc_id in two files present at the same time: a conflict, never a silent overwrite
        conflicted = {doc_id: sorted(set(rels)) for doc_id, rels in claims.items() if len(set(rels)) > 1}
        for doc_id, rels in conflicted.items():
            report.conflicts.append({"doc_id": doc_id, "files": rels})
            for rel in rels:
                path, fhash = scanned[rel]
                report.quarantined.append(self._quarantine(
                    rel, path, f"doc_id conflict: {doc_id} is also claimed by {', '.join(r for r in rels if r != rel)}"))
                file_updates.append((rel, fhash, path.stat().st_mtime, doc_id, "conflict", now))
                files_out[rel] = {"hash": fhash, "status": "conflict", "doc_id": doc_id}
            log.error("doc_id conflict %s between %s - both quarantined, the document is left unchanged", doc_id, rels)

        # pass 2: index the changed, non-conflicting files
        for rel, path, fhash, res in changed:
            doc = res.document
            if doc.doc_id in conflicted:
                continue
            if res.removed_injections:
                report.sanitized.append({"path": rel, "removed": len(res.removed_injections)})
            chash = doc.content_hash
            # exact duplicate of a *different* document (same content, other id/path)
            dup_of = hashes.get(chash)
            if dup_of and dup_of != doc.doc_id and dup_of in new_docs and self._same_scope(
                    new_docs[dup_of]["metadata"], doc.metadata):
                report.duplicates.append({"path": rel, "duplicate_of": dup_of, "kind": "exact"})
                file_updates.append((rel, fhash, path.stat().st_mtime, dup_of, "duplicate", now))
                files_out[rel] = {"hash": fhash, "status": "duplicate", "doc_id": dup_of}
                continue
            # same doc, same content (e.g. file touched / re-saved): nothing to do
            if doc.doc_id in new_docs and new_docs[doc.doc_id]["content_hash"] == chash \
                    and new_docs[doc.doc_id]["metadata"] == doc.metadata:
                report.unchanged.append(rel)
                new_docs[doc.doc_id]["path"], new_docs[doc.doc_id]["file_hash"] = rel, fhash
                file_updates.append((rel, fhash, path.stat().st_mtime, doc.doc_id, "indexed", now))
                files_out[rel] = {"hash": fhash, "status": "indexed", "doc_id": doc.doc_id}
                continue
            # near-duplicate: different doc id, almost the same text, and identical scoping metadata
            sh = shingles(doc.text)
            near = None
            for other_id, other in new_docs.items():
                if other_id == doc.doc_id:
                    continue
                if self._same_scope(other["metadata"], doc.metadata) and jaccard(sh, set(other.get("shingles", []))) >= float(
                        cfg.get("knowledge_base.near_duplicate_threshold", 0.92)):
                    near = other_id
                    break
            if near:
                report.duplicates.append({"path": rel, "duplicate_of": near, "kind": "near"})
                file_updates.append((rel, fhash, path.stat().st_mtime, near, "duplicate", now))
                files_out[rel] = {"hash": fhash, "status": "duplicate", "doc_id": near}
                continue
            revision = int(new_docs.get(doc.doc_id, {}).get("revision", 0)) + 1
            (report.modified if doc.doc_id in new_docs else report.added).append(doc.doc_id)
            if str(cfg.get("knowledge_base.chunk_strategy", "paragraph")) == "recursive":
                chunks = recursive_chunk_document(doc, int(cfg.get("knowledge_base.chunk_size_chars", 1000)),
                                                  int(cfg.get("knowledge_base.chunk_overlap_chars", 150)))
            else:
                chunks = chunk_document(doc, int(cfg.get("knowledge_base.chunk_size_words", 180)),
                                        int(cfg.get("knowledge_base.chunk_overlap_words", 30)))
            changed_chunks[doc.doc_id] = chunks
            new_docs[doc.doc_id] = {"path": rel, "revision": revision, "content_hash": chash,
                                    "file_hash": fhash, "metadata": doc.metadata, "title": doc.title,
                                    "shingles": sorted(sh)[:4000]}
            hashes[chash] = doc.doc_id
            file_updates.append((rel, fhash, path.stat().st_mtime, doc.doc_id, "indexed", now))
            files_out[rel] = {"hash": fhash, "status": "indexed", "doc_id": doc.doc_id}

        gone = set(parent_files) - set(scanned)
        for rel in gone:
            doc_id = (parent_files.get(rel) or {}).get("doc_id") or path_to_doc.get(rel)
            if doc_id and doc_id in new_docs and new_docs[doc_id]["path"] == rel:
                del new_docs[doc_id]
                report.removed.append(doc_id)

        if not report.has_changes:
            self._commit_files(file_updates, set(known) - set(scanned))
            return report

        chunks: list[Chunk] = []
        for doc_id in sorted(new_docs):
            chunks.extend(changed_chunks.get(doc_id) or parent_chunks.get(doc_id, []))
        index = VectorIndex.build(chunks, self.embedder_factory())  # may raise (outage) -> retried
        manifest = {"documents": new_docs, "files": files_out, "created_at": now, "build_report": {
            "added": report.added, "modified": report.modified, "removed": report.removed,
            "conflicts": report.conflicts}}
        vid = self.store.create_version(manifest, index, created_by, parent,
                                        notes=f"+{len(report.added)} ~{len(report.modified)} -{len(report.removed)}")
        report.candidate_version = vid
        for doc_id in report.added + report.modified:
            d = new_docs[doc_id]
            self.db.execute("INSERT OR REPLACE INTO kb_documents(doc_id, version, path, content_hash, file_hash, "
                            "metadata, status, created_at) VALUES (?,?,?,?,?,?,?,?)",
                            (doc_id, d["revision"], d["path"], d["content_hash"], d["file_hash"],
                             dumps(d["metadata"]), f"in_candidate_v{vid}", now))
        self._commit_files(file_updates, set(known) - set(scanned))
        return report

    @staticmethod
    def _same_scope(a: dict, b: dict) -> bool:
        """Same text with a different effective date/region/product/access level is a distinct,
        legitimate document version - only identical scoping makes it a duplicate."""
        return all(a.get(k) == b.get(k) for k in ("policy_key", "product", "region", "effective_date",
                                                   "expiry_date", "access_level"))

    def _commit_files(self, updates: list[tuple], removed: set[str]) -> None:
        with self.db.tx() as conn:
            for u in updates:
                conn.execute("INSERT OR REPLACE INTO kb_files(path, file_hash, mtime, doc_id, status, last_seen) "
                             "VALUES (?,?,?,?,?,?)", u)
            for rel in removed:
                conn.execute("DELETE FROM kb_files WHERE path=?", (rel,))

    def forget_files_of(self, version_id: int) -> None:
        """After a rejected candidate, make its changed files eligible for reprocessing
        once they change again (status 'rejected' with the same hash = skipped)."""
        self.db.execute("UPDATE kb_files SET status='rejected' WHERE doc_id IN "
                        "(SELECT doc_id FROM kb_documents WHERE status=?)", (f"in_candidate_v{version_id}",))
