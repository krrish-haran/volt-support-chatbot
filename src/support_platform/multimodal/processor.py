"""Capability 2 entry point: secure upload -> OCR -> extraction -> evidence check,
with a 30 s processing budget, background fallback and retention-based deletion."""
from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from ..clock import Clock
from ..db import Database, dumps, loads
from ..entities import extract_entities
from ..monitoring.metrics import Metrics
from ..security.injection import detect_injection
from ..security.logging_setup import get_logger
from ..security.masking import mask_obj, mask_text
from ..workers import BackgroundQueue
from .evidence import compare_evidence
from .file_safety import check_upload
from .ocr import ocr_bytes

log = get_logger("multimodal")
EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp", "application/pdf": ".pdf", "text/plain": ".txt"}


class UploadExpired(Exception):
    pass


def describe_verified(v: dict) -> str:
    parts = []
    if v.get("order_ids"):
        parts.append("order " + ", ".join(v["order_ids"]))
    if v.get("dates"):
        parts.append("date " + ", ".join(v["dates"]))
    totals = [a for a in v.get("amounts", []) if a.get("is_total")] or v.get("amounts", [])[:1]
    if totals:
        a = totals[-1]
        parts.append(f"amount {(a.get('currency') or '')} {a['value']:,.2f}".replace("  ", " "))
    if v.get("product_codes"):
        parts.append("product " + ", ".join(v["product_codes"]))
    if v.get("error_codes"):
        parts.append("error " + ", ".join(v["error_codes"]))
    return "; ".join(parts)


class MultimodalProcessor:
    def __init__(self, db: Database, clock: Clock, cfg, queue: BackgroundQueue, metrics: Metrics, upload_dir: Path):
        self.db, self.clock, self.cfg, self.queue, self.metrics = db, clock, cfg, queue, metrics
        self.upload_dir = upload_dir
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.ocr_fn = ocr_bytes            # injectable for tests (e.g. to simulate slow OCR)
        queue.register("analyse_upload", self._analyse)

    # ---------------------------------------------------------------- upload
    def handle_upload(self, session_id: str, filename: str, data: bytes, message: str = "", lang: str = "en",
                      on_done=None) -> dict:
        cfg = self.cfg
        safe = check_upload(data, os.path.basename(filename or "upload"), cfg.get("multimodal.allowed_mime"),
                            float(cfg.get("multimodal.max_upload_mb", 10)), int(cfg.get("multimodal.max_image_pixels", 4e7)))
        if not safe.ok:
            self.metrics.incr("upload_rejected", reason=safe.reason)
            log.warning("upload rejected for session %s: %s", session_id, safe.reason)
            return {"status": "rejected", "reason": safe.reason,
                    "message": f"I can't accept this file: {safe.reason}. Please upload a PNG/JPEG/WebP image or a PDF."}
        upload_id = uuid.uuid4().hex
        path = self.upload_dir / f"{upload_id}{EXT[safe.mime]}"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        now = self.clock.now()
        expires = now + timedelta(hours=float(cfg.get("multimodal.retention_hours", 24)))
        import hashlib
        self.db.execute("INSERT INTO uploads(upload_id, session_id, stored_path, mime, sha256, status, created_at, expires_at) "
                        "VALUES (?,?,?,?,?,?,?,?)", (upload_id, session_id, str(path), safe.mime,
                                                     hashlib.sha256(data).hexdigest(), "stored", now.isoformat(), expires.isoformat()))
        payload = {"upload_id": upload_id, "message": message}
        budget = float(cfg.get("multimodal.processing_timeout_seconds", 30))
        state, result, job_id = self.queue.run_with_budget("analyse_upload", session_id, payload, budget,
                                                           on_background_done=lambda r: self._done_message(r, lang, on_done))
        if state == "queued":
            self.metrics.incr("upload_backgrounded")
            return {"status": "processing_in_background", "upload_id": upload_id, "job_id": job_id,
                    "message": "Your file is taking longer than usual to analyse. I've moved it to a background queue "
                               "and will notify you here as soon as it's done."}
        return {**result, "job_id": job_id}

    @staticmethod
    def _done_message(result: dict, lang: str, on_done=None) -> str:
        if on_done:
            try:
                on_done(result)
            except Exception:
                log.exception("upload completion hook failed")
        if lang == "en":
            return result["message"]
        from ..responses import upload_reply
        return upload_reply(result, lang)

    # -------------------------------------------------------------- analysis
    def _analyse(self, payload: dict) -> dict:
        upload_id = payload["upload_id"]
        row = self.get_upload(upload_id)
        data = Path(row["stored_path"]).read_bytes()
        ocr = self.ocr_fn(data, row["mime"], self.cfg)
        inj = detect_injection(ocr.text)
        if inj.is_injection:
            self.delete_upload(upload_id, reason="injection")
            self.metrics.incr("upload_rejected", reason="hidden_instructions")
            log.warning("upload %s rejected: hidden instructions in file content (%s)", upload_id, inj.categories)
            result = {"status": "rejected", "reason": "hidden_instructions", "upload_id": upload_id,
                      "message": "This file contains embedded instructions, so I can't process it. "
                                 "Please upload the original invoice or a plain screenshot."}
            self._store_result(upload_id, "rejected", result)
            return result
        msg_ents = extract_entities(payload.get("message", ""), self.cfg)
        file_ents = extract_entities(ocr.text, self.cfg)
        ev = compare_evidence(msg_ents, file_ents, ocr, float(self.cfg.get("multimodal.min_ocr_confidence", 55)),
                              float(self.cfg.get("multimodal.amount_tolerance", 0.01)))
        message = ev.message
        if ev.status == "consistent" and ev.verified:
            message = f"{ev.message} I read: {describe_verified(ev.verified)}."
        result = {"status": ev.status, "upload_id": upload_id, "evidence": ev.to_dict(), "message": message,
                  "ocr": {"source": ocr.source, "mean_confidence": round(ocr.mean_confidence, 1),
                          "blur_score": round(ocr.blur_score, 1) if ocr.blur_score is not None else None}}
        self._store_result(upload_id, ev.status, result)
        log.info("upload %s analysed: %s %s", upload_id, ev.status, mask_text(dumps(ev.verified)))
        return result

    def _store_result(self, upload_id: str, status: str, result: dict) -> None:
        self.db.execute("UPDATE uploads SET status=?, result=? WHERE upload_id=?",
                        (status, dumps(mask_obj(result)), upload_id))

    # ------------------------------------------------------------- retention
    def get_upload(self, upload_id: str) -> dict:
        row = self.db.one("SELECT * FROM uploads WHERE upload_id=?", (upload_id,))
        if not row:
            raise KeyError("unknown upload")
        if row["deleted_at"] or datetime.fromisoformat(row["expires_at"]) <= self.clock.now():
            if not row["deleted_at"]:
                self.delete_upload(upload_id, reason="expired")
            raise UploadExpired("this file has expired and was deleted; please upload it again")
        row["result"] = loads(row["result"])
        return row

    def delete_upload(self, upload_id: str, reason: str = "") -> None:
        row = self.db.one("SELECT stored_path FROM uploads WHERE upload_id=?", (upload_id,))
        if row and row["stored_path"]:
            try:
                Path(row["stored_path"]).unlink(missing_ok=True)
            except OSError as exc:
                log.error("could not delete upload %s: %s", upload_id, exc)
                return
        self.db.execute("UPDATE uploads SET deleted_at=?, stored_path=NULL, status=CASE WHEN status='stored' "
                        "THEN 'deleted' ELSE status END WHERE upload_id=?", (self.clock.now().isoformat(), upload_id))
        log.info("upload %s deleted (%s)", upload_id, reason)

    def purge_expired(self) -> int:
        rows = self.db.query("SELECT upload_id FROM uploads WHERE deleted_at IS NULL AND expires_at<=?",
                             (self.clock.now().isoformat(),))
        for r in rows:
            self.delete_upload(r["upload_id"], reason="retention period elapsed")
        return len(rows)
