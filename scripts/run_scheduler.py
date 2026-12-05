"""Standalone scheduler process (use with SUPPORT_DISABLE_SCHEDULER=1 on the API).
Runs every interval: session timeouts, 15-min negative escalation, SLA checks,
upload retention, and the KB update manager (schedule, retries, window, health, rollback)."""
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dotenv import load_dotenv  # noqa: E402

load_dotenv()
from support_platform.platform import SupportPlatform  # noqa: E402

if __name__ == "__main__":
    p = SupportPlatform()
    p.assistant()  # bootstrap KB on first start
    interval = float(p.cfg.get("knowledge_base.health_check.interval_seconds", 30))
    stop = threading.Event()
    print(f"scheduler running every {interval:g}s - Ctrl+C to stop")
    try:
        while not stop.is_set():
            report = p.periodic()
            if any(report.get(k) for k in ("sessions_ended", "negative_timeouts", "sla_events", "uploads_purged", "kb")):
                print(report)
            stop.wait(interval)
    except KeyboardInterrupt:
        pass
