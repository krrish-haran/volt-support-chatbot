"""KB admin CLI.
  python scripts/kb_admin.py status
  python scripts/kb_admin.py update  --key <kb_editor/admin key>     # build + quality gate (+ activate if in window)
  python scripts/kb_admin.py rollback --key <admin key> [--reason ...]
  python scripts/kb_admin.py evaluate [--version N]                  # run the quality gate eval set
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dotenv import load_dotenv  # noqa: E402

load_dotenv()
from support_platform.kb.quality import evaluate, load_eval_set  # noqa: E402
from support_platform.platform import SupportPlatform  # noqa: E402
from support_platform.config import PROJECT_ROOT  # noqa: E402
from support_platform.db import loads  # noqa: E402
from support_platform.security.rbac import AuthError  # noqa: E402


def print_build(p, job_id):
    """What the last build did: added/modified/removed, duplicates, quarantined, sanitised."""
    job = p.db.one("SELECT * FROM kb_jobs WHERE job_id=?", (job_id,))
    rep = None
    if job and job["candidate_version"]:
        rep = ((p.store.get(job["candidate_version"]) or {}).get("quality") or {}).get("build")
    elif job and job["last_error"] and job["last_error"].startswith("{"):
        rep = loads(job["last_error"])
    if not rep:
        return
    for key in ("added", "modified", "removed"):
        if rep.get(key):
            print(f"  {key}: {', '.join(rep[key])}")
    for d in rep.get("duplicates", []):
        print(f"  duplicate ({d['kind']}): {d['path']} = {d['duplicate_of']}")
    for q in rep.get("quarantined", []):
        print(f"  quarantined: {q['path']} - {q['reason']}")
    for s_ in rep.get("sanitized", []):
        print(f"  sanitised: {s_['path']} ({s_['removed']} injected sentence(s) removed)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["status", "update", "rollback", "evaluate"])
    ap.add_argument("--key")
    ap.add_argument("--reason", default="manual rollback (CLI)")
    ap.add_argument("--version", type=int)
    a = ap.parse_args()
    p = SupportPlatform()
    if p.store.active_id() is None:
        print("bootstrapping initial KB version", p.kb.bootstrap())
    if a.command == "status":
        for v in p.store.list():
            q = (v.get("quality") or {}).get("candidate") or v.get("quality") or {}
            print(f"v{v['version_id']:<3} {v['status']:<12} acc={q.get('accuracy')} grd={q.get('grounding')} {v['notes'] or ''}")
        for j in p.kb.jobs()[:10]:
            print(f"job {j['job_id']} {j['kind']} {j['status']} attempt={j['attempt']} next={j['run_at']} {j['last_error'] or ''}"[:200])
    elif a.command in ("update", "rollback"):
        try:
            who = p.access.authenticate_key(a.key)
            if a.command == "update":
                job_id = p.kb.request_update(who)
                for _ in range(5):  # one build per tick: run until this job has been processed
                    events = p.kb.tick()
                    for e in events:
                        print(e)
                        m = re.match(r"job (\d+):", e)
                        if m:
                            print_build(p, int(m.group(1)))
                    if p.db.one("SELECT status FROM kb_jobs WHERE job_id=?", (job_id,))["status"] != "pending":
                        break
                print("active version:", p.store.active_id())
            else:
                print("active version is now", p.kb.rollback(who, a.reason))
        except AuthError as exc:
            print(f"DENIED: {exc}")
            sys.exit(1)
    else:
        vid = a.version or p.store.active_id()
        rep = evaluate(p.store.load_index(vid), p.cfg, load_eval_set(PROJECT_ROOT / "config/eval_set.yaml"),
                       p.clock.now().date())
        print(json.dumps(rep.to_dict(), indent=2))
