"""One-click local start: picks a free port, finds Tesseract (optional, for invoices and screenshots),
starts the Streamlit app and opens your browser when it is ready.

Called by START_HERE.bat / run_demo.sh after the virtual environment is ready:
    python scripts/start_app.py
Demo settings (sample passwords, the movable demo clock) are for local evaluation only.
"""
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ.setdefault("SUPPORT_DEMO_PASSWORD", "sample2026")
os.environ.setdefault("SUPPORT__APP__SIMULATED_CLOCK", "true")
os.environ.setdefault("SUPPORT_JWT_SECRET", "local-demo-only-secret-change-me-0123456789")


def free_port(start=8501, tries=20):
    for port in range(start, start + tries):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SystemExit(f"No free port between {start} and {start + tries - 1}. Close other apps and try again.")


def find_tesseract():
    if shutil.which("tesseract"):
        return True
    for folder in (r"C:\Program Files\Tesseract-OCR", r"C:\Program Files (x86)\Tesseract-OCR",
                   os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR"), "/opt/homebrew/bin", "/usr/local/bin"):
        if Path(folder, "tesseract.exe").exists() or Path(folder, "tesseract").exists():
            os.environ["PATH"] = folder + os.pathsep + os.environ.get("PATH", "")
            return True
    return False


def refresh_data_if_kb_changed():
    """The knowledge base shipped with the project changed (e.g. the catalogue grew from 25 to 104 products):
    move the old local data aside (never deleted) so the app builds a fresh index from the new files at once,
    instead of waiting for the nightly maintenance window to activate the update. Your .env (API key) is untouched."""
    import hashlib
    kb = ROOT / "knowledge_base" / "incoming"
    h = hashlib.sha256()
    for f in sorted(kb.rglob("*")):
        if f.is_file():
            h.update(str(f.relative_to(kb)).encode())
            h.update(f.read_bytes())
    digest = h.hexdigest()
    data = ROOT / "data"
    mark = data / ".kb_fingerprint"
    if data.exists() and (data / "kb_versions").exists() and (not mark.exists() or mark.read_text().strip() != digest):
        backup = ROOT / f"data_backup_{time.strftime('%Y%m%d_%H%M%S')}"
        try:
            data.rename(backup)
            print(f"  The knowledge base files changed: old local data moved to {backup.name} (safe to delete).")
        except OSError:
            # Windows: a file inside is still open (an older copy of the app still running, or Explorer / OneDrive
            # looking at the folder). Never stop here - say what to do and start with the existing data.
            print("  NOTE: the knowledge base files changed, but the old 'data' folder is in use, so it could not be")
            print("        refreshed. Close every other Volt Support / Python window (or restart the computer),")
            print("        then start again. Starting now with the existing data.")
            return
    data.mkdir(exist_ok=True)
    try:
        mark.write_text(digest)
    except OSError:
        pass


def open_when_ready(url, port):
    for _ in range(600):                    # the first start builds the knowledge base; allow a few minutes
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                time.sleep(1.0)
                webbrowser.open(url)
                return
        time.sleep(0.5)


if __name__ == "__main__":
    refresh_data_if_kb_changed()
    port = free_port()
    url = f"http://localhost:{port}"
    print()
    print("  Volt Electronics Support - Consumer Electronics RAG chatbot")
    print("  ------------------------------------------------------------")
    print(f"  Starting at {url} - your browser opens by itself.")
    print("  The first start downloads the embedding model (~90 MB) and builds the knowledge base (under a minute).")
    print("  Keep this window open while you use the app. Press Ctrl+C here to stop it.")
    print("  Sign in with a sample account: customer@ / agent@ / editor@ / admin@volt.example (password: sample2026).")
    if not find_tesseract():
        print()
        print("  Note: Tesseract OCR was not found. Everything works except reading invoices and screenshots.")
        print("        Install it from https://github.com/UB-Mannheim/tesseract/wiki and start again.")
    print()
    threading.Thread(target=open_when_ready, args=(url, port), daemon=True).start()
    # headless=true: this script opens the browser itself (a global Streamlit setting can't stop it)
    cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"), "--server.port", str(port),
           "--server.headless", "true", "--browser.gatherUsageStats", "false"]
    try:
        sys.exit(subprocess.call(cmd))
    except KeyboardInterrupt:
        pass
