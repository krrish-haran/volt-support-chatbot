"""Fast start: exit 0 when the packages for the current requirements files are already installed.

START_HERE.bat calls this first and skips `pip install` (which takes ~20 s even when nothing changes) unless the
requirements files changed since the last successful install. `--mark` records a successful install."""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARK = Path(sys.prefix) / ".volt_requirements_ok"


def digest() -> str:
    h = hashlib.sha256()
    for name in ("requirements.txt", "requirements-vector.txt"):
        f = ROOT / name
        if f.exists():
            h.update(f.read_bytes())
    return h.hexdigest()


if __name__ == "__main__":
    if "--mark" in sys.argv:
        MARK.write_text(digest(), encoding="utf-8")
        sys.exit(0)
    try:
        import streamlit, sklearn, pandas  # noqa: F401,E401 - the core stack imports
    except ImportError:
        sys.exit(1)
    sys.exit(0 if MARK.exists() and MARK.read_text(encoding="utf-8").strip() == digest() else 1)
