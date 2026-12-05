"""Account administration from the command line (for the server operator).

  python scripts/accounts.py list                       accounts with role and status
  python scripts/accounts.py outbox [email]             latest account emails (reset/invite links) when no SMTP is set up
  python scripts/accounts.py set-password <email>       set a password (asked twice, never shown or logged)
  python scripts/accounts.py create-admin <email> <name>   first administrator for a fresh install

Roles of existing users are changed in the web app (Administration > Users) by an administrator.
"""
import argparse
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dotenv import load_dotenv  # noqa: E402

load_dotenv()
from support_platform.platform import SupportPlatform  # noqa: E402
from support_platform.security.accounts import ValidationError, password_problems  # noqa: E402


def ask_password(email: str, name: str, min_len: int) -> str:
    while True:
        pw = getpass.getpass("New password: ")
        problems = password_problems(pw, getpass.getpass("Repeat it: "), email, name, min_len)
        if not problems:
            return pw
        print(" ".join(problems.values()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    ob = sub.add_parser("outbox")
    ob.add_argument("email", nargs="?")
    sp = sub.add_parser("set-password")
    sp.add_argument("email")
    ca = sub.add_parser("create-admin")
    ca.add_argument("email")
    ca.add_argument("name")
    a = ap.parse_args()
    p = SupportPlatform()
    try:
        if a.cmd == "list":
            for acc in p.accounts.all():
                print(f"{acc['user_id']:<18} {acc['role']:<10} {acc['status']:<9} {acc['email'] or '-':<34} {acc['name']}")
        elif a.cmd == "outbox":
            for m in p.accounts.mail.latest(a.email, 5):
                print(f"--- {m['ts']} to {m['to_addr']}\nSubject: {m['subject']}\n\n{m['body']}\n")
        elif a.cmd == "set-password":
            acc = p.accounts.by_email(a.email)
            if not acc:
                print("No account with that email.")
                return 1
            p.accounts._set_password(acc["user_id"], ask_password(acc["email"], acc["name"],
                                                                  int(p.cfg.get("auth.min_password_length", 10))))
            p.access.audit("operator-cli", "auth:set_password", True, acc["user_id"])
            print("Password set. Existing sign-ins for this account were ended.")
        elif a.cmd == "create-admin":
            if p.accounts.by_email(a.email):
                print("An account with that email already exists.")
                return 1
            acc = p.accounts.admin_create("operator-cli", {"name": a.name, "email": a.email, "role": "admin"})
            p.accounts._set_password(acc["user_id"], ask_password(acc["email"], acc["name"],
                                                                  int(p.cfg.get("auth.min_password_length", 10))))
            print(f"Administrator {acc['user_id']} created.")
    except ValidationError as exc:
        print("; ".join(f"{k}: {v}" for k, v in exc.errors.items()))
        return 1
    finally:
        p.queue.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
