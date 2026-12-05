import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from support_platform.clock import FakeClock  # noqa: E402
from support_platform.config import Config  # noqa: E402
from support_platform.platform import SupportPlatform  # noqa: E402
from support_platform.security.rbac import Principal  # noqa: E402

# sample accounts from settings.yaml get this password (hashed) when the test platform starts
DEMO_PASSWORD = "Sample-Pass-2026"
os.environ["SUPPORT_DEMO_PASSWORD"] = DEMO_PASSWORD
import yaml  # noqa: E402
TEST_USERS = yaml.safe_load((ROOT / "tests" / "demo_users.yaml").read_text(encoding="utf-8"))
KEYS = "cust-key:customer:cust-1,cust2-key:customer:cust-2,agent-key:agent:agent-1,editor-key:kb_editor:editor-1,admin-key:admin:admin-1"
# Thursday 29 Oct 2026, 11:00 IST - a normal working day, outside the 02:00-04:00 maintenance window
WORKDAY_11AM = datetime(2026, 10, 29, 11, 0)


@pytest.fixture(autouse=True)
def _free_disk_after_test(tmp_path):
    """Each platform test writes a full knowledge-base version (~40 MB with 104 products): delete it afterwards
    so the whole suite does not need gigabytes of free disk."""
    yield
    shutil.rmtree(tmp_path, ignore_errors=True)


@pytest.fixture
def kb_dir(tmp_path):
    """A private copy of the sample knowledge base so tests can add/modify files."""
    d = tmp_path / "incoming"
    shutil.copytree(ROOT / "knowledge_base" / "incoming", d)
    return d


@pytest.fixture
def cfg(kb_dir, tmp_path):
    c = Config(overrides={"app": {"data_dir": str(tmp_path / "data")},
                          # the tests sign in with their own fixed set of accounts (tests/demo_users.yaml)
                          "users": TEST_USERS, "retired_users": [],
                          # the engine tests use a weekday 09:00-18:00 calendar and the earlier ticket rules
                          "business_hours": {"always_open": False, "workdays": ["mon", "tue", "wed", "thu", "fri"], "start": "09:00",
                                             "end": "18:00", "holidays": ["2026-01-26", "2026-08-15", "2026-10-02",
                                                                          "2026-11-09", "2026-12-25"]},
                          "tickets": {"unanswered_before_ticket": 2},
                          "knowledge_base": {"incoming_dir": str(kb_dir)},
                          # cheaper scrypt cost and a higher sign-in rate limit keep the suite fast;
                          # dedicated tests check the production defaults
                          "auth": {"scrypt_n": 4096, "rate_limit_per_minute": 1000},
                          "security": {"chat_rate_limit_per_minute": 1000, "ticket_rate_limit_per_hour": 1000}})
    return c


@pytest.fixture
def clock():
    return FakeClock(WORKDAY_11AM)


@pytest.fixture
def platform(cfg, clock, tmp_path):
    p = SupportPlatform(cfg, clock, tmp_path / "data", api_keys=KEYS, jwt_secret="test-secret-0123456789abcdef0123456789")
    p.kb.bootstrap()
    yield p
    p.queue.shutdown()


@pytest.fixture
def customer():
    return Principal("cust-1", "customer")


@pytest.fixture
def customer2():
    return Principal("cust-2", "customer")


@pytest.fixture
def agent():
    return Principal("agent-1", "agent")


@pytest.fixture
def editor():
    return Principal("editor-1", "kb_editor")


@pytest.fixture
def admin():
    return Principal("admin-1", "admin")
