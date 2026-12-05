"""Injectable clock so every time-based rule (SLA, sessions, maintenance windows,
retries, retention, 15-minute escalation) can be tested with simulated time."""
from __future__ import annotations

import threading
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo


class Clock:
    adjustable = False

    def __init__(self, tz: str = "Asia/Kolkata"):
        self.tz = ZoneInfo(tz)

    def now(self) -> datetime:
        return datetime.now(self.tz)


class FakeClock(Clock):
    """Manually advanced clock for tests and simulations."""

    adjustable = True

    def __init__(self, start: datetime, tz: str = "Asia/Kolkata"):
        super().__init__(tz)
        if start.tzinfo is None:
            start = start.replace(tzinfo=self.tz)
        self._now = start
        self._lock = threading.Lock()

    def now(self) -> datetime:
        with self._lock:
            return self._now

    def advance(self, **kwargs) -> datetime:
        with self._lock:
            self._now = self._now + timedelta(**kwargs)
            return self._now

    def set(self, when: datetime) -> None:
        with self._lock:
            self._now = when if when.tzinfo else when.replace(tzinfo=self.tz)


class SimulatedClock(Clock):
    """Real time plus an adjustable offset, for live demonstrations of the time rules
    (SLA warnings and breaches, the 15-minute escalation, session expiry, upload
    retention, maintenance windows). Enabled only with ``app.simulated_clock: true``;
    the administrator moves it forward from the web app (Administration > Time)."""

    adjustable = True

    def __init__(self, tz: str = "Asia/Kolkata"):
        super().__init__(tz)
        self._offset = timedelta(0)
        self._lock = threading.Lock()

    def now(self) -> datetime:
        with self._lock:
            return datetime.now(self.tz) + self._offset

    def advance(self, **kwargs) -> datetime:
        delta = timedelta(**kwargs)
        if delta < timedelta(0):
            raise ValueError("the simulated clock only moves forward")
        with self._lock:
            self._offset += delta
        return self.now()

    def set(self, when: datetime) -> None:
        when = when if when.tzinfo else when.replace(tzinfo=self.tz)
        with self._lock:
            target = when - datetime.now(self.tz)
            if target < self._offset:
                raise ValueError("the simulated clock only moves forward")
            self._offset = target

    def reset(self) -> None:
        with self._lock:
            self._offset = timedelta(0)

    @property
    def offset(self) -> timedelta:
        return self._offset


def parse_dt(value: str | datetime | None, tz: ZoneInfo) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=tz)
    dt = datetime.fromisoformat(str(value))
    return dt if dt.tzinfo else dt.replace(tzinfo=tz)
