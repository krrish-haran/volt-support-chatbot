"""Business-hours calendar. Reads config on every call so runtime changes to
working days, hours or holidays apply immediately (SLA, routing, scheduling)."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta

DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def _hm(s: str) -> time:
    h, m = str(s).split(":")
    return time(int(h), int(m))


class BusinessCalendar:
    def __init__(self, cfg):
        self.cfg = cfg

    @property
    def _bh(self) -> dict:
        return self.cfg.get("business_hours", {}) or {}

    def is_workday(self, d: date) -> bool:
        bh = self._bh
        return DAYS[d.weekday()] in [x.lower()[:3] for x in bh.get("workdays", DAYS[:5])] \
            and d.isoformat() not in {str(h) for h in bh.get("holidays", [])}

    def _bounds(self, d: date, tz) -> tuple[datetime, datetime]:
        bh = self._bh
        return (datetime.combine(d, _hm(bh.get("start", "09:00")), tzinfo=tz),
                datetime.combine(d, _hm(bh.get("end", "18:00")), tzinfo=tz))

    @property
    def always_open(self) -> bool:
        """business_hours.always_open: support runs 24/7 - every moment counts as open and SLAs run continuously."""
        return bool(self._bh.get("always_open", False))

    def is_business_time(self, dt: datetime) -> bool:
        if self.always_open:
            return True
        if not self.is_workday(dt.date()):
            return False
        s, e = self._bounds(dt.date(), dt.tzinfo)
        return s <= dt < e

    def next_business_start(self, dt: datetime) -> datetime:
        """dt itself if inside business hours, otherwise the start of the next business period."""
        if self.is_business_time(dt):
            return dt
        d = dt.date()
        s, _ = self._bounds(d, dt.tzinfo)
        if self.is_workday(d) and dt < s:
            return s
        for _ in range(370):
            d += timedelta(days=1)
            if self.is_workday(d):
                return self._bounds(d, dt.tzinfo)[0]
        raise ValueError("no working day within a year - check business_hours config")

    def add_business_hours(self, start: datetime, hours: float) -> datetime:
        if self.always_open:
            return start + timedelta(hours=hours)
        remaining = timedelta(hours=hours)
        cur = self.next_business_start(start)
        for _ in range(200000):  # bounded even for very short configured business days
            _, end = self._bounds(cur.date(), cur.tzinfo)
            avail = end - cur
            if remaining <= avail:
                return cur + remaining
            remaining -= avail
            cur = self.next_business_start(end)
        raise ValueError("SLA horizon too long for the configured business hours")

    def business_hours_between(self, a: datetime, b: datetime) -> float:
        if b <= a:
            return 0.0
        if self.always_open:
            return (b - a).total_seconds() / 3600.0
        total = timedelta()
        cur = self.next_business_start(a)
        while cur < b:
            _, end = self._bounds(cur.date(), cur.tzinfo)
            total += min(end, b) - cur
            if b <= end:
                break
            cur = self.next_business_start(end)
        return total.total_seconds() / 3600.0
