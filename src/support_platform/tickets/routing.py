"""Skill/availability/workload/business-hours routing. Agents come from config
(``agents``) and are re-read on every decision, so availability changes at runtime."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from ..business_calendar import BusinessCalendar


@dataclass
class RouteDecision:
    agent_id: str | None
    queue: str            # assigned | on_call | next_business_day | waiting_for_team
    reason: str
    scheduled_for: str | None = None


def route(skill: str, priority: str, language: str, agents: list[dict], loads: dict[str, int],
          now: datetime, calendar: BusinessCalendar) -> RouteDecision:
    urgent = priority in ("P1",)
    in_hours = calendar.is_business_time(now)
    regular = [a for a in agents if not a.get("on_call")]
    on_call = [a for a in agents if a.get("on_call") and a.get("available", True)
               and loads.get(a["id"], 0) < int(a.get("max_load", 50))]

    def pick(cands: list[dict]) -> dict | None:
        cands = [a for a in cands if a.get("available", True) and loads.get(a["id"], 0) < int(a.get("max_load", 5))]
        if not cands:
            return None
        return min(cands, key=lambda a: (language not in a.get("languages", ["en"]),
                                         loads.get(a["id"], 0) / max(1, int(a.get("max_load", 5))), a["id"]))

    if not in_hours:
        if urgent and on_call:
            return RouteDecision(on_call[0]["id"], "on_call", "urgent ticket outside business hours -> on-call")
        return RouteDecision(None, "next_business_day", "outside business hours; scheduled for next working day",
                             calendar.next_business_start(now).isoformat())
    skilled = [a for a in regular if skill in a.get("skills", [])]
    agent = pick(skilled)
    if agent:
        return RouteDecision(agent["id"], "assigned", f"skill '{skill}', least loaded available agent")
    # skilled team unavailable / at capacity
    if urgent and on_call:
        return RouteDecision(on_call[0]["id"], "on_call", f"no available '{skill}' agent; urgent -> on-call")
    general = pick([a for a in regular if "general" in a.get("skills", [])])
    if general and skill != "general":
        return RouteDecision(general["id"], "assigned", f"no available '{skill}' agent; routed to general support")
    return RouteDecision(None, "waiting_for_team", f"no available agent for '{skill}'; queued for the team")
