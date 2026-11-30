"""Weekly study plan, finish-date projection and calendar export (design doc §5.5)."""

from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta
from urllib.parse import urlencode
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator

DAYS = ("MO", "TU", "WE", "TH", "FR", "SA", "SU")
REVIEW_MINUTES_PER_SESSION = 15  # spaced review comes first every session


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    days: list[str] = Field(default_factory=lambda: ["MO", "WE", "FR", "SA"], min_length=1)
    start: str = "19:00"  # local HH:MM
    session_minutes: int = Field(default=60, ge=20, le=240)
    timezone: str = "UTC"
    target_date: date | None = None
    daily_review_limit: int = Field(default=40, ge=5, le=500)
    desired_retention: float = Field(default=0.9, ge=0.7, le=0.97)
    alarm_minutes: int = Field(default=10, ge=0, le=120)

    @field_validator("days")
    @classmethod
    def _days(cls, v: list[str]) -> list[str]:
        v = [d.upper() for d in v]
        bad = [d for d in v if d not in DAYS]
        if bad:
            raise ValueError(f"unknown days {bad}; use {DAYS}")
        return sorted(set(v), key=DAYS.index)

    @field_validator("start")
    @classmethod
    def _start(cls, v: str) -> str:
        try:
            time.fromisoformat(v)
        except ValueError as e:
            raise ValueError("start must be HH:MM") from e
        return v

    @field_validator("timezone")
    @classmethod
    def _tz(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as e:
            raise ValueError(f"unknown timezone {v!r}") from e
        return v

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)

    @property
    def minutes_per_week(self) -> int:
        return len(self.days) * self.session_minutes


class Projection(BaseModel):
    lessons_remaining: int
    lesson_minutes_remaining: int
    lesson_minutes_per_week: int
    weeks_needed: float | None
    projected_finish: date | None
    on_track: bool | None  # None when there is no target date
    required_minutes_per_week: int | None  # to hit the target date


def project(plan: Plan, lesson_minutes: list[int], today: date) -> Projection:
    """Project when the remaining lessons finish. Each session reserves review time first (P2)."""
    per_session = max(plan.session_minutes - REVIEW_MINUTES_PER_SESSION, 0)
    per_week = per_session * len(plan.days)
    remaining = sum(lesson_minutes)
    weeks = None if per_week == 0 else remaining / per_week
    finish = None if weeks is None else today + timedelta(days=math.ceil(weeks * 7))
    on_track = required = None
    if plan.target_date is not None:
        weeks_left = max((plan.target_date - today).days / 7, 1 / 7)
        required = math.ceil(remaining / weeks_left + REVIEW_MINUTES_PER_SESSION * len(plan.days))
        on_track = finish is not None and finish <= plan.target_date
    return Projection(
        lessons_remaining=len(lesson_minutes), lesson_minutes_remaining=remaining,
        lesson_minutes_per_week=per_week, weeks_needed=weeks, projected_finish=finish,
        on_track=on_track, required_minutes_per_week=required,
    )


def next_sessions(plan: Plan, now: datetime, count: int = 7) -> list[datetime]:
    """Upcoming session start times (aware, in the plan's timezone)."""
    tz = plan.tz
    local_now = now.astimezone(tz)
    start = time.fromisoformat(plan.start)
    out: list[datetime] = []
    day = local_now.date()
    while len(out) < count:
        if DAYS[day.weekday()] in plan.days:
            dt = datetime.combine(day, start, tzinfo=tz)
            if dt > local_now:
                out.append(dt)
        day += timedelta(days=1)
    return out


# --------------------------------------------------------------------------- iCalendar


def _ics_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def _fold(line: str) -> str:
    """RFC 5545 §3.1: lines longer than 75 octets are folded with CRLF + space."""
    raw = line.encode("utf-8")
    if len(raw) <= 75:
        return line
    parts, cur = [], b""
    for ch in line:
        b = ch.encode("utf-8")
        if len(cur) + len(b) > (75 if not parts else 74):
            parts.append(cur.decode("utf-8"))
            cur = b""
        cur += b
    parts.append(cur.decode("utf-8"))
    return "\r\n ".join(parts)


def to_ics(plan: Plan, now: datetime, title: str = "Study session", url: str = "http://127.0.0.1:8000",
           uid_domain: str = "textbook-study.local") -> str:
    first = next_sessions(plan, now, 1)[0]
    end = first + timedelta(minutes=plan.session_minutes)
    fmt = "%Y%m%dT%H%M%S"
    description = (
        f"Open {url} and start with your reviews.\n"
        "Plan: reviews (15 min) -> lesson -> exit quiz. Short on energy? Do reviews only - it still counts."
    )
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//textbook-study//planner//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        "BEGIN:VEVENT",
        f"UID:study-plan@{uid_domain}",
        f"DTSTAMP:{now.astimezone(ZoneInfo('UTC')).strftime(fmt)}Z",
        f"DTSTART;TZID={plan.timezone}:{first.strftime(fmt)}",
        f"DTEND;TZID={plan.timezone}:{end.strftime(fmt)}",
        f"RRULE:FREQ=WEEKLY;BYDAY={','.join(plan.days)}"
        + (f";UNTIL={plan.target_date.strftime('%Y%m%d')}T235959Z" if plan.target_date else ""),
        f"SUMMARY:{_ics_escape(title)}",
        f"DESCRIPTION:{_ics_escape(description)}",
        f"URL:{url}",
    ]
    if plan.alarm_minutes:
        lines += [
            "BEGIN:VALARM",
            "ACTION:DISPLAY",
            f"DESCRIPTION:{_ics_escape(title)}",
            f"TRIGGER:-PT{plan.alarm_minutes}M",
            "END:VALARM",
        ]
    lines += ["END:VEVENT", "END:VCALENDAR"]
    return "\r\n".join(_fold(line) for line in lines) + "\r\n"


def google_calendar_link(plan: Plan, now: datetime, title: str = "Study session",
                         url: str = "http://127.0.0.1:8000") -> str:
    first = next_sessions(plan, now, 1)[0]
    end = first + timedelta(minutes=plan.session_minutes)
    fmt = "%Y%m%dT%H%M%S"
    params = {
        "action": "TEMPLATE",
        "text": title,
        "dates": f"{first.strftime(fmt)}/{end.strftime(fmt)}",
        "ctz": plan.timezone,
        "recur": f"RRULE:FREQ=WEEKLY;BYDAY={','.join(plan.days)}",
        "details": f"Open {url} and start with your reviews.",
    }
    return "https://calendar.google.com/calendar/render?" + urlencode(params)
