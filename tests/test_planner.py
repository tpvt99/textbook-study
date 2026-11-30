from datetime import date, datetime, timezone

import pytest

from studyengine.planner import Plan, google_calendar_link, next_sessions, project, to_ics

NOW = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)  # a Tuesday


def test_plan_validation():
    with pytest.raises(ValueError):
        Plan(days=["XX"])
    with pytest.raises(ValueError):
        Plan(start="25:99")
    with pytest.raises(ValueError):
        Plan(timezone="Mars/Olympus")
    assert Plan(days=["fr", "MO", "MO"]).days == ["MO", "FR"]


def test_next_sessions_respects_days_and_timezone():
    plan = Plan(days=["TU", "TH"], start="19:00", timezone="Asia/Ho_Chi_Minh")
    # NOW is Tue 19:00 in Ho Chi Minh City, so today's session has just started -> next is Thursday
    s = next_sessions(plan, NOW, 3)
    assert [d.strftime("%a %H:%M") for d in s] == ["Thu 19:00", "Tue 19:00", "Thu 19:00"]
    s = next_sessions(plan, NOW.replace(hour=5), 3)  # 12:00 local
    assert [d.strftime("%a %H:%M") for d in s] == ["Tue 19:00", "Thu 19:00", "Tue 19:00"]
    assert s[0].utcoffset().total_seconds() == 7 * 3600


def test_projection():
    plan = Plan(days=["MO", "WE"], session_minutes=60, target_date=date(2026, 12, 15))
    p = project(plan, [45, 45, 45, 45], NOW.date())
    assert p.lesson_minutes_per_week == 90  # (60-15) * 2
    assert p.weeks_needed == pytest.approx(2.0)
    assert p.on_track is True
    p2 = project(plan.model_copy(update={"target_date": date(2026, 12, 3)}), [45] * 4, NOW.date())
    assert p2.on_track is False and p2.required_minutes_per_week > 90


def test_ics_shape():
    plan = Plan(days=["MO", "WE", "FR"], start="07:30", timezone="Europe/London", target_date=date(2027, 3, 1))
    ics = to_ics(plan, NOW, title="Study, convex; sets")
    assert ics.startswith("BEGIN:VCALENDAR\r\n") and ics.endswith("END:VCALENDAR\r\n")
    assert "RRULE:FREQ=WEEKLY;BYDAY=MO,WE,FR;UNTIL=20270301T235959Z" in ics
    assert "DTSTART;TZID=Europe/London:20261202T073000" in ics
    assert r"SUMMARY:Study\, convex\; sets" in ics
    assert "TRIGGER:-PT10M" in ics
    for line in ics.split("\r\n"):
        assert len(line.encode()) <= 75


def test_google_link():
    link = google_calendar_link(Plan(days=["MO"]), NOW)
    assert link.startswith("https://calendar.google.com/calendar/render?action=TEMPLATE")
    assert "RRULE%3AFREQ%3DWEEKLY%3BBYDAY%3DMO" in link
