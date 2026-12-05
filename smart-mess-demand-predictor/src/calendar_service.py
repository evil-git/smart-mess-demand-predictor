"""Pure-Python RFC-5545 (.ics) academic calendar parser for auto-tagging campus phases."""

from __future__ import annotations

from datetime import date, datetime, timedelta
import re

SAMPLE_ACADEMIC_ICS = """BEGIN:VCALENDAR
VERSION:2.0
PRODID:-//BTech Campus//Academic Calendar//EN
BEGIN:VEVENT
SUMMARY:Midterm Examinations
DTSTART;VALUE=DATE:20251110
DTEND;VALUE=DATE:20251115
END:VEVENT
BEGIN:VEVENT
SUMMARY:Annual Tech & Cultural Fest
DTSTART;VALUE=DATE:20251116
DTEND;VALUE=DATE:20251119
END:VEVENT
BEGIN:VEVENT
SUMMARY:Endterm Semester Exams
DTSTART;VALUE=DATE:20251122
DTEND;VALUE=DATE:20251129
END:VEVENT
BEGIN:VEVENT
SUMMARY:Founder's Day Public Holiday
DTSTART;VALUE=DATE:20251120
DTEND;VALUE=DATE:20251121
END:VEVENT
BEGIN:VEVENT
SUMMARY:Winter Semester Break
DTSTART;VALUE=DATE:20251215
DTEND;VALUE=DATE:20260105
END:VEVENT
END:VCALENDAR
"""


def _parse_ics_date(raw: str) -> date | None:
    digits = re.sub(r"[^0-9]", "", raw.strip())
    if len(digits) < 8:
        return None
    try:
        return datetime.strptime(digits[:8], "%Y%m%d").date()
    except ValueError:
        return None


def _summary_to_phase(summary: str) -> tuple[str, bool]:
    """Map an .ics event summary to (semester_phase, is_public_holiday)."""
    s = summary.lower()
    if any(k in s for k in ("holiday", "diwali", "holi", "republic", "independence", "founder")):
        return "Regular", True
    if any(k in s for k in ("break", "vacation", "recess", "summer", "winter")):
        return "Semester_Break", False
    if any(k in s for k in ("endterm", "end-term", "end sem", "final exam", "finals")):
        return "Endterm_Exam", False
    if any(k in s for k in ("midterm", "mid-term", "mid sem", "quiz week")):
        return "Midterm_Exam", False
    if any(k in s for k in ("fest", "carnival", "hackathon", "symposium", "cult")):
        return "College_Fest", False
    if "exam" in s:
        return "Endterm_Exam", False
    return "Regular", False


def parse_ics_events(ics_text: str) -> list[dict]:
    """Extract VEVENT start/end dates and classify academic phases from .ics content."""
    # Unfold folded lines per RFC-5545
    unfolded = re.sub(r"\r?\n[ \t]", "", ics_text)
    events: list[dict] = []
    cur: dict[str, str] | None = None

    for line in unfolded.splitlines():
        line = line.strip()
        if line == "BEGIN:VEVENT":
            cur = {}
        elif line == "END:VEVENT" and cur is not None:
            start_dt = _parse_ics_date(cur.get("DTSTART", ""))
            end_dt = _parse_ics_date(cur.get("DTEND", "")) or (
                start_dt + timedelta(days=1) if start_dt else None
            )
            summary = cur.get("SUMMARY", "Campus Event")
            if start_dt is not None and end_dt is not None:
                # RFC-5545 DTEND is exclusive for VALUE=DATE; handle same-day cleanly
                if end_dt <= start_dt:
                    end_dt = start_dt + timedelta(days=1)
                phase, is_holiday = _summary_to_phase(summary)
                events.append(
                    {
                        "summary": summary,
                        "start": start_dt.isoformat(),
                        "end_exclusive": end_dt.isoformat(),
                        "semester_phase": phase,
                        "is_public_holiday": is_holiday,
                    }
                )
            cur = None
        elif cur is not None and ":" in line:
            key_part, val = line.split(":", 1)
            key = key_part.split(";", 1)[0].upper()
            cur[key] = val

    return events


def classify_date_from_events(target_date: date, events: list[dict]) -> dict:
    """Resolve semester_phase, holiday flag, and event name for a target date."""
    for ev in events:
        start_dt = date.fromisoformat(ev["start"])
        end_dt = date.fromisoformat(ev["end_exclusive"])
        if start_dt <= target_date < end_dt:
            return {
                "date": target_date.isoformat(),
                "semester_phase": ev["semester_phase"],
                "is_public_holiday": bool(ev["is_public_holiday"]),
                "matched_event": ev["summary"],
            }
    return {
        "date": target_date.isoformat(),
        "semester_phase": "Regular",
        "is_public_holiday": False,
        "matched_event": None,
    }
