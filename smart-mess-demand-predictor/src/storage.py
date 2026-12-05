"""Persistent database layer (SQLite default, optional Neon/Supabase Postgres via DATABASE_URL)."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import urllib.parse

import pandas as pd

from src.config import DB_PATH, MENU_POPULARITY_MAP


def _is_postgres() -> bool:
    url = os.environ.get("DATABASE_URL", "")
    return url.startswith("postgres://") or url.startswith("postgresql://")


def _sqlite_path() -> Path:
    if os.environ.get("VERCEL"):
        return Path("/tmp/smart_mess.db")
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return DB_PATH


@contextmanager
def _get_conn():
    if _is_postgres():
        import pg8000.dbapi  # type: ignore

        parsed = urllib.parse.urlparse(os.environ["DATABASE_URL"])
        conn = pg8000.dbapi.connect(
            user=parsed.username,
            password=parsed.password,
            host=parsed.hostname,
            port=parsed.port or 5432,
            database=parsed.path.lstrip("/"),
            ssl_context=True,
        )
        try:
            yield conn, "pg"
            conn.commit()
        finally:
            conn.close()
    else:
        conn = sqlite3.connect(_sqlite_path(), timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn, "sqlite"
            conn.commit()
        finally:
            conn.close()


def _ph(kind: str, n: int) -> str:
    token = "%s" if kind == "pg" else "?"
    return ", ".join([token] * n)


def init_db() -> None:
    """Create database tables if they do not exist."""
    id_col = "SERIAL PRIMARY KEY" if _is_postgres() else "INTEGER PRIMARY KEY AUTOINCREMENT"
    stmts = [
        f"""
        CREATE TABLE IF NOT EXISTS student_polls (
            id {id_col},
            poll_date TEXT NOT NULL,
            hostel_name TEXT NOT NULL,
            meal_type TEXT NOT NULL,
            action TEXT NOT NULL,
            menu_item TEXT,
            rating REAL,
            comment TEXT,
            created_at TEXT NOT NULL
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS mess_logs (
            id {id_col},
            log_date TEXT NOT NULL,
            hostel_name TEXT NOT NULL,
            meal_type TEXT NOT NULL,
            menu_item TEXT NOT NULL,
            semester_phase TEXT NOT NULL,
            weather TEXT NOT NULL,
            temperature_c REAL NOT NULL,
            registered_students INTEGER NOT NULL,
            actual_meals_served INTEGER NOT NULL,
            actual_waste_kg REAL NOT NULL,
            created_at TEXT NOT NULL
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS dish_adjustments (
            id {id_col},
            hostel_name TEXT NOT NULL,
            menu_item TEXT NOT NULL,
            adjusted_popularity REAL NOT NULL,
            source TEXT NOT NULL,
            note TEXT,
            updated_at TEXT NOT NULL
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS briefing_logs (
            id {id_col},
            run_date TEXT NOT NULL,
            delivery_status TEXT NOT NULL,
            summary_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """,
    ]
    with _get_conn() as (conn, _):
        cur = conn.cursor()
        for sql in stmts:
            cur.execute(sql)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def record_student_poll(
    *,
    poll_date: str,
    hostel_name: str,
    meal_type: str,
    action: str,
    menu_item: str | None = None,
    rating: float | None = None,
    comment: str = "",
) -> dict:
    init_db()
    ts = _now_iso()
    with _get_conn() as (conn, kind):
        cur = conn.cursor()
        cur.execute(
            f"INSERT INTO student_polls (poll_date, hostel_name, meal_type, action, menu_item, rating, comment, created_at) "
            f"VALUES ({_ph(kind, 8)})",
            (poll_date, hostel_name, meal_type, action, menu_item, rating, comment[:250], ts),
        )
    return get_live_poll_summary(poll_date=poll_date, hostel_name=hostel_name, meal_type=meal_type)


def get_live_poll_summary(
    *, poll_date: str, hostel_name: str, meal_type: str
) -> dict:
    init_db()
    with _get_conn() as (conn, kind):
        cur = conn.cursor()
        p = "%s" if kind == "pg" else "?"
        cur.execute(
            f"SELECT action, rating FROM student_polls "
            f"WHERE poll_date = {p} AND hostel_name = {p} AND meal_type = {p}",
            (poll_date, hostel_name, meal_type),
        )
        rows = cur.fetchall()

    skips = sum(1 for r in rows if r[0] == "skip")
    guests = sum(1 for r in rows if r[0] == "join_guest")
    ratings = [float(r[1]) for r in rows if r[1] is not None]
    avg_rating = round(sum(ratings) / len(ratings), 2) if ratings else None

    return {
        "poll_date": poll_date,
        "hostel_name": hostel_name,
        "meal_type": meal_type,
        "skip_count": skips,
        "guest_count": guests,
        "rating_count": len(ratings),
        "avg_rating": avg_rating,
    }


def get_recent_polls(limit: int = 12) -> list[dict]:
    init_db()
    with _get_conn() as (conn, kind):
        cur = conn.cursor()
        p = "%s" if kind == "pg" else "?"
        cur.execute(
            f"SELECT poll_date, hostel_name, meal_type, action, menu_item, rating, comment, created_at "
            f"FROM student_polls ORDER BY id DESC LIMIT {p}",
            (limit,),
        )
        rows = cur.fetchall()
    return [
        {
            "poll_date": r[0],
            "hostel_name": r[1],
            "meal_type": r[2],
            "action": r[3],
            "menu_item": r[4],
            "rating": r[5],
            "comment": r[6],
            "created_at": r[7],
        }
        for r in rows
    ]


def save_dish_adjustment(
    *, hostel_name: str, menu_item: str, adjusted_popularity: float, source: str, note: str = ""
) -> None:
    init_db()
    clamped = float(round(max(1.0, min(5.0, adjusted_popularity)), 2))
    with _get_conn() as (conn, kind):
        cur = conn.cursor()
        cur.execute(
            f"INSERT INTO dish_adjustments (hostel_name, menu_item, adjusted_popularity, source, note, updated_at) "
            f"VALUES ({_ph(kind, 6)})",
            (hostel_name, menu_item, clamped, source, note[:250], _now_iso()),
        )


def get_effective_popularity(hostel_name: str, menu_item: str) -> tuple[float, str]:
    """Return latest adjusted popularity (from student ratings or CV waste) or default catalog score."""
    init_db()
    base = float(MENU_POPULARITY_MAP.get(menu_item, 3.5))
    with _get_conn() as (conn, kind):
        cur = conn.cursor()
        p = "%s" if kind == "pg" else "?"
        cur.execute(
            f"SELECT adjusted_popularity, source FROM dish_adjustments "
            f"WHERE hostel_name = {p} AND menu_item = {p} ORDER BY id DESC LIMIT 1",
            (hostel_name, menu_item),
        )
        adj_row = cur.fetchone()

        cur.execute(
            f"SELECT rating FROM student_polls "
            f"WHERE hostel_name = {p} AND menu_item = {p} AND rating IS NOT NULL ORDER BY id DESC LIMIT 30",
            (hostel_name, menu_item),
        )
        poll_ratings = [float(r[0]) for r in cur.fetchall()]

    if adj_row is not None and poll_ratings:
        student_avg = sum(poll_ratings) / len(poll_ratings)
        blended = round(0.5 * float(adj_row[0]) + 0.5 * student_avg, 2)
        return blended, f"CV ({adj_row[1]}) + {len(poll_ratings)} student ratings"
    if adj_row is not None:
        return float(adj_row[0]), str(adj_row[1])
    if poll_ratings:
        # Shrinkage blend toward catalog prior so 1 vote doesn't swing wildly
        weight = min(0.7, len(poll_ratings) / 10.0)
        student_avg = sum(poll_ratings) / len(poll_ratings)
        return round((1 - weight) * base + weight * student_avg, 2), f"{len(poll_ratings)} student ratings"
    return base, "catalog_default"


def record_mess_log(
    *,
    log_date: str,
    hostel_name: str,
    meal_type: str,
    menu_item: str,
    semester_phase: str,
    weather: str,
    temperature_c: float,
    registered_students: int,
    actual_meals_served: int,
    actual_waste_kg: float,
) -> None:
    init_db()
    with _get_conn() as (conn, kind):
        cur = conn.cursor()
        cur.execute(
            f"INSERT INTO mess_logs (log_date, hostel_name, meal_type, menu_item, semester_phase, weather, "
            f"temperature_c, registered_students, actual_meals_served, actual_waste_kg, created_at) "
            f"VALUES ({_ph(kind, 11)})",
            (
                log_date,
                hostel_name,
                meal_type,
                menu_item,
                semester_phase,
                weather,
                float(temperature_c),
                int(registered_students),
                int(actual_meals_served),
                float(actual_waste_kg),
                _now_iso(),
            ),
        )


def get_mess_logs_df() -> pd.DataFrame:
    """Return logged nightly records formatted to match training schema."""
    init_db()
    with _get_conn() as (conn, _):
        cur = conn.cursor()
        cur.execute(
            "SELECT log_date, hostel_name, meal_type, menu_item, semester_phase, weather, "
            "temperature_c, registered_students, actual_meals_served, actual_waste_kg, created_at "
            "FROM mess_logs ORDER BY id DESC"
        )
        rows = cur.fetchall()

    if not rows:
        return pd.DataFrame()

    records = []
    for r in rows:
        dt = pd.to_datetime(r[0]).date()
        pop, _ = get_effective_popularity(r[1], r[3])
        records.append(
            {
                "date": r[0],
                "hostel_name": r[1],
                "meal_type": r[2],
                "day_of_week": dt.strftime("%A"),
                "day_of_week_num": dt.weekday(),
                "month": dt.month,
                "is_weekend": int(dt.weekday() >= 5),
                "is_public_holiday": 0,
                "semester_phase": r[4],
                "weather": r[5],
                "temperature_c": float(r[6]),
                "menu_item": r[3],
                "menu_popularity_score": pop,
                "registered_students": int(r[7]),
                "prev_day_same_meal_attendance": None,
                "rolling_7d_meal_avg": None,
                "actual_meals_served": int(r[8]),
                "naive_meals_prepared": int(round(r[7] * 0.78)),
                "naive_waste_kg": float(r[9]),
                "created_at": r[10],
            }
        )
    return pd.DataFrame(records)


def save_briefing_log(run_date: str, delivery_status: str, summary: dict) -> None:
    init_db()
    with _get_conn() as (conn, kind):
        cur = conn.cursor()
        cur.execute(
            f"INSERT INTO briefing_logs (run_date, delivery_status, summary_json, created_at) "
            f"VALUES ({_ph(kind, 4)})",
            (run_date, delivery_status, json.dumps(summary), _now_iso()),
        )


def get_storage_backend_name() -> str:
    return "PostgreSQL (DATABASE_URL)" if _is_postgres() else "SQLite (built-in)"
