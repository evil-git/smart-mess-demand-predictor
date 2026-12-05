"""FastAPI web API entrypoint for Vercel deployment and local web serving."""

from __future__ import annotations

import base64
import inspect
import json
import os
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from src.briefing_service import build_daily_briefing, dispatch_briefing
from src.calendar_service import (
    SAMPLE_ACADEMIC_ICS,
    classify_date_from_events,
    parse_ics_events,
)
from src.config import (
    BASE_DIR,
    CAMPUS_CITIES,
    CO2_KG_PER_KG_WASTE,
    COST_PER_PLATE_INR,
    DATA_PATH,
    HOSTEL_CONFIG,
    HOSTELS,
    KG_PER_PLATE,
    MEAL_TYPES,
    MENU_CATALOG,
    MENU_POPULARITY_MAP,
    METRICS_PATH,
    MODEL_PATH,
    SEMESTER_PHASES,
    WEATHER_CONDITIONS,
)
from src.data_generator import generate_mess_dataset
from src.predictor import load_model_bundle, predict_batch, predict_single_meal
from src.storage import (
    get_effective_popularity,
    get_live_poll_summary,
    get_mess_logs_df,
    get_recent_polls,
    get_storage_backend_name,
    init_db,
    record_mess_log,
    record_student_poll,
    save_dish_adjustment,
)
from src.train_model import train_and_evaluate
from src.vision_analyzer import analyze_tray_waste
from src.weather_service import fetch_7day_forecast, fetch_campus_weather

_fastapi_kwargs: dict = {
    "title": "Smart Mess Demand & Food-Waste Predictor API",
    "version": "2.0.0",
}
if "telemetry" in inspect.signature(FastAPI.__init__).parameters:
    _fastapi_kwargs["telemetry"] = {"tracing": False, "metrics": False, "logs": False}

app = FastAPI(**_fastapi_kwargs)


class PredictRequest(BaseModel):
    target_date: date = Field(default=date(2025, 11, 10))
    hostel_name: str = Field(default="Boys Hostel 1")
    meal_type: str = Field(default="Lunch")
    semester_phase: str = Field(default="Regular")
    weather: str = Field(default="Sunny")
    temperature_c: float = Field(default=26.0, ge=0.0, le=50.0)
    menu_item: str = Field(default="Hyderabadi Veg Biryani & Raita")
    menu_popularity_score: float | None = Field(default=None, ge=1.0, le=5.0)
    is_public_holiday: bool = Field(default=False)
    registered_students: int | None = Field(default=None, ge=50, le=5000)
    skip_opt_outs: int | None = Field(default=None, ge=0, le=2000)
    guest_add_ons: int | None = Field(default=None, ge=0, le=500)
    use_live_feedback: bool = Field(default=True)
    prev_day_same_meal_attendance: float | None = Field(default=None, ge=0.0)
    rolling_7d_meal_avg: float | None = Field(default=None, ge=0.0)
    safety_buffer_pct: float = Field(default=6.0, ge=0.0, le=25.0)


class WeeklyPlanRequest(BaseModel):
    start_date: date = Field(default=date(2025, 11, 17))
    hostel_name: str = Field(default="Boys Hostel 1")
    semester_phase: str = Field(default="Regular")
    weather: str = Field(default="Sunny")
    temperature_c: float = Field(default=26.0, ge=0.0, le=50.0)
    registered_students: int | None = Field(default=None, ge=50, le=5000)
    safety_buffer_pct: float = Field(default=6.0, ge=0.0, le=25.0)
    use_live_weather: bool = Field(default=False)
    city: str = Field(default="New Delhi")
    ics_text: str | None = Field(default=None)


class StudentPollRequest(BaseModel):
    poll_date: date = Field(default_factory=date.today)
    hostel_name: str = Field(default="Boys Hostel 1")
    meal_type: str = Field(default="Dinner")
    action: str = Field(default="skip")  # "skip" | "join_guest" | "rate_only"
    menu_item: str | None = Field(default=None)
    rating: float | None = Field(default=None, ge=1.0, le=5.0)
    comment: str = Field(default="", max_length=250)


class MessLogRequest(BaseModel):
    log_date: date = Field(default_factory=date.today)
    hostel_name: str = Field(default="Boys Hostel 1")
    meal_type: str = Field(default="Lunch")
    menu_item: str = Field(default="Hyderabadi Veg Biryani & Raita")
    semester_phase: str = Field(default="Regular")
    weather: str = Field(default="Sunny")
    temperature_c: float = Field(default=26.0, ge=0.0, le=50.0)
    registered_students: int = Field(default=600, ge=20, le=5000)
    actual_meals_served: int = Field(ge=1, le=5000)
    actual_waste_kg: float = Field(default=0.0, ge=0.0, le=2000.0)


class VisionAnalyzeRequest(BaseModel):
    image_base64: str
    mime_type: str = Field(default="image/jpeg")
    hostel_name: str = Field(default="Boys Hostel 1")
    menu_item: str = Field(default="Rajma Chawal & Papad")
    apply_adjustment: bool = Field(default=True)


class CalendarParseRequest(BaseModel):
    ics_text: str
    target_date: date = Field(default_factory=date.today)


_TMP_ROOT = Path("/tmp/smart_mess")


def _active_paths() -> tuple[Path, Path, Path]:
    if MODEL_PATH.exists() and DATA_PATH.exists() and METRICS_PATH.exists():
        return DATA_PATH, MODEL_PATH, METRICS_PATH

    tmp_data = _TMP_ROOT / "mess_demand.csv"
    tmp_model = _TMP_ROOT / "demand_model.joblib"
    tmp_metrics = _TMP_ROOT / "metrics.json"
    tmp_preds = _TMP_ROOT / "test_predictions.csv"
    if not (tmp_data.exists() and tmp_model.exists() and tmp_metrics.exists()):
        _TMP_ROOT.mkdir(parents=True, exist_ok=True)
        generate_mess_dataset(output_path=tmp_data)
        train_and_evaluate(
            data_path=tmp_data,
            model_path=tmp_model,
            metrics_path=tmp_metrics,
            test_preds_path=tmp_preds,
        )
    return tmp_data, tmp_model, tmp_metrics


@lru_cache(maxsize=1)
def get_bundle() -> dict:
    _, model_path, _ = _active_paths()
    if model_path == MODEL_PATH:
        return load_model_bundle()
    import joblib
    return joblib.load(model_path)


@lru_cache(maxsize=1)
def get_insights_payload() -> dict:
    data_path, _, metrics_path = _active_paths()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    df = pd.read_csv(data_path)

    meal_avg = (
        df.groupby("meal_type", as_index=False)[["actual_meals_served", "naive_waste_kg"]]
        .mean()
        .round(1)
    )
    meal_order = {m: i for i, m in enumerate(MEAL_TYPES)}
    meal_avg["_ord"] = meal_avg["meal_type"].map(meal_order)
    meal_avg = meal_avg.sort_values("_ord").drop(columns=["_ord"])

    hostel_avg = (
        df.groupby("hostel_name", as_index=False)[["actual_meals_served", "naive_waste_kg"]]
        .mean()
        .round(1)
    )

    phase_avg = (
        df.groupby("semester_phase", as_index=False)["actual_meals_served"]
        .mean()
        .round(1)
        .sort_values("actual_meals_served", ascending=False)
    )

    return {
        "metrics": metrics,
        "eda": {
            "total_rows": int(len(df)),
            "by_meal_type": meal_avg.to_dict(orient="records"),
            "by_hostel": hostel_avg.to_dict(orient="records"),
            "by_semester_phase": phase_avg.to_dict(orient="records"),
        },
    }


@app.get("/api/health")
def health() -> dict:
    init_db()
    bundle = get_bundle()
    return {
        "status": "ok",
        "model": bundle["model_name"],
        "storage": get_storage_backend_name(),
    }


@app.get("/api/meta")
def metadata() -> dict:
    return {
        "hostels": HOSTELS,
        "hostel_defaults": {h: cfg["default_students"] for h, cfg in HOSTEL_CONFIG.items()},
        "campus_cities": list(CAMPUS_CITIES.keys()),
        "meal_types": MEAL_TYPES,
        "semester_phases": SEMESTER_PHASES,
        "weather_conditions": WEATHER_CONDITIONS,
        "menu_catalog": {
            meal: [{"name": name, "popularity": pop} for name, pop in items]
            for meal, items in MENU_CATALOG.items()
        },
        "menu_popularity_map": MENU_POPULARITY_MAP,
        "cost_per_plate_inr": COST_PER_PLATE_INR,
        "kg_per_plate": KG_PER_PLATE,
        "co2_kg_per_kg_waste": CO2_KG_PER_KG_WASTE,
        "storage_backend": get_storage_backend_name(),
    }


@app.get("/api/weather")
def live_weather(city: str = Query(default="New Delhi")) -> dict:
    return fetch_campus_weather(city)


@app.get("/api/weather/7day")
def live_weather_7day(city: str = Query(default="New Delhi")) -> dict:
    return fetch_7day_forecast(city)


@app.get("/api/calendar/sample.ics")
def sample_ics() -> PlainTextResponse:
    return PlainTextResponse(
        SAMPLE_ACADEMIC_ICS,
        media_type="text/calendar",
        headers={"Content-Disposition": "attachment; filename=campus_calendar.ics"},
    )


@app.post("/api/calendar/parse")
def parse_calendar(req: CalendarParseRequest) -> dict:
    events = parse_ics_events(req.ics_text)
    matched = classify_date_from_events(req.target_date, events)
    return {"events_count": len(events), "events": events, "target_day": matched}


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict:
    if req.hostel_name not in HOSTELS:
        raise HTTPException(status_code=400, detail="Invalid hostel_name")
    if req.meal_type not in MEAL_TYPES:
        raise HTTPException(status_code=400, detail="Invalid meal_type")
    if req.semester_phase not in SEMESTER_PHASES:
        raise HTTPException(status_code=400, detail="Invalid semester_phase")
    if req.weather not in WEATHER_CONDITIONS:
        raise HTTPException(status_code=400, detail="Invalid weather")

    pop = req.menu_popularity_score
    pop_source = "manual"
    skips = req.skip_opt_outs if req.skip_opt_outs is not None else 0
    guests = req.guest_add_ons if req.guest_add_ons is not None else 0

    if req.use_live_feedback:
        live_pop, pop_source = get_effective_popularity(req.hostel_name, req.menu_item)
        if pop is None:
            pop = live_pop
        poll_summary = get_live_poll_summary(
            poll_date=req.target_date.isoformat(),
            hostel_name=req.hostel_name,
            meal_type=req.meal_type,
        )
        if req.skip_opt_outs is None:
            skips = poll_summary["skip_count"]
        if req.guest_add_ons is None:
            guests = poll_summary["guest_count"]

    bundle = get_bundle()
    result = predict_single_meal(
        bundle,
        target_date=req.target_date,
        hostel_name=req.hostel_name,
        meal_type=req.meal_type,
        semester_phase=req.semester_phase,
        weather=req.weather,
        temperature_c=req.temperature_c,
        menu_item=req.menu_item,
        menu_popularity_score=pop,
        is_public_holiday=req.is_public_holiday,
        registered_students=req.registered_students,
        skip_opt_outs=skips,
        guest_add_ons=guests,
        prev_day_same_meal_attendance=req.prev_day_same_meal_attendance,
        rolling_7d_meal_avg=req.rolling_7d_meal_avg,
        safety_buffer_pct=req.safety_buffer_pct,
    )
    return {
        **result,
        "effective_popularity": pop if pop is not None else MENU_POPULARITY_MAP.get(req.menu_item, 3.5),
        "popularity_source": pop_source,
        "applied_skips": skips,
        "applied_guests": guests,
        "day_of_week": req.target_date.strftime("%A"),
        "model_name": bundle["model_name"],
    }


@app.post("/api/weekly-plan")
def weekly_plan(req: WeeklyPlanRequest) -> dict:
    if req.hostel_name not in HOSTELS:
        raise HTTPException(status_code=400, detail="Invalid hostel_name")
    if req.semester_phase not in SEMESTER_PHASES:
        raise HTTPException(status_code=400, detail="Invalid semester_phase")
    if req.weather not in WEATHER_CONDITIONS:
        raise HTTPException(status_code=400, detail="Invalid weather")

    reg = req.registered_students or HOSTEL_CONFIG[req.hostel_name]["default_students"]
    wx_days = (
        fetch_7day_forecast(req.city, start_date=req.start_date)["days"]
        if req.use_live_weather
        else []
    )
    cal_events = parse_ics_events(req.ics_text) if req.ics_text else []

    rows = []
    for day_offset in range(7):
        cur = req.start_date + timedelta(days=day_offset)
        dow = cur.weekday()
        day_wx = (
            wx_days[day_offset]
            if day_offset < len(wx_days)
            else {"weather": req.weather, "temperature_c": req.temperature_c}
        )
        cal_info = (
            classify_date_from_events(cur, cal_events)
            if cal_events
            else {"semester_phase": req.semester_phase, "is_public_holiday": False}
        )
        for meal in MEAL_TYPES:
            opts = MENU_CATALOG[meal]
            menu_item, _ = opts[(day_offset + MEAL_TYPES.index(meal)) % len(opts)]
            pop, _ = get_effective_popularity(req.hostel_name, menu_item)
            rows.append(
                {
                    "date": cur.isoformat(),
                    "day_of_week": cur.strftime("%A"),
                    "hostel_name": req.hostel_name,
                    "meal_type": meal,
                    "menu_item": menu_item,
                    "menu_popularity_score": pop,
                    "semester_phase": cal_info["semester_phase"],
                    "weather": day_wx["weather"],
                    "temperature_c": day_wx["temperature_c"],
                    "is_public_holiday": int(cal_info["is_public_holiday"]),
                    "is_weekend": int(dow >= 5),
                    "day_of_week_num": dow,
                    "month": cur.month,
                    "registered_students": reg,
                    "prev_day_same_meal_attendance": None,
                    "rolling_7d_meal_avg": None,
                }
            )

    bundle = get_bundle()
    forecast = predict_batch(
        bundle, pd.DataFrame(rows), safety_buffer_pct=req.safety_buffer_pct
    )
    cols = [
        "date",
        "day_of_week",
        "hostel_name",
        "meal_type",
        "menu_item",
        "menu_popularity_score",
        "semester_phase",
        "weather",
        "temperature_c",
        "predicted_demand",
        "predicted_low",
        "predicted_high",
        "recommended_prep",
        "estimated_food_kg",
    ]
    return {"items": forecast[cols].to_dict(orient="records")}


@app.post("/api/student/poll")
def submit_student_poll(req: StudentPollRequest) -> dict:
    if req.hostel_name not in HOSTELS:
        raise HTTPException(status_code=400, detail="Invalid hostel_name")
    if req.meal_type not in MEAL_TYPES:
        raise HTTPException(status_code=400, detail="Invalid meal_type")
    if req.action not in ("skip", "join_guest", "rate_only"):
        raise HTTPException(status_code=400, detail="Invalid poll action")

    summary = record_student_poll(
        poll_date=req.poll_date.isoformat(),
        hostel_name=req.hostel_name,
        meal_type=req.meal_type,
        action=req.action,
        menu_item=req.menu_item,
        rating=req.rating,
        comment=req.comment,
    )
    return {"summary": summary, "recent": get_recent_polls(limit=10)}


@app.get("/api/student/poll")
def read_student_poll(
    poll_date: date = Query(default_factory=date.today),
    hostel_name: str = Query(default="Boys Hostel 1"),
    meal_type: str = Query(default="Dinner"),
) -> dict:
    return {
        "summary": get_live_poll_summary(
            poll_date=poll_date.isoformat(),
            hostel_name=hostel_name,
            meal_type=meal_type,
        ),
        "recent": get_recent_polls(limit=10),
    }


@app.post("/api/mess-log")
def add_mess_log(req: MessLogRequest) -> dict:
    record_mess_log(
        log_date=req.log_date.isoformat(),
        hostel_name=req.hostel_name,
        meal_type=req.meal_type,
        menu_item=req.menu_item,
        semester_phase=req.semester_phase,
        weather=req.weather,
        temperature_c=req.temperature_c,
        registered_students=req.registered_students,
        actual_meals_served=req.actual_meals_served,
        actual_waste_kg=req.actual_waste_kg,
    )
    df_logs = get_mess_logs_df()
    return {"logged_count": len(df_logs), "logs": df_logs.head(15).to_dict(orient="records")}


@app.get("/api/mess-log")
def list_mess_logs() -> dict:
    df_logs = get_mess_logs_df()
    return {
        "logged_count": len(df_logs),
        "logs": df_logs.head(15).to_dict(orient="records") if len(df_logs) else [],
    }


@app.post("/api/retrain")
def retrain_on_logs() -> dict:
    data_path, model_path, metrics_path = _active_paths()
    extra_df = get_mess_logs_df()
    if len(extra_df) > 0:
        extra_df = extra_df.drop(columns=["created_at"], errors="ignore")

    summary = train_and_evaluate(
        data_path=data_path,
        model_path=model_path if not os.environ.get("VERCEL") else _TMP_ROOT / "demand_model.joblib",
        metrics_path=metrics_path if not os.environ.get("VERCEL") else _TMP_ROOT / "metrics.json",
        test_preds_path=_TMP_ROOT / "test_predictions.csv"
        if os.environ.get("VERCEL")
        else BASE_DIR / "models" / "test_predictions.csv",
        extra_rows=extra_df,
    )
    get_bundle.cache_clear()
    get_insights_payload.cache_clear()
    return {
        "status": "retrained",
        "extra_campus_rows_used": int(len(extra_df)),
        "selected_model": summary["selected_model"],
        "test_metrics": summary["test_metrics"],
    }


@app.post("/api/vision/analyze")
def vision_analyze(req: VisionAnalyzeRequest) -> dict:
    raw_b64 = req.image_base64.split(",", 1)[-1]
    try:
        image_bytes = base64.b64decode(raw_b64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}")

    cur_pop, _ = get_effective_popularity(req.hostel_name, req.menu_item)
    analysis = analyze_tray_waste(
        image_bytes,
        menu_item=req.menu_item,
        mime_type=req.mime_type,
        current_popularity=cur_pop,
    )
    if req.apply_adjustment:
        save_dish_adjustment(
            hostel_name=req.hostel_name,
            menu_item=req.menu_item,
            adjusted_popularity=analysis["adjusted_popularity"],
            source=analysis["engine"],
            note=analysis["summary"],
        )
    return analysis


@app.get("/api/briefing/preview")
def preview_briefing(
    city: str = Query(default="New Delhi"),
    semester_phase: str = Query(default="Regular"),
) -> dict:
    bundle = get_bundle()
    return build_daily_briefing(bundle, city=city, semester_phase=semester_phase)


@app.post("/api/cron/briefing")
def cron_briefing(authorization: str | None = Header(default=None)) -> dict:
    cron_secret = os.environ.get("CRON_SECRET")
    if cron_secret and authorization != f"Bearer {cron_secret}":
        raise HTTPException(status_code=401, detail="Unauthorized")

    bundle = get_bundle()
    briefing = build_daily_briefing(bundle)
    return dispatch_briefing(briefing)


@app.get("/api/insights")
def insights() -> dict:
    return get_insights_payload()


if not os.environ.get("VERCEL"):
    _index_file = Path(BASE_DIR) / "public" / "index.html"

    @app.get("/", include_in_schema=False)
    def local_index():
        if _index_file.exists():
            return FileResponse(_index_file)
        return {"message": "Smart Mess Demand Predictor API is running"}
