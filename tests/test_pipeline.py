"""Automated tests for multi-hostel ML, live feedback, calendar, CV waste, briefing, and API."""

from __future__ import annotations

import base64
import io
from datetime import date

import pandas as pd
from PIL import Image, ImageDraw

from src.calendar_service import SAMPLE_ACADEMIC_ICS, classify_date_from_events, parse_ics_events
from src.config import DATA_PATH, HOSTELS, METRICS_PATH, MODEL_PATH
from src.data_generator import generate_mess_dataset
from src.predictor import load_model_bundle, predict_batch, predict_single_meal
from src.train_model import chronological_split, train_and_evaluate
from src.vision_analyzer import analyze_tray_waste


def test_dataset_generation_and_schema(tmp_path):
    csv_path = tmp_path / "mess.csv"
    df = generate_mess_dataset(num_days=30, output_path=csv_path)

    assert csv_path.exists()
    assert len(df) == 30 * 4 * len(HOSTELS)
    assert set(df["hostel_name"].unique()) == set(HOSTELS)
    assert (df["actual_meals_served"] > 0).all()
    assert (df["actual_meals_served"] <= df["registered_students"]).all()


def test_chronological_split_has_no_date_overlap():
    df = pd.read_csv(DATA_PATH)
    train_df, val_df, test_df = chronological_split(df)

    train_dates = set(train_df["date"])
    val_dates = set(val_df["date"])
    test_dates = set(test_df["date"])

    assert train_dates.isdisjoint(val_dates)
    assert val_dates.isdisjoint(test_dates)
    assert train_dates.isdisjoint(test_dates)
    assert max(train_dates) < min(val_dates)
    assert max(val_dates) < min(test_dates)


def test_trained_model_beats_naive_baseline():
    results = train_and_evaluate()
    assert MODEL_PATH.exists()
    assert METRICS_PATH.exists()
    assert results["test_metrics"]["mae"] < results["test_naive_metrics"]["mae"]
    assert results["test_metrics"]["r2"] > 0.90
    assert results["interval_coverage_pct"] >= 60.0
    assert results["business_impact_test_period"]["waste_reduction_pct"] > 30.0


def test_single_batch_intervals_and_xai():
    bundle = load_model_bundle()

    biryani = predict_single_meal(
        bundle,
        target_date=date(2025, 11, 10),
        hostel_name="Boys Hostel 1",
        meal_type="Lunch",
        semester_phase="Regular",
        weather="Rainy",
        temperature_c=24.0,
        menu_item="Hyderabadi Veg Biryani & Raita",
        menu_popularity_score=4.9,
        registered_students=600,
    )
    lauki = predict_single_meal(
        bundle,
        target_date=date(2025, 11, 10),
        hostel_name="Boys Hostel 1",
        meal_type="Lunch",
        semester_phase="Regular",
        weather="Sunny",
        temperature_c=32.0,
        menu_item="Lauki Sabzi & Tawa Roti",
        menu_popularity_score=1.8,
        registered_students=600,
    )

    assert biryani["predicted_low"] <= biryani["predicted_demand"] <= biryani["predicted_high"]
    assert biryani["recommended_prep"] >= biryani["predicted_demand"]
    assert biryani["predicted_demand"] > lauki["predicted_demand"]
    assert len(biryani["explanations"]) >= 5

    batch_df = pd.DataFrame(
        [
            {
                "is_weekend": 0,
                "is_public_holiday": 0,
                "temperature_c": 25.0,
                "menu_popularity_score": 4.6,
                "registered_students": 500,
                "prev_day_same_meal_attendance": None,
                "rolling_7d_meal_avg": None,
                "day_of_week_num": 0,
                "month": 11,
                "hostel_name": "Girls Hostel 1",
                "meal_type": "Breakfast",
                "semester_phase": "Regular",
                "weather": "Sunny",
                "menu_item": "Aloo Paratha & Curd",
            }
        ]
    )
    out = predict_batch(bundle, batch_df)
    assert len(out) == 1
    assert out.loc[0, "predicted_low"] <= out.loc[0, "predicted_demand"] <= out.loc[0, "predicted_high"]


def test_ics_calendar_and_vision_analyzer():
    events = parse_ics_events(SAMPLE_ACADEMIC_ICS)
    assert len(events) >= 4
    midterm = classify_date_from_events(date(2025, 11, 12), events)
    assert midterm["semester_phase"] == "Midterm_Exam"
    holiday = classify_date_from_events(date(2025, 11, 20), events)
    assert holiday["is_public_holiday"] is True

    # Create synthetic high-waste tray PNG image
    img = Image.new("RGB", (160, 160), color=(200, 205, 210))
    draw = ImageDraw.Draw(img)
    draw.rectangle([25, 25, 135, 135], fill=(217, 119, 6))
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    res = analyze_tray_waste(buf.getvalue(), menu_item="Rajma Chawal & Papad", current_popularity=4.6)
    assert res["waste_pct"] > 40.0
    assert res["adjusted_popularity"] < 4.6


def test_fastapi_full_endpoints():
    from fastapi.testclient import TestClient
    from api_server import app

    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/api/health").json()["status"] == "ok"
    assert len(client.get("/api/meta").json()["hostels"]) == len(HOSTELS)

    # Student poll submission feeds into live poll summary
    poll_res = client.post(
        "/api/student/poll",
        json={
            "poll_date": "2025-11-10",
            "hostel_name": "Boys Hostel 1",
            "meal_type": "Lunch",
            "action": "skip",
            "menu_item": "Hyderabadi Veg Biryani & Raita",
            "rating": 4.0,
            "comment": "Skipping today",
        },
    )
    assert poll_res.status_code == 200
    assert poll_res.json()["summary"]["skip_count"] >= 1

    # Prediction with P10-P90 + XAI
    r_pred = client.post(
        "/api/predict",
        json={
            "target_date": "2025-11-10",
            "hostel_name": "Boys Hostel 1",
            "meal_type": "Lunch",
            "semester_phase": "Regular",
            "weather": "Sunny",
            "temperature_c": 27.0,
            "menu_item": "Hyderabadi Veg Biryani & Raita",
        },
    )
    assert r_pred.status_code == 200
    pdata = r_pred.json()
    assert pdata["applied_skips"] >= 1
    assert "explanations" in pdata and "co2_saved_kg" in pdata

    # Weekly plan with .ics text
    r_week = client.post(
        "/api/weekly-plan",
        json={"hostel_name": "Main Canteen", "ics_text": SAMPLE_ACADEMIC_ICS},
    )
    assert r_week.status_code == 200
    assert len(r_week.json()["items"]) == 28

    # Nightly mess log
    r_log = client.post(
        "/api/mess-log",
        json={
            "log_date": "2025-11-10",
            "hostel_name": "Boys Hostel 1",
            "meal_type": "Lunch",
            "menu_item": "Hyderabadi Veg Biryani & Raita",
            "actual_meals_served": 465,
            "actual_waste_kg": 8.0,
        },
    )
    assert r_log.status_code == 200
    assert r_log.json()["logged_count"] >= 1

    # Vision endpoint
    img = Image.new("RGB", (80, 80), color=(200, 200, 205))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    r_vis = client.post(
        "/api/vision/analyze",
        json={
            "image_base64": b64,
            "mime_type": "image/png",
            "hostel_name": "Girls Hostel 1",
            "menu_item": "Pav Bhaji",
            "apply_adjustment": False,
        },
    )
    assert r_vis.status_code == 200
    assert "waste_pct" in r_vis.json()

    # Daily briefing preview
    r_br = client.get("/api/briefing/preview")
    assert r_br.status_code == 200
    assert len(r_br.json()["hostels"]) == len(HOSTELS)
