"""Inference, uncertainty bounds, XAI factor breakdown, and waste-savings calculator."""

from __future__ import annotations

import math
from datetime import date
import joblib
import pandas as pd

from src.config import (
    CO2_KG_PER_KG_WASTE,
    COST_PER_PLATE_INR,
    HOSTEL_CONFIG,
    KG_PER_PLATE,
    MENU_CATALOG,
    MENU_POPULARITY_MAP,
    MODEL_PATH,
)


def load_model_bundle():
    """Load the serialized scikit-learn pipelines and metadata."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run `python -m src.train_model` first."
        )
    return joblib.load(MODEL_PATH)


def _make_feature_row(
    *,
    target_date: date,
    hostel_name: str,
    meal_type: str,
    semester_phase: str,
    weather: str,
    temperature_c: float,
    menu_item: str,
    menu_popularity_score: float,
    is_public_holiday: bool,
    effective_students: int,
    prev_day_same_meal_attendance: float | None,
    rolling_7d_meal_avg: float | None,
) -> pd.DataFrame:
    dow_num = target_date.weekday()
    return pd.DataFrame(
        [
            {
                "is_weekend": int(dow_num >= 5),
                "is_public_holiday": int(is_public_holiday),
                "temperature_c": float(temperature_c),
                "menu_popularity_score": float(menu_popularity_score),
                "registered_students": int(effective_students),
                "prev_day_same_meal_attendance": prev_day_same_meal_attendance,
                "rolling_7d_meal_avg": rolling_7d_meal_avg,
                "day_of_week_num": dow_num,
                "month": target_date.month,
                "hostel_name": hostel_name,
                "meal_type": meal_type,
                "semester_phase": semester_phase,
                "weather": weather,
                "menu_item": menu_item,
            }
        ]
    )


def _explain_prediction(
    pipeline,
    *,
    target_date: date,
    hostel_name: str,
    meal_type: str,
    semester_phase: str,
    weather: str,
    temperature_c: float,
    menu_item: str,
    menu_popularity_score: float,
    is_public_holiday: bool,
    registered_students: int,
    skip_opt_outs: int,
    guest_add_ons: int,
    prev_day_same_meal_attendance: float | None,
    rolling_7d_meal_avg: float | None,
    predicted_demand: int,
) -> list[dict]:
    """Compute interpretable per-factor plate contributions via sequential model ablation."""
    neutral_menu = MENU_CATALOG[meal_type][len(MENU_CATALOG[meal_type]) // 2][0]
    neutral_date = date(2025, 9, 10)  # Midweek regular non-holiday

    def _pred(row_df: pd.DataFrame) -> float:
        return float(pipeline.predict(row_df)[0])

    base_kwargs = dict(
        target_date=neutral_date,
        hostel_name=hostel_name,
        meal_type=meal_type,
        semester_phase="Regular",
        weather="Sunny",
        temperature_c=26.0,
        menu_item=neutral_menu,
        menu_popularity_score=3.2,
        is_public_holiday=False,
        effective_students=registered_students,
        prev_day_same_meal_attendance=prev_day_same_meal_attendance,
        rolling_7d_meal_avg=rolling_7d_meal_avg,
    )
    p0 = _pred(_make_feature_row(**base_kwargs))

    net_student_delta = max(20, registered_students - skip_opt_outs + guest_add_ons)
    steps: list[tuple[str, dict]] = [
        (
            f"Menu Popularity ({menu_popularity_score:.1f}/5)",
            {"menu_item": menu_item, "menu_popularity_score": menu_popularity_score},
        ),
        (
            f"Academic Phase ({semester_phase})",
            {"semester_phase": semester_phase},
        ),
        (
            f"Weather ({weather}, {temperature_c:.0f}°C)",
            {"weather": weather, "temperature_c": temperature_c},
        ),
        (
            f"Calendar ({target_date.strftime('%a')}{' • Holiday' if is_public_holiday else ''})",
            {"target_date": target_date, "is_public_holiday": is_public_holiday},
        ),
        (
            f"Live Student Poll (-{skip_opt_outs} skip / +{guest_add_ons} guest)",
            {"effective_students": net_student_delta},
        ),
    ]

    explanations = [
        {"factor": f"{hostel_name} {meal_type} Base", "impact_plates": round(p0)}
    ]
    cur_kwargs = dict(base_kwargs)
    prev_val = p0
    for label, updates in steps:
        cur_kwargs.update(updates)
        new_val = _pred(_make_feature_row(**cur_kwargs))
        explanations.append({"factor": label, "impact_plates": int(round(new_val - prev_val))})
        prev_val = new_val

    explanations.append({"factor": "Final Predicted Turnout", "impact_plates": predicted_demand})
    return explanations


def predict_single_meal(
    bundle: dict,
    *,
    target_date: date,
    hostel_name: str = "Boys Hostel 1",
    meal_type: str,
    semester_phase: str,
    weather: str,
    temperature_c: float,
    menu_item: str,
    menu_popularity_score: float | None = None,
    is_public_holiday: bool = False,
    registered_students: int | None = None,
    skip_opt_outs: int = 0,
    guest_add_ons: int = 0,
    prev_day_same_meal_attendance: float | None = None,
    rolling_7d_meal_avg: float | None = None,
    safety_buffer_pct: float = 6.0,
) -> dict:
    """Predict expected turnout, P10-P90 range, XAI drivers, and waste savings."""
    if menu_popularity_score is None:
        menu_popularity_score = MENU_POPULARITY_MAP.get(menu_item, 3.5)

    if registered_students is None:
        registered_students = HOSTEL_CONFIG.get(hostel_name, {}).get("default_students", 600)

    effective_students = max(
        20, int(registered_students) - max(0, int(skip_opt_outs)) + max(0, int(guest_add_ons))
    )
    row = _make_feature_row(
        target_date=target_date,
        hostel_name=hostel_name,
        meal_type=meal_type,
        semester_phase=semester_phase,
        weather=weather,
        temperature_c=temperature_c,
        menu_item=menu_item,
        menu_popularity_score=menu_popularity_score,
        is_public_holiday=is_public_holiday,
        effective_students=effective_students,
        prev_day_same_meal_attendance=prev_day_same_meal_attendance,
        rolling_7d_meal_avg=rolling_7d_meal_avg,
    )

    pipeline = bundle["pipeline"]
    raw_pred = float(pipeline.predict(row)[0])
    predicted_demand = int(max(20, min(effective_students, round(raw_pred))))

    q10_pipe = bundle.get("q10_pipeline")
    q90_pipe = bundle.get("q90_pipeline")
    if q10_pipe is not None and q90_pipe is not None:
        raw_low = float(q10_pipe.predict(row)[0])
        raw_high = float(q90_pipe.predict(row)[0])
        predicted_low = int(max(20, min(predicted_demand, round(min(raw_low, raw_high)))))
        predicted_high = int(
            min(effective_students, max(predicted_demand, round(max(raw_low, raw_high))))
        )
    else:
        predicted_low = int(max(20, round(predicted_demand * 0.94)))
        predicted_high = int(min(effective_students, round(predicted_demand * 1.06)))

    recommended_prep = int(
        min(effective_students, math.ceil(predicted_demand * (1.0 + safety_buffer_pct / 100.0)))
    )
    smart_p90_prep = int(min(effective_students, max(recommended_prep, predicted_high)))

    static_rates = {"Breakfast": 0.62, "Lunch": 0.82, "Snacks": 0.50, "Dinner": 0.78}
    h_bias = HOSTEL_CONFIG.get(hostel_name, {}).get("meal_bias", {}).get(meal_type, 1.0)
    phase_scale = 0.45 if semester_phase == "Semester_Break" else 1.0
    naive_prep = int(
        min(
            registered_students,
            round(registered_students * static_rates[meal_type] * h_bias * phase_scale * 1.12),
        )
    )

    naive_excess = max(0, naive_prep - predicted_demand)
    ml_excess = max(0, recommended_prep - predicted_demand)
    plates_saved = max(0, naive_excess - ml_excess)
    waste_saved_kg = round(plates_saved * KG_PER_PLATE, 2)
    co2_saved_kg = round(waste_saved_kg * CO2_KG_PER_KG_WASTE, 2)

    explanations = _explain_prediction(
        pipeline,
        target_date=target_date,
        hostel_name=hostel_name,
        meal_type=meal_type,
        semester_phase=semester_phase,
        weather=weather,
        temperature_c=temperature_c,
        menu_item=menu_item,
        menu_popularity_score=float(menu_popularity_score),
        is_public_holiday=is_public_holiday,
        registered_students=int(registered_students),
        skip_opt_outs=max(0, int(skip_opt_outs)),
        guest_add_ons=max(0, int(guest_add_ons)),
        prev_day_same_meal_attendance=prev_day_same_meal_attendance,
        rolling_7d_meal_avg=rolling_7d_meal_avg,
        predicted_demand=predicted_demand,
    )

    return {
        "hostel_name": hostel_name,
        "predicted_demand": predicted_demand,
        "predicted_low": predicted_low,
        "predicted_high": predicted_high,
        "uncertainty_spread": predicted_high - predicted_low,
        "recommended_prep": recommended_prep,
        "smart_p90_prep": smart_p90_prep,
        "naive_prep": naive_prep,
        "plates_saved": plates_saved,
        "waste_saved_kg": waste_saved_kg,
        "co2_saved_kg": co2_saved_kg,
        "cost_saved_inr": round(plates_saved * COST_PER_PLATE_INR, 0),
        "naive_waste_kg": round(naive_excess * KG_PER_PLATE, 2),
        "ml_buffer_kg": round(ml_excess * KG_PER_PLATE, 2),
        "explanations": explanations,
    }


def predict_batch(bundle: dict, df_plan: pd.DataFrame, safety_buffer_pct: float = 6.0) -> pd.DataFrame:
    """Run batch predictions (with P10/P90 bounds) for a multi-day mess plan."""
    pipeline = bundle["pipeline"]
    features = bundle["features"]
    preds = pipeline.predict(df_plan[features])

    q10_pipe = bundle.get("q10_pipeline")
    q90_pipe = bundle.get("q90_pipeline")
    q10_preds = q10_pipe.predict(df_plan[features]) if q10_pipe is not None else preds * 0.94
    q90_preds = q90_pipe.predict(df_plan[features]) if q90_pipe is not None else preds * 1.06

    out = df_plan.copy()
    out["predicted_demand"] = [
        int(max(20, min(reg, round(p))))
        for p, reg in zip(preds, out["registered_students"])
    ]
    out["predicted_low"] = [
        int(max(20, min(d, round(min(lo, hi)))))
        for d, lo, hi in zip(out["predicted_demand"], q10_preds, q90_preds)
    ]
    out["predicted_high"] = [
        int(min(reg, max(d, round(max(lo, hi)))))
        for d, reg, lo, hi in zip(
            out["predicted_demand"], out["registered_students"], q10_preds, q90_preds
        )
    ]
    out["recommended_prep"] = [
        int(min(reg, math.ceil(d * (1.0 + safety_buffer_pct / 100.0))))
        for d, reg in zip(out["predicted_demand"], out["registered_students"])
    ]
    out["estimated_food_kg"] = (out["recommended_prep"] * KG_PER_PLATE).round(1)
    return out
