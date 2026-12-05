"""Interactive Streamlit dashboard for the Smart Mess AI Platform."""

from __future__ import annotations

import json
from datetime import date, timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.briefing_service import build_daily_briefing
from src.calendar_service import SAMPLE_ACADEMIC_ICS, classify_date_from_events, parse_ics_events
from src.config import (
    CAMPUS_CITIES,
    COST_PER_PLATE_INR,
    DATA_PATH,
    HOSTEL_CONFIG,
    HOSTELS,
    MEAL_TYPES,
    MENU_CATALOG,
    MENU_POPULARITY_MAP,
    METRICS_PATH,
    MODEL_PATH,
    SEMESTER_PHASES,
    TEST_PREDICTIONS_PATH,
    WEATHER_CONDITIONS,
)
from src.data_generator import generate_mess_dataset
from src.predictor import load_model_bundle, predict_batch, predict_single_meal
from src.storage import (
    get_effective_popularity,
    get_live_poll_summary,
    get_mess_logs_df,
    get_recent_polls,
    record_mess_log,
    record_student_poll,
    save_dish_adjustment,
)
from src.train_model import train_and_evaluate
from src.vision_analyzer import analyze_tray_waste
from src.weather_service import fetch_campus_weather

st.set_page_config(
    page_title="Smart mess AI — demand, vision & waste platform",
    page_icon=":material/restaurant:",
    layout="wide",
)


@st.cache_resource
def get_assets():
    """Ensure dataset and trained model exist, then load them into memory."""
    if not DATA_PATH.exists():
        generate_mess_dataset(output_path=DATA_PATH)
    if not MODEL_PATH.exists() or not METRICS_PATH.exists() or not TEST_PREDICTIONS_PATH.exists():
        train_and_evaluate()

    bundle = load_model_bundle()
    df = pd.read_csv(DATA_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    test_preds = pd.read_csv(TEST_PREDICTIONS_PATH)
    return bundle, df, metrics, test_preds


def _build_default_week_plan(start: date, hostel_name: str, registered: int) -> pd.DataFrame:
    rows = []
    for day_offset in range(7):
        cur_date = start + timedelta(days=day_offset)
        dow = cur_date.weekday()
        for meal in MEAL_TYPES:
            options = MENU_CATALOG[meal]
            menu_item, _ = options[(day_offset + MEAL_TYPES.index(meal)) % len(options)]
            pop, _ = get_effective_popularity(hostel_name, menu_item)
            rows.append(
                {
                    "date": cur_date.isoformat(),
                    "day_of_week": cur_date.strftime("%A"),
                    "hostel_name": hostel_name,
                    "meal_type": meal,
                    "menu_item": menu_item,
                    "menu_popularity_score": pop,
                    "semester_phase": "Regular",
                    "weather": "Cloudy" if day_offset % 3 == 0 else "Sunny",
                    "temperature_c": 26.0,
                    "is_public_holiday": 0,
                    "is_weekend": int(dow >= 5),
                    "day_of_week_num": dow,
                    "month": cur_date.month,
                    "registered_students": registered,
                    "prev_day_same_meal_attendance": None,
                    "rolling_7d_meal_avg": None,
                }
            )
    return pd.DataFrame(rows)


def _init_session_state() -> None:
    defaults = {
        "pred_hostel": "Boys Hostel 1",
        "pred_date": date(2025, 11, 10),
        "pred_meal": "Lunch",
        "pred_menu": MENU_CATALOG["Lunch"][0][0],
        "pred_pop": float(MENU_CATALOG["Lunch"][0][1]),
        "pred_phase": "Regular",
        "pred_weather": "Sunny",
        "pred_temp": 26.0,
        "pred_students": 600,
        "pred_skips": 0,
        "pred_holiday": False,
        "pred_buffer": 6.0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _apply_preset(
    *,
    hostel: str,
    preset_date: date,
    meal: str,
    menu: str,
    phase: str,
    weather: str,
    temp: float,
) -> None:
    st.session_state["pred_hostel"] = hostel
    st.session_state["pred_students"] = HOSTEL_CONFIG[hostel]["default_students"]
    st.session_state["pred_date"] = preset_date
    st.session_state["pred_meal"] = meal
    st.session_state["pred_menu"] = menu
    st.session_state["pred_pop"] = float(MENU_POPULARITY_MAP.get(menu, 3.5))
    st.session_state["pred_phase"] = phase
    st.session_state["pred_weather"] = weather
    st.session_state["pred_temp"] = temp
    st.session_state["pred_holiday"] = False


bundle, df, metrics, test_preds = get_assets()
_init_session_state()

with st.sidebar:
    st.subheader("Quick scenario presets", icon=":material/bolt:")
    st.caption("Test multi-hostel campus scenarios in one click.")

    if st.button("BH-1 Sunday biryani", icon=":material/lunch_dining:", width="stretch"):
        _apply_preset(
            hostel="Boys Hostel 1",
            preset_date=date(2025, 11, 16),
            meal="Lunch",
            menu="Hyderabadi Veg Biryani & Raita",
            phase="Regular",
            weather="Sunny",
            temp=27.0,
        )
    if st.button("GH-1 rainy exam dinner", icon=":material/thunderstorm:", width="stretch"):
        _apply_preset(
            hostel="Girls Hostel 1",
            preset_date=date(2025, 11, 24),
            meal="Dinner",
            menu="Paneer Butter Masala & Naan",
            phase="Endterm_Exam",
            weather="Rainy",
            temp=20.0,
        )
    if st.button("Main Canteen snacks rush", icon=":material/coffee:", width="stretch"):
        _apply_preset(
            hostel="Main Canteen",
            preset_date=date(2025, 11, 12),
            meal="Snacks",
            menu="Samosa & Masala Chai",
            phase="Regular",
            weather="Rainy",
            temp=22.0,
        )

    st.space("small")
    st.subheader("Live weather sync", icon=":material/cloud:")
    selected_city = st.selectbox("Campus city", list(CAMPUS_CITIES.keys()))
    if st.button("Sync Open-Meteo weather", icon=":material/sync:", width="stretch"):
        wx = fetch_campus_weather(selected_city)
        st.session_state["pred_weather"] = wx["weather"]
        st.session_state["pred_temp"] = wx["temperature_c"]
        st.toast(f"Synced {wx['city']}: {wx['weather']}, {wx['temperature_c']}°C")

    st.space("small")
    st.subheader("Model status", icon=":material/neurology:")
    st.badge(metrics["selected_model"], icon=":material/check_circle:", color="green")
    st.caption(
        f"Test R² = {metrics['test_metrics']['r2']} | "
        f"P10–P90 coverage = {metrics.get('interval_coverage_pct', '--')}%"
    )

st.title("Smart mess AI — multi-hostel demand & waste platform", icon=":material/restaurant:")
st.caption(
    f"Active model: {metrics['selected_model']} | "
    f"Held-out test MAE: {metrics['test_metrics']['mae']} plates across {len(HOSTELS)} hostels"
)

impact = metrics["business_impact_test_period"]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Test-set waste reduction", f"{impact['waste_reduction_pct']}%", f"-{impact['waste_saved_kg']} kg saved")
k2.metric("Estimated cost saved (55 days)", f"Rs. {int(impact['estimated_cost_saved_inr']):,}", f"At Rs. {int(COST_PER_PLATE_INR)}/plate")
k3.metric("ML test error (MAE)", f"{metrics['test_metrics']['mae']} plates", f"vs {metrics['test_naive_metrics']['mae']} naive", delta_color="inverse")
k4.metric("P10–P90 interval coverage", f"{metrics.get('interval_coverage_pct', '--')}%", f"R² = {metrics['test_metrics']['r2']}")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "Live predictor & XAI",
        "Student poll & ratings",
        "7-day planner",
        "CV tray waste analyzer",
        "Nightly logs & 6 AM briefing",
        "Model & multi-hostel EDA",
    ]
)

with tab1:
    col_left, col_right = st.columns([1.05, 1.25], gap="large")
    with col_left:
        with st.container(border=True):
            st.subheader("Meal parameters", icon=":material/tune:")

            def _sync_hostel_strength() -> None:
                h = st.session_state["pred_hostel"]
                st.session_state["pred_students"] = HOSTEL_CONFIG[h]["default_students"]

            c_h, c_s = st.columns(2)
            hostel_name = c_h.selectbox("Hostel / Mess", HOSTELS, key="pred_hostel", on_change=_sync_hostel_strength)
            registered_students = c_s.number_input("Registered strength", 50, 2500, step=10, key="pred_students")

            target_date = st.date_input("Meal date", key="pred_date")
            meal_type = st.segmented_control("Meal type", options=MEAL_TYPES, key="pred_meal", width="stretch") or "Lunch"

            menu_options = [item for item, _ in MENU_CATALOG[meal_type]]
            if st.session_state["pred_menu"] not in menu_options:
                st.session_state["pred_menu"] = menu_options[0]
                st.session_state["pred_pop"] = float(MENU_POPULARITY_MAP.get(menu_options[0], 3.5))

            def _sync_menu_pop() -> None:
                sel = st.session_state["pred_menu"]
                st.session_state["pred_pop"] = float(MENU_POPULARITY_MAP.get(sel, 3.5))

            menu_item = st.selectbox("Menu item", options=menu_options, key="pred_menu", on_change=_sync_menu_pop)
            popularity = st.slider("Menu popularity (1–5)", 1.0, 5.0, step=0.1, key="pred_pop")
            weather = st.segmented_control("Weather", options=WEATHER_CONDITIONS, key="pred_weather", width="stretch") or "Sunny"

            c_a, c_b = st.columns(2)
            semester_phase = c_a.selectbox("Academic phase", SEMESTER_PHASES, key="pred_phase")
            skip_opt_outs = c_b.number_input("Skip opt-outs", 0, 1500, step=5, key="pred_skips")

            c_c, c_d = st.columns(2)
            temperature_c = c_c.slider("Temperature (°C)", 6.0, 44.0, step=0.5, key="pred_temp")
            safety_buffer = c_d.slider("Safety buffer (%)", 0.0, 12.0, step=0.5, key="pred_buffer")
            is_holiday = st.checkbox("Public holiday", key="pred_holiday")

            ics_file = st.file_uploader("Auto-tag academic phase from .ics calendar", type=["ics"])
            if ics_file is not None:
                events = parse_ics_events(ics_file.read().decode("utf-8", errors="ignore"))
                matched = classify_date_from_events(target_date, events)
                semester_phase = matched["semester_phase"]
                is_holiday = matched["is_public_holiday"]
                st.caption(f"Matched calendar event: {matched['matched_event'] or 'Regular day'}")

    live_polls = get_live_poll_summary(
        poll_date=target_date.isoformat(), hostel_name=hostel_name, meal_type=meal_type
    )
    eff_skips = int(skip_opt_outs) if int(skip_opt_outs) > 0 else live_polls["skip_count"]
    result = predict_single_meal(
        bundle,
        target_date=target_date,
        hostel_name=hostel_name,
        meal_type=meal_type,
        semester_phase=semester_phase,
        weather=weather,
        temperature_c=float(temperature_c),
        menu_item=menu_item,
        menu_popularity_score=float(popularity),
        is_public_holiday=bool(is_holiday),
        registered_students=int(registered_students),
        skip_opt_outs=eff_skips,
        guest_add_ons=live_polls["guest_count"],
        safety_buffer_pct=float(safety_buffer),
    )

    with col_right:
        with st.container(border=True):
            st.subheader("Forecast & explainable AI", icon=":material/savings:")
            m1, m2, m3 = st.columns(3)
            m1.metric("Expected turnout", f"{result['predicted_demand']} plates", f"P10–P90: {result['predicted_low']}–{result['predicted_high']}")
            m2.metric("Recommended prep", f"{result['recommended_prep']} plates", f"P90 safe: {result['smart_p90_prep']}")
            m3.metric("Static baseline", f"{result['naive_prep']} plates", f"Live poll skips: {eff_skips}")

            s1, s2, s3 = st.columns(3)
            s1.success(f"{result['waste_saved_kg']} kg ({result['plates_saved']} plates)", title="Waste saved")
            s2.info(f"Rs. {int(result['cost_saved_inr']):,}", title="Cost saved")
            s3.info(f"{result['co2_saved_kg']} kg CO2e", title="CO2 avoided")

            xai_df = pd.DataFrame(result["explanations"])
            st.dataframe(xai_df, hide_index=True, width="stretch", alt="Per-factor plate contributions explaining the final meal turnout forecast.")

with tab2:
    with st.container(border=True):
        st.subheader("Student skip-meal & rating portal", icon=":material/how_to_vote:")
        sc1, sc2, sc3, sc4 = st.columns(4)
        st_hostel = sc1.selectbox("Hostel", HOSTELS, key="st_hostel_sb")
        st_date = sc2.date_input("Date", value=date(2025, 11, 10), key="st_date_sb")
        st_meal = sc3.selectbox("Meal", MEAL_TYPES, index=3, key="st_meal_sb")
        st_menu = sc4.selectbox("Dish", [x for x, _ in MENU_CATALOG[st_meal]], key="st_menu_sb")
        st_rating = st.slider("Dish rating (1–5 stars)", 1.0, 5.0, 4.0, 0.5)
        st_comment = st.text_input("Feedback comment (optional)", placeholder="Taste or portion feedback")

        b1, b2, b3 = st.columns(3)
        if b1.button("I'm skipping meal", width="stretch"):
            record_student_poll(poll_date=st_date.isoformat(), hostel_name=st_hostel, meal_type=st_meal, action="skip", menu_item=st_menu, rating=st_rating, comment=st_comment)
            st.success("Recorded skip opt-out!")
        if b2.button("Bringing +1 guest", width="stretch"):
            record_student_poll(poll_date=st_date.isoformat(), hostel_name=st_hostel, meal_type=st_meal, action="join_guest", menu_item=st_menu, rating=st_rating, comment=st_comment)
            st.success("Recorded guest add-on!")
        if b3.button("Submit rating only", width="stretch"):
            record_student_poll(poll_date=st_date.isoformat(), hostel_name=st_hostel, meal_type=st_meal, action="rate_only", menu_item=st_menu, rating=st_rating, comment=st_comment)
            st.success("Recorded dish rating!")

        recent_polls = get_recent_polls(10)
        if recent_polls:
            st.dataframe(pd.DataFrame(recent_polls), hide_index=True, width="stretch", alt="Recent student meal opt-outs and dish ratings.")

with tab3:
    with st.container(border=True):
        st.subheader("Weekly mess production planner", icon=":material/calendar_month:")
        p1, p2, p3 = st.columns(3)
        wk_hostel = p1.selectbox("Hostel", HOSTELS, key="wk_h")
        wk_start = p2.date_input("Week starting", value=date(2025, 11, 17), key="wk_d")
        wk_buf = p3.slider("Buffer (%)", 0.0, 12.0, 6.0, 0.5, key="wk_b")
        plan_df = _build_default_week_plan(wk_start, wk_hostel, HOSTEL_CONFIG[wk_hostel]["default_students"])
        forecast_df = predict_batch(bundle, plan_df, safety_buffer_pct=wk_buf)
        cols = ["date", "day_of_week", "hostel_name", "meal_type", "menu_item", "predicted_demand", "predicted_low", "predicted_high", "recommended_prep", "estimated_food_kg"]
        st.dataframe(forecast_df[cols], hide_index=True, width="stretch", alt="Weekly multi-hostel cooking plan with P10-P90 intervals.")

with tab4:
    with st.container(border=True):
        st.subheader("Computer vision tray / bin waste analyzer", icon=":material/photo_camera:")
        cv1, cv2 = st.columns(2)
        cv_hostel = cv1.selectbox("Hostel", HOSTELS, key="cv_h")
        all_dishes = [name for items in MENU_CATALOG.values() for name, _ in items]
        cv_dish = cv2.selectbox("Dish served", all_dishes, key="cv_m")
        uploaded_img = st.file_uploader("Upload leftover tray or bin photo", type=["png", "jpg", "jpeg", "webp"])
        if uploaded_img is not None:
            raw_bytes = uploaded_img.read()
            cur_pop, _ = get_effective_popularity(cv_hostel, cv_dish)
            cv_res = analyze_tray_waste(raw_bytes, menu_item=cv_dish, current_popularity=cur_pop)
            save_dish_adjustment(hostel_name=cv_hostel, menu_item=cv_dish, adjusted_popularity=cv_res["adjusted_popularity"], source=cv_res["engine"], note=cv_res["summary"])
            st.image(raw_bytes, width=320, alt="Uploaded leftover mess tray or bin photo.")
            c1, c2, c3 = st.columns(3)
            c1.metric("Leftover waste %", f"{cv_res['waste_pct']}%")
            c2.metric("Dominant leftover", cv_res["dominant_leftover"])
            c3.metric("Updated popularity", f"{cv_res['adjusted_popularity']} / 5", f"{cv_res['popularity_delta']:+.1f}")

with tab5:
    col_n1, col_n2 = st.columns(2)
    with col_n1:
        with st.container(border=True):
            st.subheader("Nightly actuals log & auto-retraining", icon=":material/database:")
            nl_h = st.selectbox("Hostel", HOSTELS, key="nl_h")
            nl_m = st.selectbox("Meal", MEAL_TYPES, key="nl_m")
            nl_d = st.selectbox("Dish", [x for x, _ in MENU_CATALOG[nl_m]], key="nl_d")
            nl_served = st.number_input("Actual plates served", 20, 2500, 440)
            nl_waste = st.number_input("Actual waste (kg)", 0.0, 1000.0, 9.0, 0.5)
            if st.button("Log tonight's actuals"):
                record_mess_log(log_date=date.today().isoformat(), hostel_name=nl_h, meal_type=nl_m, menu_item=nl_d, semester_phase="Regular", weather="Sunny", temperature_c=26.0, registered_students=HOSTEL_CONFIG[nl_h]["default_students"], actual_meals_served=int(nl_served), actual_waste_kg=float(nl_waste))
                st.success("Saved nightly record!")
            if st.button("Retrain ML model on campus logs"):
                logs_df = get_mess_logs_df()
                if len(logs_df) > 0:
                    logs_df = logs_df.drop(columns=["created_at"], errors="ignore")
                train_and_evaluate(extra_rows=logs_df)
                st.cache_resource.clear()
                st.success("Retrained model successfully!")

    with col_n2:
        with st.container(border=True):
            st.subheader("Automated 6:00 AM daily kitchen briefing", icon=":material/schedule:")
            briefing = build_daily_briefing(bundle, city=selected_city)
            st.code(briefing["formatted_message"], language="text")

with tab6:
    st.subheader("Model comparison & multi-hostel EDA", icon=":material/monitoring:")
    st.dataframe(pd.DataFrame(metrics["validation_comparison"]), hide_index=True, width="stretch", alt="Chronological validation comparison across baseline, Ridge, Random Forest, and HistGradientBoosting.")
    e1, e2 = st.columns(2)
    with e1:
        hostel_avg = df.groupby("hostel_name", as_index=False)["actual_meals_served"].mean().round(1)
        fig_h = px.bar(hostel_avg, x="hostel_name", y="actual_meals_served", color="hostel_name", title="Average meals served by hostel / canteen")
        fig_h.update_layout(showlegend=False)
        st.plotly_chart(fig_h, width="stretch", alt="Average meal turnout across Boys Hostel 1, Boys Hostel 2, Girls Hostel 1, and Main Canteen.")
    with e2:
        imp_df = pd.DataFrame(metrics["feature_importance"]).head(10)
        fig_imp = px.bar(imp_df.iloc[::-1], x="importance_mae", y="feature", orientation="h", title="Top 10 features driving mess demand")
        st.plotly_chart(fig_imp, width="stretch", alt="Top ML features driving demand predictions.")
