"""Multi-hostel, domain-realistic college mess demand dataset generator."""

from __future__ import annotations

from collections import defaultdict, deque
from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import (
    DATA_PATH,
    HOSTEL_CONFIG,
    HOSTELS,
    KG_PER_PLATE,
    MEAL_TYPES,
    MENU_CATALOG,
    WEATHER_CONDITIONS,
)


def _semester_phase_for_day(day: date) -> str:
    """Assign a realistic academic calendar phase for a given date."""
    month, dom = day.month, day.day
    if month in (5, 6) or (month == 12 and dom >= 15):
        return "Semester_Break"
    if (month == 3 and 1 <= dom <= 10) or (month == 9 and 15 <= dom <= 24):
        return "Midterm_Exam"
    if (month == 4 and dom >= 20) or (month == 11 and dom >= 22):
        return "Endterm_Exam"
    if (month == 2 and 14 <= dom <= 17) or (month == 10 and 18 <= dom <= 21):
        return "College_Fest"
    return "Regular"


def _weather_for_day(day: date, rng: np.random.Generator) -> tuple[str, float]:
    """Generate realistic seasonal weather condition and ambient temperature (C)."""
    month = day.month
    if month in (12, 1, 2):
        probs = [0.35, 0.25, 0.08, 0.32]
        base_temp = 15.0
    elif month in (3, 4, 5, 6):
        probs = [0.68, 0.20, 0.10, 0.02]
        base_temp = 33.0
    elif month in (7, 8, 9):
        probs = [0.22, 0.30, 0.46, 0.02]
        base_temp = 27.0
    else:
        probs = [0.50, 0.28, 0.12, 0.10]
        base_temp = 24.0

    weather = str(rng.choice(WEATHER_CONDITIONS, p=probs))
    temp_shift = {"Sunny": 3.5, "Cloudy": -1.5, "Rainy": -4.0, "Cold": -6.0}[weather]
    temp = float(np.clip(base_temp + temp_shift + rng.normal(0, 2.5), 6.0, 44.0))
    return weather, round(temp, 1)


def generate_mess_dataset(
    start_date: date = date(2025, 1, 1),
    num_days: int = 365,
    seed: int = 42,
    output_path: Path = DATA_PATH,
) -> pd.DataFrame:
    """Create a 1-year multi-hostel dataset with zero future data leakage."""
    rng = np.random.default_rng(seed)

    meal_base_rate = {
        "Breakfast": 0.62,
        "Lunch": 0.82,
        "Snacks": 0.50,
        "Dinner": 0.78,
    }
    phase_multiplier = {
        "Regular": 1.00,
        "Midterm_Exam": 0.94,
        "Endterm_Exam": 0.90,
        "College_Fest": 0.76,
        "Semester_Break": 0.26,
    }
    weather_multiplier = {
        "Sunny": 0.98,
        "Cloudy": 1.01,
        "Rainy": 1.07,
        "Cold": 1.04,
    }

    holiday_set = {
        date(2025, 1, 26),
        date(2025, 3, 14),
        date(2025, 4, 18),
        date(2025, 8, 15),
        date(2025, 10, 2),
        date(2025, 10, 20),
        date(2025, 11, 5),
        date(2025, 12, 25),
    }

    history_by_key: dict[tuple[str, str], deque[int]] = {
        (h, m): deque(maxlen=7) for h in HOSTELS for m in MEAL_TYPES
    }
    last_day_by_key: dict[tuple[str, str], int | None] = defaultdict(lambda: None)

    rows: list[dict] = []
    for offset in range(num_days):
        cur_date = start_date + timedelta(days=offset)
        dow_num = cur_date.weekday()
        dow_name = cur_date.strftime("%A")
        is_weekend = int(dow_num >= 5)
        is_holiday = int(cur_date in holiday_set)
        phase = _semester_phase_for_day(cur_date)
        weather, temp_c = _weather_for_day(cur_date, rng)

        for hostel_name in HOSTELS:
            h_cfg = HOSTEL_CONFIG[hostel_name]
            base_reg = h_cfg["default_students"]
            if phase == "Semester_Break":
                registered = int(base_reg - rng.integers(15, 35))
            else:
                registered = int(base_reg + rng.integers(-8, 12))

            for meal in MEAL_TYPES:
                menu_options = MENU_CATALOG[meal]
                if is_weekend:
                    weights = np.array([score**2 for _, score in menu_options], dtype=float)
                else:
                    weights = np.ones(len(menu_options), dtype=float)
                weights /= weights.sum()

                idx = int(rng.choice(len(menu_options), p=weights))
                menu_item, popularity = menu_options[idx]

                rate = meal_base_rate[meal] * h_cfg["meal_bias"][meal]
                rate *= phase_multiplier[phase]
                rate *= weather_multiplier[weather]
                rate *= 1.0 + 0.08 * (popularity - 3.2)

                # Hostel-specific taste affinity multiplier
                for kw, mult in h_cfg["taste_keywords"].items():
                    if kw.lower() in menu_item.lower():
                        rate *= mult
                        break

                if is_weekend:
                    rate *= h_cfg["weekend_drop"]
                    if meal == "Breakfast":
                        rate *= 0.84 if dow_num == 6 else 0.90

                if is_holiday:
                    rate *= 0.88

                if meal == "Snacks" and weather in ("Rainy", "Cold"):
                    rate *= 1.08

                key = (hostel_name, meal)
                prev_att = last_day_by_key[key]
                hist = history_by_key[key]
                rolling_7d = float(np.mean(hist)) if len(hist) > 0 else np.nan

                expected_count = min(float(registered), registered * rate)
                if prev_att is not None and phase != "Semester_Break":
                    expected_count = 0.88 * expected_count + 0.12 * prev_att

                noise = rng.normal(0, max(6.0, 0.03 * expected_count))
                actual_served = int(np.clip(round(expected_count + noise), 20, registered))

                naive_rate = meal_base_rate[meal] * h_cfg["meal_bias"][meal] * (
                    0.45 if phase == "Semester_Break" else 1.0
                )
                naive_prepared = int(min(registered, round(registered * naive_rate * 1.12)))
                naive_waste_kg = round(max(0, naive_prepared - actual_served) * KG_PER_PLATE, 2)

                recorded_temp = np.nan if rng.random() < 0.015 else temp_c
                recorded_prev = (
                    np.nan
                    if (prev_att is None or rng.random() < 0.015)
                    else float(prev_att)
                )

                rows.append(
                    {
                        "date": cur_date.isoformat(),
                        "hostel_name": hostel_name,
                        "meal_type": meal,
                        "day_of_week": dow_name,
                        "day_of_week_num": dow_num,
                        "month": cur_date.month,
                        "is_weekend": is_weekend,
                        "is_public_holiday": is_holiday,
                        "semester_phase": phase,
                        "weather": weather,
                        "temperature_c": recorded_temp,
                        "menu_item": menu_item,
                        "menu_popularity_score": popularity,
                        "registered_students": registered,
                        "prev_day_same_meal_attendance": recorded_prev,
                        "rolling_7d_meal_avg": round(rolling_7d, 1)
                        if not np.isnan(rolling_7d)
                        else np.nan,
                        "actual_meals_served": actual_served,
                        "naive_meals_prepared": naive_prepared,
                        "naive_waste_kg": naive_waste_kg,
                    }
                )

                last_day_by_key[key] = actual_served
                history_by_key[key].append(actual_served)

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    generated_df = generate_mess_dataset()
    print(f"Generated {len(generated_df)} rows across {len(HOSTELS)} hostels -> {DATA_PATH}")
