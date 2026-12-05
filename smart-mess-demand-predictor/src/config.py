"""Shared configuration, paths, hostels, and domain constants."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

DATA_PATH = DATA_DIR / "mess_demand.csv"
MODEL_PATH = MODELS_DIR / "demand_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
TEST_PREDICTIONS_PATH = MODELS_DIR / "test_predictions.csv"
DB_PATH = DATA_DIR / "smart_mess.db"

KG_PER_PLATE = 0.35  # Average food weight per wasted plate (kg)
COST_PER_PLATE_INR = 65.0  # Approximate ingredient + prep cost per plate (INR)
CO2_KG_PER_KG_WASTE = 2.5  # Approximate CO2e emissions per kg food waste

CAMPUS_CITIES: dict[str, tuple[float, float]] = {
    "New Delhi": (28.6139, 77.2090),
    "Bengaluru": (12.9716, 77.5946),
    "Mumbai": (19.0760, 72.8777),
    "Hyderabad": (17.3850, 78.4867),
    "Chennai": (13.0827, 80.2707),
    "Pune": (18.5204, 73.8567),
    "Kolkata": (22.5726, 88.3639),
    "Jaipur": (26.9124, 75.7873),
}

HOSTEL_CONFIG: dict[str, dict] = {
    "Boys Hostel 1": {
        "default_students": 600,
        "meal_bias": {"Breakfast": 0.96, "Lunch": 1.02, "Snacks": 0.92, "Dinner": 1.05},
        "weekend_drop": 0.92,
        "taste_keywords": {"Biryani": 1.08, "Paneer": 1.07, "Chole": 1.06, "Paratha": 1.05},
    },
    "Boys Hostel 2": {
        "default_students": 450,
        "meal_bias": {"Breakfast": 0.90, "Lunch": 1.00, "Snacks": 0.95, "Dinner": 1.04},
        "weekend_drop": 0.90,
        "taste_keywords": {"Biryani": 1.07, "Rajma": 1.05, "Egg": 1.06, "Samosa": 1.05},
    },
    "Girls Hostel 1": {
        "default_students": 500,
        "meal_bias": {"Breakfast": 1.05, "Lunch": 1.01, "Snacks": 1.08, "Dinner": 0.98},
        "weekend_drop": 0.95,
        "taste_keywords": {"Dosa": 1.09, "Idli": 1.07, "Pav Bhaji": 1.08, "Poha": 1.05, "Chaat": 1.07},
    },
    "Main Canteen": {
        "default_students": 850,
        "meal_bias": {"Breakfast": 0.72, "Lunch": 1.06, "Snacks": 1.24, "Dinner": 0.70},
        "weekend_drop": 0.62,  # Day scholars leave on weekends
        "taste_keywords": {"Samosa": 1.12, "Maggi": 1.12, "Pav Bhaji": 1.10, "Dosa": 1.06},
    },
}

HOSTELS = list(HOSTEL_CONFIG.keys())

MEAL_TYPES = ["Breakfast", "Lunch", "Snacks", "Dinner"]

SEMESTER_PHASES = [
    "Regular",
    "Midterm_Exam",
    "Endterm_Exam",
    "College_Fest",
    "Semester_Break",
]

WEATHER_CONDITIONS = ["Sunny", "Cloudy", "Rainy", "Cold"]

# Realistic Indian college hostel mess menu items with base popularity score (1.0 - 5.0)
MENU_CATALOG: dict[str, list[tuple[str, float]]] = {
    "Breakfast": [
        ("Aloo Paratha & Curd", 4.6),
        ("Masala Dosa & Sambar", 4.7),
        ("Chole Bhature", 4.8),
        ("Poha & Jalebi", 4.1),
        ("Idli Vada & Chutney", 3.9),
        ("Bread Omelette / Toast", 3.5),
        ("Upma & Banana", 2.4),
        ("Plain Dalia & Sprouts", 1.9),
    ],
    "Lunch": [
        ("Hyderabadi Veg Biryani & Raita", 4.9),
        ("Rajma Chawal & Papad", 4.6),
        ("Chole Chawal & Salad", 4.4),
        ("Kadhi Pakora & Rice", 3.8),
        ("Dal Makhani & Jeera Rice", 4.3),
        ("Aloo Gobi & Dal Fry", 3.2),
        ("Lauki Sabzi & Tawa Roti", 1.8),
        ("Tinda Masala & Plain Dal", 1.6),
    ],
    "Snacks": [
        ("Samosa & Masala Chai", 4.7),
        ("Pav Bhaji", 4.6),
        ("Veg Maggi & Cold Coffee", 4.5),
        ("Bread Pakora & Chutney", 4.0),
        ("Aloo Tikki Chaat", 4.2),
        ("Biscuits & Tea", 2.5),
        ("Boiled Chana Chaat", 2.1),
    ],
    "Dinner": [
        ("Paneer Butter Masala & Naan", 4.9),
        ("Kadhai Paneer & Roti", 4.6),
        ("Egg Curry / Mushroom Masala", 4.1),
        ("Dal Tadka & Jeera Rice", 3.7),
        ("Mix Veg & Dal Fry", 3.1),
        ("Soyabean Curry & Roti", 2.3),
        ("Simple Khichdi & Kadhi", 2.0),
    ],
}

MENU_POPULARITY_MAP: dict[str, float] = {
    item: score
    for items in MENU_CATALOG.values()
    for item, score in items
}

NUMERIC_FEATURES = [
    "is_weekend",
    "is_public_holiday",
    "temperature_c",
    "menu_popularity_score",
    "registered_students",
    "prev_day_same_meal_attendance",
    "rolling_7d_meal_avg",
    "day_of_week_num",
    "month",
]

CATEGORICAL_FEATURES = [
    "hostel_name",
    "meal_type",
    "semester_phase",
    "weather",
    "menu_item",
]

TARGET_COL = "actual_meals_served"
