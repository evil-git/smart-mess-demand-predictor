"""Automated Daily 6:00 AM Kitchen Briefing generator & Telegram notifier."""

from __future__ import annotations

import json
import os
import urllib.request
from datetime import date

from src.config import HOSTEL_CONFIG, HOSTELS, MEAL_TYPES, MENU_CATALOG
from src.predictor import predict_single_meal
from src.storage import get_effective_popularity, get_live_poll_summary, save_briefing_log
from src.weather_service import fetch_campus_weather


def build_daily_briefing(
    bundle: dict,
    *,
    target_date: date | None = None,
    city: str = "New Delhi",
    semester_phase: str = "Regular",
    safety_buffer_pct: float = 6.0,
) -> dict:
    """Compile daily meal forecasts across all hostels & canteens."""
    day = target_date or date.today()
    wx = fetch_campus_weather(city)
    dow = day.weekday()

    hostel_summaries = []
    grand_total_plates = 0
    grand_waste_saved_kg = 0.0

    for hostel in HOSTELS:
        reg = HOSTEL_CONFIG[hostel]["default_students"]
        meals = []
        for idx, meal in enumerate(MEAL_TYPES):
            opts = MENU_CATALOG[meal]
            menu_item, _ = opts[(day.toordinal() + idx) % len(opts)]
            pop, pop_src = get_effective_popularity(hostel, menu_item)
            polls = get_live_poll_summary(
                poll_date=day.isoformat(), hostel_name=hostel, meal_type=meal
            )
            pred = predict_single_meal(
                bundle,
                target_date=day,
                hostel_name=hostel,
                meal_type=meal,
                semester_phase=semester_phase,
                weather=wx["weather"],
                temperature_c=wx["temperature_c"],
                menu_item=menu_item,
                menu_popularity_score=pop,
                registered_students=reg,
                skip_opt_outs=polls["skip_count"],
                guest_add_ons=polls["guest_count"],
                safety_buffer_pct=safety_buffer_pct,
            )
            grand_total_plates += pred["recommended_prep"]
            grand_waste_saved_kg += pred["waste_saved_kg"]
            meals.append(
                {
                    "meal_type": meal,
                    "menu_item": menu_item,
                    "popularity": pop,
                    "popularity_source": pop_src,
                    "predicted_demand": pred["predicted_demand"],
                    "p10_p90_range": f"{pred['predicted_low']}–{pred['predicted_high']}",
                    "recommended_prep": pred["recommended_prep"],
                    "skip_opt_outs": polls["skip_count"],
                }
            )
        hostel_summaries.append({"hostel_name": hostel, "meals": meals})

    lines = [
        f"Smart Mess 6:00 AM Daily Briefing — {day.strftime('%A, %d %b %Y')}",
        f"Campus Weather ({wx['city']}): {wx['weather']}, {wx['temperature_c']}°C",
        f"Total Recommended Prep Across All Messes: {grand_total_plates} plates "
        f"(Est. {round(grand_waste_saved_kg, 1)} kg waste prevented)",
        "",
    ]
    for hs in hostel_summaries:
        lines.append(f"[{hs['hostel_name']}]")
        for m in hs["meals"]:
            lines.append(
                f"  • {m['meal_type']}: {m['recommended_prep']} plates "
                f"(P10–P90: {m['p10_p90_range']}) — {m['menu_item']}"
            )

    return {
        "date": day.isoformat(),
        "day_of_week": day.strftime("%A"),
        "weather": wx,
        "total_recommended_plates": grand_total_plates,
        "estimated_waste_saved_kg": round(grand_waste_saved_kg, 1),
        "hostels": hostel_summaries,
        "formatted_message": "\n".join(lines),
    }


def dispatch_briefing(briefing: dict) -> dict:
    """Send briefing to Telegram Bot if configured, and log execution in DB."""
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")

    status = "logged_only (set TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID to push to Telegram)"
    if bot_token and chat_id:
        try:
            url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
            body = json.dumps({"chat_id": chat_id, "text": briefing["formatted_message"]}).encode(
                "utf-8"
            )
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                if resp.status == 200:
                    status = "sent_telegram"
                else:
                    status = f"telegram_http_{resp.status}"
        except Exception as exc:
            status = f"telegram_error: {exc}"

    save_briefing_log(briefing["date"], status, briefing)
    return {"delivery_status": status, "briefing": briefing}
