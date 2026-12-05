"""Live campus weather & 7-day forecast using the free Open-Meteo API (no key needed)."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from datetime import date, timedelta

from src.config import CAMPUS_CITIES


def _map_wmo_code(code: int, temp_c: float) -> str:
    """Map Open-Meteo WMO weather code & temperature to model weather categories."""
    if code in (51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99):
        return "Rainy"
    if temp_c <= 17.0:
        return "Cold"
    if code in (2, 3, 45, 48):
        return "Cloudy"
    return "Sunny"


def _resolve_coords(city: str) -> tuple[float, float, str]:
    coords = CAMPUS_CITIES.get(city)
    if coords is not None:
        return coords[0], coords[1], city
    geo_url = (
        "https://geocoding-api.open-meteo.com/v1/search?"
        + urllib.parse.urlencode({"name": city, "count": 1, "language": "en"})
    )
    with urllib.request.urlopen(geo_url, timeout=4) as resp:
        geo = json.loads(resp.read().decode("utf-8"))
    results = geo.get("results") or []
    if not results:
        raise ValueError(f"City not found: {city}")
    return float(results[0]["latitude"]), float(results[0]["longitude"]), results[0].get("name", city)


def fetch_campus_weather(city: str = "New Delhi") -> dict:
    """Fetch current weather for a campus city; gracefully falls back if offline."""
    try:
        lat, lon, resolved_name = _resolve_coords(city)
        wx_url = (
            "https://api.open-meteo.com/v1/forecast?"
            + urllib.parse.urlencode(
                {
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,weather_code",
                }
            )
        )
        with urllib.request.urlopen(wx_url, timeout=4) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        cur = payload["current"]
        temp_c = float(round(max(6.0, min(44.0, float(cur["temperature_2m"]))), 1))
        wmo = int(cur.get("weather_code", 0))
        return {
            "source": "open-meteo-live",
            "city": resolved_name,
            "weather": _map_wmo_code(wmo, temp_c),
            "temperature_c": temp_c,
            "wmo_code": wmo,
        }
    except Exception as exc:
        return {
            "source": "fallback",
            "city": city,
            "weather": "Sunny",
            "temperature_c": 26.0,
            "error": str(exc),
        }


def fetch_7day_forecast(city: str = "New Delhi", start_date: date | None = None) -> dict:
    """Fetch 7-day daily forecast from Open-Meteo; falls back cleanly if offline."""
    base_start = start_date or date.today()
    try:
        lat, lon, resolved_name = _resolve_coords(city)
        wx_url = (
            "https://api.open-meteo.com/v1/forecast?"
            + urllib.parse.urlencode(
                {
                    "latitude": lat,
                    "longitude": lon,
                    "daily": "weather_code,temperature_2m_max,temperature_2m_min",
                    "forecast_days": 7,
                    "timezone": "auto",
                }
            )
        )
        with urllib.request.urlopen(wx_url, timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        daily = payload["daily"]
        days = []
        for idx, day_str in enumerate(daily["time"]):
            t_max = float(daily["temperature_2m_max"][idx])
            t_min = float(daily["temperature_2m_min"][idx])
            avg_temp = float(round(max(6.0, min(44.0, (t_max + t_min) / 2.0)), 1))
            wmo = int(daily["weather_code"][idx])
            days.append(
                {
                    "date": day_str,
                    "weather": _map_wmo_code(wmo, avg_temp),
                    "temperature_c": avg_temp,
                }
            )
        return {"source": "open-meteo-live", "city": resolved_name, "days": days}
    except Exception as exc:
        days = [
            {
                "date": (base_start + timedelta(days=i)).isoformat(),
                "weather": "Cloudy" if i % 3 == 0 else "Sunny",
                "temperature_c": 26.0,
            }
            for i in range(7)
        ]
        return {"source": "fallback", "city": city, "days": days, "error": str(exc)}
