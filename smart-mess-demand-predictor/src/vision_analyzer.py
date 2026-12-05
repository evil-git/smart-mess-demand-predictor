"""Computer Vision Tray / Bin Waste Analyzer using Pillow+NumPy (+ optional Gemini 4 Vision)."""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.request

import numpy as np
from PIL import Image

from src.config import KG_PER_PLATE, MENU_POPULARITY_MAP


def _analyze_with_gemini_vision(image_bytes: bytes, mime_type: str, menu_item: str) -> dict | None:
    """Optional Gemini 4 Hydrogen multimodal inspection when GEMINI_API_KEY is configured."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None
    try:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        payload = {
            "model": "gemini-4-hydrogen",
            "input": [
                {
                    "type": "text",
                    "text": (
                        f"You are inspecting a college mess leftover tray/bin photo for '{menu_item}'. "
                        "Reply ONLY with strict JSON: "
                        '{"waste_pct": <0-100 number>, "most_wasted_component": "<short label>", '
                        '"summary": "<1 sentence>"}.'
                    ),
                },
                {"type": "image", "data": b64, "mime_type": mime_type},
            ],
        }
        req = urllib.request.Request(
            "https://generativelanguage.googleapis.com/v1beta/interactions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        outputs = data.get("outputs") or []
        text_out = ""
        for item in outputs:
            if item.get("type") == "text":
                text_out += item.get("text", "")
        start, end = text_out.find("{"), text_out.rfind("}")
        if start != -1 and end != -1:
            parsed = json.loads(text_out[start : end + 1])
            return {
                "engine": "Gemini 4 Hydrogen Vision",
                "waste_pct": float(max(0.0, min(100.0, parsed["waste_pct"]))),
                "most_wasted_component": str(parsed.get("most_wasted_component", "Mixed leftovers")),
                "summary": str(parsed.get("summary", "")),
            }
    except Exception:
        return None
    return None


def analyze_tray_waste(
    image_bytes: bytes,
    *,
    menu_item: str,
    mime_type: str = "image/jpeg",
    current_popularity: float | None = None,
) -> dict:
    """Analyze a leftover tray/bin photo and compute popularity feedback adjustment."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    resized = img.resize((160, 160))
    arr = np.asarray(resized, dtype=np.float32) / 255.0

    # Focus on central 80% tray/bin area to ignore table edges
    crop = arr[16:144, 16:144, :]
    r, g, b = crop[:, :, 0], crop[:, :, 1], crop[:, :, 2]

    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    sat = np.where(max_c > 0, (max_c - min_c) / np.maximum(max_c, 1e-6), 0.0)
    val = max_c

    # Clean stainless steel tray / empty plate tends to have very low color saturation
    food_mask = (sat > 0.18) & (val > 0.12)
    pixel_waste_pct = float(round(np.mean(food_mask) * 100.0, 1))

    # Classify dominant leftover tone (curry/dal/rice vs bread/roti/fried vs greens/salad)
    if np.any(food_mask):
        fr, fg, fb = r[food_mask], g[food_mask], b[food_mask]
        warm_curry_ratio = float(np.mean((fr > fg) & (fg > fb) & (fr > 0.45)))
        green_ratio = float(np.mean((fg > fr * 1.05) & (fg > fb * 1.05)))
        bright_rice_ratio = float(np.mean((fr > 0.65) & (fg > 0.62) & (sat[food_mask] < 0.35)))

        scores = {
            "Curry / Dal / Gravy": warm_curry_ratio,
            "Rice / Staples": bright_rice_ratio,
            "Vegetables / Salad": green_ratio,
            "Roti / Bread / Fried Items": max(0.0, 1.0 - warm_curry_ratio - green_ratio - bright_rice_ratio),
        }
        dominant_component = max(scores, key=scores.get)
    else:
        dominant_component = "Minimal residue (Clean tray)"

    # Upgrade with Gemini Vision if GEMINI_API_KEY is configured
    gemini_res = _analyze_with_gemini_vision(image_bytes, mime_type, menu_item)
    if gemini_res is not None:
        waste_pct = round(gemini_res["waste_pct"], 1)
        dominant_component = gemini_res["most_wasted_component"]
        engine = gemini_res["engine"]
        note = gemini_res["summary"]
    else:
        waste_pct = pixel_waste_pct
        engine = "Built-in CV Color-Region Analyzer (HSV)"
        note = f"Detected {waste_pct:.1f}% tray food coverage; primary leftover type: {dominant_component}."

    base_pop = (
        float(current_popularity)
        if current_popularity is not None
        else float(MENU_POPULARITY_MAP.get(menu_item, 3.5))
    )

    # Automatic popularity feedback rule based on leftover %
    if waste_pct >= 45.0:
        delta = -0.5
    elif waste_pct >= 28.0:
        delta = -0.3
    elif waste_pct >= 16.0:
        delta = -0.1
    elif waste_pct <= 7.0:
        delta = +0.1
    else:
        delta = 0.0

    new_popularity = float(round(max(1.0, min(5.0, base_pop + delta)), 2))
    est_waste_kg_per_plate = round((waste_pct / 100.0) * KG_PER_PLATE, 3)

    return {
        "engine": engine,
        "menu_item": menu_item,
        "waste_pct": waste_pct,
        "estimated_waste_kg_per_plate": est_waste_kg_per_plate,
        "dominant_leftover": dominant_component,
        "previous_popularity": round(base_pop, 2),
        "popularity_delta": delta,
        "adjusted_popularity": new_popularity,
        "summary": note,
    }
