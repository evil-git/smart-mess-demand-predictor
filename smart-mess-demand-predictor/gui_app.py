"""Native desktop GUI for the Smart Mess / Canteen Demand & Food-Waste Predictor."""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import tkinter as tk
from datetime import date, timedelta
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import pandas as pd

from src.config import (
    BASE_DIR,
    DATA_PATH,
    HOSTEL_CONFIG,
    HOSTELS,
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
from src.train_model import train_and_evaluate

# Enable crisp DPI scaling on Windows displays
if sys.platform == "win32":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


class SmartMessDesktopApp(tk.Tk):
    """Modern desktop GUI wrapping the Smart Mess ML predictor."""

    BG_DARK = "#0F172A"
    CARD_BG = "#1E293B"
    CARD_BORDER = "#334155"
    TEXT_PRIMARY = "#F8FAFC"
    TEXT_MUTED = "#94A3B8"
    ACCENT_BLUE = "#38BDF8"
    ACCENT_INDIGO = "#6366F1"
    ACCENT_GREEN = "#22C55E"
    ACCENT_AMBER = "#F59E0B"

    def __init__(self) -> None:
        super().__init__()
        self.title("Smart Mess Demand & Food-Waste Predictor")
        self.geometry("1120x720")
        self.minsize(980, 650)
        self.configure(bg=self.BG_DARK)

        self._ensure_model_ready()
        self.bundle = load_model_bundle()
        self.metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

        self._configure_styles()
        self._init_variables()
        self._build_layout()
        self._update_menu_options()
        self.run_prediction()

    @staticmethod
    def _ensure_model_ready() -> None:
        if not DATA_PATH.exists():
            generate_mess_dataset(output_path=DATA_PATH)
        if not MODEL_PATH.exists() or not METRICS_PATH.exists():
            train_and_evaluate()

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background=self.BG_DARK)
        style.configure("Card.TFrame", background=self.CARD_BG)
        style.configure(
            "TLabel",
            background=self.CARD_BG,
            foreground=self.TEXT_PRIMARY,
            font=("Segoe UI", 10),
        )
        style.configure(
            "Muted.TLabel",
            background=self.CARD_BG,
            foreground=self.TEXT_MUTED,
            font=("Segoe UI", 9),
        )
        style.configure(
            "Header.TLabel",
            background=self.BG_DARK,
            foreground=self.TEXT_PRIMARY,
            font=("Segoe UI", 18, "bold"),
        )
        style.configure(
            "Subheader.TLabel",
            background=self.BG_DARK,
            foreground=self.TEXT_MUTED,
            font=("Segoe UI", 10),
        )
        style.configure(
            "CardTitle.TLabel",
            background=self.CARD_BG,
            foreground=self.ACCENT_BLUE,
            font=("Segoe UI", 11, "bold"),
        )
        style.configure(
            "TCombobox",
            fieldbackground="#0F172A",
            background="#334155",
            foreground=self.TEXT_PRIMARY,
            arrowcolor=self.TEXT_PRIMARY,
        )
        style.configure(
            "TCheckbutton",
            background=self.CARD_BG,
            foreground=self.TEXT_PRIMARY,
            font=("Segoe UI", 10),
        )

    def _init_variables(self) -> None:
        self.hostel_var = tk.StringVar(value=HOSTELS[0])
        self.date_var = tk.StringVar(value="2025-11-10")
        self.meal_var = tk.StringVar(value="Lunch")
        self.menu_var = tk.StringVar(value=MENU_CATALOG["Lunch"][0][0])
        self.popularity_var = tk.DoubleVar(value=4.9)
        self.phase_var = tk.StringVar(value="Regular")
        self.weather_var = tk.StringVar(value="Sunny")
        self.temp_var = tk.DoubleVar(value=26.0)
        self.students_var = tk.IntVar(value=600)
        self.buffer_var = tk.DoubleVar(value=6.0)
        self.holiday_var = tk.BooleanVar(value=False)

    def _build_layout(self) -> None:
        # Top Header Bar
        header = tk.Frame(self, bg=self.BG_DARK, padx=24, pady=16)
        header.pack(fill="x")

        title_box = tk.Frame(header, bg=self.BG_DARK)
        title_box.pack(side="left")
        ttk.Label(
            title_box,
            text="Smart Mess Demand & Food-Waste Predictor",
            style="Header.TLabel",
        ).pack(anchor="w")
        ttk.Label(
            title_box,
            text=(
                f"Active Model: {self.metrics['selected_model']}  |  "
                f"Test MAE: {self.metrics['test_metrics']['mae']} plates  |  "
                f"R² = {self.metrics['test_metrics']['r2']}  |  "
                f"Test Waste Reduction: {self.metrics['business_impact_test_period']['waste_reduction_pct']}%"
            ),
            style="Subheader.TLabel",
        ).pack(anchor="w", pady=(2, 0))

        action_box = tk.Frame(header, bg=self.BG_DARK)
        action_box.pack(side="right")

        tk.Button(
            action_box,
            text="Export 7-Day CSV",
            command=self.export_weekly_plan,
            bg="#1E293B",
            fg=self.TEXT_PRIMARY,
            activebackground="#334155",
            activeforeground=self.TEXT_PRIMARY,
            relief="flat",
            padx=14,
            pady=8,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side="left", padx=(0, 10))

        tk.Button(
            action_box,
            text="Open Web Dashboard",
            command=self.launch_streamlit_dashboard,
            bg=self.ACCENT_INDIGO,
            fg="#FFFFFF",
            activebackground="#4F46E5",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=14,
            pady=8,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side="left")

        # Main Two-Column Content
        body = tk.Frame(self, bg=self.BG_DARK, padx=24, pady=4)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=4)
        body.columnconfigure(1, weight=6)
        body.rowconfigure(0, weight=1)

        # Left Panel: Inputs & Presets
        left_card = tk.Frame(
            body,
            bg=self.CARD_BG,
            highlightbackground=self.CARD_BORDER,
            highlightthickness=1,
            padx=18,
            pady=16,
        )
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 14), pady=(0, 18))

        ttk.Label(left_card, text="Scenario Presets", style="CardTitle.TLabel").pack(
            anchor="w", pady=(0, 8)
        )
        preset_row = tk.Frame(left_card, bg=self.CARD_BG)
        preset_row.pack(fill="x", pady=(0, 14))

        for label, preset_fn in [
            ("Sunday Biryani", self._preset_sunday_biryani),
            ("Rainy Exam Dinner", self._preset_rainy_exam),
            ("Semester Break", self._preset_semester_break),
        ]:
            tk.Button(
                preset_row,
                text=label,
                command=preset_fn,
                bg="#0F172A",
                fg=self.ACCENT_BLUE,
                activebackground="#334155",
                activeforeground="#FFFFFF",
                relief="flat",
                padx=10,
                pady=5,
                font=("Segoe UI", 8, "bold"),
                cursor="hand2",
            ).pack(side="left", padx=(0, 6))

        ttk.Label(left_card, text="Meal Parameters", style="CardTitle.TLabel").pack(
            anchor="w", pady=(0, 8)
        )

        form = tk.Frame(left_card, bg=self.CARD_BG)
        form.pack(fill="x")
        form.columnconfigure(1, weight=1)

        # Date
        ttk.Label(form, text="Date (YYYY-MM-DD)").grid(row=0, column=0, sticky="w", pady=6)
        date_entry = tk.Entry(
            form,
            textvariable=self.date_var,
            bg="#0F172A",
            fg=self.TEXT_PRIMARY,
            insertbackground=self.TEXT_PRIMARY,
            relief="flat",
            font=("Segoe UI", 10),
        )
        date_entry.grid(row=0, column=1, sticky="ew", padx=(12, 0), pady=6, ipady=4)

        # Meal type
        ttk.Label(form, text="Meal Type").grid(row=1, column=0, sticky="w", pady=6)
        meal_cb = ttk.Combobox(
            form, textvariable=self.meal_var, values=MEAL_TYPES, state="readonly"
        )
        meal_cb.grid(row=1, column=1, sticky="ew", padx=(12, 0), pady=6)
        meal_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_meal_changed())

        # Menu item
        ttk.Label(form, text="Menu Item").grid(row=2, column=0, sticky="w", pady=6)
        self.menu_cb = ttk.Combobox(form, textvariable=self.menu_var, state="readonly")
        self.menu_cb.grid(row=2, column=1, sticky="ew", padx=(12, 0), pady=6)
        self.menu_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_menu_changed())

        # Popularity slider
        self.pop_label = ttk.Label(form, text="Popularity (4.9 / 5.0)")
        self.pop_label.grid(row=3, column=0, sticky="w", pady=6)
        tk.Scale(
            form,
            from_=1.0,
            to=5.0,
            resolution=0.1,
            orient="horizontal",
            variable=self.popularity_var,
            command=lambda _v: self._on_slider_change(),
            bg=self.CARD_BG,
            fg=self.TEXT_PRIMARY,
            troughcolor="#0F172A",
            highlightthickness=0,
            showvalue=False,
        ).grid(row=3, column=1, sticky="ew", padx=(12, 0), pady=4)

        # Academic phase
        ttk.Label(form, text="Academic Phase").grid(row=4, column=0, sticky="w", pady=6)
        phase_cb = ttk.Combobox(
            form, textvariable=self.phase_var, values=SEMESTER_PHASES, state="readonly"
        )
        phase_cb.grid(row=4, column=1, sticky="ew", padx=(12, 0), pady=6)
        phase_cb.bind("<<ComboboxSelected>>", lambda _e: self.run_prediction())

        # Weather
        ttk.Label(form, text="Weather").grid(row=5, column=0, sticky="w", pady=6)
        weather_cb = ttk.Combobox(
            form, textvariable=self.weather_var, values=WEATHER_CONDITIONS, state="readonly"
        )
        weather_cb.grid(row=5, column=1, sticky="ew", padx=(12, 0), pady=6)
        weather_cb.bind("<<ComboboxSelected>>", lambda _e: self.run_prediction())

        # Temperature slider
        self.temp_label = ttk.Label(form, text="Temperature (26.0 °C)")
        self.temp_label.grid(row=6, column=0, sticky="w", pady=6)
        tk.Scale(
            form,
            from_=6.0,
            to=44.0,
            resolution=0.5,
            orient="horizontal",
            variable=self.temp_var,
            command=lambda _v: self._on_slider_change(),
            bg=self.CARD_BG,
            fg=self.TEXT_PRIMARY,
            troughcolor="#0F172A",
            highlightthickness=0,
            showvalue=False,
        ).grid(row=6, column=1, sticky="ew", padx=(12, 0), pady=4)

        # Registered students
        ttk.Label(form, text="Registered Students").grid(row=7, column=0, sticky="w", pady=6)
        tk.Spinbox(
            form,
            from_=100,
            to=2000,
            increment=10,
            textvariable=self.students_var,
            command=self.run_prediction,
            bg="#0F172A",
            fg=self.TEXT_PRIMARY,
            buttonbackground="#334155",
            relief="flat",
            font=("Segoe UI", 10),
        ).grid(row=7, column=1, sticky="ew", padx=(12, 0), pady=6, ipady=3)

        # Safety buffer slider
        self.buf_label = ttk.Label(form, text="Safety Buffer (6.0%)")
        self.buf_label.grid(row=8, column=0, sticky="w", pady=6)
        tk.Scale(
            form,
            from_=0.0,
            to=12.0,
            resolution=0.5,
            orient="horizontal",
            variable=self.buffer_var,
            command=lambda _v: self._on_slider_change(),
            bg=self.CARD_BG,
            fg=self.TEXT_PRIMARY,
            troughcolor="#0F172A",
            highlightthickness=0,
            showvalue=False,
        ).grid(row=8, column=1, sticky="ew", padx=(12, 0), pady=4)

        # Hostel
        ttk.Label(form, text="Hostel / Mess").grid(row=9, column=0, sticky="w", pady=6)
        hostel_cb = ttk.Combobox(
            form, textvariable=self.hostel_var, values=HOSTELS, state="readonly"
        )
        hostel_cb.grid(row=9, column=1, sticky="ew", padx=(12, 0), pady=6)
        hostel_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_hostel_changed())

        ttk.Checkbutton(
            left_card,
            text="Public Holiday",
            variable=self.holiday_var,
            command=self.run_prediction,
        ).pack(anchor="w", pady=(8, 12))

        tk.Button(
            left_card,
            text="Predict Meal Demand",
            command=self.run_prediction,
            bg=self.ACCENT_GREEN,
            fg="#052E16",
            activebackground="#16A34A",
            activeforeground="#FFFFFF",
            relief="flat",
            pady=10,
            font=("Segoe UI", 10, "bold"),
            cursor="hand2",
        ).pack(fill="x", side="bottom")

        # Right Panel: KPI Cards + Visual Comparison Canvas
        right_panel = tk.Frame(body, bg=self.BG_DARK)
        right_panel.grid(row=0, column=1, sticky="nsew", pady=(0, 18))
        right_panel.rowconfigure(1, weight=1)
        right_panel.columnconfigure(0, weight=1)

        kpi_grid = tk.Frame(right_panel, bg=self.BG_DARK)
        kpi_grid.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        for col in range(2):
            kpi_grid.columnconfigure(col, weight=1)

        self.kpi_expected = self._make_kpi_card(
            kpi_grid, 0, 0, "Expected Turnout", "--", "ML point forecast", self.ACCENT_BLUE
        )
        self.kpi_recommended = self._make_kpi_card(
            kpi_grid, 0, 1, "Recommended to Cook", "--", "Includes safety buffer", self.ACCENT_GREEN
        )
        self.kpi_naive = self._make_kpi_card(
            kpi_grid, 1, 0, "Traditional Static Prep", "--", "Fixed baseline + 12%", self.ACCENT_AMBER
        )
        self.kpi_saved = self._make_kpi_card(
            kpi_grid, 1, 1, "Waste & Cost Saved", "--", "Compared to static prep", self.ACCENT_INDIGO
        )

        chart_card = tk.Frame(
            right_panel,
            bg=self.CARD_BG,
            highlightbackground=self.CARD_BORDER,
            highlightthickness=1,
            padx=18,
            pady=16,
        )
        chart_card.grid(row=1, column=0, sticky="nsew")

        ttk.Label(
            chart_card, text="Meal Quantity Comparison", style="CardTitle.TLabel"
        ).pack(anchor="w")
        self.summary_label = ttk.Label(
            chart_card, text="", style="Muted.TLabel"
        )
        self.summary_label.pack(anchor="w", pady=(2, 10))

        self.chart_canvas = tk.Canvas(
            chart_card, bg="#0F172A", highlightthickness=0, height=260
        )
        self.chart_canvas.pack(fill="both", expand=True)
        self.chart_canvas.bind("<Configure>", lambda _e: self._redraw_last_chart())
        self._last_result: dict | None = None

    def _make_kpi_card(
        self,
        parent: tk.Frame,
        row: int,
        col: int,
        title: str,
        value: str,
        subtitle: str,
        accent: str,
    ) -> tuple[tk.Label, tk.Label]:
        card = tk.Frame(
            parent,
            bg=self.CARD_BG,
            highlightbackground=self.CARD_BORDER,
            highlightthickness=1,
            padx=16,
            pady=14,
        )
        pad_x = (0, 7) if col == 0 else (7, 0)
        pad_y = (0, 7) if row == 0 else (7, 0)
        card.grid(row=row, column=col, sticky="nsew", padx=pad_x, pady=pad_y)

        tk.Label(
            card, text=title, bg=self.CARD_BG, fg=self.TEXT_MUTED, font=("Segoe UI", 9, "bold")
        ).pack(anchor="w")
        val_lbl = tk.Label(
            card, text=value, bg=self.CARD_BG, fg=accent, font=("Segoe UI", 22, "bold")
        )
        val_lbl.pack(anchor="w", pady=(4, 2))
        sub_lbl = tk.Label(
            card, text=subtitle, bg=self.CARD_BG, fg=self.TEXT_MUTED, font=("Segoe UI", 9)
        )
        sub_lbl.pack(anchor="w")
        return val_lbl, sub_lbl

    def _update_menu_options(self) -> None:
        meal = self.meal_var.get()
        items = [name for name, _ in MENU_CATALOG[meal]]
        self.menu_cb["values"] = items
        if self.menu_var.get() not in items:
            self.menu_var.set(items[0])
        self.popularity_var.set(MENU_POPULARITY_MAP.get(self.menu_var.get(), 3.5))
        self._refresh_slider_labels()

    def _on_hostel_changed(self) -> None:
        h = self.hostel_var.get()
        self.students_var.set(HOSTEL_CONFIG.get(h, {}).get("default_students", 600))
        self.run_prediction()

    def _on_meal_changed(self) -> None:
        self._update_menu_options()
        self.run_prediction()

    def _on_menu_changed(self) -> None:
        self.popularity_var.set(MENU_POPULARITY_MAP.get(self.menu_var.get(), 3.5))
        self._refresh_slider_labels()
        self.run_prediction()

    def _refresh_slider_labels(self) -> None:
        self.pop_label.config(text=f"Popularity ({self.popularity_var.get():.1f} / 5.0)")
        self.temp_label.config(text=f"Temperature ({self.temp_var.get():.1f} °C)")
        self.buf_label.config(text=f"Safety Buffer ({self.buffer_var.get():.1f}%)")

    def _on_slider_change(self) -> None:
        self._refresh_slider_labels()
        self.run_prediction()

    def _preset_sunday_biryani(self) -> None:
        self.date_var.set("2025-11-16")
        self.meal_var.set("Lunch")
        self._update_menu_options()
        self.menu_var.set("Hyderabadi Veg Biryani & Raita")
        self.popularity_var.set(4.9)
        self.phase_var.set("Regular")
        self.weather_var.set("Sunny")
        self.temp_var.set(27.0)
        self.holiday_var.set(False)
        self._refresh_slider_labels()
        self.run_prediction()

    def _preset_rainy_exam(self) -> None:
        self.date_var.set("2025-11-24")
        self.meal_var.set("Dinner")
        self._update_menu_options()
        self.menu_var.set("Paneer Butter Masala & Naan")
        self.popularity_var.set(4.9)
        self.phase_var.set("Endterm_Exam")
        self.weather_var.set("Rainy")
        self.temp_var.set(20.0)
        self.holiday_var.set(False)
        self._refresh_slider_labels()
        self.run_prediction()

    def _preset_semester_break(self) -> None:
        self.date_var.set("2025-05-18")
        self.meal_var.set("Breakfast")
        self._update_menu_options()
        self.menu_var.set("Upma & Banana")
        self.popularity_var.set(2.4)
        self.phase_var.set("Semester_Break")
        self.weather_var.set("Sunny")
        self.temp_var.set(36.0)
        self.holiday_var.set(False)
        self._refresh_slider_labels()
        self.run_prediction()

    def run_prediction(self) -> None:
        try:
            target_dt = date.fromisoformat(self.date_var.get().strip())
        except ValueError:
            messagebox.showerror("Invalid Date", "Please enter date in YYYY-MM-DD format.")
            return

        result = predict_single_meal(
            self.bundle,
            target_date=target_dt,
            hostel_name=self.hostel_var.get(),
            meal_type=self.meal_var.get(),
            semester_phase=self.phase_var.get(),
            weather=self.weather_var.get(),
            temperature_c=float(self.temp_var.get()),
            menu_item=self.menu_var.get(),
            menu_popularity_score=float(self.popularity_var.get()),
            is_public_holiday=bool(self.holiday_var.get()),
            registered_students=int(self.students_var.get()),
            safety_buffer_pct=float(self.buffer_var.get()),
        )
        self._last_result = result

        self.kpi_expected[0].config(text=f"{result['predicted_demand']} plates")
        self.kpi_expected[1].config(
            text=f"P10–P90: {result['predicted_low']}–{result['predicted_high']} plates"
        )
        self.kpi_recommended[0].config(text=f"{result['recommended_prep']} plates")
        self.kpi_recommended[1].config(
            text=f"+{self.buffer_var.get():.1f}% safety margin"
        )
        self.kpi_naive[0].config(text=f"{result['naive_prep']} plates")
        self.kpi_saved[0].config(text=f"{result['waste_saved_kg']} kg")
        self.kpi_saved[1].config(
            text=f"Rs. {int(result['cost_saved_inr']):,} ({result['plates_saved']} plates saved)"
        )

        self.summary_label.config(
            text=(
                f"{self.menu_var.get()} | {self.phase_var.get()} | {self.weather_var.get()} "
                f"({self.temp_var.get():.1f}°C)"
            )
        )
        self._draw_bar_chart(result)

    def _redraw_last_chart(self) -> None:
        if self._last_result is not None:
            self._draw_bar_chart(self._last_result)

    def _draw_bar_chart(self, result: dict) -> None:
        c = self.chart_canvas
        c.delete("all")
        w = max(c.winfo_width(), 420)
        h = max(c.winfo_height(), 220)

        bars = [
            ("Expected Students", result["predicted_demand"], self.ACCENT_BLUE),
            ("ML Recommended Prep", result["recommended_prep"], self.ACCENT_GREEN),
            ("Traditional Static Prep", result["naive_prep"], self.ACCENT_AMBER),
        ]
        max_val = max(val for _, val, _ in bars) * 1.18 or 1

        left_pad = 175
        right_pad = 85
        usable_w = max(w - left_pad - right_pad, 100)
        row_h = (h - 40) / len(bars)

        for idx, (label, val, color) in enumerate(bars):
            y_center = 24 + idx * row_h + row_h / 2
            bar_h = min(38, row_h * 0.56)
            bar_w = int((val / max_val) * usable_w)

            c.create_text(
                left_pad - 14,
                y_center,
                text=label,
                anchor="e",
                fill=self.TEXT_PRIMARY,
                font=("Segoe UI", 10, "bold"),
            )
            c.create_rectangle(
                left_pad,
                y_center - bar_h / 2,
                left_pad + usable_w,
                y_center + bar_h / 2,
                fill="#1E293B",
                outline="",
            )
            c.create_rectangle(
                left_pad,
                y_center - bar_h / 2,
                left_pad + bar_w,
                y_center + bar_h / 2,
                fill=color,
                outline="",
            )
            c.create_text(
                left_pad + bar_w + 10,
                y_center,
                text=f"{val} plates",
                anchor="w",
                fill=self.TEXT_PRIMARY,
                font=("Segoe UI", 10, "bold"),
            )

    def export_weekly_plan(self) -> None:
        try:
            start_dt = date.fromisoformat(self.date_var.get().strip())
        except ValueError:
            start_dt = date(2025, 11, 17)

        rows = []
        reg = int(self.students_var.get())
        for day_offset in range(7):
            cur = start_dt + timedelta(days=day_offset)
            dow = cur.weekday()
            for meal in MEAL_TYPES:
                opts = MENU_CATALOG[meal]
                menu_item, pop = opts[(day_offset + MEAL_TYPES.index(meal)) % len(opts)]
                rows.append(
                    {
                        "date": cur.isoformat(),
                        "day_of_week": cur.strftime("%A"),
                        "hostel_name": self.hostel_var.get(),
                        "meal_type": meal,
                        "menu_item": menu_item,
                        "menu_popularity_score": pop,
                        "semester_phase": self.phase_var.get(),
                        "weather": self.weather_var.get(),
                        "temperature_c": float(self.temp_var.get()),
                        "is_public_holiday": 0,
                        "is_weekend": int(dow >= 5),
                        "day_of_week_num": dow,
                        "month": cur.month,
                        "registered_students": reg,
                        "prev_day_same_meal_attendance": None,
                        "rolling_7d_meal_avg": None,
                    }
                )
        forecast = predict_batch(
            self.bundle, pd.DataFrame(rows), safety_buffer_pct=float(self.buffer_var.get())
        )
        save_path = filedialog.asksaveasfilename(
            title="Save 7-Day Mess Plan",
            defaultextension=".csv",
            initialfile=f"mess_weekly_plan_{start_dt.isoformat()}.csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if save_path:
            cols = [
                "date",
                "day_of_week",
                "meal_type",
                "menu_item",
                "semester_phase",
                "weather",
                "predicted_demand",
                "recommended_prep",
                "estimated_food_kg",
            ]
            forecast[cols].to_csv(save_path, index=False)
            messagebox.showinfo("Export Complete", f"Saved weekly schedule to:\n{save_path}")

    def launch_streamlit_dashboard(self) -> None:
        app_path = Path(BASE_DIR) / "app.py"
        subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", str(app_path)],
            cwd=str(BASE_DIR),
        )
        messagebox.showinfo(
            "Web Dashboard Launching",
            "The interactive Streamlit Web Dashboard is starting in your browser.",
        )


if __name__ == "__main__":
    app = SmartMessDesktopApp()
    app.mainloop()
