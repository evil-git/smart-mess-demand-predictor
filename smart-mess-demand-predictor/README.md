# Smart Mess AI — Multi-Hostel Demand, Vision & Food-Waste Platform

**Live Web App (24×7 on Vercel):** https://smart-mess-demand-predictor.vercel.app

A full-stack AI/ML platform for college hostels and canteens that forecasts meal demand across multiple messes, reduces food waste, and adapts in real time from student feedback and tray waste photos.

## Advanced Features
- **Multi-Hostel & Multi-Mess Support:** Models distinct turnout and taste profiles for `Boys Hostel 1`, `Boys Hostel 2`, `Girls Hostel 1`, and `Main Canteen`.
- **Quantile Uncertainty Intervals (P10–P90) & XAI:** Trains point + P10/P90 quantile `HistGradientBoosting` pipelines and explains per-prediction factor impacts (popularity, weather, academic phase, calendar, live student skips).
- **Student Poll & Rating Portal:** Students tap *"I'm Skipping Meal"*, *"Bringing +1 Guest"*, or rate dishes `1–5 ★`, feeding live opt-outs and rolling ratings directly into predictions.
- **Live Weather & `.ics` Calendar Sync:** Auto-fetches current & 7-day forecasts from **Open-Meteo** (no API key) and parses `.ics` college calendars to auto-tag exams, fests, holidays, and semester breaks.
- **CV Tray / Bin Waste Analyzer:** Analyzes uploaded leftover tray photos using HSV color-region computer vision (plus optional `GEMINI_API_KEY` Gemini 4 Hydrogen multimodal vision) and updates dish popularity automatically.
- **Persistent DB & Auto-Retraining:** Built-in SQLite (plus automatic PostgreSQL support when `DATABASE_URL` is configured via Neon/Supabase) with nightly actuals logging and 1-click model retraining.
- **Automated 6:00 AM Daily Briefings & CI/CD:** Configured in `vercel.json` (`schedules`) to dispatch morning forecasts across all 4 hostels (optional `TELEGRAM_BOT_TOKEN` & `TELEGRAM_CHAT_ID`), plus `.github/workflows/ci.yml` running `pytest` on every push.

## Run Locally
- **Desktop GUI:** double-click `launch_gui.bat` (or run `python gui_app.py`)
- **Streamlit Analytics UI:** double-click `launch_web.bat` (or run `streamlit run app.py`)
- **Tests:** `.\.venv\Scripts\pytest.exe -v`
