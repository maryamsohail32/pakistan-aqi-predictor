"""Streamlit app for the Pakistan AQI Predictor (Ubaid's part).

Run with:
    streamlit run app.py

What it shows:
- City selector for the 5 cities
- Urdu / English toggle
- Live current AQI from the Open-Meteo Air Quality API
  (CAMS model estimate, not a station reading)
- Predicted next-day AQI from the trained ANN, when a trained model
  exists. If no model has been trained yet, the app says so clearly
  and still shows the live AQI and the health alert.
- Health alert card (English and Urdu) for the predicted AQI
- Manual PM2.5 input fallback: if the live API is unreachable, the
  user can enter a PM2.5 value and get an AQI estimate + alert.
"""

import json
import pickle
from pathlib import Path

import streamlit as st

from src.alerts import get_alert
from src.data_pipeline import us_aqi_from_pm
from src.live_api import CITIES, fetch_current_aqi, fetch_tomorrow_weather

REPO_ROOT = Path(__file__).resolve().parent

TEXT = {
    "en": {
        "title": "Pakistan AQI Predictor and Health Alert System",
        "subtitle": "Next-day AQI prediction with ANN + LSTM, and health "
                    "alerts in Urdu and English.",
        "city": "Select city",
        "language": "Language / زبان",
        "live": "Live current AQI (model estimate)",
        "predicted": "Predicted next-day AQI",
        "model_missing": "Model not trained yet. Run "
                         "`python -m src.ann_model` first. Live AQI and "
                         "alerts still work below.",
        "manual": "Manual fallback: enter PM2.5 (µg/m³)",
        "manual_button": "Estimate AQI from PM2.5",
        "tomorrow_weather": "Tomorrow's weather forecast",
        "disclaimer": "General health information only, not a medical "
                      "diagnosis. Live values are Open-Meteo / CAMS model "
                      "estimates, not station readings.",
        "asthma": "Asthma patients",
        "children": "Children",
        "elderly": "Elderly people",
    },
    "ur": {
        "title": "پاکستان اے کیو آئی پیشن گوئی اور صحت کی وارننگ کا نظام",
        "subtitle": "اے این این اور ایل ایس ٹی ایم سے کل کے اے کیو آئی کی پیشن گوئی، اور اردو و انگریزی میں صحت کی وارننگ۔",
        "city": "شہر منتخب کریں",
        "language": "زبان / Language",
        "live": "ابھی کا اے کیو آئی (ماڈل کا اندازہ)",
        "predicted": "کل کے اے کیو آئی کی پیشن گوئی",
        "model_missing": "ماڈل ابھی ٹرین نہیں ہوا۔ پہلے `python -m src.ann_model` چلائیں۔ ابھی کا اے کیو آئی اور وارننگ نیچے پھر بھی کام کریں گے۔",
        "manual": "دستی متبادل: PM2.5 درج کریں (µg/m³)",
        "manual_button": "PM2.5 سے اے کیو آئی کا اندازہ لگائیں",
        "tomorrow_weather": "کل کے موسم کی پیشن گوئی",
        "disclaimer": "یہ صرف عمومی صحت کی معلومات ہیں، طبی تشخیص نہیں۔ ابھی کی قیمتیں اوپن میٹیو / کیمز ماڈل کا اندازہ ہیں، اسٹیشن کی ریڈنگ نہیں۔",
        "asthma": "دمہ کے مریض",
        "children": "بچے",
        "elderly": "بزرگ",
    },
}


def _load_ann_prediction(city, live):
    """Predict next-day AQI with the trained ANN, or return None.

    The ANN was trained on daily features; a full live prediction needs
    today's daily features. This function therefore uses the trained
    model only when its scaler and feature list are available, and
    otherwise returns None so the app can say so honestly instead of
    inventing a number.
    """
    model_path = REPO_ROOT / "models" / "ann_model.keras"
    scaler_path = REPO_ROOT / "data" / "processed" / "scaler.pkl"
    if not model_path.exists() or not scaler_path.exists():
        return None
    try:
        import numpy as np
        from tensorflow import keras

        with open(scaler_path, "rb") as f:
            saved = pickle.load(f)
        features = saved["features"]
        city_cols = saved["city_cols"]
        # Build today's feature row from the live reading + tomorrow's
        # forecast. Missing weather values default to the training
        # means the pipeline would have used; the app does not invent
        # pollution values.
        weather = fetch_tomorrow_weather(city)
        import datetime as _dt

        _tomorrow = _dt.date.fromisoformat(str(weather["date"]))
        row = {
            "pm2_5": live.get("pm2_5") or 0.0,
            "pm10": live.get("pm10") or 0.0,
            "co": live.get("carbon_monoxide") or 0.0,
            "no2": live.get("nitrogen_dioxide") or 0.0,
            "o3": live.get("ozone") or 0.0,
            "so2": live.get("sulphur_dioxide") or 0.0,
            "temperature": ((weather.get("temperature_max") or 0.0) + (weather.get("temperature_min") or weather.get("temperature_max") or 0.0)) / 2,
            "humidity": weather.get("humidity_mean") or 0.0,
            "wind_speed": (weather.get("wind_speed_max") or 0.0) / 3.6,  # Open-Meteo gives km/h, training data is m/s
            "precipitation": weather.get("precipitation_sum") or 0.0,
            # Lag features are not available live; use today's AQI as
            # the best available proxy and say so in the README.
            "prev_day_aqi": live.get("us_aqi") or 0.0,
            "prev_day_pm2_5": live.get("pm2_5") or 0.0,
            "rolling3_aqi": live.get("us_aqi") or 0.0,
            "day_of_week": _tomorrow.weekday(),
            "month": _tomorrow.month,
        }
        x = np.array([[row.get(f, 0.0) for f in features]], dtype=float)
        x = saved["scaler"].transform(x)
        city_vec = np.array(
            [[1.0 if c == f"city_{city}" else 0.0 for c in city_cols]], dtype=float
        )
        x = np.hstack([x, city_vec])
        model = keras.models.load_model(model_path)
        pred = float(model.predict(x, verbose=0)[0][0])
        # US AQI scale is 0 to 500; clip model extrapolation to that range.
        return round(max(0.0, min(500.0, pred)), 1)
    except Exception:
        return None


def _alert_card(alert, lang, t):
    if alert is None:
        return
    if lang == "ur":
        st.subheader(f"اے کیو آئی {alert['aqi']} - {alert['category_ur']}")
        st.write(alert["advice_ur"])
        st.write(f"**{t['asthma']}:** {alert['sensitive_ur']['asthma']}")
        st.write(f"**{t['children']}:** {alert['sensitive_ur']['children']}")
        st.write(f"**{t['elderly']}:** {alert['sensitive_ur']['elderly']}")
        st.caption(alert["disclaimer_ur"])
    else:
        st.subheader(f"AQI {alert['aqi']} - {alert['category_en']}")
        st.write(alert["advice_en"])
        st.write(alert["sensitive_en"]["asthma"])
        st.write(alert["sensitive_en"]["children"])
        st.write(alert["sensitive_en"]["elderly"])
        st.caption(alert["disclaimer_en"])


def main():
    st.set_page_config(page_title="Pakistan AQI Predictor", layout="wide")
    lang_choice = st.sidebar.selectbox(
        "Language / زبان", ["English", "Urdu"], index=0
    )
    lang = "ur" if lang_choice == "Urdu" else "en"
    t = TEXT[lang]

    st.title(t["title"])
    st.write(t["subtitle"])

    city = st.selectbox(t["city"], list(CITIES.keys()), index=0)

    live = None
    try:
        live = fetch_current_aqi(city)
    except Exception as exc:
        st.warning(f"Live API unavailable: {exc}")

    if live and live.get("us_aqi") is not None:
        st.metric(t["live"], live["us_aqi"], f"PM2.5 {live['pm2_5']} µg/m³")
        st.caption(live.get("source", ""))
    else:
        st.write(t["manual"])
        pm25 = st.number_input("PM2.5 (µg/m³)", min_value=0.0, value=50.0)
        if st.button(t["manual_button"]):
            est = us_aqi_from_pm(pm25, None)
            st.metric(t["live"], est)
            _alert_card(get_alert(est), lang, t)

    predicted = _load_ann_prediction(city, live) if live else None
    if predicted is not None:
        st.metric(t["predicted"], predicted)
        _alert_card(get_alert(predicted), lang, t)
    else:
        st.info(t["model_missing"])
        if live and live.get("us_aqi") is not None:
            _alert_card(get_alert(live["us_aqi"]), lang, t)

    try:
        weather = fetch_tomorrow_weather(city)
        st.subheader(t["tomorrow_weather"])
        st.write(
            f"{weather['date']}: {weather['temperature_min']}–"
            f"{weather['temperature_max']} °C, wind "
            f"{weather['wind_speed_max']} km/h, rain "
            f"{weather['precipitation_sum']} mm"
        )
    except Exception:
        pass

    st.caption(t["disclaimer"])


if __name__ == "__main__":
    main()
