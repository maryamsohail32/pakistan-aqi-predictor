"""Pakistan AQI Predictor and Health Alert System - Streamlit app.

Run with:
    streamlit run app.py

Live AQI comes from the Open-Meteo Air Quality API (CAMS model
estimate, not a station reading). Next-day AQI is predicted by the
trained ANN when models/ann_model.keras exists. Health alerts follow
the US EPA AQI categories, in Urdu and English.
"""

import pickle
from pathlib import Path

import streamlit as st

from src.alerts import get_alert
from src.data_pipeline import us_aqi_from_pm
from src.live_api import CITIES, fetch_current_aqi, fetch_tomorrow_weather

REPO_ROOT = Path(__file__).resolve().parent

COLOURS = {
    "green": "#00b050", "yellow": "#e6c200", "orange": "#ff7e00",
    "red": "#ff0000", "purple": "#8f3f97", "maroon": "#7e0023",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Noto+Nastaliq+Urdu:wght@400;600;700&display=swap');
html, body, [class*="css"], .stApp, button, input, select, textarea {
  font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif !important;
}
[dir="rtl"], [dir="rtl"] * {
  font-family: 'Noto Nastaliq Urdu', serif !important;
  line-height: 2.1 !important;
}
.block-container {padding-top: 1.2rem; max-width: 1150px;}
.stApp {
  background: linear-gradient(180deg, #e9efec 0%, #f6f8f7 340px, #f6f8f7 100%);
}
section[data-testid="stSidebar"] {
  background: #ffffff; border-right: 1px solid #e2e8f0;
}

.hero {
  background: linear-gradient(115deg, #06281c 0%, #0b3d2e 55%, #14532d 100%);
  border-radius: 20px; padding: 46px 48px 40px 48px; color: #ffffff;
  box-shadow: 0 18px 40px rgba(6,40,28,.35); margin-bottom: 26px;
  border-bottom: 5px solid #c9a227;
}
.hero h1 {font-size: 2.9rem; font-weight: 800; letter-spacing: -.01em; margin: 0 0 8px 0; line-height: 1.15;}
.hero p {font-size: 1.12rem; opacity: .92; margin: 0;}
.hero .badge {
  display: inline-block; background: rgba(255,255,255,.16);
  border: 1px solid rgba(255,255,255,.45); border-radius: 999px;
  padding: 4px 14px; margin: 14px 8px 0 0; font-size: .85rem;
}
.card {
  background: #ffffff; border-radius: 18px; padding: 24px 26px;
  box-shadow: 0 6px 22px rgba(15,23,42,.10); height: 100%;
  border: 1px solid #e5e7eb; color: #111827;
}
.card .label {font-size: .9rem; color: #6b7280; letter-spacing: .04em;
  text-transform: uppercase; font-weight: 600;}
.card .big {font-size: 3.6rem; font-weight: 800; line-height: 1.05;}
.card .sub {color: #4b5563; font-size: .95rem;}
.pill {display: inline-block; color: #fff; font-weight: 700;
  border-radius: 999px; padding: 5px 16px; font-size: .95rem;}
.scale {display: flex; border-radius: 10px; overflow: hidden;
  height: 16px; margin: 10px 0 4px 0;}
.scale div {flex: 1;}
.marker {position: relative; height: 22px;}
.marker span {position: absolute; transform: translateX(-50%);
  font-size: 1.05rem;}
.chip {display: inline-block; background: #eef6f2; color: #14532d;
  border-radius: 12px; padding: 8px 14px; margin: 4px 6px 4px 0;
  font-weight: 600; font-size: .95rem;}
.alertbox {border-radius: 18px; padding: 24px 28px; color: #111827;
  box-shadow: 0 6px 22px rgba(15,23,42,.10); margin-top: 20px;
  border: 1px solid #e5e7eb; background: #ffffff;}
.sens {background: #f8fafc; border-radius: 14px; padding: 16px 18px;
  border: 1px solid #e5e7eb; height: 100%; color: #1f2937;}
.footer {text-align: center; color: #6b7280; margin: 28px 0 6px 0;
  font-size: .9rem;}
</style>
"""


def _load_ann_prediction(city, live):
    """Predict next-day AQI with the trained ANN, or return None."""
    model_path = REPO_ROOT / "models" / "ann_model.keras"
    scaler_path = REPO_ROOT / "data" / "processed" / "scaler.pkl"
    if not model_path.exists() or not scaler_path.exists():
        return None
    try:
        import datetime as _dt

        import numpy as np
        from tensorflow import keras

        with open(scaler_path, "rb") as f:
            saved = pickle.load(f)
        features, city_cols = saved["features"], saved["city_cols"]
        weather = fetch_tomorrow_weather(city)
        tomorrow = _dt.date.fromisoformat(str(weather["date"]))
        tmax = weather.get("temperature_max") or 0.0
        tmin = weather.get("temperature_min")
        row = {
            "pm2_5": live.get("pm2_5") or 0.0,
            "pm10": live.get("pm10") or 0.0,
            "co": live.get("carbon_monoxide") or 0.0,
            "no2": live.get("nitrogen_dioxide") or 0.0,
            "o3": live.get("ozone") or 0.0,
            "so2": live.get("sulphur_dioxide") or 0.0,
            "temperature": (tmax + (tmin if tmin is not None else tmax)) / 2,
            "humidity": weather.get("humidity_mean") or 0.0,
            # Open-Meteo gives km/h; the training data is in m/s.
            "wind_speed": (weather.get("wind_speed_max") or 0.0) / 3.6,
            "precipitation": weather.get("precipitation_sum") or 0.0,
            "prev_day_aqi": live.get("us_aqi") or 0.0,
            "prev_day_pm2_5": live.get("pm2_5") or 0.0,
            "rolling3_aqi": live.get("us_aqi") or 0.0,
            "day_of_week": tomorrow.weekday(),
            "month": tomorrow.month,
        }
        x = np.array([[row.get(f, 0.0) for f in features]], dtype=float)
        x = saved["scaler"].transform(x)
        city_vec = np.array(
            [[1.0 if c == f"city_{city}" else 0.0 for c in city_cols]],
            dtype=float)
        x = np.hstack([x, city_vec])
        model = keras.models.load_model(model_path)
        pred = float(model.predict(x, verbose=0)[0][0])
        # US AQI scale is 0 to 500; clip model extrapolation to it.
        return round(max(0.0, min(500.0, pred)), 1)
    except Exception:
        return None


def _aqi_card(label, aqi, sub):
    alert = get_alert(aqi) if aqi is not None else None
    colour = COLOURS.get(alert["colour"], "#14532d") if alert else "#14532d"
    category = alert["category_en"] if alert else "Not available"
    # Marker position on the 6 equal category segments (ranges are
    # not equal width, so map AQI into its segment, not linearly).
    bounds = [(0, 50), (51, 100), (101, 150), (151, 200),
              (201, 300), (301, 500)]
    value = max(0.0, min(500.0, float(aqi or 0)))
    pct = 100.0
    for i, (lo, hi) in enumerate(bounds):
        if value <= hi:
            pct = (i + (value - lo) / max(1.0, hi - lo)) * 100.0 / 6
            break
    scale = "".join(
        f'<div style="background:{c}"></div>' for c in
        ["#00b050", "#ffff00", "#ff7e00", "#ff0000", "#8f3f97", "#7e0023"])
    # Semicircle gauge: 6 coloured arcs, needle at the AQI position.
    import math
    seg_colours = ["#00b050", "#ffff00", "#ff7e00", "#ff0000",
                   "#8f3f97", "#7e0023"]
    arcs = ""
    for i, c in enumerate(seg_colours):
        a1 = math.radians(180 - i * 30)
        a2 = math.radians(180 - (i + 1) * 30)
        x1, y1 = 110 + 92 * math.cos(a1), 105 - 92 * math.sin(a1)
        x2, y2 = 110 + 92 * math.cos(a2), 105 - 92 * math.sin(a2)
        arcs += (f'<path d="M {x1:.1f} {y1:.1f} A 92 92 0 0 1 '
                 f'{x2:.1f} {y2:.1f}" stroke="{c}" stroke-width="20" '
                 f'fill="none"/>')
    needle_angle = math.radians(180 - pct * 1.8)
    nx, ny = 110 + 74 * math.cos(needle_angle), 105 - 74 * math.sin(needle_angle)
    gauge = (f'<svg viewBox="0 0 220 118" width="240">{arcs}'
             f'<line x1="110" y1="105" x2="{nx:.1f}" y2="{ny:.1f}" '
             f'stroke="#111827" stroke-width="4" stroke-linecap="round"/>'
             f'<circle cx="110" cy="105" r="8" fill="#111827"/>'
             f'<text x="8" y="117" font-size="11" fill="#6b7280">0</text>'
             f'<text x="196" y="117" font-size="11" fill="#6b7280">500</text>'
             f'</svg>')
    st.markdown(f"""
    <div class="card" style="text-align:center">
      <div class="label">{label}</div>
      {gauge}
      <div class="big" style="color:{colour}">{aqi if aqi is not None else "-"}</div>
      <span class="pill" style="background:{colour}">{category}</span>
      <div class="sub" style="margin-top:10px">{sub}</div>
    </div>""", unsafe_allow_html=True)
    return alert


def main():
    st.set_page_config(page_title="Pakistan AQI Predictor",
                       layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### Pakistan AQI Predictor")
        lang_choice = st.selectbox("Language / زبان",
                                   ["English", "Urdu / اردو"])
        city = st.selectbox("Select city / شہر منتخب کریں",
                            list(CITIES.keys()))
        st.markdown("---")
        st.markdown(
            "**About this system**\n\n"
            "An Artificial Neural Network trained on 2021-2024 daily "
            "pollution and weather data for five Pakistani cities "
            "predicts tomorrow's AQI from today's live air. Health "
            "alerts follow the US EPA categories, in Urdu and English.")
        st.markdown(
            "**Model results (test set)**\n\n"
            "- ANN: MAE 30.3, R² 0.79\n"
            "- Random Forest: MAE 28.9, R² 0.80\n"
            "- LSTM: MAE 41.1, R² 0.61")
        st.caption("Live values: Open-Meteo / CAMS model estimate, "
                   "not a station reading.")

    urdu = lang_choice.startswith("Urdu")
    st.markdown(f"""
    <div class="hero">
      <h1 dir="{'rtl' if urdu else 'ltr'}">{'پاکستان اے کیو آئی پیشن گوئی اور صحت کی وارننگ' if urdu else 'Pakistan AQI Predictor and Health Alert System'}</h1>
      <p>{'کل کے اے کیو آئی کی پیشن گوئی، اردو و انگریزی صحت کی وارننگ کے ساتھ' if urdu else "Tomorrow's air, predicted today. Live pollution data, an ANN forecast, and health alerts in Urdu and English."}</p>
      <span class="badge">ANN + LSTM + Random Forest</span>
      <span class="badge">5 cities</span>
      <span class="badge">Live Open-Meteo data</span>
      <span class="badge">Urdu + English alerts</span>
    </div>""", unsafe_allow_html=True)

    live = None
    try:
        live = fetch_current_aqi(city)
    except Exception as exc:
        st.warning(f"Live API unavailable: {exc}")

    if not live or live.get("us_aqi") is None:
        st.info("Live data is unavailable right now. "
                "Enter a PM2.5 value to estimate the AQI.")
        pm25 = st.number_input("PM2.5 (µg/m³)", min_value=0.0, value=50.0)
        if st.button("Estimate AQI"):
            aqi = us_aqi_from_pm(pm25, 0)
            _aqi_card(f"{city} - estimated AQI", aqi,
                      f"From manual PM2.5 = {pm25} µg/m³")
        return

    predicted = _load_ann_prediction(city, live)
    left, right = st.columns(2)
    with left:
        _aqi_card(
            f"{city} - live AQI now", live["us_aqi"],
            f"PM2.5 {live.get('pm2_5')} µg/m³ · PM10 {live.get('pm10')} "
            f"µg/m³<br>{live.get('source', '')}")
    with right:
        if predicted is not None:
            alert = _aqi_card(
                f"{city} - predicted AQI tomorrow", predicted,
                "ANN forecast from today's live air and tomorrow's "
                "weather")
        else:
            alert = None
            st.markdown("""
            <div class="card"><div class="label">Predicted AQI tomorrow</div>
            <div class="big">-</div>
            <div class="sub">Model not trained yet. Run
            <code>python -m src.ann_model</code> first. Live AQI and
            alerts still work.</div></div>""", unsafe_allow_html=True)

    chips = "".join(
        f'<span class="chip">{name}: {value}</span>'
        for name, value in [
            ("PM2.5", f"{live.get('pm2_5')} µg/m³"),
            ("PM10", f"{live.get('pm10')} µg/m³"),
            ("NO₂", f"{live.get('nitrogen_dioxide')} µg/m³"),
            ("O₃", f"{live.get('ozone')} µg/m³"),
            ("SO₂", f"{live.get('sulphur_dioxide')} µg/m³"),
            ("CO", f"{live.get('carbon_monoxide')} µg/m³"),
        ])
    st.markdown(f"<br><b>Today's pollutants in {city}</b><br>{chips}",
                unsafe_allow_html=True)

    shown = alert or get_alert(live["us_aqi"])
    colour = COLOURS.get(shown["colour"], "#14532d")
    advice = shown["advice_ur"] if urdu else shown["advice_en"]
    category = shown["category_ur"] if urdu else shown["category_en"]
    title = (f"صحت کی وارننگ: اے کیو آئی {shown['aqi']} - {category}"
             if urdu else
             f"Health alert: AQI {shown['aqi']} - {category}")
    st.markdown(f"""
    <div class="alertbox" dir="{'rtl' if urdu else 'ltr'}" style="border-top: 8px solid {colour}; text-align: {'right' if urdu else 'left'}">
      <h3 style="margin:0 0 8px 0">{title}</h3>
      <p style="font-size:1.05rem;margin:0">{advice}</p>
    </div><br>""", unsafe_allow_html=True)

    sens = shown["sensitive_ur"] if urdu else shown["sensitive_en"]
    direction = "rtl" if urdu else "ltr"
    align = "right" if urdu else "left"
    cols = st.columns(3)
    for col, key in zip(cols, ["asthma", "children", "elderly"]):
        with col:
            st.markdown(
                f'<div class="sens" dir="{direction}" '
                f'style="text-align: {align}">{sens[key]}</div>',
                unsafe_allow_html=True)


    st.markdown("<br><b>Air Quality Index scale</b>", unsafe_allow_html=True)
    rows = [
        ("#00b050", "Good", "0-50", "Air is clean. Outdoor activity is safe for everyone."),
        ("#e6c200", "Moderate", "51-100", "Acceptable air. Sensitive people should take it easy."),
        ("#ff7e00", "Unhealthy for Sensitive Groups", "101-150", "Asthma patients, children and elderly should reduce outdoor exertion."),
        ("#ff0000", "Unhealthy", "151-200", "Everyone may feel effects. Wear a mask outside."),
        ("#8f3f97", "Very Unhealthy", "201-300", "Health alert. Avoid outdoor activity."),
        ("#7e0023", "Hazardous", "301-500", "Emergency. Stay indoors, keep windows sealed."),
    ]
    legend_html = "".join(
        f'<div style="display:flex;gap:14px;align-items:center;background:#ffffff;'
        f'border:1px solid #e5e7eb;border-radius:12px;padding:10px 16px;margin:6px 0;color:#111827">'
        f'<span style="background:{c};color:#fff;font-weight:700;border-radius:8px;'
        f'padding:4px 12px;min-width:86px;text-align:center">{r}</span>'
        f'<b style="min-width:230px">{name}</b><span>{desc}</span></div>'
        for c, name, r, desc in rows)
    st.markdown(legend_html, unsafe_allow_html=True)

    disclaimer = shown["disclaimer_ur"] if urdu else shown["disclaimer_en"]
    st.markdown(f"""
    <div class="footer">{disclaimer}<br>
    Pakistan AQI Predictor · Maryam Sohail Ahmed · Muhammad Ubaid Idrees ·
    Muhammad Zayyam Latif · Mariyam</div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
