"""Live data fetch for the Pakistan AQI Predictor (Ubaid's part).

Uses the free Open-Meteo APIs, no API key needed:
- Air Quality API: https://air-quality-api.open-meteo.com/v1/air-quality
  (Copernicus CAMS model output; current + hourly US AQI, PM2.5, PM10,
  NO2, O3, SO2, CO)
- Weather forecast API: https://api.open-meteo.com/v1/forecast
  (temperature, humidity, wind, precipitation)

Note on honesty: CAMS values are model estimates for the city
coordinates, not readings from a monitoring station on the ground.
The paper and the app must say "model estimate" next to live values
where they are not station readings. A station-based source
(WAQI / aqicn.org, Karachi stations such as the US Consulate) needs a
free token and is an optional cross-check, not used here.

If the API call fails (no internet, timeout), the caller gets a clear
error and can fall back to manual PM2.5 input (see app.py).
"""

import requests

CITIES = {
    "Karachi": (24.8607, 67.0011),
    "Lahore": (31.5204, 74.3587),
    "Islamabad": (33.6844, 73.0479),
    "Quetta": (30.1798, 66.9750),
    "Peshawar": (34.0151, 71.5249),
}

AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
TIMEOUT_SECONDS = 15


def fetch_current_aqi(city):
    """Current US AQI and pollutants for one city.

    Returns a dict with keys: city, time, us_aqi, pm2_5, pm10,
    nitrogen_dioxide, ozone, sulphur_dioxide, carbon_monoxide.
    Raises ValueError for an unknown city and requests.RequestException
    (or RuntimeError) when the API cannot be reached.
    """
    if city not in CITIES:
        raise ValueError(f"Unknown city: {city}. Choose one of {list(CITIES)}")
    lat, lon = CITIES[city]
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "us_aqi,pm2_5,pm10,nitrogen_dioxide,ozone,sulphur_dioxide,"
                   "carbon_monoxide",
        "timezone": "Asia/Karachi",
    }
    try:
        resp = requests.get(AIR_QUALITY_URL, params=params, timeout=TIMEOUT_SECONDS)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not reach the Open-Meteo Air Quality API: {exc}")
    current = resp.json().get("current", {})
    return {
        "city": city,
        "time": current.get("time"),
        "us_aqi": current.get("us_aqi"),
        "pm2_5": current.get("pm2_5"),
        "pm10": current.get("pm10"),
        "nitrogen_dioxide": current.get("nitrogen_dioxide"),
        "ozone": current.get("ozone"),
        "sulphur_dioxide": current.get("sulphur_dioxide"),
        "carbon_monoxide": current.get("carbon_monoxide"),
        "source": "Open-Meteo / CAMS (model estimate, not a station reading)",
    }


def fetch_tomorrow_weather(city):
    """Tomorrow's forecast weather for one city (for the ANN inputs).

    Returns a dict with tomorrow's date, max/min temperature, max wind
    speed and total precipitation.
    """
    if city not in CITIES:
        raise ValueError(f"Unknown city: {city}. Choose one of {list(CITIES)}")
    lat, lon = CITIES[city]
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "temperature_2m_max,temperature_2m_min,wind_speed_10m_max,"
                 "precipitation_sum,relative_humidity_2m_mean",
        "forecast_days": 2,
        "timezone": "Asia/Karachi",
    }
    try:
        resp = requests.get(WEATHER_URL, params=params, timeout=TIMEOUT_SECONDS)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not reach the Open-Meteo Weather API: {exc}")
    daily = resp.json().get("daily", {})
    return {
        "city": city,
        "date": daily["time"][1],
        "temperature_max": daily["temperature_2m_max"][1],
        "temperature_min": daily["temperature_2m_min"][1],
        "wind_speed_max": daily["wind_speed_10m_max"][1],
        "precipitation_sum": daily["precipitation_sum"][1],
        "humidity_mean": daily["relative_humidity_2m_mean"][1],
        "source": "Open-Meteo weather forecast",
    }


if __name__ == "__main__":
    for city in CITIES:
        print(fetch_current_aqi(city))
        print(fetch_tomorrow_weather(city))
