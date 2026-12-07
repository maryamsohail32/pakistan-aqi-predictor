"""Data pipeline for the Pakistan AQI Predictor (Mariyam's part).

Reads the Kaggle dataset "Pakistan Air Quality & Weather Data (2021-2024)"
from data/raw/, cleans it, computes a US AQI, and builds a daily
next-day prediction dataset.

THREE DATA ISSUES FOUND IN THE RAW DATASET (flagged here and in the
README, so the paper can report them honestly in Preprocessing):

1. ``main_aqi`` in this dataset is a 1-5 scale (OpenWeatherMap
   qualitative scale), NOT the 0-500 US AQI. It is therefore NOT used
   as the target. The regression target is a US AQI computed from
   PM2.5 (primary) and PM10 using the US EPA breakpoint table
   (see ``us_aqi_from_pm`` below).
2. The big concatenated training file
   (``concatenated_dataset_Aug_2021_to_July_2024.csv``) has NO city
   column, so it cannot be used for a 5-city model as-is. This
   pipeline instead loads the five per-city files and adds the city
   label from the file name.
3. Column names are inconsistent: per-city files use dots
   (``main.aqi``, ``components.pm2_5``) while the concatenated file
   uses underscores (``main_aqi``, ``components_pm2_5``). All names
   are normalised to underscores here.

Usage:
    python -m src.data_pipeline
    python -m src.data_pipeline --raw-dir /path/to/data-raw
    python -m src.data_pipeline --raw-dir data/raw --out-dir data/processed

Expected layout under --raw-dir:
    Training/islamabad_complete_data.xlsx
    Training/karachi_complete_data.xlsx
    Training/lahore_complete_data.xlsx
    Training/peshawar_complete_data.csv
    Training/quetta_complete_data.csv
    Testing/<city>_complete_data_july_to_dec_2024.csv   (one per city)
"""

import argparse
import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "processed"

CITIES = ["Karachi", "Lahore", "Islamabad", "Quetta", "Peshawar"]

# Per-city training file inside the Kaggle download (relative to raw dir).
TRAIN_FILES = {
    "Islamabad": "Training/islamabad_complete_data.xlsx",
    "Karachi": "Training/karachi_complete_data.xlsx",
    "Lahore": "Training/lahore_complete_data.xlsx",
    "Peshawar": "Training/peshawar_complete_data.csv",
    "Quetta": "Training/quetta_complete_data.csv",
}

TEST_FILES = {
    city: f"Testing/{city.lower()}_complete_data_july_to_dec_2024.csv"
    for city in CITIES
}

# ---------------------------------------------------------------------------
# US AQI from a pollutant concentration (US EPA breakpoints).
# Source: US EPA, "Air Quality Index (AQI)" breakpoint tables for PM2.5
# (24-hour average, ug/m3) and PM10 (24-hour average, ug/m3).
# AQI = (I_hi - I_lo) / (C_hi - C_lo) * (C - C_lo) + I_lo, rounded.
# The overall US AQI for an hour is the maximum of the pollutant AQIs.
# ---------------------------------------------------------------------------
# (C_lo, C_hi, I_lo, I_hi)
PM25_BREAKPOINTS = [
    (0.0, 12.0, 0, 50),
    (12.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 150.4, 151, 200),
    (150.5, 250.4, 201, 300),
    (250.5, 350.4, 301, 400),
    (350.5, 500.4, 401, 500),
]

PM10_BREAKPOINTS = [
    (0, 54, 0, 50),
    (55, 154, 51, 100),
    (155, 254, 101, 150),
    (255, 354, 151, 200),
    (355, 424, 201, 300),
    (425, 504, 301, 400),
    (505, 604, 401, 500),
]


def _aqi_from_breakpoints(concentration, breakpoints):
    """Convert one pollutant concentration to its AQI sub-index."""
    if concentration is None or pd.isna(concentration) or concentration < 0:
        return float("nan")
    for c_lo, c_hi, i_lo, i_hi in breakpoints:
        if c_lo <= concentration <= c_hi:
            return round((i_hi - i_lo) / (c_hi - c_lo) * (concentration - c_lo) + i_lo)
    return 500  # above the top breakpoint: cap at the Hazardous ceiling


def us_aqi_from_pm(pm2_5, pm10):
    """US AQI for one hour = max(PM2.5 sub-index, PM10 sub-index)."""
    aqi_pm25 = _aqi_from_breakpoints(pm2_5, PM25_BREAKPOINTS)
    aqi_pm10 = _aqi_from_breakpoints(pm10, PM10_BREAKPOINTS)
    values = [v for v in (aqi_pm25, aqi_pm10) if not pd.isna(v)]
    return max(values) if values else float("nan")


def _normalise_columns(df):
    """Dots -> underscores, lower-case, stripped. Fixes data issue 3."""
    df = df.copy()
    df.columns = [c.strip().lower().replace(".", "_") for c in df.columns]
    return df


def _load_city_file(path):
    """Load one per-city file (.csv or .xlsx), normalise, parse datetime."""
    path = Path(path)
    if path.suffix == ".xlsx":
        df = pd.read_excel(path, sheet_name=0)
    else:
        df = pd.read_csv(path)
    df = _normalise_columns(df)
    # Dates appear as "24/08/2021 00:00:00" in CSVs and "2021-08-24" in
    # the .xlsx files; dayfirst + mixed format handles both.
    df["datetime"] = pd.to_datetime(df["datetime"], dayfirst=True, format="mixed")
    return df


def load_hourly(raw_dir):
    """Load all five cities (training + testing files) into one hourly frame.

    The city label comes from the file name (data issue 2: the
    concatenated file has no city column, so it is not used).
    Overlapping July 2024 rows (training files run to July, testing
    files start in July) are de-duplicated on city + datetime.
    """
    raw_dir = Path(raw_dir)
    frames = []
    for city in CITIES:
        for rel in (TRAIN_FILES[city], TEST_FILES[city]):
            path = raw_dir / rel
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing dataset file: {path}. See data/README.md."
                )
            df = _load_city_file(path)
            df["city"] = city
            frames.append(df)
    hourly = pd.concat(frames, ignore_index=True)
    hourly = hourly.drop_duplicates(subset=["city", "datetime"])
    hourly = hourly.sort_values(["city", "datetime"]).reset_index(drop=True)
    return hourly


def build_daily(hourly):
    """Aggregate hourly rows to one row per city per day, with US AQI."""
    hourly = hourly.copy()
    # Data issue 1: compute US AQI from PM2.5 / PM10, ignore main_aqi
    # (the dataset's 1-5 scale) as a target.
    hourly["us_aqi"] = [
        us_aqi_from_pm(pm25, pm10)
        for pm25, pm10 in zip(hourly["components_pm2_5"], hourly["components_pm10"])
    ]
    hourly["date"] = hourly["datetime"].dt.date

    agg = {
        "us_aqi": ["mean", "max"],
        "components_pm2_5": "mean",
        "components_pm10": "mean",
        "components_co": "mean",
        "components_no2": "mean",
        "components_o3": "mean",
        "components_so2": "mean",
        "temperature_2m": "mean",
        "relative_humidity_2m": "mean",
        "wind_speed_10m": "mean",
        "precipitation": "mean",
    }
    daily = hourly.groupby(["city", "date"]).agg(agg)
    daily.columns = [
        "daily_mean_us_aqi",
        "daily_max_us_aqi",
        "pm2_5",
        "pm10",
        "co",
        "no2",
        "o3",
        "so2",
        "temperature",
        "humidity",
        "wind_speed",
        "precipitation",
    ]
    daily = daily.reset_index()
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values(["city", "date"]).reset_index(drop=True)
    return daily


def add_features(daily):
    """Lag features and the next-day target, per city."""
    daily = daily.copy()
    daily["prev_day_aqi"] = daily.groupby("city")["daily_mean_us_aqi"].shift(1)
    daily["prev_day_pm2_5"] = daily.groupby("city")["pm2_5"].shift(1)
    # 3-day rolling mean of the daily mean US AQI, using only past days.
    daily["rolling3_aqi"] = (
        daily.groupby("city")["daily_mean_us_aqi"]
        .transform(lambda s: s.shift(1).rolling(3).mean())
    )
    daily["target_next_day_aqi"] = daily.groupby("city")["daily_mean_us_aqi"].shift(-1)
    daily["day_of_week"] = daily["date"].dt.dayofweek
    daily["month"] = daily["date"].dt.month
    daily = daily.dropna(subset=["target_next_day_aqi"]).reset_index(drop=True)
    return daily


FEATURE_COLUMNS = [
    "pm2_5",
    "pm10",
    "co",
    "no2",
    "o3",
    "so2",
    "temperature",
    "humidity",
    "wind_speed",
    "precipitation",
    "prev_day_aqi",
    "prev_day_pm2_5",
    "rolling3_aqi",
    "day_of_week",
    "month",
]

TARGET_COLUMN = "target_next_day_aqi"


def chronological_split(daily, split_date="2024-07-01"):
    """Chronological split: train up to June 2024, test July-Dec 2024.

    A chronological split (not a random split) is used because this is
    time-series data; a random split would leak future information.
    """
    train = daily[daily["date"] < split_date].copy()
    test = daily[daily["date"] >= split_date].copy()
    return train, test


def run(raw_dir=DEFAULT_RAW_DIR, out_dir=DEFAULT_OUT_DIR):
    """Run the full pipeline and save processed files. Returns a summary."""
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hourly = load_hourly(raw_dir)
    daily = build_daily(hourly)
    daily = add_features(daily)
    train, test = chronological_split(daily)

    # One-hot city columns (kept unscaled; numeric features are scaled).
    daily_enc = pd.get_dummies(daily, columns=["city"], prefix="city")
    city_cols = [c for c in daily_enc.columns if c.startswith("city_")]
    train_enc = daily_enc[daily_enc["date"] < "2024-07-01"]
    test_enc = daily_enc[daily_enc["date"] >= "2024-07-01"]

    scaler = StandardScaler()
    scaler.fit(train_enc[FEATURE_COLUMNS])
    with open(out_dir / "scaler.pkl", "wb") as f:
        pickle.dump(
            {"scaler": scaler, "features": FEATURE_COLUMNS, "city_cols": city_cols}, f
        )

    daily.to_csv(out_dir / "daily_features.csv", index=False)
    train.to_csv(out_dir / "train.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)

    summary = {
        "hourly_rows": int(len(hourly)),
        "daily_rows": int(len(daily)),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "features": FEATURE_COLUMNS,
        "city_columns": city_cols,
        "target": TARGET_COLUMN,
        "split_date": "2024-07-01",
    }
    per_city = {}
    for city in CITIES:
        sub = daily[daily["city"] == city]
        per_city[city] = {
            "daily_rows": int(len(sub)),
            "date_from": str(sub["date"].min().date()) if len(sub) else None,
            "date_to": str(sub["date"].max().date()) if len(sub) else None,
            "daily_mean_us_aqi_min": round(float(sub["daily_mean_us_aqi"].min()), 1)
            if len(sub)
            else None,
            "daily_mean_us_aqi_max": round(float(sub["daily_mean_us_aqi"].max()), 1)
            if len(sub)
            else None,
            "daily_mean_us_aqi_mean": round(float(sub["daily_mean_us_aqi"].mean()), 1)
            if len(sub)
            else None,
        }
    summary["per_city"] = per_city
    with open(out_dir / "data_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the daily AQI dataset.")
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args()

    summary = run(args.raw_dir, args.out_dir)
    print(f"Hourly rows loaded: {summary['hourly_rows']}")
    print(f"Daily rows (all cities): {summary['daily_rows']}")
    print(f"Train rows (before 2024-07-01): {summary['train_rows']}")
    print(f"Test rows (from 2024-07-01): {summary['test_rows']}")
    print(f"Target: {summary['target']}")
    print()
    for city, info in summary["per_city"].items():
        print(
            f"{city}: {info['daily_rows']} daily rows, "
            f"{info['date_from']} to {info['date_to']}, "
            f"daily mean US AQI {info['daily_mean_us_aqi_min']}-"
            f"{info['daily_mean_us_aqi_max']} "
            f"(mean {info['daily_mean_us_aqi_mean']})"
        )
