# Data

## Where the dataset goes

Download the Kaggle dataset and unzip it into `data/raw/` so the layout is:

```
data/raw/
├── Training/
│   ├── islamabad_complete_data.xlsx
│   ├── karachi_complete_data.xlsx
│   ├── lahore_complete_data.xlsx
│   ├── peshawar_complete_data.csv
│   └── quetta_complete_data.csv
├── Testing/
│   ├── islamabad_complete_data_july_to_dec_2024.csv
│   ├── karachi_complete_data_july_to_dec_2024.csv
│   ├── lahore_complete_data_july_to_dec_2024.csv
│   ├── peshawar_complete_data_july_to_dec_2024.csv
│   └── quetta_complete_data_july_to_dec_2024.csv
└── (the Kaggle zip itself, optional)
```

The `Training/` folder also contains `concatenated_dataset_Aug_2021_to_July_2024.csv`
(123,134 hourly rows). The pipeline does **not** use it, because it has
no city column (see issue 2 below).

## Dataset

- **Name:** Pakistan Air Quality & Weather Data (2021-2024)
- **Kaggle slug:** `hajramohsin/pakistan-air-quality-pollutant-concentrations`
- **URL:** https://www.kaggle.com/datasets/hajramohsin/pakistan-air-quality-pollutant-concentrations
- **Coverage:** hourly, Aug 2021 - Dec 2024, five cities (Karachi, Lahore, Islamabad, Quetta, Peshawar)
- **Columns (18):** datetime, main_aqi, components_co, components_no, components_no2, components_o3, components_so2, components_pm2_5, components_pm10, components_nh3, temperature_2m, relative_humidity_2m, dew_point_2m, precipitation, surface_pressure, wind_speed_10m, wind_direction_10m, shortwave_radiation
- **Sources inside the dataset:** air pollutants via the OpenWeatherMap API, weather via the Open-Meteo API.

## Three data issues (also in the main README and the paper outline)

1. `main_aqi` is a **1-5 scale** (OpenWeatherMap), not the 0-500 US AQI. The pipeline computes US AQI from PM2.5 and PM10 with US EPA breakpoints and uses that as the target.
2. The concatenated training file has **no city column**. City labels come from the per-city file names.
3. Column names are inconsistent: per-city files use **dots** (`main.aqi`), the concatenated file uses **underscores** (`main_aqi`). The pipeline normalises them.

## Processed data

`python -m src.data_pipeline` creates `data/processed/`:

- `daily_features.csv` — one row per city per day, with lag features and the next-day target
- `train.csv` — dates before 2024-07-01
- `test.csv` — dates from 2024-07-01
- `scaler.pkl` — StandardScaler fitted on the training features only
- `data_summary.json` — row counts, date ranges and US AQI ranges per city

`data/raw/` and `data/processed/` are gitignored. Do not commit the raw Kaggle files to the repo.
