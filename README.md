# Pakistan AQI Predictor and Health Alert System

**One line:** A deep learning system (ANN and LSTM) that predicts the next-day Air Quality Index for five major Pakistani cities from live pollution and weather data and issues bilingual Urdu and English health alerts for sensitive groups.

- **Course:** ANN Deep Learning Lab Project, Dawood University of Engineering and Technology (DUET), Department of Artificial Intelligence
- **Due:** Wednesday 9 December 2026
- **Marks:** Project file (10) + Research Paper (10)
- **Repo:** `pakistan-aqi-predictor`

> No results are claimed in this README. Metrics appear only after a
> real training run, in `outputs/ann_metrics.json`,
> `outputs/lstm_metrics.json` and `outputs/model_comparison.csv`.
> Anywhere a number would go before that run, the paper outline says
> `[RESULT TO FILL AFTER RUN]`.

## Team

| Member | Roll No. | Project role | Paper sections |
|---|---|---|---|
| Mariyam | (to confirm) | Data Pipeline + EDA | Literature Review (450 words) + Dataset / Preprocessing (350) |
| Maryam Sohail Ahmed | 24F-AI-132 | ANN model (main) | Abstract (150) + Methodology (650) |
| Muhammad Zayyam Latif | 24F-AI-141 | LSTM + model comparison | Results (500) + Discussion (300) |
| Muhammad Ubaid Idrees | 24F-AI-124 | Live Streamlit app + health alert system | Introduction (400) + Alert System (250) + Conclusion (150) |

Paper target: **800 words per member** (800 + 800 + 800 + 800 = 3,200 words of body text; Abstract, references, tables and figures are additional). The counts are targets; recount after writing before calling the split equal. Roles were deliberately shuffled so nobody repeats their ATLAS-ML role.

GitHub: owner `maryamsohail32`; collaborators `Ubaidrees`, `zayyam2836`, `mariyam1221`. See `COLLABORATION.md`.

## What the system does

1. **Trains on history:** Kaggle hourly air quality + weather data for Karachi, Lahore, Islamabad, Quetta and Peshawar (Aug 2021 - Dec 2024). The pipeline aggregates it to daily values, computes a US AQI, and builds lag features.
2. **Predicts tomorrow:** an ANN (128 + 64 neurons, Dropout 0.2, Adam) predicts the next day's daily mean US AQI. An LSTM (7-day sequences) and two baselines (Random Forest, Linear Regression) are compared on the same split.
3. **Alerts in two languages:** the predicted AQI is translated into the US EPA category and health advice in English and Urdu, with separate advice for asthma patients, children and elderly people.
4. **Live, no daily manual feeding:** when the app runs, it fetches today's pollution from the Open-Meteo Air Quality API and tomorrow's weather from the Open-Meteo Weather API (both free, no key). If the API is unreachable, the app offers a manual PM2.5 input instead.

## Dataset

- **Source:** Kaggle, "Pakistan Air Quality & Weather Data (2021-2024)", slug `hajramohsin/pakistan-air-quality-pollutant-concentrations`
- **Put the download in:** `data/raw/` (see `data/README.md` for the exact layout)
- **Training:** per-city files, Aug 2021 - Jul 2024; **Testing:** per-city files, Jul - Dec 2024

### Three data issues found in this dataset (report them in the paper)

1. **`main_aqi` is a 1-5 scale, not the 0-500 US AQI.** It is an OpenWeatherMap qualitative scale (1 = Good ... 5 = Very Poor). It is NOT used as the target. The target is a US AQI computed from PM2.5 (primary) and PM10 with the US EPA breakpoint table — see `src/data_pipeline.py`.
2. **The concatenated training file has no city column.** The pipeline therefore loads the five per-city files and adds the city label from the file name.
3. **Column names are inconsistent.** Per-city files use dots (`main.aqi`, `components.pm2_5`); the concatenated file uses underscores (`main_aqi`, `components_pm2_5`). The pipeline normalises all names to underscores.

## Folder structure

```
pakistan-aqi-predictor/
├── README.md
├── COLLABORATION.md
├── requirements.txt
├── .gitignore
├── app.py                    # Streamlit app (Ubaid)
├── src/
│   ├── data_pipeline.py      # Mariyam: load, clean, US AQI, daily features
│   ├── ann_model.py          # Maryam: Keras ANN, sklearn fallback
│   ├── lstm_model.py         # Zayyam: Keras LSTM, lag baseline fallback
│   ├── compare_models.py     # Zayyam: RF + LR baselines, comparison table
│   ├── live_api.py           # Ubaid: Open-Meteo Air Quality + Weather APIs
│   └── alerts.py             # Ubaid: AQI categories + EN/UR health advice
├── data/
│   ├── README.md             # where the Kaggle data goes
│   ├── raw/                  # (gitignored) Kaggle download, unzipped
│   └── processed/            # (gitignored) created by data_pipeline.py
├── models/                   # (gitignored) saved trained models
├── outputs/                  # metrics JSON/CSV + plots (created by runs)
└── paper/
    └── PAPER_OUTLINE.md      # outline only; full text is written by the team
```

Notebooks: this starter pack has **no notebooks**. The team works in the `.py` files above (one file per member, as in ATLAS-ML). If a member wants a notebook for EDA, they can add one later and it must be a real, runnable notebook.

## Setup

```bash
git clone https://github.com/maryamsohail32/pakistan-aqi-predictor.git
cd pakistan-aqi-predictor
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
```

Download the Kaggle dataset into `data/raw/` (see `data/README.md`).

## Run it in order (each member's part)

```bash
# 1. Mariyam: build the daily dataset (prints per-city counts and AQI ranges)
python -m src.data_pipeline

# 2. Maryam: train the ANN and evaluate it
python -m src.ann_model
# Quick test only (3 epochs): python -m src.ann_model --quick

# 3. Zayyam: train the LSTM and compare all models
python -m src.lstm_model
python -m src.compare_models

# 4. Ubaid: run the app
streamlit run app.py
```

## TensorFlow note (honest fallback)

TensorFlow/Keras is the primary implementation for the ANN and LSTM. If TensorFlow is not installed on a lab PC, the model scripts fall back automatically and say so:

- `src/ann_model.py` → sklearn `MLPRegressor` with hidden layers (128, 64)
- `src/lstm_model.py` → a 7-day lag-sequence baseline

Each run prints its backend and records it in its metrics JSON (`"backend": "keras"` or `"...-fallback"`). **A fallback run is not a Keras run, and its metrics must not be reported as Keras results.** For the final submission, run the full training once on a machine with TensorFlow installed if one is available.

## Live API note

Live values come from the Open-Meteo Air Quality API (Copernicus CAMS model output). They are **model estimates for the city coordinates, not readings from a ground monitoring station**. The app and the paper must say that. A station-based cross-check (WAQI / aqicn.org) needs a free token and is optional.

## Paper

Outline only: `paper/PAPER_OUTLINE.md`. It lists every section, who writes it, the 800-word target per member, the tables and figures to include, and `[RESULT TO FILL AFTER RUN]` placeholders. The full paper text is written by the team, not in this repo.
