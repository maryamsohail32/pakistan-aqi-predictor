<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f9b8e,50:1f6feb,100:8250df&height=200&section=header&text=Pakistan%20AQI%20Predictor&fontSize=44&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Deep%20Learning%20based%20Next-Day%20Air%20Quality%20Forecasting%20and%20Health%20Alerts&descAlignY=58&descSize=16" width="100%"/>

<a href="https://git.io/typing-svg"><img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&pause=1000&color=1F6FEB&center=true&vCenter=true&width=650&lines=Predicting+tomorrow's+AQI,+today.;ANN+vs+LSTM+vs+Random+Forest;5+cities+of+Pakistan,+one+system;Health+alerts+in+Urdu+%2B+English" alt="Typing SVG" /></a>

<br/>

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Live%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Pipeline-150458?style=for-the-badge&logo=pandas&logoColor=white)

![Cities](https://img.shields.io/badge/Cities-5-success?style=flat-square)
![Rows](https://img.shields.io/badge/Daily%20Rows-6%2C103-blue?style=flat-square)
![Models](https://img.shields.io/badge/Models-ANN%20%7C%20LSTM%20%7C%20RF-purple?style=flat-square)
![Languages](https://img.shields.io/badge/Alerts-Urdu%20%2B%20English-orange?style=flat-square)
![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=flat-square)

</div>

---

## Overview

Most air quality apps only tell you how bad the air is **right now**. By then, the damage for the day is already done.

**Pakistan AQI Predictor** forecasts **tomorrow's US AQI** for five major Pakistani cities using deep learning, and converts that forecast into **practical health alerts in Urdu and English**, with separate guidance for sensitive groups such as asthma patients, children, older adults and people with heart or lung disease.

> In 2024, Pakistan was ranked the **third most polluted country in the world** (IQAir). During the Lahore smog crisis of November 2024, the AQI peaked at **1,110**. This project is our attempt to give families and schools **one day of warning**.

---

## Cities Covered and What Our Data Shows

| City | Daily Rows | Mean US AQI | Highest Daily Mean | Category (mean) |
|---|---:|---:|---:|---|
| Lahore | 1,221 | **244.8** | 500.0 | Very Unhealthy |
| Peshawar | 1,221 | 191.2 | 500.0 | Unhealthy |
| Islamabad | 1,221 | 189.7 | 496.2 | Unhealthy |
| Karachi | 1,220 | 145.3 | 492.4 | Unhealthy for Sensitive Groups |
| Quetta | 1,220 | 101.7 | 500.0 | Unhealthy for Sensitive Groups |

*Computed by our own data pipeline from 144,926 hourly records (Aug 2021 to Dec 2024).*

---

## How It Works

```mermaid
flowchart LR
    A[Kaggle Historical Data<br/>144,926 hourly rows] --> B[Data Pipeline<br/>cleaning, city labels,<br/>US AQI from PM2.5 and PM10]
    B --> C[Daily Features<br/>6,103 rows, lag features,<br/>chronological split]
    C --> D[ANN Model<br/>128 + 64, dropout 0.2]
    C --> E[LSTM Model<br/>7 day sequences]
    C --> F[Random Forest<br/>baseline]
    D --> G[Model Comparison<br/>MAE, RMSE, R2]
    E --> G
    F --> G
    H[Open-Meteo Live API<br/>today's pollution +<br/>tomorrow's weather] --> I[Streamlit App]
    G --> I
    I --> J[Bilingual Health Alerts<br/>Urdu + English<br/>EPA based guidance]
```

**No manual daily data feeding.** The historical data trains the models once. After that, the app fetches live pollution and weather data itself from the free Open-Meteo APIs every time it is opened.

---

## Models Compared

| Model | Type | Why it is included |
|---|---|---|
| **ANN** (main model) | Feed forward neural network, 128 + 64 neurons, ReLU, dropout 0.2, Adam, early stopping | The core deep learning model of this lab project |
| **LSTM** | Recurrent network with memory over 7 day sequences | Air quality is time based, yesterday affects today, so a model with memory may win |
| **Random Forest** | Classical machine learning baseline | A strong, honest baseline. A deep model only matters if it beats this |

All three are compared on the **same chronological test split** (train 5,190 rows, test 913 rows) with **MAE, RMSE and R2**, following the fairness rule used in published comparison studies.

---

## Health Alert System

Alerts follow the **official US EPA AQI guidance**, translated into Urdu and English, not invented by us.

| US AQI | Category | Alert (short form) |
|---:|---|---|
| 0 to 50 | Good | Air is fine, enjoy outdoor activity |
| 51 to 100 | Moderate | Unusually sensitive people should watch for symptoms |
| 101 to 150 | Unhealthy for Sensitive Groups | Asthma patients, children and older adults: shorter, lighter outdoor activity |
| 151 to 200 | Unhealthy | Everyone reduces long or intense outdoor activity, sensitive groups move indoors |
| 201 to 300 | Very Unhealthy | Health alert, sensitive groups avoid all outdoor activity |
| 301 to 500 | Hazardous | Emergency conditions, everyone stays indoors, N95 if going out is unavoidable |

---

## Project Structure

```
pakistan-aqi-predictor/
├── app.py                    # Streamlit live app (city selector, Urdu/English toggle)
├── requirements.txt
├── data/
│   ├── README.md             # dataset description and sources
│   └── processed/            # train.csv, test.csv, scaler, summary
├── src/
│   ├── data_pipeline.py      # cleaning, US AQI calculation, lag features, split
│   ├── ann_model.py          # main ANN model and evaluation
│   ├── lstm_model.py         # LSTM model on 7 day sequences
│   ├── compare_models.py     # ANN vs LSTM vs Random Forest comparison
│   ├── live_api.py           # Open-Meteo live data (no API key needed)
│   └── alerts.py             # EPA based bilingual health alerts
└── paper/
    └── PAPER_OUTLINE.md      # research paper plan and section division
```

---

## Quick Start

```bash
git clone https://github.com/maryamsohail32/pakistan-aqi-predictor.git
cd pakistan-aqi-predictor
pip install -r requirements.txt

# 1. Build the dataset (or use the ready files in data/processed/)
python src/data_pipeline.py

# 2. Train and evaluate the models
python src/ann_model.py
python src/lstm_model.py
python src/compare_models.py

# 3. Run the live app
streamlit run app.py
```

---

## Dataset

**Pakistan Air Quality and Weather Data (2021-2024)**, Kaggle. Pollutant data originally from OpenWeatherMap, weather data from Open-Meteo. Hourly records for Karachi, Lahore, Islamabad, Peshawar and Quetta: PM2.5, PM10, CO, NO, NO2, O3, SO2, NH3 plus temperature, humidity, dew point, precipitation, pressure, wind speed, wind direction and solar radiation.

One important detail: the raw file's `main_aqi` column is a 1 to 5 qualitative scale, **not** the 0 to 500 US AQI. Our pipeline therefore **calculates the US AQI itself** from PM2.5 and PM10 using the official EPA breakpoints, and that calculated value is the prediction target.

---

## Team

| Member | Project Work | Research Paper |
|---|---|---|
| **Mariyam** | Data pipeline and EDA | Literature Review, Dataset and Preprocessing |
| **Maryam Sohail Ahmed** | ANN model | Abstract, Methodology |
| **Muhammad Zayyam Latif** | LSTM and model comparison | Results, Discussion |
| **Muhammad Ubaid Idrees** | Live app and health alerts | Introduction, Alert System, Conclusion |

Deep Learning Lab project, Department of Artificial Intelligence, Dawood University of Engineering and Technology, Karachi.

---

## Limitations

- Five cities only, limited by monitoring coverage in the source dataset.
- Forecasts are only as good as the weather forecast they are built on.
- If the live API is unavailable, the app falls back to manual input sliders so a demonstration never stalls.
- This system gives general public health guidance based on EPA categories. It is **not medical advice** for any individual patient.

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:8250df,50:1f6feb,100:0f9b8e&height=120&section=footer" width="100%"/>

**Built with real data, real models, and one goal: one day of warning before the air turns dangerous.**

</div>
