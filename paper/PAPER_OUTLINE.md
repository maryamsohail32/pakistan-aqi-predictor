# Research Paper Outline — Pakistan AQI Predictor and Health Alert System

**This is an outline only, not the paper.** Each member writes their own
sections in full, in their own words. Everywhere a measured number would
go, the outline says `[RESULT TO FILL AFTER RUN]` — fill it only from a
real run of the code in this repo, never from a guess.

**Suggested title:** Deep Learning Based Next-Day Air Quality Index
Prediction and Bilingual Health Alerts for Five Major Cities of Pakistan

**Authors (in the order the team agrees):** Mariyam (surname to confirm),
Maryam Sohail Ahmed (24F-AI-132), Muhammad Zayyam Latif (24F-AI-141),
Muhammad Ubaid Idrees (24F-AI-124) — Department of Artificial
Intelligence, Dawood University of Engineering and Technology, Karachi.

## Word-count plan (the equal split)

| Member | Sections | Words |
|---|---|---|
| Mariyam | Literature Review (450) + Dataset / Preprocessing (350) | 800 |
| Maryam Sohail Ahmed | Abstract (150) + Methodology (650) | 800 |
| Muhammad Zayyam Latif | Results (500) + Discussion (300) | 800 |
| Muhammad Ubaid Idrees | Introduction (400) + Health Alert System (250) + Conclusion (150) | 800 |
| **Total body text** | | **3,200** |

Arithmetic: 800 + 800 + 800 + 800 = 3,200 words. References, tables,
figures and their captions are additional. Recount every section after
writing; if one member is more than a few percent above or below the
others, trim or expand that section before submission.

## Section-by-section prompts

### Abstract — Maryam Sohail Ahmed (150 words)
- One sentence: the problem (Pakistan's cities, especially Lahore and Karachi, regularly face unhealthy air, and people get no advance warning).
- One sentence: what we built (ANN + LSTM next-day AQI prediction for 5 cities, with Urdu/English health alerts).
- One sentence: the data (Kaggle hourly data Aug 2021 - Dec 2024, 5 cities; live Open-Meteo APIs at run time).
- One sentence: the headline result — `[RESULT TO FILL AFTER RUN]` (best model, its test MAE/RMSE/R2).
- One sentence: who it helps (asthma patients, children, elderly, schools).

### 1. Introduction — Muhammad Ubaid Idrees (400 words)
- Why air quality matters in Pakistan: smog in Lahore, winter pollution in Karachi, health burden on sensitive groups. Cite 2-3 published studies.
- What exists now: apps that show *today's* AQI only; no next-day prediction, no Urdu advice, no advice by group (asthma / children / elderly).
- The research gap (this is the paper's key claim): no system that (a) predicts tomorrow's AQI for Pakistani cities with deep learning, (b) compares ANN and LSTM on the same data, and (c) turns the prediction into bilingual, group-specific health alerts.
- What this paper contributes, as 3 bullet points.
- Paper structure in one short paragraph.

### 2. Literature Review — Mariyam (450 words)
- AQI prediction with machine learning: Random Forest and gradient boosting studies (2-3 papers, with their reported errors).
- Deep learning for AQI: ANN and LSTM studies (2-3 papers), what sequences they used, what they achieved.
- Air pollution and health in Pakistan / Karachi: 2 papers linking PM2.5 / gases to asthma and respiratory admissions (the Karachi hospital-admission study is one candidate).
- Air quality monitoring in Pakistan: the shortage of ground stations, why CAMS/Open-Meteo model data is used, and its limits.
- End with a short table or paragraph: what each cited study did, and what none of them did (the gap from the Introduction).

### 3. Dataset and Preprocessing — Mariyam (350 words)
- Dataset name, source (Kaggle), coverage, 18 columns, 5 cities, hourly, Aug 2021 - Dec 2024. Row counts: `[RESULT TO FILL AFTER RUN]` from `data/processed/data_summary.json`.
- **Report the three data issues honestly:** (1) `main_aqi` is a 1-5 scale, not the 0-500 US AQI, so it was not used as the target; (2) the concatenated file has no city column, so the per-city files were used with the city label from the file name; (3) column names were inconsistent (dots vs underscores) and were normalised.
- US AQI computation: PM2.5 (primary) and PM10, US EPA breakpoint table, hourly AQI = max of the two sub-indices.
- Daily aggregation (mean of hourly values), lag features (previous-day AQI, previous-day PM2.5, 3-day rolling mean), target = next-day daily mean US AQI.
- Chronological split: train before 1 Jul 2024, test 1 Jul - 31 Dec 2024. Say why the split is chronological (time series; a random split would leak the future).
- Scaling: StandardScaler fitted on training data only.

### 4. Methodology — Maryam Sohail Ahmed (650 words)
- System diagram (draw it): raw data → pipeline → daily features → models → best model → live API inputs → prediction → health alert.
- ANN architecture: input features (list them), Dense 128 (ReLU) + Dropout 0.2, Dense 64 (ReLU) + Dropout 0.2, Dense 1 output; Adam; MSE loss; EarlyStopping (patience 8); batch 32; up to 50 epochs.
- Why an ANN fits this problem (non-linear links between pollution, weather and tomorrow's AQI).
- LSTM (brief, Zayyam's detail is in Results/Discussion): 7-day sequences, LSTM 64 + Dense 32, same loss/optimiser.
- Baselines: Random Forest and Linear Regression on the same features and split.
- Evaluation: MAE, RMSE, R2 — overall and per city. Define each metric in one line.
- Live prediction: how the app fetches today's live values (Open-Meteo) and what it does when a value is missing (manual PM2.5 input).
- TensorFlow note: the primary implementation is Keras; if a machine has no TensorFlow, the scripts use the sklearn fallback and label it as such.

### 5. Results — Muhammad Zayyam Latif (500 words)
- Table 1 — Model comparison (from `outputs/model_comparison.csv`): Model | MAE | RMSE | R2 | Backend. Fill from the real run: `[RESULT TO FILL AFTER RUN]`.
- Figure 1 — Daily mean US AQI trend per city, 2021-2024 (from EDA).
- Figure 2 — Correlation heatmap of PM2.5, PM10, gases and weather vs AQI.
- Figure 3 — ANN actual vs predicted scatter (`outputs/ann_actual_vs_predicted.png`).
- Table 2 — Per-city results for the best model: `[RESULT TO FILL AFTER RUN]` (which city was easiest/hardest to predict, and a one-line reason).
- State the best model by test RMSE and by how much it beat the baselines: `[RESULT TO FILL AFTER RUN]`.
- One short paragraph on errors: where the model misses (e.g. sudden smog spikes) and what that means for the alerts.

### 6. Health Alert System — Muhammad Ubaid Idrees (250 words)
- Table 3 — Alert matrix: AQI range | Category | English advice | Urdu advice (the six EPA categories, 0-50 to 301+).
- How an alert is made: predicted AQI → category → advice; no separate model.
- Group-specific advice: asthma patients, children, elderly (one line each).
- App walkthrough in 4-5 sentences: city selector, language toggle, live AQI, predicted AQI, alert card, manual fallback.
- The disclaimer: general health information, not a medical diagnosis; live values are CAMS model estimates, not station readings.

### 7. Discussion — Muhammad Zayyam Latif (300 words)
- What the comparison shows: why the best model won and why the others lagged.
- City differences: Lahore vs Karachi vs Islamabad patterns and what drives them.
- Limitations (be honest, Sirs notice this): CAMS model data instead of ground stations; only 5 cities; sudden weather/smog events are hard to predict; the 1-5 `main_aqi` column could not be used.
- What the alerts can and cannot do: they warn, they do not diagnose.

### 8. Conclusion and Future Work — Muhammad Ubaid Idrees (150 words)
- Restate the result in 2 sentences: `[RESULT TO FILL AFTER RUN]`.
- Who benefits and how.
- Future work: more cities, station data (WAQI) as a cross-check, hourly prediction, push notifications, a school-facing version.

### References
- Use Google Scholar; cite the papers actually read for the Literature Review plus the dataset, the Open-Meteo API docs and the US EPA AQI page. Keep the citation style consistent (pick one and use it everywhere).

## Tables and figures list

| # | Item | Made by | File / source |
|---|---|---|---|
| Fig 1 | Daily mean US AQI trend per city | Mariyam (EDA) | EDA output |
| Fig 2 | Correlation heatmap | Mariyam (EDA) | EDA output |
| Fig 3 | ANN actual vs predicted | Maryam | `outputs/ann_actual_vs_predicted.png` |
| Table 1 | Model comparison (MAE/RMSE/R2) | Zayyam | `outputs/model_comparison.csv` |
| Table 2 | Per-city results, best model | Zayyam | `outputs/ann_metrics.json` / `lstm_metrics.json` |
| Table 3 | Health alert matrix (EN + UR) | Ubaid | `src/alerts.py` |

## Before submitting the paper

- [ ] Every `[RESULT TO FILL AFTER RUN]` is filled from a real run.
- [ ] Word counts recounted; all four members within a few percent of 800.
- [ ] No number in the paper comes from a guess or from this outline.
- [ ] Turnitin / plagiarism check done; paraphrase and cite properly.
- [ ] Mariyam's surname and roll number added to the title page.
- [ ] Dataset, API and EPA sources cited.
