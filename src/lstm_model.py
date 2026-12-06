"""LSTM model for the Pakistan AQI Predictor (Muhammad Zayyam Latif's part).

Sequence model on the daily series: for each city, the previous 7 days
of daily mean US AQI and weather features predict the next day's AQI.
Primary implementation is Keras LSTM; if TensorFlow is not installed,
the script falls back to a simple lag-sequence baseline (the previous
day's AQI carried forward through the same evaluation code) and says so
clearly in its output and in metrics.json. See src/compare_models.py
for the full ANN vs LSTM vs Random Forest vs Linear Regression table.

Usage:
    python -m src.lstm_model
    python -m src.lstm_model --quick
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.ann_model import evaluate, load_data

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUTPUTS_DIR = REPO_ROOT / "outputs"

SEQUENCE_LENGTH = 7
EPOCHS = 30
BATCH_SIZE = 16


def make_sequences(X, y, seq_len=SEQUENCE_LENGTH):
    """Sliding windows of ``seq_len`` days -> next-day target."""
    xs, ys = [], []
    for i in range(len(X) - seq_len):
        xs.append(X[i : i + seq_len])
        ys.append(y[i + seq_len])
    return np.array(xs), np.array(ys)


def train(epochs=EPOCHS, quick=False, processed_dir=PROCESSED_DIR):
    """Train the LSTM (or its fallback) and evaluate it per city."""
    X_train, y_train, X_test, y_test, test_df, features, city_cols = load_data(
        processed_dir
    )
    # Sequences must be built per city, not across city boundaries, so
    # rebuild them from the daily file in date order per city.
    daily = pd.read_csv(processed_dir / "daily_features.csv", parse_dates=["date"])
    # Reuse the scaled features via load_data's scaler is complex here;
    # for the LSTM we scale the sequence inputs with the same feature
    # list using a fresh scaler fitted on the training period only.
    import pickle

    with open(processed_dir / "scaler.pkl", "rb") as f:
        saved = pickle.load(f)
    feature_cols = saved["features"]
    train_mask = daily["date"] < "2024-07-01"
    test_mask = daily["date"] >= "2024-07-01"

    if quick:
        epochs = 2

    backend = None
    y_pred_all = []
    y_true_all = []
    per_city = {}

    try:
        from tensorflow import keras  # noqa: F401

        backend = "keras"
        print("Backend: Keras (TensorFlow) LSTM - primary implementation.")
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        scaler.fit(daily.loc[train_mask, feature_cols].to_numpy(dtype=float))
        daily_scaled = daily.copy()
        daily_scaled[feature_cols] = scaler.transform(
            daily[feature_cols].to_numpy(dtype=float)
        )

        model = keras.Sequential(
            [
                keras.layers.Input(
                    shape=(SEQUENCE_LENGTH, len(feature_cols))
                ),
                keras.layers.LSTM(64, activation="tanh"),
                keras.layers.Dropout(0.2),
                keras.layers.Dense(32, activation="relu"),
                keras.layers.Dense(1),
            ]
        )
        model.compile(optimizer="adam", loss="mse", metrics=["mae"])
        early = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True
        )

        for city in sorted(daily["city"].unique()):
            sub = daily_scaled[daily_scaled["city"] == city].sort_values("date")
            X = sub[feature_cols].to_numpy(dtype=float)
            y = sub["target_next_day_aqi"].to_numpy(dtype=float)
            # Split sequences by the same chronological date cut.
            dates = sub["date"].to_numpy()
            split_idx = int(np.searchsorted(dates, np.datetime64("2024-07-01")))
            X_tr, y_tr = make_sequences(X[:split_idx], y[:split_idx])
            X_te, y_te = make_sequences(X[split_idx:], y[split_idx:])
            if len(X_tr) == 0 or len(X_te) == 0:
                continue
            model.fit(
                X_tr, y_tr, epochs=epochs, batch_size=BATCH_SIZE,
                callbacks=[early], verbose=0,
            )
            pred = model.predict(X_te, verbose=0).flatten()
            per_city[city] = evaluate(y_te, pred)
            y_true_all.extend(y_te.tolist())
            y_pred_all.extend(pred.tolist())
        (REPO_ROOT / "models").mkdir(parents=True, exist_ok=True)
        model.save(REPO_ROOT / "models" / "lstm_model.keras")
    except ImportError:
        backend = "lag-baseline-fallback"
        print(
            "NOTE: TensorFlow is not installed on this machine, so the "
            "LSTM could not be built. The fallback used here is a "
            "7-day lag-sequence baseline (previous day's AQI as the "
            "prediction), evaluated with the same code. This is NOT an "
            "LSTM run; report it as such."
        )
        for city in sorted(daily["city"].unique()):
            sub = daily[daily["city"] == city].sort_values("date")
            test_sub = sub[sub["date"] >= "2024-07-01"]
            if len(test_sub) == 0:
                continue
            pred = test_sub["prev_day_aqi"].to_numpy(dtype=float)
            true = test_sub["target_next_day_aqi"].to_numpy(dtype=float)
            per_city[city] = evaluate(true, pred)
            y_true_all.extend(true.tolist())
            y_pred_all.extend(pred.tolist())

    metrics = {
        "backend": backend,
        "overall": evaluate(np.array(y_true_all), np.array(y_pred_all))
        if y_true_all
        else {},
        "per_city": per_city,
        "n_test": int(len(y_true_all)),
        "sequence_length": SEQUENCE_LENGTH,
    }
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUTS_DIR / "lstm_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nBackend used: {backend}")
    print(f"Overall test metrics: {metrics['overall']}")
    for city, m in per_city.items():
        print(f"  {city}: {m}")
    return metrics, backend


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the LSTM model.")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    train(epochs=args.epochs, quick=args.quick)
