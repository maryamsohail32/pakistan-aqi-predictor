"""Model comparison for the Pakistan AQI Predictor (Zayyam's part).

Trains the baselines (Random Forest, Linear Regression) on the same
train/test split and features as the ANN, then combines their metrics
with the ANN metrics (outputs/ann_metrics.json) and LSTM metrics
(outputs/lstm_metrics.json) into one comparison table, saved as
outputs/model_comparison.csv. If the ANN or LSTM has not been trained
yet, those rows say "not trained yet" instead of inventing numbers.

Usage:
    python -m src.compare_models
    python -m src.compare_models --quick
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from src.ann_model import evaluate, load_data

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = REPO_ROOT / "outputs"


def _read_metrics(name):
    path = OUTPUTS_DIR / name
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def select_best(rows):
    """Best model = lowest RMSE on the overall test set (ties: lowest MAE)."""
    done = [r for r in rows if r.get("RMSE") != "not trained yet"]
    if not done:
        return None
    return min(done, key=lambda r: (r["RMSE"], r["MAE"]))["Model"]


def run(quick=False):
    X_train, y_train, X_test, y_test, test_df, features, city_cols = load_data()
    rows = []

    # --- Baselines (always run, no TensorFlow needed) ----------------------
    rf = RandomForestRegressor(n_estimators=200 if not quick else 50,
                               random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    pred = rf.predict(X_test)
    m = evaluate(y_test, pred)
    rows.append({"Model": "Random Forest", **m, "Backend": "sklearn"})

    lr = LinearRegression()
    lr.fit(X_train, y_train)
    pred = lr.predict(X_test)
    m = evaluate(y_test, pred)
    rows.append({"Model": "Linear Regression", **m, "Backend": "sklearn"})

    # --- ANN and LSTM rows from their own metric files --------------------
    for label, filename in (("ANN", "ann_metrics.json"),
                           ("LSTM", "lstm_metrics.json")):
        saved = _read_metrics(filename)
        if saved is None:
            rows.append({"Model": label, "MAE": "not trained yet",
                         "RMSE": "not trained yet", "R2": "not trained yet",
                         "Backend": "not trained yet"})
        else:
            rows.append({"Model": label, **saved["overall"],
                         "Backend": saved.get("backend", "")})

    comparison = pd.DataFrame(rows, columns=["Model", "MAE", "RMSE", "R2", "Backend"])
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUTS_DIR / "model_comparison.csv", index=False)

    best = select_best(rows)
    with open(OUTPUTS_DIR / "best_model.json", "w", encoding="utf-8") as f:
        json.dump({"best_model_by_rmse": best}, f, indent=2)

    print(comparison.to_string(index=False))
    print(f"\nBest model by test RMSE: {best}")
    print("Saved to outputs/model_comparison.csv")
    return comparison, best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare all models.")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    run(quick=args.quick)
