"""ANN model for the Pakistan AQI Predictor (Maryam Sohail Ahmed's part).

Primary implementation: Keras (TensorFlow) Sequential model, 128 + 64
hidden neurons, Dropout 0.2, Adam optimiser, MSE loss, EarlyStopping.
Target: next-day daily mean US AQI (see src/data_pipeline.py).

FALLBACK, stated honestly: if TensorFlow is not installed on the
machine (many lab PCs do not have it), this script uses
sklearn MLPRegressor with hidden layers (128, 64) on the same scaled
features. The run prints which path it used, and metrics.json records
``"backend"`` as "keras" or "sklearn-mlp-fallback". A fallback run is
NOT a Keras run, and its metrics must not be reported as Keras results.

Usage:
    python -m src.ann_model
    python -m src.ann_model --epochs 50 --quick   # quick test run

Outputs (in models/ and outputs/):
    models/ann_model.keras   (Keras path only) / ann_model.pkl (fallback)
    outputs/ann_metrics.json
    outputs/ann_actual_vs_predicted.png
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"
OUTPUTS_DIR = REPO_ROOT / "outputs"

# Architecture from the project plan (12-page plan, 6 Dec 2026).
HIDDEN_LAYERS = (128, 64)
DROPOUT = 0.2
EPOCHS = 50
BATCH_SIZE = 32
PATIENCE = 8


def evaluate(y_true, y_pred):
    """MAE, RMSE, R2 for one set of predictions."""
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def load_data(processed_dir=PROCESSED_DIR):
    """Load train/test daily data and the fitted scaler."""
    train = pd.read_csv(processed_dir / "train.csv", parse_dates=["date"])
    test = pd.read_csv(processed_dir / "test.csv", parse_dates=["date"])
    # Safety net: the first days of each city have no lag features, so an
    # older train.csv can contain NaNs. Drop those rows here too, so the
    # model never crashes on NaN inputs even if the pipeline was not rerun.
    train = train.dropna().reset_index(drop=True)
    test = test.dropna().reset_index(drop=True)
    with open(processed_dir / "scaler.pkl", "rb") as f:
        saved = pickle.load(f)
    features = saved["features"]
    city_cols = saved["city_cols"]

    def encode(df):
        df = pd.get_dummies(df, columns=["city"], prefix="city")
        for col in city_cols:
            if col not in df.columns:
                df[col] = 0
        return df

    # Keep the city name for per-city reporting: get_dummies() removes the
    # 'city' column, which used to make the per-city groupby in train()
    # crash with KeyError: 'city'. Restoring it here fixes that for every
    # caller of load_data().
    train_city = train["city"].copy()
    test_city = test["city"].copy()
    train = encode(train)
    test = encode(test)
    train["city"] = train_city.values
    test["city"] = test_city.values
    X_train = train[features].to_numpy(dtype=float)
    X_test = test[features].to_numpy(dtype=float)
    X_train = saved["scaler"].transform(X_train)
    X_test = saved["scaler"].transform(X_test)
    # City one-hot columns are appended unscaled.
    X_train = np.hstack([X_train, train[city_cols].to_numpy(dtype=float)])
    X_test = np.hstack([X_test, test[city_cols].to_numpy(dtype=float)])
    y_train = train["target_next_day_aqi"].to_numpy(dtype=float)
    y_test = test["target_next_day_aqi"].to_numpy(dtype=float)
    return X_train, y_train, X_test, y_test, test, features, city_cols


def build_keras_model(input_dim):
    """Keras ANN: 128 + 64 neurons, Dropout 0.2, Adam, MSE loss."""
    from tensorflow import keras

    model = keras.Sequential(
        [
            keras.layers.Input(shape=(input_dim,)),
            keras.layers.Dense(HIDDEN_LAYERS[0], activation="relu"),
            keras.layers.Dropout(DROPOUT),
            keras.layers.Dense(HIDDEN_LAYERS[1], activation="relu"),
            keras.layers.Dropout(DROPOUT),
            keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def train(epochs=EPOCHS, quick=False, processed_dir=PROCESSED_DIR):
    """Train the ANN and evaluate it. Returns (metrics dict, backend)."""
    X_train, y_train, X_test, y_test, test_df, features, city_cols = load_data(
        processed_dir
    )
    n_features = X_train.shape[1]
    backend = None

    if quick:
        epochs = 3

    try:
        from tensorflow import keras  # noqa: F401

        backend = "keras"
        print("Backend: Keras (TensorFlow) - primary implementation.")
        model = build_keras_model(n_features)
        early = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PATIENCE, restore_best_weights=True
        )
        model.fit(
            X_train,
            y_train,
            validation_split=0.2,
            epochs=epochs,
            batch_size=BATCH_SIZE,
            callbacks=[early],
            verbose=1,
        )
        y_pred = model.predict(X_test, verbose=0).flatten()
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model.save(MODELS_DIR / "ann_model.keras")
    except ImportError:
        backend = "sklearn-mlp-fallback"
        print(
            "NOTE: TensorFlow is not installed on this machine, so the "
            "sklearn MLPRegressor fallback is used with hidden layers "
            "(128, 64). This is NOT a Keras run; report it as such."
        )
        from sklearn.neural_network import MLPRegressor

        model = MLPRegressor(
            hidden_layer_sizes=HIDDEN_LAYERS,
            activation="relu",
            solver="adam",
            alpha=0.0001,
            max_iter=300 if not quick else 50,
            early_stopping=True,
            random_state=42,
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        with open(MODELS_DIR / "ann_model.pkl", "wb") as f:
            pickle.dump({"model": model, "backend": backend}, f)

    metrics = {"backend": backend, "overall": evaluate(y_test, y_pred)}
    # Per-city metrics (same test predictions, grouped by city).
    test_df = test_df.copy()
    test_df["y_pred"] = y_pred
    per_city = {}
    for city, sub in test_df.groupby("city"):
        per_city[city] = evaluate(sub["target_next_day_aqi"], sub["y_pred"])
    metrics["per_city"] = per_city
    metrics["n_test"] = int(len(y_test))
    metrics["features"] = features
    metrics["city_columns"] = city_cols

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUTS_DIR / "ann_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Actual vs predicted plot.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, y_pred, s=12, alpha=0.6)
    lo, hi = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    plt.plot([lo, hi], [lo, hi], "r--", label="Perfect prediction")
    plt.xlabel("Actual next-day US AQI")
    plt.ylabel("Predicted next-day US AQI")
    plt.title(f"ANN actual vs predicted ({backend})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "ann_actual_vs_predicted.png", dpi=150)
    plt.close()

    print(f"\nBackend used: {backend}")
    print(f"Overall test metrics: {metrics['overall']}")
    for city, m in per_city.items():
        print(f"  {city}: {m}")
    return metrics, backend


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the ANN model.")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--quick", action="store_true",
                        help="3 epochs / 50 iterations only, to test the script.")
    args = parser.parse_args()
    train(epochs=args.epochs, quick=args.quick)
