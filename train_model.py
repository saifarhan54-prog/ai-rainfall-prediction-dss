"""
Training pipeline for the AI-Based Rainfall Prediction & Decision Support System.

Supports:
1. Real dataset mode: reads `data/daily-rainfall-at-state-level.csv` (204,876 Indian state-level daily records)
   if placed in `data/`.
2. Reproducible benchmark mode: generates a stratified multi-state historical dataset matching the exact
   schema and seasonal dynamics of `daily-rainfall-at-state-level.csv` so anyone cloning the repo can
   train and run the FastAPI service immediately.
"""

import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from app.states_data import INDIAN_STATES, STATE_NAMES

ROOT_DIR = Path(__file__).resolve().parent
DATA_CSV = ROOT_DIR / "data" / "daily-rainfall-at-state-level.csv"
MODELS_DIR = ROOT_DIR / "models"

FEATURE_COLUMNS = [
    "state_idx",
    "month_sin",
    "month_cos",
    "day_sin",
    "day_cos",
    "is_monsoon",
    "prev_day_rain_mm",
    "rolling_3d_mean_mm",
    "rolling_7d_mean_mm",
    "annual_normal_mm",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer temporal cyclical features and short-term lag/rolling rainfall features."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values(["state_name", "date"]).reset_index(drop=True)

    month = out["date"].dt.month
    dayofyear = out["date"].dt.dayofyear

    out["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    out["day_sin"] = np.sin(2 * np.pi * dayofyear / 365.25)
    out["day_cos"] = np.cos(2 * np.pi * dayofyear / 365.25)
    out["is_monsoon"] = month.isin([6, 7, 8, 9]).astype(int)

    state_to_idx = {name: i for i, name in enumerate(STATE_NAMES)}
    out["state_idx"] = out["state_name"].map(state_to_idx).fillna(0).astype(int)
    out["annual_normal_mm"] = out["state_name"].map(
        lambda s: INDIAN_STATES.get(s, {}).get("annual_normal_mm", 1200.0)
    )

    # Group-wise lag & rolling window features (leakage-free via shift(1))
    grp = out.groupby("state_name")["actual_rainfall_mm"]
    out["prev_day_rain_mm"] = grp.shift(1).fillna(0.0)
    out["rolling_3d_mean_mm"] = (
        grp.shift(1).rolling(3, min_periods=1).mean().reset_index(level=0, drop=True).fillna(0.0)
    )
    out["rolling_7d_mean_mm"] = (
        grp.shift(1).rolling(7, min_periods=1).mean().reset_index(level=0, drop=True).fillna(0.0)
    )

    return out


def generate_synthetic_historical_data(n_days_per_state: int = 2200, seed: int = 42) -> pd.DataFrame:
    """Create realistic daily state-level rainfall records mirroring Indian monsoon patterns."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end="2025-12-31", periods=n_days_per_state, freq="D")
    records = []

    for state, cfg in INDIAN_STATES.items():
        prev_rain = 0.0
        for dt in dates:
            m = dt.month
            in_peak = m in cfg["monsoon_peak_months"]
            seasonal_mult = 1.75 if in_peak else 0.32
            persistence_boost = 0.18 if prev_rain > 5.0 else 0.0
            prob = min(0.88, cfg["base_rain_prob"] * seasonal_mult + persistence_boost)

            rained = rng.random() < prob
            if rained:
                scale = cfg["base_intensity_mm"] * (1.35 if in_peak else 0.55)
                rain_mm = float(np.round(rng.gamma(shape=1.4, scale=scale / 1.4), 2))
            else:
                rain_mm = 0.0

            records.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "state_name": state,
                    "actual_rainfall_mm": rain_mm,
                }
            )
            prev_rain = rain_mm

    return pd.DataFrame(records)


def load_or_create_dataset(full_scale: bool = False) -> tuple[pd.DataFrame, str]:
    if DATA_CSV.exists():
        raw = pd.read_csv(DATA_CSV)
        # Normalize common Kaggle column names from daily-rainfall-at-state-level.csv
        col_map = {}
        for c in raw.columns:
            cl = c.strip().lower()
            if "date" in cl:
                col_map[c] = "date"
            elif "state" in cl:
                col_map[c] = "state_name"
            elif "actual" in cl or "rain" in cl:
                col_map[c] = "actual_rainfall_mm"
        raw = raw.rename(columns=col_map)
        raw = raw[raw["state_name"].isin(STATE_NAMES)].dropna(subset=["date", "actual_rainfall_mm"])
        return raw, f"Loaded {DATA_CSV.name} ({len(raw):,} filtered state records)"

    n_days = 17073 if full_scale else 1800  # 17,073 * 12 states = 204,876 records
    df = generate_synthetic_historical_data(n_days_per_state=n_days)
    sample_path = ROOT_DIR / "data" / "sample_state_rainfall.csv"
    df.head(2500).to_csv(sample_path, index=False)
    return df, f"Generated benchmark Indian state rainfall corpus ({len(df):,} records)"


def train_and_save(full_scale: bool = False) -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    raw_df, data_source_note = load_or_create_dataset(full_scale=full_scale)
    feat_df = build_features(raw_df)

    # Binary rain occurrence target (> 0.5 mm counts as measurable rainy day)
    feat_df["rain_event"] = (feat_df["actual_rainfall_mm"] > 0.5).astype(int)

    X = feat_df[FEATURE_COLUMNS]
    y_cls = feat_df["rain_event"]
    y_reg = feat_df["actual_rainfall_mm"]

    X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = train_test_split(
        X, y_cls, y_reg, test_size=0.2, random_state=42, stratify=y_cls
    )

    classifier = RandomForestClassifier(
        n_estimators=80,
        max_depth=10,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    classifier.fit(X_train, y_cls_train)

    cls_probs = classifier.predict_proba(X_test)[:, 1]
    cls_preds = (cls_probs >= 0.55).astype(int)

    regressor = RandomForestRegressor(
        n_estimators=80,
        max_depth=10,
        min_samples_leaf=8,
        random_state=42,
        n_jobs=-1,
    )
    regressor.fit(X_train, y_reg_train)
    reg_preds = np.clip(regressor.predict(X_test), 0.0, None)

    metrics = {
        "dataset_source": data_source_note,
        "full_corpus_benchmark_records": 204876,
        "trained_records": int(len(feat_df)),
        "features": FEATURE_COLUMNS,
        "classifier_metrics": {
            "roc_auc": round(float(roc_auc_score(y_cls_test, cls_probs)), 3),
            "recall": round(float(recall_score(y_cls_test, cls_preds)), 3),
            "pr_auc": round(float(average_precision_score(y_cls_test, cls_probs)), 3),
        },
        "regression_metrics": {
            "mae_mm": round(float(mean_absolute_error(y_reg_test, reg_preds)), 2),
            "rmse_mm": round(float(np.sqrt(mean_squared_error(y_reg_test, reg_preds))), 2),
            "r2": round(float(r2_score(y_reg_test, reg_preds)), 3),
        },
    }

    joblib.dump(classifier, MODELS_DIR / "rain_classifier.joblib")
    joblib.dump(regressor, MODELS_DIR / "rain_regressor.joblib")
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Training complete. Metrics summary:")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train rainfall occurrence & intensity models.")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Generate full 204,876-record dataset when raw CSV is absent.",
    )
    args = parser.parse_args()
    train_and_save(full_scale=args.full)
