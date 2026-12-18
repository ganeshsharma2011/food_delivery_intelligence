"""Load the trusted Part B artifacts shared by serving and evaluation."""

import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_VERSION = "1.0.0"
# Raw inputs read by build_features. Restaurant attributes come from its lookup.
RAW_INPUTS = [
    "restaurant_id", "order_ts", "city", "items", "order_value_inr",
    "distance_km", "rider_load", "weather", "payment_mode", "promo_used",
]


def load_models():
    eta = joblib.load(ROOT / "models/eta_pipeline.joblib")
    cancel = joblib.load(ROOT / "models/cancel_pipeline.joblib")
    settings = json.loads((ROOT / "models/cancel_threshold.json").read_text())
    if not 0 <= settings["threshold"] <= 1:
        raise ValueError("The saved cancellation threshold must be between 0 and 1.")
    return eta, cancel, settings


def load_split():
    return pd.read_csv(ROOT / "data/train.csv"), pd.read_csv(ROOT / "data/test.csv")


def eta_validation_rmse():
    log = pd.read_csv(ROOT / "experiments/experiment_log.csv")
    return float(log.loc[log["run_id"] == "FINAL", "val_rmse"].item())


def cancel_probabilities(pipeline, orders):
    positive_index = list(pipeline.classes_).index(1)
    return pipeline.predict_proba(orders)[:, positive_index]

