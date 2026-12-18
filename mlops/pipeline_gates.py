"""Check training data, held-out performance and prediction outputs."""

import argparse
import json

import numpy as np
from sklearn.metrics import average_precision_score, root_mean_squared_error

from mlops.artifacts import cancel_probabilities, load_models, load_split
from src.features import FEATURE_COLUMNS


def outcome(name, measurements, reasons):
    return {"gate": name, "passed": not reasons, "measurements": measurements, "reasons": reasons}


def data_quality_gate(train, eta, cancel, minimum_share=0.05):
    reasons = []
    measurements = {}
    for name, pipeline in [("eta", eta), ("cancel", cancel)]:
        features = pipeline.steps[0][1].transform(train)
        prepared = pipeline.steps[1][1].transform(features)
        constant = features.columns[features.nunique(dropna=True) <= 1].tolist()
        missing = int(np.isnan(prepared).sum())
        expected_encoded = pipeline.steps[-1][1].n_features_in_
        measurements[name] = {
            "feature_count": features.shape[1], "expected_features": len(FEATURE_COLUMNS),
            "encoded_count": prepared.shape[1], "expected_encoded": expected_encoded,
            "missing_after_imputation": missing, "constant_features": constant,
        }
        if missing:
            reasons.append(f"{name}: {missing} missing values after preprocessing.")
        if features.columns.tolist() != FEATURE_COLUMNS or prepared.shape[1] != expected_encoded:
            reasons.append(f"{name}: feature layout differs from training.")
        if constant:
            reasons.append(f"{name}: constant features: {', '.join(constant)}.")
    target = train["cancelled"]
    binary = set(target.unique()) == {0, 1} and not target.isna().any()
    share = float(target.value_counts(normalize=True).min()) if binary else 0.0
    measurements.update(binary_target=binary, minority_share=share, minimum_share=minimum_share)
    if not binary:
        reasons.append("Cancellation target must contain both 0 and 1 without missing values.")
    if share < minimum_share:
        reasons.append(f"Minority share {share:.2%} is below {minimum_share:.2%}.")
    return outcome("Data quality", measurements, reasons)


def performance_gate(train, test, eta, probabilities):
    reasons = []
    baseline = root_mean_squared_error(test.delivery_time_min, np.full(len(test), train.delivery_time_min.mean()))
    rmse = root_mean_squared_error(test.delivery_time_min, eta) if np.isfinite(eta).all() else None
    improvement = (baseline - rmse) / baseline if rmse is not None and baseline else None
    rate = float(test.cancelled.mean())
    invalid_probabilities = int((~np.isfinite(probabilities)).sum())
    pr_auc = None if invalid_probabilities else float(average_precision_score(test.cancelled, probabilities))
    if improvement is None or improvement < 0.30:
        reasons.append("ETA RMSE improvement must be at least 30%.")
    if pr_auc is None or pr_auc < 2 * rate:
        reasons.append("Average precision must reach twice the positive rate and probabilities must be finite.")
    return outcome("Model performance", {
        "training_mean_baseline_rmse": baseline, "eta_rmse": rmse, "rmse_improvement": improvement,
        "positive_rate": rate, "minimum_pr_auc": 2 * rate, "pr_auc": pr_auc,
        "non_finite_probabilities": invalid_probabilities,
    }, reasons)


def output_gate(eta, probabilities, flags):
    failures = {
        "invalid_eta": int((~np.isfinite(eta) | (eta <= 0)).sum()),
        "invalid_probabilities": int((~np.isfinite(probabilities) | (probabilities < 0) | (probabilities > 1)).sum()),
        "invalid_flags": int((~np.isin(flags, [0, 1])).sum()),
    }
    return outcome("Output validation", failures, [f"{key}: {value}" for key, value in failures.items() if value])


def evaluate(train, test, eta, cancel, threshold, minimum_share=0.05, deliberate_failure=False):
    quality_data = train.assign(items=1) if deliberate_failure else train
    minutes = eta.predict(test)
    probabilities = cancel_probabilities(cancel, test)
    return [
        data_quality_gate(quality_data, eta, cancel, minimum_share),
        performance_gate(train, test, minutes, probabilities),
        output_gate(minutes, probabilities, (probabilities >= threshold).astype(int)),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimum-share", type=float, default=0.05,
                        help="Minimum training minority share. Adjust for naturally rare events.")
    parser.add_argument("--deliberate-failure", action="store_true", help="Make items constant in memory.")
    args = parser.parse_args()
    if not 0 <= args.minimum_share <= 0.5:
        parser.error("--minimum-share must be between 0 and 0.5")
    train, test = load_split()
    eta, cancel, settings = load_models()
    results = evaluate(train, test, eta, cancel, settings["threshold"], args.minimum_share, args.deliberate_failure)
    print(json.dumps(results, indent=2, allow_nan=False))
    return 0 if all(gate["passed"] for gate in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

