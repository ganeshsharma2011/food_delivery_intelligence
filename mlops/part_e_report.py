"""Render the Part E results and model cards as Markdown."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score

from mlops.artifacts import MODEL_VERSION, RAW_INPUTS, ROOT, eta_validation_rmse
from mlops.drift import WEATHER, weather_counts
from src.eta_model import test_segment_results

FAIRNESS_COLUMNS = ["City", "Orders", "Actual cancellations", "Flagged", "TP", "FP", "Selection rate", "TPR", "FPR", "Precision"]
DRIFT_COLUMNS = ["Feature", "Model feature status", "Bins", "KS statistic", "KS p-value", "PSI", "Drift status"]


def cell(value):
    if value is None:
        return "N/A"
    if isinstance(value, (float, np.floating)):
        return f"{value:.6g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(map(cell, row)) + " |" for row in lines)


def write(path, content):
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.strip() + "\n", encoding="utf-8")


def code_block(output, language="text"):
    return f"```{language}\n{output.strip()}\n```"


def fairness_notes(city_rows, fairness_metrics):
    high = max(city_rows, key=lambda row: row[6])
    low = min(city_rows, key=lambda row: row[6])
    positive_counts = [row[2] for row in city_rows]
    ratio = fairness_metrics["Selection ratio"]
    if ratio is None:
        flag = "Selection ratio is undefined."
    elif ratio < 0.80:
        flag = "Selection ratio is below the 0.80 investigation threshold."
    else:
        flag = "Selection ratio meets the 0.80 screening threshold."
    return (
        f"{high[0]} had the highest selection rate ({high[6]:.1%}) and {low[0]} had the lowest ({low[6]:.1%}). "
        f"Cities had {min(positive_counts)} to {max(positive_counts)} actual cancellations, so a few orders can materially change recall. "
        f"{flag} City estimates from one test split carry statistical uncertainty, and the ratio alone cannot establish discrimination or fairness. "
        "Collect more labelled orders in smaller city cohorts and re-evaluate group metrics with confidence intervals before changing the policy. "
        "That delays any threshold change while improving the reliability of the investigation."
    )


def eta_card(train, test, minutes, gates):
    residuals = test_segment_results(test, minutes)
    summary = [
        ["Test RMSE (minutes)", gates[1]["measurements"]["eta_rmse"]],
        ["Test MAE (minutes)", mean_absolute_error(test.delivery_time_min, minutes)],
        ["Test R²", r2_score(test.delivery_time_min, minutes)],
        ["Validation RMSE (minutes)", eta_validation_rmse()],
    ]
    display = ["Segment", "Orders", "RMSE (minutes)", "Residual SD (minutes)"]
    keys = ["group", "count", "rmse", "residual_std"]
    city = table(display, [[row[key] for key in keys] for row in residuals["city"]])
    distance = table(display, [[row[key] for key in keys] for row in residuals["distance"]])
    write("docs/model_card_eta.md", f"""
# Zomato Order Intelligence Platform · ETA model card

ElasticNet {MODEL_VERSION} estimates delivery time at order placement. Use it to communicate an estimated wait. Guaranteed arrival times, courier performance scoring and punitive decisions are out of scope.

The model was fitted on {len(train):,} synthetic orders from `data/train.csv` and evaluated on {len(test):,} held-out orders from `data/test.csv`. Part B used an 80/20 development and validation split inside training, plus five-fold development cross-validation. ElasticNet with alpha 0.01 and l1 ratio 0.9 won on validation RMSE before refitting on all training rows.

Raw inputs are {", ".join(f"`{name}`" for name in RAW_INPUTS)}. The shared pipeline joins restaurant history, looks up training-only frequency, derives cyclical and peak-hour features, calculates a rainy-distance interaction and groups distance. It imputes, scales and one-hot encodes inputs. Actual preparation and delivery times are excluded.

{table(["Metric", "Value"], summary)}

## By city

{city}

## By distance

{distance}

The synthetic split cannot establish live accuracy. Extreme weather, unseen restaurants and new cities may increase errors. Customer-facing estimates should communicate uncertainty and operators should avoid using ETA error to assign blame. Monitor error and calibration of ETA ranges when labels arrive, segmented by city and distance, plus input drift and tail latency. The validation RMSE is a historical error scale in minutes.
""")


def cancellation_card(train, test, probabilities, settings, cities, metrics, gates):
    threshold = settings["threshold"]
    flags = probabilities >= threshold
    outcomes = test.cancelled
    scores = [
        ["Accuracy", accuracy_score(outcomes, flags)],
        ["F1", f1_score(outcomes, flags)],
        ["ROC-AUC", roc_auc_score(outcomes, probabilities)],
        ["Average precision (PR-AUC)", gates[1]["measurements"]["pr_auc"]],
        ["Precision", float(outcomes[flags].mean()) if flags.any() else None],
        ["Recall", float(flags[outcomes.eq(1)].mean()) if outcomes.eq(1).any() else None],
        ["Classification cost per 1,000 (INR)",
         (int((~flags & outcomes.eq(1)).sum()) * settings["false_negative_cost_inr"] +
          int((flags & outcomes.eq(0)).sum()) * settings["false_positive_cost_inr"]) * 1000 / len(test)],
    ]
    write("docs/model_card_cancel_risk.md", f"""
# Zomato Order Intelligence Platform · Cancellation risk model card

Logistic Regression {MODEL_VERSION} prioritizes order confirmation and follow-up. Automatic cancellation, denial of service and customer scoring outside the active order are out of scope.

Training used {len(train):,} synthetic orders with {int(train.cancelled.sum()):,} actual cancellations ({train.cancelled.mean():.2%}). Evaluation used {len(test):,} held-out orders. Inputs are {", ".join(f"`{name}`" for name in RAW_INPUTS)}. The fitted pipeline uses the shared feature builder and preprocessing. Actual preparation time, cancellation, delivery time and refunds are excluded to avoid leakage.

The saved cutoff is {threshold:g}. The loss model assigns INR {settings["false_negative_cost_inr"]} to each missed cancellation and INR {settings["false_positive_cost_inr"]} to each unnecessary flag. The Stage 2 logistic regression achieved 0.3374 average precision and INR 5,229.93 per 1,000 orders on the held-out comparison. The neural challenger achieved 0.2953 and INR 13,143.81 with higher recall (0.9936 versus 0.6051). Logistic regression was retained for lower measured cost, higher average precision and simpler coefficient interpretation. See [Part B neural challenger](../reports/partB_neural_challenger.md).

{table(["Test metric", "Value"], scores)}

## Results by city

{table(FAIRNESS_COLUMNS, cities)}

{table(["Fairness measure", "Value"], metrics.items())}

{fairness_notes(cities, metrics)}

The synthetic split and small city cohorts limit deployment conclusions. A risk flag can lead to unnecessary contact, and low scores can miss genuine cancellations. Monitor precision, recall, live cancellation rates, group differences and interaction burden. Staff should confirm the customer's intent before acting on high-risk orders.
""")


def drift_section(train, test, shifted, normal, shifted_rows, shift):
    counts = [weather_counts(dataset) for dataset in (train, test, shifted)]
    totals = [len(dataset) for dataset in (train, test, shifted)]
    weather_rows = [
        [category, *[f"{group[index]} ({group[index] / total:.2%})" for group, total in zip(counts, totals)]]
        for index, category in enumerate(WEATHER)
    ]
    return f"""
Reference is `data/train.csv`. Normal comparison uses the original held-out test data. The shifted copy adds 4 km to distance and changes {shift['relabelled']} rows using seed 42, increasing heavy rain from {shift['original_heavy_rain']} to {shift['final_heavy_rain']} of {shift['test_rows']} rows ({shift['final_heavy_rain'] / shift['test_rows']:.2%}).

**Normal comparison**

{table(DRIFT_COLUMNS, normal)}

**Shifted comparison**

{table(DRIFT_COLUMNS, shifted_rows)}

**Weather counts and shares**

{table(["Category", "Train", "Test", "Shifted test"], weather_rows)}

PSI uses unique training deciles, outer bins that include out-of-range observations and 0.0001 smoothing for zero shares. A single bin has PSI zero, as for `promo_used`. KS uses nonmissing numeric inputs and is unavailable for categorical weather.

Investigate significant drift (PSI above 0.20) or persistent moderate drift across consecutive monitoring windows. Retrain only after investigating the cause and confirming performance or operational deterioration, then revalidate the replacement through performance, fairness and release checks before deployment.
"""


def evidence_lines(checks):
    return "\n\n".join(f"`{command}` exited with status {status}.\n\n{code_block(output)}"
                       for command, status, output in checks)

