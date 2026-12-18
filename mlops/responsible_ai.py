"""Calculate city metrics and oversight volumes and classify source data."""

import json

import numpy as np
import pandas as pd

from mlops.artifacts import ROOT

CSV_FILES = ["orders", "restaurants", "customers", "anomaly_truth", "interactions", "tickets"]
JSON_FILES = ["help_center", "golden_set"]

DIRECT = {
    "customer_id": "Links a customer to their profile and orders",
    "user_id": "Links a user across interactions",
    "order_id": "Identifies an individual order and links related records",
    "ticket_id": "Identifies one support ticket and can link to a case record",
}
PUBLIC = {
    "doc_id": "Identifies a public policy",
    "expected_doc_id": "References a public policy",
    "cuisine": "Describes a restaurant category",
    "category": "Labels a general topic",
}
QUASI = {
    "restaurant_id": "Links restaurant, transaction and interaction tables",
    "order_ts": "Exact time can link a transaction with other records",
    "city": "Location narrows the set of potential matches",
    "question": "Free text may reveal an identity or order details",
    "text": "Free text may contain names, contacts or order details",
    "weather": "Local conditions can help match a transaction by place and time",
    "payment_mode": "Payment method can help link a matching transaction",
    "cancelled": "Order outcome can identify a case when combined with other details",
    "refund_issued": "Order outcome can identify a case when combined with other details",
}


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def fairness(test, probabilities, threshold):
    rows = []
    orders = test.assign(flag=probabilities >= threshold)
    for city, group in orders.groupby("city", dropna=False):
        positives = group.cancelled.eq(1)
        flags = group.flag
        tp = int((flags & positives).sum())
        fp = int((flags & ~positives).sum())
        actual_positives = int(positives.sum())
        selected = int(flags.sum())
        rows.append([city, len(group), actual_positives, selected, tp, fp, selected / len(group),
                     safe_ratio(tp, actual_positives), safe_ratio(fp, len(group) - actual_positives),
                     safe_ratio(tp, selected)])
    selection = [row[6] for row in rows]
    tpr = [row[7] for row in rows if row[7] is not None]
    return rows, {
        "Demographic parity difference": max(selection) - min(selection),
        "Equal-opportunity difference": max(tpr) - min(tpr) if len(tpr) >= 2 else None,
        "Selection ratio": safe_ratio(min(selection), max(selection)),
    }


def stage2_high_boundary(saved_threshold):
    report = (ROOT / "reports/partB_cancel_risk.md").read_text(encoding="utf-8")
    lines = iter(report.splitlines())
    for line in lines:
        if line.startswith("| Threshold | TN | FP | FN | TP | Cost per 1,000"):
            break
    next(lines, None)  # Skip the Markdown table separator.
    candidates = []
    for line in lines:
        if not line.startswith("|"):
            break
        threshold, _, fp, fn, _, cost, *_ = [cell.strip() for cell in line.strip("|").split("|")]
        if float(threshold) > saved_threshold:
            candidates.append((float(cost), float(threshold), int(fp), int(fn)))
    if not candidates:
        raise ValueError("No higher threshold in the published Part B Stage 2 cost sweep.")
    return min(candidates)


def oversight(test, probabilities, settings):
    low = settings["threshold"]
    sweep_cost, high, sweep_fp, sweep_fn = stage2_high_boundary(low)
    positives = test.cancelled.to_numpy() == 1
    scale = 1000 / len(test)
    fn_cost = settings["false_negative_cost_inr"]
    fp_cost = settings["false_positive_cost_inr"]
    rows = []
    for band, interval, action, mask, error_mask, cost in [
        ("Low", f"[0, {low:g})", "No action", probabilities < low, positives, fn_cost),
        ("Medium", f"[{low:g}, {high:g})", "Proactive confirmation message",
         (probabilities >= low) & (probabilities < high), ~positives, fp_cost),
        ("High", f"[{high:g}, 1]", "Human support call", probabilities >= high, ~positives, fp_cost),
    ]:
        count = int(mask.sum())
        errors = int(np.count_nonzero(mask & error_mask))
        error_type = "FN" if band == "Low" else "FP"
        rows.append([band, interval, action, count, count * scale, f"{errors} {error_type}, INR {errors * cost * scale:,.2f}/1,000"])
    return rows, (sweep_cost, high, sweep_fp, sweep_fn)


def json_keys(value, prefix=""):
    keys = set()
    if isinstance(value, dict):
        for key, nested in value.items():
            path = f"{prefix}.{key}" if prefix else key
            keys.add(path)
            keys.update(json_keys(nested, path))
    if isinstance(value, list):
        for row in value:
            keys.update(json_keys(row, prefix))
    return keys


def classify(dataset, path):
    key = path.rsplit(".", 1)[-1]
    if key in DIRECT:
        return "Direct identifier", DIRECT[key]
    if key == "text" and dataset == "help_center.json":
        return "Non-identifying", "Published policy text"
    if key in PUBLIC:
        return "Non-identifying", PUBLIC[key]
    if key in QUASI:
        return "Quasi-identifier", QUASI[key]
    if key in {"items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used",
               "delivery_time_min", "monthly_orders", "avg_order_value_inr", "promo_share",
               "late_night_share", "rating", "avg_prep_min", "price_tier"}:
        return "Quasi-identifier", "Measurement or behaviour can help match linked records in combination"
    raise ValueError(f"Privacy classification needed for {dataset}.{path}")


def privacy():
    rows = []
    for name in CSV_FILES:
        dataset = f"{name}.csv"
        for column in pd.read_csv(ROOT / "data" / dataset, nrows=0).columns:
            rows.append([dataset, column, *classify(dataset, column), "Omit"])
    for name in JSON_FILES:
        dataset = f"{name}.json"
        content = json.loads((ROOT / "data" / dataset).read_text(encoding="utf-8"))
        for key in sorted(json_keys(content)):
            rows.append([dataset, key, *classify(dataset, key), "Omit"])
    return rows

