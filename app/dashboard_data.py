"""Select public evaluation summaries from the capstone's local reports."""

import csv
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def read_text(path):
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def section(text, heading):
    match = re.search(rf"^(#+) {re.escape(heading)}\s*$", text, re.MULTILINE)
    if not match:
        return ""
    following = text[match.end():]
    return re.split(rf"^#{{1,{len(match[1])}}} ", following, maxsplit=1, flags=re.MULTILINE)[0]


def tables(text):
    """Read the simple pipe tables emitted by the Part C and E report writers."""
    for match in re.finditer(r"(?:^\|[^\r\n]+\|[\r]?\n?)+", text, re.MULTILINE):
        rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in match[0].splitlines()]
        if len(rows) >= 3:
            yield {"columns": rows[0], "rows": rows[2:]}


def table(text, heading, index=0):
    matches = list(tables(section(text, heading)))
    return matches[index] if index < len(matches) else None


def number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def measure(text, pattern):
    found = re.search(pattern, text)
    return number(found[1]) if found else None


def dashboard_data():
    eta_report = read_text(REPORTS / "partB_eta_model.md")
    cancellation = read_text(REPORTS / "partB_cancel_risk.md")
    customer = read_text(REPORTS / "partC_customer_intelligence.md")
    operations = read_text(REPORTS / "partE_serving_and_responsible_ai.md")
    log = read_text(ROOT / "experiments" / "experiment_log.csv")
    final = next((row for row in csv.DictReader(log.splitlines()) if row.get("run_id") == "FINAL"), {})
    threshold = read_text(ROOT / "models" / "cancel_threshold.json")
    try:
        cutoff = number(json.loads(threshold)["threshold"])
    except (ValueError, KeyError, TypeError):
        cutoff = None
    cancel_test = section(cancellation, "7. Final test evaluation")
    anomaly = table(customer, "2.2 Three-Method Comparison")
    sensitivity = table(customer, "2.3 Isolation Forest Sensitivity Analysis")
    segments = table(customer, "1.4 Customer Segment Profiles")
    if segments:
        # Use the published business name once and keep the original-scale profile.
        indices = (6, 1, 2, 3, 4, 5, 7)
        segments = {key: [[row[i] for i in indices] for row in value] if key == "rows"
                    else [value[i] for i in indices] for key, value in segments.items()}
    recommendations = list(tables(section(customer, "3.4 Top Five Recommendations")))
    gates = table(operations, "4. Release Gates")
    if gates:
        gates = {"columns": gates["columns"][:2], "rows": [row[:2] for row in gates["rows"]]}
    return {
        "eta": {
            "rmse": number(final.get("test_rmse")), "mae": number(final.get("test_mae")),
            "r2": number(final.get("test_r2")),
            "improvement": measure(eta_report, r"reduced RMSE by ([\d.]+)%"),
        },
        "cancellation": {
            "ap": measure(operations, r'"pr_auc": ([\d.]+)'),
            "roc_auc": measure(cancel_test, r"ROC-AUC=([\d.]+)"),
            "threshold": cutoff,
        },
        "customer": {
            "segments": segments, "pca": table(customer, "1.6 PCA Results"),
            "anomalies": anomaly, "sensitivity": sensitivity,
            "rmse": table(customer, "3.3 RMSE Comparison"), "recommendations": recommendations,
        },
        "operations": {
            "gates": gates, "simulation": table(operations, "5. Structured Logging and Monitoring"),
            "drift": [table(operations, "6. Data Drift", i) for i in range(3)],
            "fairness": [table(operations, "7. Fairness", i) for i in range(2)],
            "oversight": table(operations, "9. Human Oversight"),
            "packaging": section(operations, "3. Packaging and Docker").strip(),
            "limitations": section(operations, "11. Limitations and Conclusion").strip(),
        },
    }
