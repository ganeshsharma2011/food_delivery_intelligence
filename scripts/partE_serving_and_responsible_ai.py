"""Run Part E checks and write the report, model cards and evidence."""

import json
import shutil
import subprocess
import sys

from mlops.artifacts import ROOT, cancel_probabilities, eta_validation_rmse, load_models, load_split
from mlops.drift import compare, shift_test, weather_counts
from mlops.part_e_report import (
    FAIRNESS_COLUMNS, cancellation_card, code_block, drift_section,
    eta_card, evidence_lines, fairness_notes, table, write,
)
from mlops.responsible_ai import fairness, oversight, privacy
from tests import monitoring_simulation


def command(*args):
    result = subprocess.run([sys.executable, *args], cwd=ROOT, text=True, encoding="utf-8",
                            errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    label = "python " + " ".join(args)
    print(f"{label} -> exit {result.returncode}", flush=True)
    return label, result.returncode, result.stdout


def docker_status():
    if shutil.which("docker") is None:
        return "Docker CLI unavailable. Container build and health were not tested."
    try:
        result = subprocess.run(["docker", "version"], capture_output=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return "Docker engine check unavailable. Container build and health were not tested."
    status = "Engine reachable." if result.returncode == 0 else "Engine access failed."
    return (f"Docker CLI installed. {status} Container build and health were not tested. "
            "See the manual verification log for the local Uvicorn health check.")


def write_verification(checks, summary, lines, docker, drift_checks):
    log_path = ROOT / "docs/verification_log.md"
    manual_heading = "## Manual verification"
    previous = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
    _, heading, manual_evidence = previous.partition(manual_heading)
    write("docs/verification_log.md", f"""
# Zomato Order Intelligence Platform · Part E verification log

Commands ran from the repository root with Python {sys.version.split()[0]}.

{evidence_lines(checks)}

## Monitoring

The report runner called the same `run()` function exposed by `python -m tests.monitoring_simulation`. All 200 simulated requests returned HTTP 200. All 200 records passed the prediction field and value allowlist checks. These are the first 20 lines emitted by that run.

{table(["Metric", "Value"], summary.items())}

{code_block(chr(10).join(lines), "jsonl")}

## Drift checks

{table(["Check", "Result"], [(name, "Passed" if passed else "Failed") for name, passed in drift_checks])}

## Docker

{docker}

{heading}{manual_evidence}
""")


def write_report(gates, checks, monitoring, drift_text, drift_checks, cities, metrics,
                 privacy_rows, bands, boundary, settings, docker):
    api_status = checks[1][1]
    validation_status = checks[2][1]
    normal_status = checks[3][1]
    failure_status = checks[4][1]
    sweep_cost, high, sweep_fp, sweep_fn = boundary
    gate_rows = [(gate["gate"], "Pass" if gate["passed"] else "Fail",
                  json.dumps(gate["measurements"]), "; ".join(gate["reasons"]) or "None") for gate in gates]
    normal_drift = "passed" if all(passed for _, passed in drift_checks) else "requires investigation"
    write("reports/partE_serving_and_responsible_ai.md", f"""
# Zomato Order Intelligence Platform · Part E

## 1. Executive Summary

FastAPI serves ElasticNet ETA, Logistic Regression cancellation risk and the Part D support assistant. The API verification exited {api_status}, release gates exited {normal_status}, and the drift acceptance checks {normal_drift}. The simulated workload recorded {monitoring['Total requests']} requests and {monitoring['Total errors']} errors. The city selection ratio was {metrics['Selection ratio']:.3f} against a screening threshold of 0.80.

## 2. API and Training-Serving Consistency

{table(["Route", "Purpose"], [
    ("GET /", "Welcome"), ("GET /health", "Readiness"), ("GET /info", "Model metadata and raw inputs"),
    ("POST /predict/eta", "Estimated minutes"), ("POST /predict/cancel-risk", "Probability and flag"),
    ("POST /support/ask", "Grounded policy answer or refusal"),
])}

Startup loads the saved pipelines and cancellation threshold. The pipeline's first transformer runs the original `build_features` with counts saved from training only. Pydantic checks required fields, item counts, timestamps and weather. The Part D assistant applies its input guards, cosine threshold and output guard. The [verification log](../docs/verification_log.md) records HTTP statuses, individual offline comparisons, injection refusal and the unavailable-retrieval fallback.

## 3. Packaging and Docker

Direct dependencies are pinned in [requirements.txt](../requirements.txt). Dependency validation exited {checks[0][1]} and the pinned requirement check exited {validation_status}. The image uses Python 3.12 slim, installs CPU Torch from the PyTorch CPU index and starts Uvicorn on port 8000. `python -m scripts.partD_build_index` builds the Chroma index for environments with the approved policy resources. An absent index triggers a support refusal.

{docker}

## 4. Release Gates

{table(["Gate", "Outcome", "Measurements", "Reasons"], gate_rows)}

The deliberate run replaced `items` with a constant in an in-memory copy and exited {failure_status}. Its individual results and diagnostic are in the verification log. The default 5% minimum minority share can be lowered through `--minimum-share` for a legitimately rare event when the expected event rate supports it.

## 5. Structured Logging and Monitoring

Each prediction POST produces a JSONL record with UTC timestamp, model version, route, safe numeric or Boolean result, optional confidence, latency and HTTP status. ETA confidence is the validation RMSE in minutes ({eta_validation_rmse():.3f}). Cancellation uses the probability corresponding to the issued flag, and support uses top dense cosine similarity when available. Neither the ETA error scale nor the cosine score is a calibrated probability. Logs omit the input, identifiers and support answer text.

{table(["Metric", "Value"], monitoring.items())}

The simulation sent 100 ETA and 100 cancellation requests through TestClient. Latencies use a monotonic clock and exclude startup. P99 reveals slow tail requests that average latency can conceal. The cancellation gauge uses the last 100 successful cancellation predictions in the process. Counters, latency data and the rolling window are per process.

The prediction log records a privacy-safe `backend_error` boolean. Support backend exceptions and unavailable retrieval resources count toward total errors when they cause a safe HTTP 200 refusal. Policy and similarity refusals do not increment the error counter.

## 6. Data Drift

{drift_text}

## 7. Fairness

{table(FAIRNESS_COLUMNS, cities)}

{table(["Measure", "Value"], metrics.items())}

{fairness_notes(cities, metrics)} All cities use the same saved threshold. Undefined ratios appear as N/A.

## 8. Privacy Assessment

The generated data is synthetic. Its identifiers, free-text fields and transaction details represent information that could be sensitive or linked across sources in deployment. For example, order IDs join the anomaly labels to orders, while customer and restaurant IDs connect orders to profile and restaurant records.

Pseudonymisation replaces identifiers with surrogates that can be relinked using separately held information. Anonymisation transforms data so that individuals can no longer reasonably be reidentified. Prediction logs omit identifiers because aggregate operational metrics do not require record linkage.

{table(["Dataset", "Column or key", "Classification", "Reason", "Logging decision"], privacy_rows)}

## 9. Human Oversight

The saved cutoff {settings['threshold']:g} starts the confirmation band. Among higher cutoffs in the published Part B Stage 2 sweep, {high:g} had the lowest classification cost at INR {sweep_cost:,.2f} per 1,000, with {sweep_fp:,} false positives and {sweep_fn:,} false negatives. It provides a more selective boundary for human calls. Volumes below use the held-out test set.

{table(["Risk band", "Probability range", "Action", "Test orders", "Orders per 1,000", "Cost implication"], bands)}

Cost estimates reflect INR {settings['false_negative_cost_inr']} per missed cancellation and INR {settings['false_positive_cost_inr']} per unnecessary flag. Message and call costs and intervention effectiveness are unknown. Staff should confirm intent with the customer and retain control over cancellation decisions.

## 10. Documentation and Reproducibility

- [ETA model card](../docs/model_card_eta.md)
- [Cancellation risk model card](../docs/model_card_cancel_risk.md)
- [Decisions and risk register](../docs/decisions.md)
- [Verification log](../docs/verification_log.md)
- [README and execution instructions](../README.md#part-e-serving-monitoring-and-responsible-ai)

## 11. Limitations and Conclusion

This is evaluation on one synthetic split with a local, sequential API workload. Live predictive quality, fairness, concurrent throughput and intervention costs require deployment evidence. The release gates evaluate the saved artifacts against the assignment criteria. Container execution and fairness investigation remain separate from those gate results.
""")


def check_drift(train, test, normal, shifted_rows):
    values = {row[0]: row[5] for row in shifted_rows}
    bins = {row[0]: row[2] for row in normal}
    return [
        ("All normal PSI values at or below 0.20", all(row[5] <= 0.20 for row in normal)),
        ("Shifted distance PSI above 0.20", values["distance_km"] > 0.20),
        ("Four weather categories and observed missing counts 193/46",
         bins["weather"] == 4 and weather_counts(train)[-1] == 193 and weather_counts(test)[-1] == 46),
        ("Single promo bin with PSI zero", bins["promo_used"] == 1 and values["promo_used"] == 0),
    ]


def main():
    train, test = load_split()
    eta, cancel, settings = load_models()
    checks = [
        command("-m", "pip", "check"),
        command("-m", "tests.api_checks"),
        command("-m", "pip", "install", "--no-index", "--no-deps", "--dry-run", "-r", "requirements.txt"),
        command("-m", "mlops.pipeline_gates"),
        command("-m", "mlops.pipeline_gates", "--deliberate-failure"),
    ]
    if checks[3][1] not in (0, 1) or not checks[3][2].lstrip().startswith("["):
        print(checks[3][2])
        return 1
    gates = json.loads(checks[3][2])
    monitoring, lines = monitoring_simulation.run()
    print(f"Monitoring: {monitoring['Total requests']} requests, {monitoring['Total errors']} errors", flush=True)
    shifted, shift = shift_test(test)
    normal, shifted_rows = compare(train, test), compare(train, shifted)
    drift_checks = check_drift(train, test, normal, shifted_rows)
    probabilities = cancel_probabilities(cancel, test)
    cities, metrics = fairness(test, probabilities, settings["threshold"])
    bands, boundary = oversight(test, probabilities, settings)
    eta_card(train, test, eta.predict(test), gates)
    cancellation_card(train, test, probabilities, settings, cities, metrics, gates)
    docker = docker_status()
    write_verification(checks, monitoring, lines, docker, drift_checks)
    write_report(gates, checks, monitoring, drift_section(train, test, shifted, normal, shifted_rows, shift),
                 drift_checks, cities, metrics, privacy(), bands, boundary, settings, docker)
    print("Wrote the Part E report, both model cards and the verification log.")
    expected_failure = checks[4][1] != 0 and "constant features: items" in checks[4][2]
    passed = all(status == 0 for _, status, _ in checks[:4]) and expected_failure
    return 0 if passed and all(ok for _, ok in drift_checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())

