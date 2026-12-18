"""Send 100 ETA and 100 cancellation requests and audit the resulting logs."""

import json
from tempfile import TemporaryDirectory
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from mlops.artifacts import RAW_INPUTS, load_split
from mlops.monitoring import LOG_PATH, PredictionMonitor


def check_log_records(lines):
    safe_fields = {"timestamp", "model_version", "endpoint", "prediction", "confidence", "latency_ms", "status", "backend_error"}
    expected_predictions = {"/predict/eta": {"eta_minutes"}, "/predict/cancel-risk": {"cancel_probability", "flag"}}
    assert len(lines) == 200
    for line in lines:
        record = json.loads(line)
        assert record.keys() == safe_fields
        assert record["prediction"].keys() == expected_predictions[record["endpoint"]]
        assert all(type(value) in (float, int) for value in record["prediction"].values())
        assert type(record["confidence"]) is float and record["status"] == 200
        assert record["backend_error"] is False
        assert record["model_version"] == "1.0.0" and record["timestamp"].endswith("+00:00")


def simulate(log_path):
    _, test = load_split()
    orders = test[RAW_INPUTS].dropna().sample(n=100, random_state=42).to_dict("records")
    previous_factory = app.state.monitor_factory
    app.state.monitor_factory = lambda: PredictionMonitor(log_path)
    try:
        with TestClient(app) as client:
            for order in orders:
                for path in ["/predict/eta", "/predict/cancel-risk"]:
                    response = client.post(path, json=order)
                    assert response.status_code == 200, (path, response.status_code)
            summary = app.state.monitor.snapshot()
    finally:
        app.state.monitor_factory = previous_factory
    assert summary["Total requests"] == 200 and summary["Total errors"] == 0
    return summary


def run():
    with TemporaryDirectory() as folder:
        path = Path(folder) / "predictions.jsonl"
        summary = simulate(path)
        lines = path.read_text(encoding="utf-8").splitlines()
        check_log_records(lines)
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as log:
            log.write("\n".join(lines) + "\n")
    return summary, lines[:20]


if __name__ == "__main__":
    summary, lines = run()
    print(json.dumps(summary, indent=2))
    print("Verified log field allowlists for all 200 records.")
    print("\n".join(lines))

