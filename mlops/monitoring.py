"""Write privacy-safe prediction records and track per-process metrics."""

import json
from collections import deque
from datetime import datetime, timezone
from threading import Lock

import numpy as np

from mlops.artifacts import MODEL_VERSION, ROOT

LOG_PATH = ROOT / "logs/predictions.jsonl"


class PredictionMonitor:
    def __init__(self, path=LOG_PATH):
        self.path = path
        self.lock = Lock()
        self.errors = 0
        self.flags = deque(maxlen=100)
        self.latencies = []

    def record(self, endpoint, latency_ms, status, prediction, confidence, *, backend_error=False):
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": MODEL_VERSION,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": confidence,
            "latency_ms": latency_ms,
            "status": status,
            "backend_error": backend_error,
        }
        line = json.dumps(entry, allow_nan=False)
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as file:
                file.write(line + "\n")
            self.latencies.append(latency_ms)
            self.errors += int(status >= 400 or backend_error)
            if endpoint == "/predict/cancel-risk" and prediction is not None:
                self.flags.append(prediction["flag"])

    def snapshot(self):
        with self.lock:
            percentiles = np.percentile(self.latencies, [50, 95, 99]).tolist() if self.latencies else [None] * 3
            return {
                "Total requests": len(self.latencies),
                "Total errors": self.errors,
                "P50 latency (ms)": percentiles[0],
                "P95 latency (ms)": percentiles[1],
                "P99 latency (ms)": percentiles[2],
                "Recent cancellation flag share": sum(self.flags) / len(self.flags) if self.flags else None,
            }

