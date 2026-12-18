# Zomato Order Intelligence Platform · Part E verification log

Commands ran from the repository root with Python 3.12.9.

`python -m pip check` exited with status 0.

```text
No broken requirements found.
```

`python -m tests.api_checks` exited with status 0.

```text
Loaded ElasticNet: build_features with 240 training-only counts
Loaded LogisticRegression: build_features with 240 training-only counts

Loading weights:   0%|          | 0/103 [00:00<?, ?it/s]
Loading weights: 100%|##########| 103/103 [00:00<00:00, 1059.44it/s]

Loading weights:   0%|          | 0/105 [00:00<?, ?it/s]
Loading weights: 100%|##########| 105/105 [00:00<00:00, 1171.71it/s]
Support request unavailable (RuntimeError)
GET /: HTTP 200
GET /health: HTTP 200
GET /info: HTTP 200
Row 1: ETA HTTP 200, cancellation HTTP 200
  ETA: offline=50.159105136900742, API=50.159105136900742, absolute difference=0
  Cancel: offline=0.019345795005892, API=0.019345795005892, absolute difference=0
Row 2: ETA HTTP 200, cancellation HTTP 200
  ETA: offline=58.833892743455095, API=58.833892743455095, absolute difference=0
  Cancel: offline=0.206257060255752, API=0.206257060255752, absolute difference=5.55e-17
Row 3: ETA HTTP 200, cancellation HTTP 200
  ETA: offline=57.567305645899715, API=57.567305645899715, absolute difference=0
  Cancel: offline=0.011092385118417, API=0.011092385118417, absolute difference=8.67e-18
Row 4: ETA HTTP 200, cancellation HTTP 200
  ETA: offline=37.491129520408663, API=37.491129520408663, absolute difference=0
  Cancel: offline=0.007455771561886, API=0.007455771561886, absolute difference=0
Row 5: ETA HTTP 200, cancellation HTTP 200
  ETA: offline=58.192343256641102, API=58.192343256641102, absolute difference=0
  Cancel: offline=0.529921172539149, API=0.529921172539149, absolute difference=1.11e-16
Invalid items=0: HTTP 422
POST /support/ask: HTTP 200, refused=False, sources=['ZPOL-RF-02']
Configured support retriever: Re-ranked, cosine threshold: 0.25
Local Qwen available: False, reranker available: True
Part D injection check: HTTP 200, refused=True, input_guard=block
Support refusal monitoring: backend_error=False, error increment=0
Support refusal monitoring: backend_error=False, error increment=0
Support refusal monitoring: backend_error=True, error increment=1
Support without retrieval resources: HTTP 200, refused=True
Support refusal monitoring: backend_error=True, error increment=1
All API assertions passed.
```

`python -m pip install --no-index --no-deps --dry-run -r requirements.txt` exited with status 0.

```text
Requirement already satisfied: numpy==1.26.4 in c:\users\admin\music\coding\food_delivery_intelligence\.venv\lib\site-packages (from -r requirements.txt (line 1)) (1.26.4)
Requirement already satisfied: pandas==2.3.3 in c:\users\admin\music\coding\food_delivery_intelligence\.venv\lib\site-packages (from -r requirements.txt (line 2)) (2.3.3)
Requirement already satisfied: scikit-learn==1.9.1 in c:\users\admin\music\coding\food_delivery_intelligence\.venv\lib\site-packages (from -r requirements.txt (line 3)) (1.9.1)
Requirement already satisfied: scipy==1.17.1 in c:\users\admin\music\coding\food_delivery_intelligence\.venv\lib\site-packages (from -r requirements.txt (line 4)) (1.17.1)
Requirement already satisfied: joblib==1.6.0 in c:\users\admin\music\coding\food_delivery_intelligence\.venv\lib\site-packages (from -r requirements.txt (line 5)) (1.6.0)
Requirement already satisfied: torch==2.15.0 in c:\users\admin\music\coding\food_delivery_intelligence\.venv\lib\site-packages (from -r requirements.txt (line 6)) (2.15.0)
Requirement already satisfied: transformers==5.26.0 in c:\users\admin\music\coding\food_delivery_intelligence\.venv\lib\site-packages (from -r requirements.txt (line 7)) (5.26.0)
Requirement already satisfied: sentence-transformers==6.3.0 in c:\users\admin\music\coding\food_delivery_intelligence\.venv\lib\site-packages (from -r requirements.txt (line 8)) (6.3.0)
Requirement already satisfied: chromadb==1.5.9 in c:\users\admin\music\coding\food_delivery_intelligence\.venv\lib\site-packages (from -r requirements.txt (line 9)) (1.5.9)
Requirement already satisfied: rank-bm25==0.2.2 in c:\users\admin\music\coding\food_delivery_intelligence\.venv\lib\site-packages (from -r requirements.txt (line 10)) (0.2.2)
Requirement already satisfied: langchain-text-splitters==1.2.0 in c:\users\admin\music\coding\food_delivery_intelligence\.venv\lib\site-packages (from -r requirements.txt (line 11)) (1.2.0)
Requirement already satisfied: xgboost==3.0.5 in c:\users\admin\music\coding\food_delivery_intelligence\.venv\lib\site-packages (from -r requirements.txt (line 12)) (3.0.5)
Requirement already satisfied: imbalanced-learn==0.14.2 in c:\users\admin\music\coding\food_delivery_intelligence\.venv\lib\site-packages (from -r requirements.txt (line 13)) (0.14.2)
Requirement already satisfied: shap==0.49.1 in c:\users\admin\music\coding\food_delivery_intelligence\.venv\lib\site-packages (from -r requirements.txt (line 14)) (0.49.1)
Requirement already satisfied: fastapi==0.168.0 in c:\users\admin\music\coding\food_delivery_intelligence\.venv\lib\site-packages (from -r requirements.txt (line 15)) (0.168.0)
Requirement already satisfied: pydantic==2.14.4 in c:\users\admin\music\coding\food_delivery_intelligence\.venv\lib\site-packages (from -r requirements.txt (line 16)) (2.14.4)
Requirement already satisfied: uvicorn==0.56.0 in c:\users\admin\music\coding\food_delivery_intelligence\.venv\lib\site-packages (from -r requirements.txt (line 17)) (0.56.0)
Requirement already satisfied: httpx==0.29.0 in c:\users\admin\music\coding\food_delivery_intelligence\.venv\lib\site-packages (from -r requirements.txt (line 18)) (0.29.0)
Requirement already satisfied: httpx2==2.18.1 in c:\users\admin\music\coding\food_delivery_intelligence\.venv\lib\site-packages (from -r requirements.txt (line 19)) (2.18.1)
```

`python -m mlops.pipeline_gates` exited with status 0.

```text
[
  {
    "gate": "Data quality",
    "passed": true,
    "measurements": {
      "eta": {
        "feature_count": 19,
        "expected_features": 19,
        "encoded_count": 30,
        "expected_encoded": 30,
        "missing_after_imputation": 0,
        "constant_features": []
      },
      "cancel": {
        "feature_count": 19,
        "expected_features": 19,
        "encoded_count": 30,
        "expected_encoded": 30,
        "missing_after_imputation": 0,
        "constant_features": []
      },
      "binary_target": true,
      "minority_share": 0.06542642140468227,
      "minimum_share": 0.05
    },
    "reasons": []
  },
  {
    "gate": "Model performance",
    "passed": true,
    "measurements": {
      "training_mean_baseline_rmse": 14.749624085190185,
      "eta_rmse": 5.580644572990711,
      "rmse_improvement": 0.6216415726422392,
      "positive_rate": 0.06563545150501672,
      "minimum_pr_auc": 0.13127090301003344,
      "pr_auc": 0.33740943730461204,
      "non_finite_probabilities": 0
    },
    "reasons": []
  },
  {
    "gate": "Output validation",
    "passed": true,
    "measurements": {
      "invalid_eta": 0,
      "invalid_probabilities": 0,
      "invalid_flags": 0
    },
    "reasons": []
  }
]
```

`python -m mlops.pipeline_gates --deliberate-failure` exited with status 1.

```text
[
  {
    "gate": "Data quality",
    "passed": false,
    "measurements": {
      "eta": {
        "feature_count": 19,
        "expected_features": 19,
        "encoded_count": 30,
        "expected_encoded": 30,
        "missing_after_imputation": 0,
        "constant_features": [
          "items"
        ]
      },
      "cancel": {
        "feature_count": 19,
        "expected_features": 19,
        "encoded_count": 30,
        "expected_encoded": 30,
        "missing_after_imputation": 0,
        "constant_features": [
          "items"
        ]
      },
      "binary_target": true,
      "minority_share": 0.06542642140468227,
      "minimum_share": 0.05
    },
    "reasons": [
      "eta: constant features: items.",
      "cancel: constant features: items."
    ]
  },
  {
    "gate": "Model performance",
    "passed": true,
    "measurements": {
      "training_mean_baseline_rmse": 14.749624085190185,
      "eta_rmse": 5.580644572990711,
      "rmse_improvement": 0.6216415726422392,
      "positive_rate": 0.06563545150501672,
      "minimum_pr_auc": 0.13127090301003344,
      "pr_auc": 0.33740943730461204,
      "non_finite_probabilities": 0
    },
    "reasons": []
  },
  {
    "gate": "Output validation",
    "passed": true,
    "measurements": {
      "invalid_eta": 0,
      "invalid_probabilities": 0,
      "invalid_flags": 0
    },
    "reasons": []
  }
]
```

## Monitoring

The report runner called the same `run()` function exposed by `python -m tests.monitoring_simulation`. All 200 simulated requests returned HTTP 200. All 200 records passed the prediction field and value allowlist checks. These are the first 20 lines emitted by that run.

| Metric | Value |
| --- | --- |
| Total requests | 200 |
| Total errors | 0 |
| P50 latency (ms) | 13.7467 |
| P95 latency (ms) | 15.5822 |
| P99 latency (ms) | 20.1249 |
| Recent cancellation flag share | 0.12 |

```jsonl
{"timestamp": "2026-12-14T11:20:29.385574+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 51.36112732353998}, "confidence": 5.410003444583577, "latency_ms": 52.68100003013387, "status": 200, "backend_error": false}
{"timestamp": "2026-12-14T11:20:29.402640+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.021789732773617204, "flag": 0}, "confidence": 0.9782102672263828, "latency_ms": 13.748599973041564, "status": 200, "backend_error": false}
{"timestamp": "2026-12-14T11:20:29.457583+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 57.408936231956034}, "confidence": 5.410003444583577, "latency_ms": 19.796100037638098, "status": 200, "backend_error": false}
{"timestamp": "2026-12-14T11:20:29.472643+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.0723732981680907, "flag": 0}, "confidence": 0.9276267018319093, "latency_ms": 13.01450002938509, "status": 200, "backend_error": false}
{"timestamp": "2026-12-14T11:20:29.488654+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 45.18572608696591}, "confidence": 5.410003444583577, "latency_ms": 13.372399960644543, "status": 200, "backend_error": false}
{"timestamp": "2026-12-14T11:20:29.504636+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.006194489731046999, "flag": 0}, "confidence": 0.993805510268953, "latency_ms": 13.284799992106855, "status": 200, "backend_error": false}
{"timestamp": "2026-12-14T11:20:29.521768+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 37.430764625653865}, "confidence": 5.410003444583577, "latency_ms": 13.679400028195232, "status": 200, "backend_error": false}
{"timestamp": "2026-12-14T11:20:29.537649+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.08494938821532519, "flag": 0}, "confidence": 0.9150506117846748, "latency_ms": 12.883799965493381, "status": 200, "backend_error": false}
{"timestamp": "2026-12-14T11:20:29.553839+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 48.63997716821469}, "confidence": 5.410003444583577, "latency_ms": 13.12860002508387, "status": 200, "backend_error": false}
{"timestamp": "2026-12-14T11:20:29.570016+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.011675409016241868, "flag": 0}, "confidence": 0.9883245909837581, "latency_ms": 13.369599997531623, "status": 200, "backend_error": false}
{"timestamp": "2026-12-14T11:20:29.586021+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 60.04498730869709}, "confidence": 5.410003444583577, "latency_ms": 13.453899999149144, "status": 200, "backend_error": false}
{"timestamp": "2026-12-14T11:20:29.606173+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.06744827056637627, "flag": 0}, "confidence": 0.9325517294336237, "latency_ms": 14.22640000237152, "status": 200, "backend_error": false}
{"timestamp": "2026-12-14T11:20:29.622563+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 81.6171902839962}, "confidence": 5.410003444583577, "latency_ms": 13.696099980734289, "status": 200, "backend_error": false}
{"timestamp": "2026-12-14T11:20:29.638601+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.06275506866565508, "flag": 0}, "confidence": 0.9372449313343449, "latency_ms": 13.393000001087785, "status": 200, "backend_error": false}
{"timestamp": "2026-12-14T11:20:29.655475+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 63.40913882041425}, "confidence": 5.410003444583577, "latency_ms": 13.538300001528114, "status": 200, "backend_error": false}
{"timestamp": "2026-12-14T11:20:29.671104+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.08032595225891492, "flag": 0}, "confidence": 0.9196740477410851, "latency_ms": 13.08239996433258, "status": 200, "backend_error": false}
{"timestamp": "2026-12-14T11:20:29.687832+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 59.81861165229491}, "confidence": 5.410003444583577, "latency_ms": 13.718100031837821, "status": 200, "backend_error": false}
{"timestamp": "2026-12-14T11:20:29.704940+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.040727658299709084, "flag": 0}, "confidence": 0.959272341700291, "latency_ms": 14.13460000185296, "status": 200, "backend_error": false}
{"timestamp": "2026-12-14T11:20:29.722892+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 36.55870165855498}, "confidence": 5.410003444583577, "latency_ms": 14.422099979128689, "status": 200, "backend_error": false}
{"timestamp": "2026-12-14T11:20:29.738936+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.13449430968383475, "flag": 1}, "confidence": 0.13449430968383475, "latency_ms": 13.410300016403198, "status": 200, "backend_error": false}
```

## Drift checks

| Check | Result |
| --- | --- |
| All normal PSI values at or below 0.20 | Passed |
| Shifted distance PSI above 0.20 | Passed |
| Four weather categories and observed missing counts 193/46 | Passed |
| Single promo bin with PSI zero | Passed |

## Docker

Docker CLI was unavailable on the verification host. Container build, CPU-only Torch and container health remain unverified. See the manual verification log for the local Uvicorn check.

## Manual verification

- Dependencies: `python -m pip install -r requirements.txt` exited 0 in the existing virtual environment. The pinned dependencies were already installed.
- Docker: `docker version` failed because PowerShell could not find the Docker executable.
- Local HTTP: `python -m uvicorn app.main:app --host 0.0.0.0 --port 8000` completed startup. `Invoke-RestMethod http://127.0.0.1:8000/health | ConvertTo-Json -Compress` returned `{"status":"ok"}`, and the Uvicorn access log recorded HTTP 200.

- Final audit local HTTP: `python -m uvicorn app.main:app --host 127.0.0.1 --port 63402` returned HTTP 200 with `{"status":"ok"}` at `/health`. Docker CLI was unavailable.

- Part A report protection: two standalone `python -m scripts.partA_analysis` runs preserved the existing hypothesis appendix and produced no duplicate sections. The complete documented Part A workflow reproduced the full report and all five derived data files. The maximum NumPy/pandas difference was 1.07e-13.
