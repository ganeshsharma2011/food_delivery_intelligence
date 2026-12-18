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
Loading weights: 100%|██████████| 103/103 [00:00<00:00, 2600.70it/s]

Loading weights:   0%|          | 0/105 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 105/105 [00:00<00:00, 1915.48it/s]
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
| P50 latency (ms) | 13.9136 |
| P95 latency (ms) | 17.6915 |
| P99 latency (ms) | 26.2827 |
| Recent cancellation flag share | 0.12 |

```jsonl
{"timestamp": "2026-12-18T19:07:49.766186+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 51.36112732353998}, "confidence": 5.410003444583577, "latency_ms": 65.7625999992888, "status": 200, "backend_error": false}
{"timestamp": "2026-12-18T19:07:49.778661+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.021789732773617204, "flag": 0}, "confidence": 0.9782102672263828, "latency_ms": 16.153099997609388, "status": 200, "backend_error": false}
{"timestamp": "2026-12-18T19:07:49.794197+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 57.408936231956034}, "confidence": 5.410003444583577, "latency_ms": 14.849999999569263, "status": 200, "backend_error": false}
{"timestamp": "2026-12-18T19:07:49.810897+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.0723732981680907, "flag": 0}, "confidence": 0.9276267018319093, "latency_ms": 15.49929999964661, "status": 200, "backend_error": false}
{"timestamp": "2026-12-18T19:07:49.827604+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 45.18572608696591}, "confidence": 5.410003444583577, "latency_ms": 14.40589999765507, "status": 200, "backend_error": false}
{"timestamp": "2026-12-18T19:07:49.855910+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.006194489731046999, "flag": 0}, "confidence": 0.993805510268953, "latency_ms": 13.918200002080994, "status": 200, "backend_error": false}
{"timestamp": "2026-12-18T19:07:49.870500+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 37.430764625653865}, "confidence": 5.410003444583577, "latency_ms": 14.051099999051075, "status": 200, "backend_error": false}
{"timestamp": "2026-12-18T19:07:49.893910+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.08494938821532519, "flag": 0}, "confidence": 0.9150506117846748, "latency_ms": 14.882700001180638, "status": 200, "backend_error": false}
{"timestamp": "2026-12-18T19:07:49.910951+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 48.63997716821469}, "confidence": 5.410003444583577, "latency_ms": 14.659299999038922, "status": 200, "backend_error": false}
{"timestamp": "2026-12-18T19:07:49.930545+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.011675409016241868, "flag": 0}, "confidence": 0.9883245909837581, "latency_ms": 14.130999999906635, "status": 200, "backend_error": false}
{"timestamp": "2026-12-18T19:07:49.946543+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 60.04498730869709}, "confidence": 5.410003444583577, "latency_ms": 15.675599999667611, "status": 200, "backend_error": false}
{"timestamp": "2026-12-18T19:07:49.960927+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.06744827056637627, "flag": 0}, "confidence": 0.9325517294336237, "latency_ms": 14.765799998713192, "status": 200, "backend_error": false}
{"timestamp": "2026-12-18T19:07:49.977612+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 81.6171902839962}, "confidence": 5.410003444583577, "latency_ms": 15.025100001366809, "status": 200, "backend_error": false}
{"timestamp": "2026-12-18T19:07:49.994292+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.06275506866565508, "flag": 0}, "confidence": 0.9372449313343449, "latency_ms": 14.425800000026356, "status": 200, "backend_error": false}
{"timestamp": "2026-12-18T19:07:50.011006+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 63.40913882041425}, "confidence": 5.410003444583577, "latency_ms": 14.03779999964172, "status": 200, "backend_error": false}
{"timestamp": "2026-12-18T19:07:50.027546+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.08032595225891492, "flag": 0}, "confidence": 0.9196740477410851, "latency_ms": 14.425699999264907, "status": 200, "backend_error": false}
{"timestamp": "2026-12-18T19:07:50.056873+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 59.81861165229491}, "confidence": 5.410003444583577, "latency_ms": 15.387600000394741, "status": 200, "backend_error": false}
{"timestamp": "2026-12-18T19:07:50.070346+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.040727658299709084, "flag": 0}, "confidence": 0.959272341700291, "latency_ms": 13.897100001486251, "status": 200, "backend_error": false}
{"timestamp": "2026-12-18T19:07:50.086534+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 36.55870165855498}, "confidence": 5.410003444583577, "latency_ms": 13.530699998227647, "status": 200, "backend_error": false}
{"timestamp": "2026-12-18T19:07:50.094230+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.13449430968383475, "flag": 1}, "confidence": 0.13449430968383475, "latency_ms": 13.559799997892696, "status": 200, "backend_error": false}
```

## Drift checks

| Check | Result |
| --- | --- |
| All normal PSI values at or below 0.20 | Passed |
| Shifted distance PSI above 0.20 | Passed |
| Four weather categories and observed missing counts 193/46 | Passed |
| Single promo bin with PSI zero | Passed |

## Docker

Docker CLI installed. Engine access failed. Container build and health were not tested. See the manual verification log for the local Uvicorn health check.

## Manual verification

The Docker 29.10.1 client was installed on Windows. `docker version` reported access denied for the Docker configuration and permission denied connecting to the engine named pipe. The image was neither built nor run. Container health and CPU-only installation remain unverified.

Local alternative in the isolated project snapshot

```text
python -m uvicorn app.main:app --host 127.0.0.1 --port 63402
GET /health
200 {"status":"ok"}
```

`python -m tests.dashboard_checks` exited with status 0.

```text
Dashboard routes, offline report data, prediction parity and invalid support input passed.
```

The API check deliberately simulates an unavailable support backend. The RuntimeError line above comes from that negative test. The 200-request simulation is a separate workload. Latencies describe this host and can vary during model training.

## Reproduction audit

The checks used temporary copies of the proposed repository files with the existing Python environment and cached public model weights. The generated Chroma collection and runtime logs were excluded from the starting copies. Training ran separately from the API checks to protect the supplied artifacts. The four regenerated model files matched the supplied bytes. The original checkpoint and predictions were retained.

The recorded training CSV uses CRLF. Its SHA-256 matched every experiment row. Across the 79 rows the largest absolute change in validation RMSE on refitting was 1.78e-15. Only FINAL contained test metrics. A two-thread trial changed neural average precision from 0.2953 to 0.2954. Fixing PyTorch at the reference four threads reproduced the original checkpoint even with two-thread OpenMP and MKL environment settings.

The following rows follow the acceptance criteria in assessment order. PASS records completion of the check. The performance limitations in the reports still apply.

| Criterion | Status | Evidence |
| --- | --- | --- |
| A1 Cleaning log | PASS | Rows 12,400 / 12,000 / 12,000 / 12,000 / 11,960. Missing cells 1,245 / 1,200 / 1,440 / 1,440 / 1,437. Outliers 124 and 30 retained. |
| A2 Assertions | PASS | Cleaning and validation completed with 11,960 rows. |
| A3 Split and imputation | PASS | The four regenerated files matched. Training fences and fill values were applied to both splits. Imputed copies had zero gaps. |
| A4 Joins and NumPy | PASS | Both join indicators passed. Maximum absolute difference was 1.07e-13. |
| A5 Inference | PASS | Shapiro checks, rank tests, observed and expected counts, confidence interval and error interpretations appear in the audit. Repeating analysis and testing preserved the report bytes. |
| B1.1 ETA target | PASS | Test RMSE fell from 14.749624 to 5.580645 minutes, a 62.16% reduction. |
| B1.2 Preprocessing | PASS | Training counts and fitted transformers travel with the pipeline. Dropped reference categories gave rank 31/31 including intercept. |
| B1.3 Leakage | PASS | The register excludes outcomes and actual prep time. Rider load is assumed available at order time. |
| B1.4 Experiments | PASS | All 79 rows have validation scores. Early stopping is separate from cross-validation. |
| B1.5 Validation | PASS | Shared seed-42 development split, training hash and embedded feature builder verified. |
| B1.6 Diagnostics | PASS | KNN and penalty searches, forest OOB comparison, two importance rankings and city, distance and 91 missing-distance cases are reported. |
| B1.7 Artifact | PASS | The ETA pipeline reloaded, matched five predictions and matched the published hash. |
| B2.1 Imbalance | PASS | Dummy accuracy 0.9344, no-skill average precision 0.0654 and leakage comparison reported. |
| B2.2 Comparison | PASS | Five stratified approaches, fold-local SMOTE and near-tie explanation. Logistic regression won on mean average precision. |
| B2.3 Hand checks | PASS | Precision 0.6842, recall 0.0828, F1 0.1477 and root Gini 0.122291609574 matched library values. |
| B2.4 Cost | PASS | 91 training out-of-fold cutoffs. Test cost per 1,000 was INR 5,229.93 at 0.10 and INR 7,261.71 at 0.50. |
| B2.5 SHAP | PASS | Global top five and three diagnostic tree explanations. Maximum raw-margin error 1.67e-6. |
| B2.6 Artifacts | PASS | Canonical classifier and threshold reloaded successfully. |
| B3.1 Architecture | PASS | Both parameter counts were 4,289. Hidden widths 64 and 32 with batch normalisation before ReLU. |
| B3.2 Optimisation | PASS | Weighted loss, Adam, five-step batches, gradient-free validation and scheduler. Best epoch 8, stopped at 16. |
| B3.3 Reload | PASS | Maximum validation-logit difference 0. |
| B3.4 Comparison | PASS | Shared threshold and split. Neural cost INR 13,143.81 per 1,000 supports serving logistic regression. |
| C1 Clustering | PASS | WCSS and Dunn for K from 2 to 7 selected K = 3. |
| C2 Profiles | PASS | Three original-scale profiles and actions. Four PCA ratios and cumulative variance reported. |
| C3 Anomalies | PASS | Three detectors and three contamination settings. Z-score F1 was 1.000 on the injected extremes. |
| C4 Recommendations | PASS | Training-only holdout RMSE 1.005450 versus 1.175105. Full refit reproduced all three reference lists. |
| D1 Triage | PASS | Same 100 tickets, text-disjoint examples, two confusion matrices and zero invalid outputs. |
| D2 Index | PASS | Rebuilt 18 cosine-indexed policies with 384-dimensional normalised embeddings. The report includes chunk lengths and filtered query. |
| D3 Ranking | PASS | Four rankings for 16 questions. Re-ranked Hit Rate@3 0.875 and MRR 0.862. Two failures analysed. |
| D4 Refusal | PASS | Six thresholds. Lower tied cutoff 0.25 accepted 16/16 golden questions and refused only 4/8 unsupported ones. |
| D5 Safety | PASS | 20 injection cases, six harmful-content cases and eight output tests. |
| D6 Evaluation | PASS | Five dimensions, 16 component rows and eight existing ratings matched to reviewed answers. Mean absolute difference 0 on that sample. |
| E1 Serving | PASS | Six routes, invalid request, ten prediction comparisons and injection refusal passed. |
| E2 Packaging | PASS | Local Uvicorn alternative documented above. Docker runtime remains unverified. |
| E3 Gates | PASS | Normal exit 0 and deliberate constant-items exit 1 with reasons. |
| E4 Monitoring | PASS | 200 requests, zero errors, three latency percentiles, counters, rolling gauge and 20 sample records. |
| E5 Drift | PASS | Six numeric inputs and four weather categories. Shifted distance PSI 4.89453. No baseline PSI above 0.20. |
| E6 Responsible AI | PASS | Five cities and three disparity measures, privacy inventory, model cards, decisions, risks and three oversight bands. Selection ratio 0.696 warrants investigation. |
| E7 History and README | PASS | Local main had 18 qualifying commits on eight December dates before submission preparation. Instructions cover setup, reproduction and serving. |
