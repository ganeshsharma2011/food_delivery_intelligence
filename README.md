# Zomato Order Intelligence Platform: Delivery-Time, Cancellation-Risk and Support-Assistant System

Independent academic capstone using synthetic data. This project is unaffiliated with Zomato.

## Project overview

The platform estimates delivery times, prioritizes cancellation follow-up, identifies customer and restaurant patterns, and answers common support questions from policy documents.

| Part | Purpose | Where to start |
| --- | --- | --- |
| A | Clean, audit and split orders, then explore and test business hypotheses | `scripts/partA_data_audit.py`, `scripts/partA_analysis.py`, `scripts/partA_hypothesis_testing.py` |
| B | Compare ETA and cancellation models and evaluate a neural challenger | `scripts/partB_eta.py`, `scripts/partB_cancel.py`, `scripts/partB_neural.py` |
| C | Segment customers, detect unusual orders and recommend restaurants | `scripts/partC_customer_intelligence.py` |
| D | Retrieve approved policies and answer support questions with guardrails | `scripts/partD_build_index.py`, `scripts/partD_support_assistant.py` |
| E | Serve predictions and verify release readiness, monitoring, privacy and fairness | `app/main.py`, `scripts/partE_serving_and_responsible_ai.py` |

`data/` holds generated data and splits. `src/` contains analysis, training and feature engineering. `models/` holds fitted pipelines and thresholds. `app/`, `guardrails/` and `prompts/` implement the support and API workflows. `mlops/` contains monitoring and evaluation code. `scripts/` and `tests/` provide runnable entry points. `reports/`, `experiments/` and `docs/` store results and evidence.

### Dataset dictionary

`orders.csv` is the intentionally dirty source. `train.csv` and `test.csv` are the existing Part A split of cleaned orders with an additional `is_value_outlier` audit flag. The corresponding `_imputed.csv` files are Part A analysis artifacts. Part E uses the original split and the saved model imputers.

| orders.csv field | Meaning |
| --- | --- |
| `order_id` | Order identifier |
| `customer_id` | Key joining orders to customers |
| `restaurant_id` | Key joining orders to restaurants |
| `order_ts` | Order timestamp text in year-first or day-first format |
| `city` | Order city with deliberately inconsistent spelling, case and spacing in raw data |
| `items` | Item count |
| `order_value_inr` | Basket value in rupees, sometimes stored as formatted text |
| `distance_km` | Restaurant-to-customer distance in kilometres |
| `prep_time_min` | Actual kitchen preparation minutes |
| `rider_load` | Orders already assigned to the rider |
| `weather` | Clear, rain, heavy rain or missing |
| `payment_mode` | Payment method |
| `promo_used` | Promotion use, 0 or 1 |
| `delivery_time_min` | Actual delivery time and ETA target |
| `cancelled` | Cancellation outcome and risk target, 0 or 1 |
| `refund_issued` | Refund indicator recorded after the outcome, 0 or 1 |

| Other file | Contents |
| --- | --- |
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` |
| `interactions.csv` | `user_id`, `restaurant_id`, `rating` from a separate user panel |
| `tickets.csv` | `ticket_id`, `text`, `category` for support triage |
| `anomaly_truth.csv` | `order_id` for 120 injected anomalies, used to score detectors |
| `help_center.json` | 18 policies with `doc_id` and `text` |
| `golden_set.json` | 16 evaluation questions with `expected_doc_id` |
| `oos_questions.json` | Support questions used to evaluate refusals |

## Installation

Use Python 3.12 and run commands from the repository root. On Windows PowerShell:

```powershell
python -m venv .venv
. .venv/Scripts/Activate.ps1
$env:PYTHONPATH = "."
```

On Linux or macOS:

```bash
python -m venv .venv
source .venv/bin/activate
export PYTHONPATH=.
```

Install the pinned packages in the active environment. The verification host used Python 3.12.9.

```shell
python -m pip install -r requirements.txt
python -m pip check
```

Expect `No broken requirements found.` The Dockerfile installs CPU PyTorch before the remaining packages.

## Reproduce the results

Run these commands in order from the root. Training overwrites saved models and reports. Use a separate checkout to compare a new run with the submitted artifacts. To test the supplied models directly, skip training and start with the index build for support retrieval.

| Command | Expected result |
| --- | --- |
| `python data/generate_data.py` | Generated orders contain 12,400 rows, including 400 exact duplicates. |
| `python -m scripts.partA_data_audit` | The cleaned 80/20 split contains 9,568 training and 2,392 test orders. |
| `python -m scripts.partA_analysis` | NumPy and pandas agree within 1e-6. |
| `python -m scripts.partA_hypothesis_testing` | Clear versus rain gives p = 3.27e-65. |
| `python -m scripts.partB_eta` | Selected ElasticNet with test RMSE of 5.581 minutes. Generates the complete ETA report, validation scores for every logged configuration, and the ETA artifact. |
| `python -m scripts.partB_cancel` | Saved Logistic Regression at 0.10 with test average precision of 0.3374. |
| `python -m scripts.partB_neural` | The neural challenger had test average precision of 0.2953. |
| `python -m scripts.partC_customer_intelligence` | The customer segmentation selected three clusters. |
| `python -m scripts.partD_build_index` | The stored MiniLM index used 384-dimensional embeddings for 18 policies. |
| `python -m scripts.partD_support_assistant` | Selected the re-ranked retriever with a cosine refusal threshold of 0.25. |

The three Part A commands build one report in sequence. The audit step starts it afresh. The analysis and hypothesis steps complete it. The experiment log hashes the exact training CSV bytes. Git checks out that file with CRLF to match the recorded run. Regenerating on Linux can change the byte hash because of line endings.

Stage 3 fixes PyTorch to four CPU threads to reproduce the reference training run. Different hardware or library builds can still change floating-point results. It saves the best validation checkpoint as `models/cancel_mlp.pt`. Serving uses the lower-cost logistic model. The neural challenger remains available for comparison.

## Part D support and fallbacks

The index is stored locally in `chroma_store/`, which is intentionally excluded from Git. MiniLM and the cross-encoder are downloaded from their public model repositories if missing, then cached locally; no paid API is used.

If a recommended model is not already available locally, the documented fallbacks are:

- Ticket triage: deterministic category-keyword scoring, with few-shot examples used as additional text evidence.
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`; use normalized TF-IDF vectors and cosine search if it cannot be downloaded or run.
- Cross-encoder: `cross-encoder/ms-marco-MiniLM-L-6-v2`; retain the hybrid ranking and report no reranking if it cannot be downloaded or run.
- Answer generation: return the retrieved policy text with its source ID.
- Injection classifier: use a separate deterministic intent-pattern check.
- Answer judge: use a deterministic text-overlap rubric with a score and reason.

The report records which backends actually ran and why a fallback was selected.

`Qwen/Qwen2.5-0.5B-Instruct` remains cache-only. The verification host lacked a usable cached Qwen model. The recorded run used all four deterministic fallbacks described above.

The project author supplied eight accuracy ratings in `data/partD_human_scores.csv`. The evaluation compares those ratings with the judge only when the reviewed answer texts, sources and refusal outcomes match. The extractive fallback can return a related but irrelevant policy, and the selected cosine gate let four of eight out-of-scope questions through in the recorded evaluation.

## Part E serving, monitoring and responsible AI

Part E uses the existing ElasticNet artifact `models/eta_pipeline.joblib`, Logistic Regression artifact `models/cancel_pipeline.joblib` and cutoff in `models/cancel_threshold.json`. Run the following in order on a checkout containing those artifacts, `data/train.csv`, `data/test.csv` and `experiments/experiment_log.csv`.

| Command | Result on the Part E verification host |
| --- | --- |
| `python -m scripts.partE_serving_and_responsible_ai` | Wrote the report, model cards and verification log. The checks below also run inside this command. |
| `python -m tests.api_checks` | Six valid endpoints returned HTTP 200, invalid items returned 422, ten predictions matched within 1e-9, and the injection test was refused. |
| `python -m mlops.pipeline_gates` | All three gates passed and exited 0. |
| `python -m mlops.pipeline_gates --deliberate-failure` | Identified constant `items` and exited 1. |
| `python -m tests.monitoring_simulation` | The report runner called the simulation function and recorded 200 requests with zero errors. |
| `python -m uvicorn app.main:app --host 0.0.0.0 --port 8000` | Local server started and `GET /health` returned HTTP 200 with `{"status":"ok"}`. |

### API

The interactive API form is at `/docs` after startup.

| Method and path | Response |
| --- | --- |
| GET `/` | Platform welcome |
| GET `/health` | `{"status":"ok"}` |
| GET `/info` | Artifact model names, version 1.0.0 and raw input features |
| POST `/predict/eta` | ETA in minutes and model version |
| POST `/predict/cancel-risk` | Positive-class probability, flag, cutoff and version |
| POST `/support/ask` | Answer, refusal flag, ZPOL sources and guardrail decisions |

Both prediction POSTs accept the same ten raw fields. For example:

```json
{
  "restaurant_id": 185,
  "order_ts": "2026-02-11 13:47:00",
  "city": "Pune",
  "items": 4,
  "order_value_inr": 805,
  "distance_km": 6.95,
  "rider_load": 3,
  "weather": "clear",
  "payment_mode": "upi",
  "promo_used": 0
}
```

The support endpoint takes a JSON object with a `question` string. It uses the existing Chroma index and matching encoder. The existing Part D scripts support local MiniLM, TF-IDF, cross-encoder or hybrid ranking, and Qwen or retrieved policy text. Serving uses cached resources. If the index or matching encoder is unavailable, the endpoint returns the documented support refusal.

### Monitoring and deployment evidence

The API appends privacy-safe records to `logs/predictions.jsonl`. Monitoring tracks total requests, errors, the last 100 cancellation flags and request latency percentiles. The Part E runner measures baseline versus shifted input distributions, assesses fairness across five cities and calculates human-follow-up volumes. Run it after model or data changes to update the [Part E report](reports/partE_serving_and_responsible_ai.md).

The Docker client was installed, but engine access failed. Only local Uvicorn health was verified. Where Docker is available, build with `docker build -t food-delivery-intelligence .`, run with `docker run --rm -p 8000:8000 food-delivery-intelligence`, and call `/health`. A container without local support resources can still serve ETA and cancellation predictions.

See the [verification log](docs/verification_log.md), [ETA model card](docs/model_card_eta.md), [cancellation model card](docs/model_card_cancel_risk.md) and [decisions and risk register](docs/decisions.md).

## Local dashboard

From the repository root with the existing virtual environment active:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open the local server on port 8000 and visit `/dashboard`. It calls the same order prediction and policy support endpoints as the API and shows offline customer intelligence and historical Part E evidence. Build the Part D index first if support retrieval is unavailable. The root endpoint still returns the JSON welcome message, and `/docs` presents the API schema.

Run `python -m tests.dashboard_checks` to verify the dashboard routes, report data, prediction parity and validation. In the browser, use **Load example** to test either prediction form, try a support example, and use **Menu** to navigate on a narrow screen.
