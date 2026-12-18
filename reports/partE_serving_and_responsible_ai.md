# Zomato Order Intelligence Platform · Part E

## 1. Executive Summary

FastAPI serves ElasticNet ETA, Logistic Regression cancellation risk and the Part D support assistant. The API verification exited 0, release gates exited 0, and the drift acceptance checks passed. The simulated workload recorded 200 requests and 0 errors. The city selection ratio was 0.696 against a screening threshold of 0.80.

## 2. API and Training-Serving Consistency

| Route | Purpose |
| --- | --- |
| GET / | Welcome |
| GET /health | Readiness |
| GET /info | Model metadata and raw inputs |
| POST /predict/eta | Estimated minutes |
| POST /predict/cancel-risk | Probability and flag |
| POST /support/ask | Grounded policy answer or refusal |

Startup loads the saved pipelines and cancellation threshold. The pipeline's first transformer runs the original `build_features` with counts saved from training only. Pydantic checks required fields, item counts, timestamps and weather. The Part D assistant applies its input guards, cosine threshold and output guard. The [verification log](../docs/verification_log.md) records HTTP statuses, individual offline comparisons, injection refusal and the unavailable-retrieval fallback.

## 3. Packaging and Docker

Direct dependencies are pinned in [requirements.txt](../requirements.txt). Dependency validation exited 0 and the pinned requirement check exited 0. The image uses Python 3.12 slim, installs CPU Torch from the PyTorch CPU index and starts Uvicorn on port 8000. `python -m scripts.partD_build_index` builds the Chroma index for environments with the approved policy resources. An absent index triggers a support refusal.

Docker CLI was unavailable on the verification host. Container build, CPU-only Torch and container health remain unverified. See the manual verification log for the local Uvicorn check.

## 4. Release Gates

| Gate | Outcome | Measurements | Reasons |
| --- | --- | --- | --- |
| Data quality | Pass | {"eta": {"feature_count": 19, "expected_features": 19, "encoded_count": 30, "expected_encoded": 30, "missing_after_imputation": 0, "constant_features": []}, "cancel": {"feature_count": 19, "expected_features": 19, "encoded_count": 30, "expected_encoded": 30, "missing_after_imputation": 0, "constant_features": []}, "binary_target": true, "minority_share": 0.06542642140468227, "minimum_share": 0.05} | None |
| Model performance | Pass | {"training_mean_baseline_rmse": 14.749624085190185, "eta_rmse": 5.580644572990711, "rmse_improvement": 0.6216415726422392, "positive_rate": 0.06563545150501672, "minimum_pr_auc": 0.13127090301003344, "pr_auc": 0.33740943730461204, "non_finite_probabilities": 0} | None |
| Output validation | Pass | {"invalid_eta": 0, "invalid_probabilities": 0, "invalid_flags": 0} | None |

The deliberate run replaced `items` with a constant in an in-memory copy and exited 1. Its individual results and diagnostic are in the verification log. The default 5% minimum minority share can be lowered through `--minimum-share` for a legitimately rare event when the expected event rate supports it.

## 5. Structured Logging and Monitoring

Each prediction POST produces a JSONL record with UTC timestamp, model version, route, safe numeric or Boolean result, optional confidence, latency and HTTP status. ETA confidence is the validation RMSE in minutes (5.410). Cancellation uses the probability corresponding to the issued flag, and support uses top dense cosine similarity when available. Neither the ETA error scale nor the cosine score is a calibrated probability. Logs omit the input, identifiers and support answer text.

| Metric | Value |
| --- | --- |
| Total requests | 200 |
| Total errors | 0 |
| P50 latency (ms) | 13.7467 |
| P95 latency (ms) | 15.5822 |
| P99 latency (ms) | 20.1249 |
| Recent cancellation flag share | 0.12 |

The simulation sent 100 ETA and 100 cancellation requests through TestClient. Latencies use a monotonic clock and exclude startup. P99 reveals slow tail requests that average latency can conceal. The cancellation gauge uses the last 100 successful cancellation predictions in the process. Counters, latency data and the rolling window are per process.

The prediction log records a privacy-safe `backend_error` boolean. Support backend exceptions and unavailable retrieval resources count toward total errors when they cause a safe HTTP 200 refusal. Policy and similarity refusals do not increment the error counter.

## 6. Data Drift


Reference is `data/train.csv`. Normal comparison uses the original held-out test data. The shifted copy adds 4 km to distance and changes 414 rows using seed 42, increasing heavy rain from 184 to 598 of 2392 rows (25.00%).

**Normal comparison**

| Feature | Model feature status | Bins | KS statistic | KS p-value | PSI | Drift status |
| --- | --- | --- | --- | --- | --- | --- |
| items | Both models | 6 | 0.00804766 | 0.99962 | 0.000743792 | No drift |
| order_value_inr | Both models | 10 | 0.0132734 | 0.886114 | 0.00167648 | No drift |
| distance_km | Both models | 10 | 0.0141768 | 0.847073 | 0.00308518 | No drift |
| prep_time_min | Not a model feature (both models) | 10 | 0.0143605 | 0.832381 | 0.00297127 | No drift |
| rider_load | Both models | 5 | 0.00476866 | 1 | 0.000899002 | No drift |
| promo_used | Both models | 1 | 0.00804766 | 0.99962 | 0 | No drift |
| weather | Both models | 4 | N/A | N/A | 0.000681698 | No drift |

**Shifted comparison**

| Feature | Model feature status | Bins | KS statistic | KS p-value | PSI | Drift status |
| --- | --- | --- | --- | --- | --- | --- |
| items | Both models | 6 | 0.00804766 | 0.99962 | 0.000743792 | No drift |
| order_value_inr | Both models | 10 | 0.0132734 | 0.886114 | 0.00167648 | No drift |
| distance_km | Both models | 10 | 0.617845 | 3.40905e-321 | 4.89453 | Significant drift |
| prep_time_min | Not a model feature (both models) | 10 | 0.0143605 | 0.832381 | 0.00297127 | No drift |
| rider_load | Both models | 5 | 0.00476866 | 1 | 0.000899002 | No drift |
| promo_used | Both models | 1 | 0.00804766 | 0.99962 | 0 | No drift |
| weather | Both models | 4 | N/A | N/A | 0.232819 | Significant drift |

**Weather counts and shares**

| Category | Train | Test | Shifted test |
| --- | --- | --- | --- |
| clear | 6566 (68.62%) | 1670 (69.82%) | 1357 (56.73%) |
| rain | 2053 (21.46%) | 492 (20.57%) | 403 (16.85%) |
| heavy_rain | 756 (7.90%) | 184 (7.69%) | 598 (25.00%) |
| missing | 193 (2.02%) | 46 (1.92%) | 34 (1.42%) |

PSI uses unique training deciles, outer bins that include out-of-range observations and 0.0001 smoothing for zero shares. A single bin has PSI zero, as for `promo_used`. KS uses nonmissing numeric inputs and is unavailable for categorical weather.

Investigate significant drift (PSI above 0.20) or persistent moderate drift across consecutive monitoring windows. Retrain only after investigating the cause and confirming performance or operational deterioration, then revalidate the replacement through performance, fairness and release checks before deployment.


## 7. Fairness

| City | Orders | Actual cancellations | Flagged | TP | FP | Selection rate | TPR | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 97 | 19 | 78 | 0.187259 | 0.575758 | 0.160825 | 0.195876 |
| Delhi | 450 | 25 | 68 | 14 | 54 | 0.151111 | 0.56 | 0.127059 | 0.205882 |
| Hyderabad | 426 | 29 | 75 | 20 | 55 | 0.176056 | 0.689655 | 0.138539 | 0.266667 |
| Mumbai | 525 | 29 | 114 | 19 | 95 | 0.217143 | 0.655172 | 0.191532 | 0.166667 |
| Pune | 473 | 41 | 79 | 23 | 56 | 0.167019 | 0.560976 | 0.12963 | 0.291139 |

| Measure | Value |
| --- | --- |
| Demographic parity difference | 0.0660317 |
| Equal-opportunity difference | 0.129655 |
| Selection ratio | 0.695906 |

Mumbai had the highest selection rate (21.7%) and Delhi had the lowest (15.1%). Cities had 25 to 41 actual cancellations, so a few orders can materially change recall. Selection ratio is below the 0.80 investigation threshold. City estimates from one test split carry statistical uncertainty, and the ratio alone cannot establish discrimination or fairness. Collect more labelled orders in smaller city cohorts and re-evaluate group metrics with confidence intervals before changing the policy. That delays any threshold change while improving the reliability of the investigation. All cities use the same saved threshold. Undefined ratios appear as N/A.

## 8. Privacy Assessment

The generated data is synthetic. Its identifiers, free-text fields and transaction details represent information that could be sensitive or linked across sources in deployment. For example, order IDs join the anomaly labels to orders, while customer and restaurant IDs connect orders to profile and restaurant records.

Pseudonymisation replaces identifiers with surrogates that can be relinked using separately held information. Anonymisation transforms data so that individuals can no longer reasonably be reidentified. Prediction logs omit identifiers because aggregate operational metrics do not require record linkage.

| Dataset | Column or key | Classification | Reason | Logging decision |
| --- | --- | --- | --- | --- |
| orders.csv | order_id | Direct identifier | Identifies an individual order and links related records | Omit |
| orders.csv | customer_id | Direct identifier | Links a customer to their profile and orders | Omit |
| orders.csv | restaurant_id | Quasi-identifier | Links restaurant, transaction and interaction tables | Omit |
| orders.csv | order_ts | Quasi-identifier | Exact time can link a transaction with other records | Omit |
| orders.csv | city | Quasi-identifier | Location narrows the set of potential matches | Omit |
| orders.csv | items | Quasi-identifier | Measurement or behaviour can help match linked records in combination | Omit |
| orders.csv | order_value_inr | Quasi-identifier | Measurement or behaviour can help match linked records in combination | Omit |
| orders.csv | distance_km | Quasi-identifier | Measurement or behaviour can help match linked records in combination | Omit |
| orders.csv | prep_time_min | Quasi-identifier | Measurement or behaviour can help match linked records in combination | Omit |
| orders.csv | rider_load | Quasi-identifier | Measurement or behaviour can help match linked records in combination | Omit |
| orders.csv | weather | Quasi-identifier | Local conditions can help match a transaction by place and time | Omit |
| orders.csv | payment_mode | Quasi-identifier | Payment method can help link a matching transaction | Omit |
| orders.csv | promo_used | Quasi-identifier | Measurement or behaviour can help match linked records in combination | Omit |
| orders.csv | delivery_time_min | Quasi-identifier | Measurement or behaviour can help match linked records in combination | Omit |
| orders.csv | cancelled | Quasi-identifier | Order outcome can identify a case when combined with other details | Omit |
| orders.csv | refund_issued | Quasi-identifier | Order outcome can identify a case when combined with other details | Omit |
| restaurants.csv | restaurant_id | Quasi-identifier | Links restaurant, transaction and interaction tables | Omit |
| restaurants.csv | cuisine | Non-identifying | Describes a restaurant category | Omit |
| restaurants.csv | rating | Quasi-identifier | Measurement or behaviour can help match linked records in combination | Omit |
| restaurants.csv | avg_prep_min | Quasi-identifier | Measurement or behaviour can help match linked records in combination | Omit |
| restaurants.csv | price_tier | Quasi-identifier | Measurement or behaviour can help match linked records in combination | Omit |
| customers.csv | customer_id | Direct identifier | Links a customer to their profile and orders | Omit |
| customers.csv | city | Quasi-identifier | Location narrows the set of potential matches | Omit |
| customers.csv | monthly_orders | Quasi-identifier | Measurement or behaviour can help match linked records in combination | Omit |
| customers.csv | avg_order_value_inr | Quasi-identifier | Measurement or behaviour can help match linked records in combination | Omit |
| customers.csv | promo_share | Quasi-identifier | Measurement or behaviour can help match linked records in combination | Omit |
| customers.csv | late_night_share | Quasi-identifier | Measurement or behaviour can help match linked records in combination | Omit |
| anomaly_truth.csv | order_id | Direct identifier | Identifies an individual order and links related records | Omit |
| interactions.csv | user_id | Direct identifier | Links a user across interactions | Omit |
| interactions.csv | restaurant_id | Quasi-identifier | Links restaurant, transaction and interaction tables | Omit |
| interactions.csv | rating | Quasi-identifier | Measurement or behaviour can help match linked records in combination | Omit |
| tickets.csv | ticket_id | Direct identifier | Identifies one support ticket and can link to a case record | Omit |
| tickets.csv | text | Quasi-identifier | Free text may contain names, contacts or order details | Omit |
| tickets.csv | category | Non-identifying | Labels a general topic | Omit |
| help_center.json | doc_id | Non-identifying | Identifies a public policy | Omit |
| help_center.json | text | Non-identifying | Published policy text | Omit |
| golden_set.json | expected_doc_id | Non-identifying | References a public policy | Omit |
| golden_set.json | question | Quasi-identifier | Free text may reveal an identity or order details | Omit |

## 9. Human Oversight

The saved cutoff 0.1 starts the confirmation band. Among higher cutoffs in the published Part B Stage 2 sweep, 0.12 had the lowest classification cost at INR 5,681.44 per 1,000, with 1,056 false positives and 321 false negatives. It provides a more selective boundary for human calls. Volumes below use the held-out test set.

| Risk band | Probability range | Action | Test orders | Orders per 1,000 | Cost implication |
| --- | --- | --- | --- | --- | --- |
| Low | [0, 0.1) | No action | 1959 | 818.98 | 62 FN, INR 3,110.37/1,000 |
| Medium | [0.1, 0.12) | Proactive confirmation message | 87 | 36.3712 | 77 FP, INR 482.86/1,000 |
| High | [0.12, 1] | Human support call | 346 | 144.649 | 261 FP, INR 1,636.71/1,000 |

Cost estimates reflect INR 120 per missed cancellation and INR 15 per unnecessary flag. Message and call costs and intervention effectiveness are unknown. Staff should confirm intent with the customer and retain control over cancellation decisions.

## 10. Documentation and Reproducibility

- [ETA model card](../docs/model_card_eta.md)
- [Cancellation risk model card](../docs/model_card_cancel_risk.md)
- [Decisions and risk register](../docs/decisions.md)
- [Verification log](../docs/verification_log.md)
- [README and execution instructions](../README.md#part-e-serving-monitoring-and-responsible-ai)

## 11. Limitations and Conclusion

This is evaluation on one synthetic split with a local, sequential API workload. Live predictive quality, fairness, concurrent throughput and intervention costs require deployment evidence. The release gates evaluate the saved artifacts against the assignment criteria. Container execution and fairness investigation remain separate from those gate results.
