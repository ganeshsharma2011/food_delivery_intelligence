# Zomato Order Intelligence Platform · Part B – Cancellation Risk Prediction

## 1. Framing and imbalance diagnostics
The positive class is `cancelled=1`. Training has 626 cancellations and 8,942 completed orders. Test has 157 cancellations and 2,235 completed orders.

The never-cancelled dummy classifier accuracy is 0.9344. The no-skill PR-AUC is the positive rate of 0.0654. Accuracy hides missed cancellations, and ROC-AUC can look strong while giving little information about the rare positive class. PR-AUC directly measures precision and recall for cancellations.

## 2. Leakage audit with evidence
| Model | Features | Test ROC-AUC |
|---|---|---:|
| Logistic Regression with leakage | Includes `refund_issued` and `delivery_time_min` | 0.9979 |
| Leak-free Logistic Regression | Order-time features only | 0.8054 |

The diagnostic logistic fits were rerun on the original split. The leaky fit was evaluated in memory and discarded. The difference is 0.1925. Refund and delivery duration are post-order outcomes and must not be available to an order-time model. `prep_time_min` is excluded under the Stage 1 availability decision, while `rider_load` is retained as an order-time field to verify in production.

| Column | Decision | Reason |
|---|---|---|
| `order_id` | Exclude | Identifier, not useful at order time |
| `cancelled` | Target | Positive cancellation outcome |
| `refund_issued` | Exclude | Generated after cancellation or order processing |
| `delivery_time_min` | Exclude | Known only after delivery |
| `prep_time_min` | Exclude | Documented unavailable at early prediction time |
| `rider_load` | Include with verification | Treated as order-time by the project workflow |

## 3. Logistic regression
Default-threshold test confusion matrix: TN=2229, FP=6, FN=144, TP=13. Precision=0.6842, recall=0.0828, F1=0.1477.

Hand-computed values from the confusion cells are precision=0.6842, recall=0.0828, F1=0.1477. The assertions match the library values.

Class-weighted test confusion matrix: TN=1656, FP=579, FN=41, TP=116. Precision=0.1669, recall=0.7389, F1=0.2723. The model uses `class_weight="balanced"`.

Five test orders show class prediction and probability separately:

| Test probability | Class label |
| --- | --- |
| 0.019346 | 0 |
| 0.206257 | 0 |
| 0.011092 | 0 |
| 0.007456 | 0 |
| 0.529921 | 1 |

## 4. Cross-validation resampling
The same shuffled stratified five-fold object uses `random_state=42` for every approach. SMOTE is inside `imblearn.pipeline.Pipeline` between preprocessing and logistic regression, so it sees only each fold's training partition.

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | PR-AUC Std |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.4996 | 0.0479 | 0.0869 | 0.2635 | 0.7799 | 0.0344 |
| Weighted Logistic Regression | 0.1531 | 0.6870 | 0.2503 | 0.2497 | 0.7775 | 0.0299 |
| Logistic Regression + SMOTE | 0.1558 | 0.6982 | 0.2547 | 0.2501 | 0.7755 | 0.0300 |
| Weighted Random Forest | 0.4324 | 0.0895 | 0.1470 | 0.2413 | 0.7621 | 0.0280 |
| Weighted XGBoost | 0.1794 | 0.5799 | 0.2737 | 0.2459 | 0.7649 | 0.0222 |

The two highest means differ by less than one fold standard deviation; the result is a near-tie and the stated PR-AUC criterion still selects the winner.

Selected approach: **Logistic Regression**.

## 5. Interpretable tree and pruning
Full unpruned tree PR-AUC: training=1.0000, test=0.0804.
Pruned tree PR-AUC: training=0.2136, test=0.2102.

Hand root Gini impurity: 0.122291609574. Library root impurity: 0.122291609574. The assertion difference is at most 1e-9.

Pruned tree rules (depth at most 4):

```text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- num__order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- num__order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.27
|   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.27
|   |   |   |--- cat__cuisine_Pizza <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cat__cuisine_Pizza >  0.50
|   |   |   |   |--- class: 0

```

## 6. Threshold tuning
Out-of-fold probabilities on training rows select the threshold. The sweep covers 0.05 through 0.95 in steps of 0.01. The audit repeated the five-fold out-of-fold run for the selected logistic model and checked all 91 cutoffs.

| Threshold | TN | FP | FN | TP | Cost per 1,000 | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 7544 | 1398 | 275 | 351 | 5640.68 | 0.2007 | 0.5607 |
| 0.12 | 7886 | 1056 | 321 | 305 | 5681.44 | 0.2241 | 0.4872 |
| 0.09 | 7319 | 1623 | 252 | 374 | 5704.95 | 0.1873 | 0.5974 |
| 0.11 | 7721 | 1221 | 303 | 323 | 5714.36 | 0.2092 | 0.5160 |
| 0.13 | 8005 | 937 | 339 | 287 | 5720.63 | 0.2345 | 0.4585 |

Selected threshold: 0.10. Test cost at it: INR 5229.93 per 1,000 orders, with precision=0.2194, recall=0.6051. Test cost at 0.50: INR 7261.71 per 1,000 orders.

Chosen-threshold confusion matrix: TN=1897, FP=338, FN=62, TP=95.

## 7. Final test evaluation
Chosen threshold: 0.10. Accuracy=0.8328, precision=0.2194, recall=0.6051, F1=0.3220, ROC-AUC=0.8054, PR-AUC=0.3374.

At threshold 0.50: accuracy=0.9373, precision=0.6842, recall=0.0828, F1=0.1477, cost per 1,000=INR 7261.71.
At threshold 0.50, the confusion matrix is TN=2229, FP=6, FN=144, TP=13.

Classification report:

```text
              precision    recall  f1-score   support

   Completed       0.97      0.85      0.90      2235
   Cancelled       0.22      0.61      0.32       157

    accuracy                           0.83      2392
   macro avg       0.59      0.73      0.61      2392
weighted avg       0.92      0.83      0.87      2392

```

### Explanation with SHAP

The diagnostic XGBoost model supplies the global importance and raw-margin explanations. The selected model is `LogisticRegression`. Its probabilities and flags are shown separately from the diagnostic XGBoost probabilities and explanations. Operational flags use the selected model’s saved cutoff of 0.10. The three examples have the highest, middle and lowest XGBoost probabilities. Base margin plus all SHAP contributions matched each raw margin within 1e-4.

| Feature | Mean absolute SHAP |
| --- | --- |
| num__rider_load | 0.48623523116111755 |
| num__distance_km | 0.46703290939331055 |
| num__order_value_inr | 0.4280974268913269 |
| cat__payment_mode_cod | 0.3994138836860657 |
| num__promo_used | 0.24896201491355896 |

| Order | XGBoost probability | Base margin | XGBoost raw margin | Base + all SHAP | Absolute error | Top three signed tree contributions | Selected model probability | Operational flag | Explanation of tree prediction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Test index 2315 | 0.9453 | -0.00047 | 2.84942 | 2.84942 | 1.67e-06 | num__distance_km:+0.95269, cat__weather_heavy_rain:+0.75729, cat__payment_mode_cod:+0.48821 | 0.7376 | 1 | The order’s distance km raised the tree model’s estimated cancellation risk more than any other feature. |
| Test index 921 | 0.2558 | -0.00047 | -1.06767 | -1.06767 | 1.19e-07 | cat__payment_mode_cod:-0.35458, num__rider_load:-0.23165, num__order_value_inr:-0.15532 | 0.0289 | 0 | The order’s payment mode cod lowered the tree model’s estimated cancellation risk more than any other feature. |
| Test index 1431 | 0.0043 | -0.00047 | -5.44853 | -5.44853 | 9.54e-07 | num__rider_load:-1.35278, num__avg_prep_min:-1.09670, num__promo_used:-0.90277 | 0.0062 | 0 | The order’s rider load lowered the tree model’s estimated cancellation risk more than any other feature. |

## 8. Saved artifacts
Pipeline: `models/cancel_pipeline.joblib`; size: 3531 bytes (0.003 MB); SHA-256: `7ac33cd48dcfc4cfa15ce1b9e8270517edbce37654f14923bb338302b911c630`.
Threshold: `models/cancel_threshold.json`.

The saved pipeline reloads and has been verified with training-sample probability and class predictions.
