# Zomato Order Intelligence Platform · Part B – ETA Problem Framing and Feature Engineering

## 1. Objective
Prepare reliable, prediction-time features for estimating how many minutes a food order will take to reach the customer.

## 2. Business Problem
Unreliable delivery estimates can disappoint customers, increase support contacts, and reduce trust. The business goal is to provide realistic estimates using information available when the ETA is shown.

## 3. Machine Learning Problem
This is a supervised regression problem. The model will learn from historical orders with known delivery times and predict a continuous number of minutes for new orders.

## 4. Target and Evaluation
- **Target:** `delivery_time_min`, the actual delivery time in minutes. It is not an input feature.
- **Primary metric:** RMSE, which gives larger errors more weight.
- **Supporting metrics:** MAE (average absolute error in minutes) and R² (explained variation).
- **Baseline for Commit 7:** Predict the training-set average for every order, then compare its test RMSE with model RMSE. The model goal is at least a 30% reduction in test RMSE.
- Baseline scores and model comparisons are not calculated in Commit 6.

## 5. Data Used
- `data/train.csv`: 9,568 rows from the existing Part A split.
- `data/test.csv`: 2,392 rows from the existing Part A split.
- `data/restaurants.csv`: restaurant details joined by `restaurant_id`.
- The existing split is reused. Original files are not changed and test data is not used to calculate training statistics.

## 6. Feature Engineering
`build_features(df, freq_counts)` returns 19 features, with 14 numeric and 5 categorical features. It copies its input, so it does not change the original DataFrame.

### Time features
- `hour`: hour extracted from `order_ts`, including the two timestamp formats present in the data.
- `is_peak_hour`: 1 for hours 19, 20, and 21; otherwise 0.
- `hour_sin` and `hour_cos`: cyclical hour values calculated from `2 * pi * hour / 24`.

### Restaurant information and frequency
- A left join adds `cuisine`, `rating`, `avg_prep_min`, and `price_tier` from `restaurants.csv`.
- `restaurant_order_frequency` looks up each restaurant in counts made once from training data only. Unseen IDs receive 0; target values are never used.
- The training frequency dictionary contains 240 restaurant IDs.

### Interaction and distance groups
- `distance_rain_interaction` is `distance_km` multiplied by a rain flag. The observed `rain` and `heavy_rain` values count as rain; missing or unexpected weather values safely count as no rain.
- `distance_band` uses fixed boundaries for both data splits: Short (0–3 km), Medium (>3–7 km), and Long (>7 km). Missing or negative distances remain missing.

### Prediction features
`items`, `order_value_inr`, `distance_km`, `rider_load`, `promo_used`, `rating`, `avg_prep_min`, `price_tier`, `hour`, `is_peak_hour`, `hour_sin`, `hour_cos`, `restaurant_order_frequency`, `distance_rain_interaction`, `city`, `weather`, `payment_mode`, `cuisine`, `distance_band`

## 7. Leakage Register
| Column | Decision | Reason |
|---|---|---|
| `order_id` | Exclude | Identifier, not a useful ETA signal. |
| `customer_id` | Exclude | Identifier that is not needed to estimate this order's delivery time. |
| `restaurant_id` | Exclude as a raw column | Restaurant details and training-only frequency are used instead. |
| `order_ts` | Exclude as a raw column | Its usable hour information is represented by engineered time features. |
| `prep_time_min` | Exclude | Actual preparation time is not known when the initial ETA is displayed; historical `avg_prep_min` is used instead. |
| `rider_load` | Include | In this project it is an order-time field available when the ETA is calculated. |
| `cancelled` | Exclude | Outcome information is not appropriate for an ETA displayed before the order outcome. |
| `refund_issued` | Exclude | This information may only become available after an order outcome. |
| `delivery_time_min` | Exclude | This is the target and is only known after delivery. |
| `is_value_outlier` | Exclude | Part A audit flag, not an order-time prediction input. |

## 8. Validation Results
The feature checks run against the existing training and test data. A check is marked passed only after its assertion succeeds.

| Check | Result |
|---|---|
| Build features for the training data | Passed |
| Build features for the test data | Passed |
| Train and test feature columns and their order match | Passed |
| `delivery_time_min` is not a feature | Passed |
| `order_id`, `cancelled`, and `refund_issued` are not features | Passed |
| Restaurant counts use the training dictionary | Passed |
| An unseen restaurant receives frequency 0 | Passed |
| Hours 19, 20, and 21 are peak hours | Passed |
| Cyclical hour features are finite for valid timestamps | Passed |
| Rain interaction handles rainy, missing, and unexpected weather | Passed |
| Distance groups use the fixed 0–3, >3–7, and >7 km bands | Passed |
| Input DataFrames remain unchanged and output row counts match | Passed |

## 9. Summary
The modelling sections below use these shared features for training and evaluation.

## Commit 7 – ETA Prediction Modelling

### 1. ETA Business Problem and Target
The model estimates delivery time in minutes as a supervised regression task. The target is `delivery_time_min`; it is never an input feature.


### 2. Dataset and Validation Split
- Existing training rows: 9,568; development rows: 7,654; ETA validation rows: 1,914.
- Original Part A test rows: 2,392; they were kept separate until final model evaluation.
- One `train_test_split(test_size=0.2, random_state=42)` created the shared development and validation sets.


### 3. Feature Engineering Pipeline Integration
The saved pipeline begins with `build_features` inside a FunctionTransformer and embeds counts for 240 restaurant IDs. The counts use the full training CSV because they are target-independent. Imputation, scaling and one-hot encoding are fitted within each development CV fold or development fit, and refitted on all training rows for the selected model. The feature output has 19 columns (14 numeric and 5 categorical).


### 4. Baseline Results
The baseline predicts the development-training mean (53.877 minutes) for every ETA validation order. Validation RMSE: 14.309; MAE: 11.287; R²: -0.000.


### 5. Linear Regression Results
Validation RMSE: 5.423; MAE: 4.077; R²: 0.856; five-fold CV RMSE: 5.426 ± 0.178.

### 8. Linear Model Coefficient Interpretation
The three largest coefficients by absolute value are listed below. Numeric coefficients describe the change per scaled feature unit; categorical coefficients compare a category with its dropped baseline.
| Feature | Coefficient | Interpretation |
|---|---:|---|
| `cat__weather_heavy_rain` | 14.2722 | Difference from `clear`, the dropped baseline for `weather`. |
| `num__distance_km` | 11.0758 | Minutes per one scaled feature unit. |
| `cat__weather_rain` | 6.1432 | Difference from `clear`, the dropped baseline for `weather`. |


### 6. KNN Results and Selected k
The selected value of k is 11, which had the lowest mean five-fold CV RMSE with scaled numeric features. Its validation RMSE is 7.277, MAE is 5.605, and R² is 0.741.
| K | Mean CV RMSE |
|---:|---:|
| 3 | 8.181 |
| 5 | 7.705 |
| 7 | 7.547 |
| 9 | 7.475 |
| 11 | 7.422 |
| 13 | 7.439 |
| 15 | 7.438 |
| 17 | 7.448 |
| 19 | 7.472 |
| 21 | 7.485 |
| 23 | 7.501 |
| 25 | 7.519 |
| 27 | 7.548 |
| 29 | 7.560 |
| 31 | 7.567 |


### 7. Ridge, Lasso, and ElasticNet Results
| Model | Best Penalty | CV RMSE | Validation RMSE | Validation MAE | Validation R² |
|---|---:|---:|---:|---:|---:|
| Ridge | {'alpha': 1} | 5.426 ± 0.178 | 5.423 | 4.076 | 0.856 |
| Lasso | {'alpha': 0.01} | 5.422 ± 0.177 | 5.411 | 4.069 | 0.857 |
| ElasticNet | {'alpha': 0.01, 'l1_ratio': 0.9} | 5.424 ± 0.177 | 5.410 | 4.068 | 0.857 |

### Lasso and Ridge Coefficient Notes
Lasso uses L1 regularization and can set coefficients exactly to zero. Ridge uses L2 regularization and usually reduces coefficient sizes without making them exactly zero.

All three families searched alpha values `[0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000]`. ElasticNet also searched L1 ratios `[0.1, 0.5, 0.9]`. The [experiment log](../experiments/experiment_log.csv) lists five-fold mean and standard deviation of CV RMSE and shared validation RMSE for every combination.

The selected Lasso model has 8 coefficients equal to zero. Zero-valued coefficients: `num__items`, `num__hour`, `num__hour_sin`, `num__restaurant_order_frequency`, `cat__city_Pune`, `cat__payment_mode_cod`, `cat__cuisine_North Indian`, `cat__cuisine_Pizza`.
For a one-hot feature, a zero coefficient means the fitted model estimates no difference from that feature's dropped baseline category.


### 9. Linear Design-Matrix Rank Check
The full-training design matrix has 9,568 rows and 31 columns including the intercept. Rank is 31/31, so the columns are linearly independent. This diagnostic uses only training data and does not supply preprocessing to cross-validation or the development fits.


### 10. Random Forest Results and OOB Comparison
Validation RMSE: 5.789; MAE: 4.413; R²: 0.836; five-fold CV RMSE: 5.930 ± 0.150.
OOB R²: 0.837; estimators: 140; maximum depth: 12; minimum leaf size: 3.
OOB R² uses development rows left out of individual bootstrap samples. Validation R² uses the separate 20% holdout. Validation R² minus OOB R² is -0.0007, which shows how closely the two estimates agree on this split.


### 11. Random Forest Feature Importance
Impurity-based importance:
| Feature | Importance |
|---|---:|
| `num__distance_km` | 0.660515 |
| `num__avg_prep_min` | 0.128441 |
| `num__distance_rain_interaction` | 0.057382 |
| `num__rider_load` | 0.031171 |
| `num__is_peak_hour` | 0.023451 |

Permutation importance:
| Feature | Importance |
|---|---:|
| `num__distance_km` | 9.862894 |
| `num__avg_prep_min` | 2.890794 |
| `num__distance_rain_interaction` | 1.407781 |
| `num__rider_load` | 0.733793 |
| `num__is_peak_hour` | 0.701091 |

The methods can disagree because split-based importance measures tree impurity reduction, while permutation importance measures the change in validation error after shuffling a feature.


### 12. XGBoost Results and Best Iteration
Best iteration: 153; validation RMSE: 5.523; MAE: 4.176; R²: 0.851; five-fold CV RMSE: 5.595 ± 0.169.
Parameters: `{"colsample_bytree": 0.8, "learning_rate": 0.05, "max_depth": 5, "n_estimators": 154, "n_jobs": 1, "objective": "reg:squarederror", "random_state": 42, "subsample": 0.8}`. Early stopping used only the shared ETA validation set, not any cross-validation estimator.


### 13. Grid Search and Randomized Search
Exhaustive Ridge GridSearchCV: 8 configurations; best parameters `{'model__alpha': 1}`; best mean CV RMSE 5.426.
Random Forest RandomizedSearchCV: 20 distinct configurations; best parameters `{'model__max_depth': 12, 'model__max_features': 1.0, 'model__min_samples_leaf': 3, 'model__n_estimators': 140}`; best mean CV RMSE 5.930.
Both searches used only the 80% development data and the shared shuffled five-fold cross-validation.


### 14. Model Comparison
| Model | CV RMSE | Validation RMSE | Validation MAE | Validation R² |
|---|---:|---:|---:|---:|
| Baseline | 14.619 | 14.309 | 11.287 | -0.000 |
| Linear Regression | 5.426 | 5.423 | 4.077 | 0.856 |
| KNN | 7.422 | 7.277 | 5.605 | 0.741 |
| Ridge | 5.426 | 5.423 | 4.076 | 0.856 |
| Lasso | 5.422 | 5.411 | 4.069 | 0.857 |
| ElasticNet | 5.424 | 5.410 | 4.068 | 0.857 |
| Random Forest | 5.930 | 5.789 | 4.413 | 0.836 |
| XGBoost | 5.595 | 5.523 | 4.176 | 0.851 |

### 15. Experiment Tracking and Data Version
The experiment log has 79 rows and the exact requested columns. Training CSV SHA-256: `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`. Exactly one `FINAL` row contains test metrics; every other row has empty test metric fields.


### 16. Final Selected Model
Selected model: **ElasticNet** with parameters `{"alpha": 0.01, "l1_ratio": 0.9}`. It was chosen using development cross-validation and ETA validation RMSE/MAE only; test results did not influence selection.


### 17. Final Test Metrics
The selected full-training pipeline achieved test RMSE 5.580645 min, MAE 4.150826 min, and R² 0.856834.
The reporting baseline predicts the full-training mean of 53.916607 min and has test RMSE 14.749624 min. The model reduced RMSE by 62.16% (met the 30% target). Test results are used for final reporting.


### 18. Test Residual Analysis
Residual is actual delivery time minus predicted delivery time. Mean residual is 0.008928 min, sample residual standard deviation (ddof=1) is 5.581804 min, test RMSE is 5.581 min, and test MAE is 4.151 min.


### 19. Test RMSE by City
| City | Number of Orders | RMSE |
|---|---:|---:|
| Bengaluru | 518 | 5.287 |
| Delhi | 450 | 5.480 |
| Hyderabad | 426 | 5.436 |
| Mumbai | 525 | 5.424 |
| Pune | 473 | 6.249 |


### 20. Test RMSE by Distance
Fixed boundaries are Short (0–3 km), Medium (>3–7 km), and Long (>7 km); missing distances are reported separately.
| Distance Group | Number of Orders | RMSE | Residual Standard Deviation |
|---|---:|---:|---:|
| Short | 950 | 4.353 | 4.354 |
| Medium | 1021 | 4.964 | 4.957 |
| Long | 330 | 6.309 | 6.313 |
| Distance Missing | 91 | 14.141 | 14.142 |


### 21. Business Interpretation and Limitations
A typical ETA prediction is approximately 4.15 minutes away from the actual delivery time. The least reliable distance segment is Distance Missing (RMSE 14.14 minutes); error spread increased with distance.

Show a wider ETA window for the segments with larger errors, especially when distance is missing. The model learns from historical records and may be less reliable when weather, traffic, rider availability, or restaurant operations change. Orders in the least reliable segment have larger observed errors, which limits the precision of an ETA for those orders.


### Saved Model Pipeline
File: `models/eta_pipeline.joblib`. Size: 3,397 bytes (limit 25 MB). SHA-256: `2a1dee42edfd10018ab81078994a106881178c8925c52780b6f3f3d04a74d395`.

During the audit, the existing artifact loaded successfully and matched a fresh in-memory refit on its first five test predictions (maximum absolute difference 0 min). The fresh refit also matched its own reload from a temporary joblib file on those rows (maximum absolute difference 0 min). The existing artifact was preserved.

Joblib files can execute code when loaded. Load model files only from trusted sources.


### Audit reproduction evidence

The audit retained the existing five-fold CV results and refit all 70 configurations with previously missing validation scores, plus the eight family winners needed to reproduce validation diagnostics. Each fit used the original development rows. The independently refit ElasticNet winner reproduced the FINAL pre-refit validation RMSE and the preserved artifact supplied the reported test predictions.
