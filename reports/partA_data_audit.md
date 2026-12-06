# Part A – Data Audit Report

# Part A – Data Cleaning Report

| Cleaning Stage | Rows | Missing Cells |
|---|---:|---:|
| Raw dataset | 12,400 | 1,245 |
| After duplicate removal | 12,000 | 1,200 |
| After text standardisation | 12,000 | 1,440 |
| After type conversion | 12,000 | 1,440 |
| After invalid record removal | 11,960 | 1,437 |


## 1. Validation Results
- Cleaned rows: 11,960 | Duplicates: 0
- Cities: Bengaluru, Delhi, Hyderabad, Mumbai, Pune
- Timestamp range: 2026-01-01 11:03:00 to 2026-04-30 23:04:00
- Numeric order_value_inr: True | Items >= 1: True | Positive distance: True


## 2. Train-Test Split
| Dataset | Expected Rows | Actual Rows |
|---|---:|---:|
| Cleaned | 11,960 | 11,960 |
| Train (80%) | 9,568 | 9,568 |
| Test (20%) | 2,392 | 2,392 |


## 3. Outlier Results (Training-Only IQR)
- Q1: 404.00 | Q3: 1066.00 | IQR: 662.00
- Lower fence: -589.00 | Upper fence: 2059.00
- Flagged rows: train=124, test=30 (fences learned from training data only; rows kept)


## 4. Imputation Results (Training-Only)
- Numeric medians: distance_km: 3.56, prep_time_min: 18.20, rider_load: 2.00
- Weather mode: clear
- Missing cells before imputation: train=1148, test=289
- Missing cells after imputation: train_imputed=0, test_imputed=0


## 5a. City and Weather Analysis (Training Only)

| city | weather | mean_delivery_time | order_count | cancel_rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.683 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.418 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.063 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.051 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

## 5b. City-wise Delayed Orders (>60 min)

| city | total_orders | delayed_orders | pct_above_60 |
| --- | --- | --- | --- |
| Bengaluru | 1892 | 573 | 30.2854 |
| Delhi | 1862 | 572 | 30.7197 |
| Hyderabad | 1733 | 506 | 29.1979 |
| Mumbai | 2119 | 638 | 30.1085 |
| Pune | 1962 | 589 | 30.0204 |


## 5c. NumPy 5x3 Mean Delivery Time Matrix

| city | clear | heavy_rain | rain |
| --- | --- | --- | --- |
| Bengaluru | 51.683 | 65.6164 | 57.9879 |
| Delhi | 51.3877 | 64.7141 | 57.2132 |
| Hyderabad | 51.418 | 65.8387 | 56.6504 |
| Mumbai | 51.4955 | 64.6113 | 58.1499 |
| Pune | 51.6214 | 67.6938 | 57.2152 |

- NumPy vs Pandas max absolute difference: `1.07e-13` (within `1e-6`)

## 5d. Skewness Before and After log1p

| feature | original_skew | log1p_skew | change |
| --- | --- | --- | --- |
| delivery_time_min | 0.7173 | -0.073 | -0.7903 |
| order_value_inr | 10.5778 | 0.6741 | -9.9037 |


## 5e. Top 3 Correlations with delivery_time_min

| feature | correlation |
| --- | --- |
| distance_km | 0.782 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.331 |


## 5f. Data Quality Assessment (Raw Orders)

| Dimension | Defect | Affected Rows | Cleaning Step |
| --- | --- | --- | --- |
| Accuracy | Impossible item counts and negative distances | 40 | Step 4 |
| Completeness | Missing values and text NA | 1432 | Steps 1-2 |
| Consistency | Date formats, city spelling/case, text order values | 4574 | Steps 2-3 |
| Timeliness | Timestamps outside 2026-01-01 to 2026-04-30 window | 0 | Step 3 / validation |
