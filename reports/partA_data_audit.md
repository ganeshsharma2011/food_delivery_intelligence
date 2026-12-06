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
