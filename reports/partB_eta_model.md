# Part B – ETA Problem Framing and Feature Engineering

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
Commit 6 prepares and checks ETA features only. It does not fit preprocessing steps, train or tune models, create a new split, or calculate baseline scores. Modelling and baseline evaluation are reserved for Commit 7.
