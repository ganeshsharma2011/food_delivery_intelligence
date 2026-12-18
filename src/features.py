# ==================================================  # Marks the start of the required script header
# Script Name : features.py  # Names this feature engineering module
# Owner       : Ganesh Sharma  # Identifies the project owner
# Purpose     : Build and validate leak-free food delivery ETA features  # Summarizes the module's job
# Used In     : Part B Commit 6 and later ETA pipelines  # Shows where the module is used
# ==================================================  # Marks the end of the required script header

import os  # Helps create and locate the report file
import numpy as np  # Calculates cyclical time features and checks numeric results
import pandas as pd  # Reads, joins, and transforms order data

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Finds the project folder
RESTAURANTS_PATH = os.path.join(ROOT_DIR, "data", "restaurants.csv")  # Points to restaurant details
RESTAURANT_FEATURES = ["cuisine", "rating", "avg_prep_min", "price_tier"]  # Lists restaurant details available at ETA time
TIMESTAMP_FORMATS = ["%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M"]  # Covers both known date layouts
DISTANCE_BINS = [0, 3, 7, np.inf]  # Sets fixed distance boundaries shared by train and test
DISTANCE_LABELS = ["Short", "Medium", "Long"]  # Names the distance groups
NUMERIC_FEATURES = [  # Starts the ordered numeric feature list
    "items", "order_value_inr", "distance_km", "rider_load", "promo_used",  # Includes order-time numeric details
    "rating", "avg_prep_min", "price_tier", "hour", "is_peak_hour",  # Includes restaurant and hour features
    "hour_sin", "hour_cos", "restaurant_order_frequency", "distance_rain_interaction",  # Includes engineered numeric features
]  # Ends the numeric feature list
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]  # Lists text features for later encoding
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES  # Fixes the output column order
EXCLUDED_COLUMNS = [  # Starts the list of columns that must not reach an ETA model
    "order_id", "customer_id", "restaurant_id", "order_ts", "prep_time_min",  # Excludes identifiers, raw time, and actual prep
    "delivery_time_min", "cancelled", "refund_issued", "is_value_outlier",  # Excludes target and post-order or audit fields
]  # Ends the excluded column list

REPORT_TEMPLATE = (  # Holds the report text with values filled in after validation
    """# Zomato Order Intelligence Platform · Part B – ETA Problem Framing and Feature Engineering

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
- `data/train.csv`: {train_rows:,} rows from the existing Part A split.
- `data/test.csv`: {test_rows:,} rows from the existing Part A split.
- `data/restaurants.csv`: restaurant details joined by `restaurant_id`.
- The existing split is reused. Original files are not changed and test data is not used to calculate training statistics.

## 6. Feature Engineering
`build_features(df, freq_counts)` returns {feature_count} features, with {numeric_count} numeric and {categorical_count} categorical features. It copies its input, so it does not change the original DataFrame.

### Time features
- `hour`: hour extracted from `order_ts`, including the two timestamp formats present in the data.
- `is_peak_hour`: 1 for hours 19, 20, and 21; otherwise 0.
- `hour_sin` and `hour_cos`: cyclical hour values calculated from `2 * pi * hour / 24`.

### Restaurant information and frequency
- A left join adds `cuisine`, `rating`, `avg_prep_min`, and `price_tier` from `restaurants.csv`.
- `restaurant_order_frequency` looks up each restaurant in counts made once from training data only. Unseen IDs receive 0; target values are never used.
- The training frequency dictionary contains {restaurant_count} restaurant IDs.

### Interaction and distance groups
- `distance_rain_interaction` is `distance_km` multiplied by a rain flag. The observed `rain` and `heavy_rain` values count as rain; missing or unexpected weather values safely count as no rain.
- `distance_band` uses fixed boundaries for both data splits: Short (0–3 km), Medium (>3–7 km), and Long (>7 km). Missing or negative distances remain missing.

### Prediction features
{feature_names}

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
"""  # Ends the report template text
)  # Completes the report template assignment


def compute_restaurant_freq(train_df):  # Counts restaurant orders using training rows only
    return train_df["restaurant_id"].value_counts().to_dict()  # Returns counts for reuse on both data splits


def parse_order_timestamps(df):  # Reads the supported timestamp formats found in project data
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")  # Starts with an empty result for every row
    for date_format in TIMESTAMP_FORMATS:  # Tries each known timestamp layout
        parsed = parsed.fillna(pd.to_datetime(df["order_ts"], format=date_format, errors="coerce"))  # Fills values parsed in this format
    return parsed  # Returns parsed dates and leaves invalid values missing


def join_restaurant_data(df):  # Adds restaurant fields without creating duplicate columns
    missing = [name for name in RESTAURANT_FEATURES if name not in df.columns]  # Finds fields not already supplied
    if not missing:  # Checks whether every restaurant field is present
        return df  # Avoids a redundant join
    return df.merge(load_restaurant_data(missing), on="restaurant_id", how="left")  # Keeps every order in a left join


def load_restaurant_data(missing):  # Reads only the restaurant fields that are not already present
    return pd.read_csv(RESTAURANTS_PATH)[["restaurant_id"] + missing]  # Loads the required restaurant columns


def add_hour_feature(df):  # Extracts order hour for downstream features
    df["hour"] = parse_order_timestamps(df).dt.hour  # Adds hour values from the order timestamp
    return df  # Returns the updated copy


def add_peak_hour_feature(df):  # Marks the requested evening peak period
    df["is_peak_hour"] = df["hour"].between(19, 21).astype(int)  # Marks hours 19 through 21 inclusive
    return df  # Returns the updated copy


def add_cyclical_hour_features(df):  # Encodes hour as a repeating clock cycle
    angle = 2 * np.pi * df["hour"] / 24  # Converts each hour to its angle on a 24-hour clock
    df["hour_sin"] = np.sin(angle)  # Adds the sine part of the cyclical encoding
    df["hour_cos"] = np.cos(angle)  # Adds the cosine part of the cyclical encoding
    return df  # Returns the updated copy


def add_time_features(df):  # Adds all time-related ETA features in a clear sequence
    df = add_hour_feature(df)  # Extracts the hour first
    df = add_peak_hour_feature(df)  # Adds the peak-hour flag
    return add_cyclical_hour_features(df)  # Adds cyclical hour values


def add_restaurant_frequency(df, freq_counts):  # Adds counts learned from training orders
    values = df["restaurant_id"].map(freq_counts).fillna(0).astype(float)  # Uses zero for restaurants not seen in training
    df["restaurant_order_frequency"] = values  # Stores the training-only count as a feature
    return df  # Returns the updated copy


def add_rain_interaction(df):  # Adds the distance effect for known rainy weather
    rain = df["weather"].isin(["rain", "heavy_rain"]).astype(int)  # Treats missing and unknown weather as not rainy
    df["distance_rain_interaction"] = df["distance_km"] * rain  # Combines distance with the rain flag
    return df  # Returns the updated copy


def add_distance_band(df):  # Groups distance using the same fixed boundaries for all data
    df["distance_band"] = pd.cut(df["distance_km"], bins=DISTANCE_BINS, labels=DISTANCE_LABELS, include_lowest=True).astype(object)  # Creates Short, Medium, and Long groups
    return df  # Returns the updated copy


def add_domain_features(df, freq_counts):  # Adds restaurant and distance-related features
    df = add_restaurant_frequency(df, freq_counts)  # Adds training-only restaurant counts
    df = add_rain_interaction(df)  # Adds the distance-by-rain interaction
    return add_distance_band(df)  # Adds fixed distance groups


def select_feature_columns(df):  # Keeps only approved features in a stable order
    return df[FEATURE_COLUMNS].copy()  # Drops the target, raw IDs, timestamps, and outcome fields


def build_features(df, freq_counts):  # Builds prediction-time features without changing the input
    out = join_restaurant_data(df.copy())  # Copies orders and adds restaurant information
    out = add_time_features(out)  # Adds hour, peak, and cyclical features
    out = add_domain_features(out, freq_counts)  # Adds frequency, interaction, and distance groups
    return select_feature_columns(out)  # Returns only the ordered feature columns


def check_output_columns(x_train, x_test):  # Checks the feature outputs and leakage exclusions
    assert list(x_train.columns) == list(x_test.columns) == FEATURE_COLUMNS, "Train/test feature columns differ."  # Checks exact ordered columns
    assert "delivery_time_min" not in x_train.columns, "The target must not be a feature."  # Checks target exclusion
    assert all(name not in x_train.columns for name in EXCLUDED_COLUMNS), "An excluded column reached the features."  # Checks the leakage register
    assert len(x_train) > 0 and len(x_test) > 0, "Feature outputs must contain rows."  # Checks that both splits were processed


def check_frequency_features(train_df, x_train, freq_counts):  # Checks known and unseen restaurant counts
    restaurant_id = train_df["restaurant_id"].iloc[0]  # Selects a restaurant present in the training data
    assert x_train["restaurant_order_frequency"].iloc[0] == freq_counts[restaurant_id], "Training frequency lookup failed."  # Checks its learned count
    unseen = train_df.iloc[[0]].copy().assign(restaurant_id=-1)  # Makes a row with an unseen restaurant ID
    assert build_features(unseen, freq_counts)["restaurant_order_frequency"].iloc[0] == 0, "Unseen restaurant must map to zero."  # Checks the safe fallback


def make_time_sample(train_df):  # Creates rows with known clock hours for validation
    return train_df.iloc[[0, 0, 0, 0]].copy().assign(order_ts=["2026-01-01 19:00", "2026-01-01 20:00", "2026-01-01 21:00", "2026-01-01 22:00"])  # Sets the check hours


def check_time_features(train_df, freq_counts):  # Checks peak-hour and cyclical feature behavior
    result = build_features(make_time_sample(train_df), freq_counts)  # Builds features for the known-time rows
    assert result["hour"].tolist() == [19, 20, 21, 22], "Timestamp hour extraction failed."  # Checks hour extraction
    assert result["is_peak_hour"].tolist() == [1, 1, 1, 0], "Peak-hour values are incorrect."  # Checks inclusive peak boundaries
    assert np.isfinite(result[["hour_sin", "hour_cos"]].to_numpy()).all(), "Valid hours must have finite cyclical values."  # Checks valid cyclical outputs


def make_domain_sample(train_df):  # Creates known distance and weather values for validation
    return train_df.iloc[[0, 0, 0, 0, 0]].copy().assign(distance_km=[0, 3, 7, 18, -1], weather=["rain", "heavy_rain", "clear", "storm", np.nan])  # Covers boundaries and unusual weather


def check_domain_features(train_df, freq_counts):  # Checks rain handling and fixed distance groups
    result = build_features(make_domain_sample(train_df), freq_counts)  # Builds features for the controlled examples
    assert result["distance_rain_interaction"].tolist() == [0, 3, 0, 0, 0], "Rain interaction handling failed."  # Checks rain and non-rain values
    assert result["distance_band"].tolist()[:4] == ["Short", "Short", "Medium", "Long"], "Distance group boundaries are incorrect."  # Checks fixed bands
    assert pd.isna(result["distance_band"].iloc[4]), "Negative distances should remain missing."  # Checks invalid distance handling


def check_special_cases(train_df, x_train, freq_counts):  # Runs the focused feature edge-case checks
    check_frequency_features(train_df, x_train, freq_counts)  # Checks training counts and unseen IDs
    check_time_features(train_df, freq_counts)  # Checks peak hours and cyclical values
    check_domain_features(train_df, freq_counts)  # Checks rain interactions and fixed distance groups


def check_input_unchanged(train_df, train_copy, test_df, test_copy):  # Confirms feature building did not change either input
    assert train_df.equals(train_copy), "Feature building changed the training input."  # Checks the training DataFrame
    assert test_df.equals(test_copy), "Feature building changed the test input."  # Checks the test DataFrame


def copy_split_data(train_df, test_df):  # Saves exact split copies for the non-mutation check
    return train_df.copy(deep=True), test_df.copy(deep=True)  # Returns independent copies


def check_split_results(train_df, test_df, copies, x_train, x_test):  # Checks output columns and original inputs
    check_output_columns(x_train, x_test)  # Checks matching columns and leakage exclusions
    assert len(x_train) == len(train_df) and len(x_test) == len(test_df), "Feature building changed row counts."  # Checks left joins keep all orders
    check_input_unchanged(train_df, copies[0], test_df, copies[1])  # Checks both original inputs


def build_and_check_split(train_df, test_df, freq_counts):  # Builds both outputs and checks that inputs stay unchanged
    copies = copy_split_data(train_df, test_df)  # Saves exact copies for comparison
    x_train, x_test = build_features(train_df, freq_counts), build_features(test_df, freq_counts)  # Builds both feature tables
    check_split_results(train_df, test_df, copies, x_train, x_test)  # Checks both outputs and original inputs
    return x_train, x_test  # Returns the checked feature tables


def validate_feature_outputs(train_df, test_df, freq_counts):  # Runs all focused Commit 6 feature checks
    x_train, x_test = build_and_check_split(train_df, test_df, freq_counts)  # Builds and checks both project splits
    check_special_cases(train_df, x_train, freq_counts)  # Checks frequency, time, weather, and distance behavior
    print(f"All 12 feature validation checks passed: train={x_train.shape}, test={x_test.shape}")  # Reports successful assertions
    return x_train, x_test  # Returns outputs for the report and later work


def build_eta_framing_report(train_df, test_df, x_train, freq_counts):  # Fills report values from the verified run
    return REPORT_TEMPLATE.format(train_rows=len(train_df), test_rows=len(test_df), feature_count=len(x_train.columns), numeric_count=len(NUMERIC_FEATURES), categorical_count=len(CATEGORICAL_FEATURES), restaurant_count=len(freq_counts), feature_names=", ".join(f"`{name}`" for name in FEATURE_COLUMNS))  # Adds observed rows and feature counts


def load_split_data():  # Reads the existing train and test splits without creating another split
    train_df = pd.read_csv(os.path.join(ROOT_DIR, "data", "train.csv"))  # Reads the training data
    test_df = pd.read_csv(os.path.join(ROOT_DIR, "data", "test.csv"))  # Reads the test data
    return train_df, test_df  # Returns both unchanged input tables


def main():  # Runs feature engineering checks
    train_df, test_df = load_split_data()  # Reads the existing Part A splits
    freq_counts = compute_restaurant_freq(train_df)  # Learns restaurant counts from training data only
    validate_feature_outputs(train_df, test_df, freq_counts)
    print("ETA feature checks passed.")


if __name__ == "__main__":  # Runs the workflow only when this file is executed directly
    main()  # Starts feature engineering validation and report creation
