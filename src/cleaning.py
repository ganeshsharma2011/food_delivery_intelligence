# ==================================================
# Script Name : cleaning.py
# Owner       : Ganesh Sharma
# Purpose     : Clean raw orders dataset in four ordered steps and audit counts
# Used In     : Part A data foundation and downstream modeling pipelines
# ==================================================

import os  # Helps us create output folders safely when needed
import numpy as np  # Gives us NaN values for missing weather entries
import pandas as pd  # Helps us read, clean, and validate table data


def load_orders():  # Loads the raw orders file while keeping text NA intact
    return pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])  # Reads CSV without auto-converting NA text


def count_missing_cells(df):  # Counts total missing cells across the four nullable columns
    cols = ["distance_km", "prep_time_min", "rider_load", "weather"]  # Lists columns that can have missing values
    return int(df[cols].isna().sum().sum())  # Sums missing cells across all four columns as an integer


def log_cleaning_step(logs, stage, df):  # Records row count and missing-cell count for one step
    if logs is not None:  # Logs counts only when a log list is provided
        logs.append((stage, len(df), count_missing_cells(df)))  # Saves stage name, row count, and missing count
    return df  # Returns the data frame so steps can run cleanly in order


def remove_duplicates(df):  # Removes exact duplicate rows while keeping the first copy
    cleaned = df.drop_duplicates(keep="first")  # Drops repeated rows and keeps the first occurrence
    return cleaned.reset_index(drop=True)  # Resets row numbering cleanly after removal


def standardize_text(df):  # Cleans spaces, city spelling, and text NA in weather
    out = df.copy()  # Makes a copy so the original table is not changed
    out["city"] = out["city"].str.strip().str.title().replace("Bangalore", "Bengaluru")  # Fixes city spaces, case, and spelling
    out["weather"] = out["weather"].str.strip().replace("NA", np.nan)  # Turns text NA in weather into real missing values
    return out  # Returns the data frame with standardised text


def parse_mixed_dates(series):  # Parses both timestamp formats separately with explicit rules
    text = series.astype(str).str.strip()  # Converts values to clean strings before parsing
    iso_dates = pd.to_datetime(text, format="%Y-%m-%d %H:%M", errors="coerce")  # Parses year-first timestamp strings
    dmy_dates = pd.to_datetime(text, format="%d/%m/%Y %H:%M", errors="coerce")  # Parses day-first timestamp strings
    return iso_dates.fillna(dmy_dates)  # Combines both parsed date series into one column


def convert_data_types(df):  # Converts order values to float and timestamps to datetime
    out = df.copy()  # Makes a copy so the input table is not altered directly
    clean_val = out["order_value_inr"].astype(str).str.replace("INR", "", regex=False)  # Removes INR prefix text from values
    out["order_value_inr"] = pd.to_numeric(clean_val.str.replace(",", "", regex=False).str.strip())  # Converts values to numeric float
    out["order_ts"] = parse_mixed_dates(out["order_ts"])  # Parses order timestamps using both explicit formats
    return out  # Returns the data frame with corrected column types


def remove_invalid_records(df):  # Removes rows with zero items or negative distances
    valid_items = df["items"] >= 1  # Keeps only orders with at least one item
    valid_dist = df["distance_km"].isna() | (df["distance_km"] > 0)  # Keeps positive distances and missing distance rows
    cleaned = df[valid_items & valid_dist].copy()  # Drops impossible rows while keeping extreme baskets intact
    return cleaned.reset_index(drop=True)  # Resets row numbering cleanly after filtering


def validate_values(df):  # Checks duplicate, city, item count, and distance rules
    assert df.duplicated().sum() == 0, "Duplicate rows still remain."  # Fails if any duplicate rows remain
    assert set(df["city"].unique()) == {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}, "Unexpected city values."  # Checks exact 5 cities
    assert (df["items"] >= 1).all(), "Found items less than 1."  # Ensures every order has at least 1 item
    assert (df["distance_km"].dropna() > 0).all(), "Found non-positive distance."  # Ensures available distances are positive


def validate_dates_and_types(df):  # Checks parsed timestamp window, numeric value type, and row count
    assert df["order_ts"].notna().all(), "Some timestamps failed to parse."  # Ensures every timestamp parsed cleanly
    assert (df["order_ts"] >= pd.Timestamp("2026-01-01 00:00")).all(), "Timestamp before window."  # Checks start date bound
    assert (df["order_ts"] <= pd.Timestamp("2026-04-30 23:59")).all(), "Timestamp after window."  # Checks end date bound
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr is not numeric."  # Ensures order value is numeric
    assert len(df) == 11960, f"Expected 11960 rows, got {len(df)}."  # Verifies expected cleaned row count


def validate_cleaned_data(df):  # Runs all validation checks on the cleaned orders table
    validate_values(df)  # Checks duplicates, city names, items, and distances
    validate_dates_and_types(df)  # Checks timestamps, numeric types, and final row count
    print(f"Validation passed. Cleaned row count: {len(df)}")  # Confirms all validation checks passed


def clean_orders(df, logs=None):  # Runs the four data cleaning steps in exact order
    df = log_cleaning_step(logs, "After duplicate removal", remove_duplicates(df))  # Step 1: remove exact duplicates
    df = log_cleaning_step(logs, "After text standardisation", standardize_text(df))  # Step 2: standardise text and NA
    df = log_cleaning_step(logs, "After type conversion", convert_data_types(df))  # Step 3: convert value and date types
    return log_cleaning_step(logs, "After invalid record removal", remove_invalid_records(df))  # Step 4: remove impossible rows


def build_report_lines(logs):  # Formats logged cleaning counts into a Markdown table
    header = ["# Zomato Order Intelligence Platform · Part A – Data Cleaning Report\n", "| Cleaning Stage | Rows | Missing Cells |", "|---|---:|---:|"]  # Creates report title and table header
    rows = [f"| {stage} | {count:,} | {missing:,} |" for stage, count, missing in logs]  # Converts each step record into a Markdown row
    return "\n".join(header + rows) + "\n"  # Joins all lines into one formatted Markdown string


def save_cleaning_report(logs):  # Saves the Markdown cleaning audit table to the reports folder
    os.makedirs("reports", exist_ok=True)  # Creates the reports directory if it does not exist yet
    with open("reports/partA_data_cleaning_report.md", "w", encoding="utf-8") as f:  # Opens the report file for writing
        f.write(build_report_lines(logs))  # Writes the Markdown table to disk


def save_outputs(cleaned_df, logs):  # Saves the cleaned dataset CSV and the cleaning report
    cleaned_df.to_csv("data/orders_cleaned.csv", index=False)  # Saves cleaned orders without changing raw data
    save_cleaning_report(logs)  # Writes the step-by-step audit report to disk
    print("Saved data/orders_cleaned.csv and reports/partA_data_cleaning_report.md")  # Prints a clear completion message


def compute_iqr_bounds(series):  # Computes Q1, Q3, IQR, and outlier fences from training values
    q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))  # Gets 25th and 75th percentiles from series
    iqr = q3 - q1  # Computes interquartile range as Q3 minus Q1
    return q1, q3, iqr, q1 - 1.5 * iqr, q3 + 1.5 * iqr  # Returns quartiles, IQR, lower fence, and upper fence


def apply_outlier_flag(df, low, high):  # Adds binary outlier flag column using fixed fences
    out = df.copy()  # Makes a copy so the input data frame stays unchanged
    mask = (out["order_value_inr"] < low) | (out["order_value_inr"] > high)  # Checks order values outside fences
    out["is_value_outlier"] = mask.astype(int)  # Stores 1 for outliers and 0 for normal orders
    return out  # Returns the data frame with the new flag column


def flag_outliers(train, test):  # Flags order_value_inr outliers using training-only IQR fences
    _, _, _, low, high = compute_iqr_bounds(train["order_value_inr"])  # Learns outlier fences from training data only
    train_out = apply_outlier_flag(train, low, high)  # Adds outlier flag column to training data
    test_out = apply_outlier_flag(test, low, high)  # Applies the same training fences to testing data
    print(f"Outliers flagged - train: {int(train_out['is_value_outlier'].sum())}, test: {int(test_out['is_value_outlier'].sum())}")  # Prints flagged counts
    return train_out, test_out  # Returns both flagged data frames without dropping any rows


def get_imputation_values(train):  # Computes numeric medians and weather mode from training data only
    num_cols = train.select_dtypes(include="number").columns  # Selects all numeric columns in training data
    medians = train[num_cols].median()  # Computes median of each numeric column from training data
    weather_mode = train["weather"].mode()[0]  # Finds most common weather category in training data
    return medians, weather_mode  # Returns training-derived medians and weather mode


def apply_imputation(df, medians, weather_mode):  # Fills missing numeric and weather cells using learned values
    out = df.copy()  # Makes a copy so the un-imputed data frame stays unchanged
    out[medians.index] = out[medians.index].fillna(medians)  # Fills missing numeric cells with training medians
    out["weather"] = out["weather"].fillna(weather_mode)  # Fills missing weather cells with training mode
    return out  # Returns the data frame with zero missing values


def impute_train_test(train, test):  # Imputes train and test missing values using training stats only
    medians, weather_mode = get_imputation_values(train)  # Learns medians and mode from training data only
    train_imp = apply_imputation(train, medians, weather_mode)  # Applies training imputation values to train data
    test_imp = apply_imputation(test, medians, weather_mode)  # Applies the same training values to test data
    assert train_imp.isna().sum().sum() == 0 and test_imp.isna().sum().sum() == 0, "Missing values remain!"  # Ensures zero missing values
    return train_imp, test_imp  # Returns both fully imputed data frames


def main():  # Runs loading, cleaning, validation, and saving end to end
    logs = []  # Creates an empty list to track counts across every step
    raw_df = log_cleaning_step(logs, "Raw dataset", load_orders())  # Loads raw orders and records initial counts
    cleaned_df = clean_orders(raw_df, logs)  # Runs all four cleaning steps in exact sequence
    validate_cleaned_data(cleaned_df)  # Checks all validation rules with assertions
    save_outputs(cleaned_df, logs)  # Writes cleaned CSV and Markdown cleaning report


if __name__ == "__main__":  # Runs main only when this script is started directly
    main()  # Executes the complete data cleaning process
