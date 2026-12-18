# ==================================================
# Script Name : data_audit.py
# Owner       : Ganesh Sharma
# Purpose     : Validate cleaned orders, split 80:20, flag outliers, impute, and audit
# Used In     : Part A Commit 3 data validation and train-test split pipeline
# ==================================================

import os  # Helps us create folders and check saved file existence
import sys  # Lets us add the project root folder to Python's search path
import pandas as pd  # Helps us load, inspect, and save tabular CSV files
from sklearn.model_selection import train_test_split  # Creates the stratified 80:20 train-test split

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Finds the project root directory
if ROOT_DIR not in sys.path:  # Checks if project root is missing from import paths
    sys.path.insert(0, ROOT_DIR)  # Adds project root so src imports work when run directly

from src.cleaning import (  # Imports cleaning, validation, outlier, and imputation helpers
    compute_iqr_bounds,  # Computes Q1, Q3, IQR, and outlier fences from training data
    count_missing_cells,
    flag_outliers,  # Flags order_value_inr outliers using training-only fences
    get_imputation_values,  # Learns numeric medians and weather mode from training data
    impute_train_test,  # Imputes missing values in train and test using training stats
    validate_dates_and_types,  # Checks timestamp range, numeric value type, and row count
    validate_values,  # Checks duplicates, city values, items, and distances
)  # Ends imports from src.cleaning


def load_cleaned_data():  # Loads the cleaned orders CSV produced by src/cleaning.py
    df = pd.read_csv("data/orders_cleaned.csv", parse_dates=["order_ts"])  # Reads cleaned data and parses timestamps
    assert not df.empty, "Cleaned dataset is empty."  # Fails loudly if the loaded table has no rows
    print(f"Loaded cleaned data: {df.shape[0]} rows, {df.shape[1]} columns")  # Prints loaded shape summary
    return df  # Returns the loaded DataFrame for validation and splitting


def validate_target_and_rows(df):  # Checks expected row count and stratification target column
    assert len(df) == 11960, f"Expected 11960 rows, got {len(df)}."  # Confirms exact expected cleaned row count
    assert "cancelled" in df.columns and df["cancelled"].notna().all(), "Target column cancelled is invalid."  # Checks target column
    assert df["cancelled"].nunique() == 2, "Target column cancelled must be binary."  # Ensures two classes for stratification


def validate_data(df):  # Runs all Part A validation assertions before splitting
    validate_values(df)  # Checks duplicates, 5 cities, items >= 1, and positive distance
    validate_dates_and_types(df)  # Checks valid timestamp window and numeric order_value_inr
    validate_target_and_rows(df)  # Checks 11,960 rows and binary cancelled target
    print(f"Validation passed. Cleaned row count: {len(df)}")  # Prints success confirmation message


def split_data(df):  # Splits cleaned orders into 80% training and 20% testing sets
    train_df, test_df = train_test_split(df, test_size=0.20, random_state=42, stratify=df["cancelled"])  # Stratified split with seed 42
    train_df, test_df = train_df.reset_index(drop=True), test_df.reset_index(drop=True)  # Resets row indexes cleanly
    assert len(train_df) + len(test_df) == len(df), "Split sizes do not match total."  # Verifies no rows were lost
    assert len(train_df) == 9568 and len(test_df) == 2392, "Unexpected train/test split sizes."  # Verifies 80:20 row counts
    return train_df, test_df  # Returns both split DataFrames


def save_datasets(train_df, test_df):  # Saves flagged, un-imputed train and test CSV datasets
    train_df.to_csv("data/train.csv", index=False)  # Saves training split while keeping missing values
    test_df.to_csv("data/test.csv", index=False)  # Saves testing split while keeping missing values
    assert os.path.isfile("data/train.csv") and os.path.isfile("data/test.csv"), "Split CSV files missing."  # Confirms files exist
    assert "is_value_outlier" in train_df.columns and "is_value_outlier" in test_df.columns, "Outlier column missing."  # Confirms flag column
    print("Saved data/train.csv and data/test.csv (with outlier flags and missing values intact)")  # Confirms un-imputed save


def save_imputed_datasets(train_imp, test_imp):  # Saves training-only imputed train and test CSV files
    train_imp.to_csv("data/train_imputed.csv", index=False)  # Saves imputed training split without index
    test_imp.to_csv("data/test_imputed.csv", index=False)  # Saves imputed testing split without index
    assert os.path.isfile("data/train_imputed.csv") and os.path.isfile("data/test_imputed.csv"), "Imputed files missing."  # Confirms files exist
    assert train_imp.isna().sum().sum() == 0 and test_imp.isna().sum().sum() == 0, "Imputed files still have NaNs."  # Confirms zero nulls
    print("Saved data/train_imputed.csv and data/test_imputed.csv (zero missing values)")  # Confirms imputed save


def read_cleaning_table():  # Reads existing cleaning report lines if available
    path = "reports/partA_data_cleaning_report.md"  # Sets path to the cleaning report file
    if not os.path.isfile(path):  # Checks if the cleaning report exists yet
        return ""  # Returns empty text when no cleaning report exists
    with open(path, "r", encoding="utf-8") as f:  # Opens cleaning report safely for reading
        return f.read() + "\n"  # Returns cleaning table text with a newline


def format_validation_section(df):  # Builds Markdown summary of pre-split validation checks
    cities = ", ".join(sorted(df["city"].unique()))  # Lists the five verified city names
    t_min, t_max = df["order_ts"].min(), df["order_ts"].max()  # Finds earliest and latest timestamps
    val_ok = pd.api.types.is_numeric_dtype(df["order_value_inr"])  # Checks numeric type of order value
    dist_ok = bool((df["distance_km"].dropna() > 0).all())  # Checks positive distance wherever present
    return f"## 1. Validation Results\n- Cleaned rows: {len(df):,} | Duplicates: {int(df.duplicated().sum())}\n- Cities: {cities}\n- Timestamp range: {t_min} to {t_max}\n- Numeric order_value_inr: {val_ok} | Items >= 1: {bool((df['items'] >= 1).all())} | Positive distance: {dist_ok}\n"  # Returns section text


def format_split_section(cleaned_df, train_df, test_df):  # Builds Markdown table for expected and actual split sizes
    lines = ["\n## 2. Train-Test Split", "| Dataset | Expected Rows | Actual Rows |", "|---|---:|---:|"]  # Starts split table
    lines.append(f"| Cleaned | 11,960 | {len(cleaned_df):,} |")  # Adds cleaned dataset row count
    lines.append(f"| Train (80%) | 9,568 | {len(train_df):,} |")  # Adds training split row count
    lines.append(f"| Test (20%) | 2,392 | {len(test_df):,} |")  # Adds testing split row count
    return "\n".join(lines) + "\n"  # Returns formatted Markdown table string


def format_outlier_section(train_df, test_df):  # Builds Markdown summary of training-only outlier flagging
    q1, q3, iqr, low, high = compute_iqr_bounds(train_df["order_value_inr"])  # Gets quartiles and fences from train only
    tr_out = int(train_df["is_value_outlier"].sum())  # Counts flagged rows in training split
    te_out = int(test_df["is_value_outlier"].sum())  # Counts flagged rows in testing split
    return f"\n## 3. Outlier Results (Training-Only IQR)\n- Q1: {q1:.2f} | Q3: {q3:.2f} | IQR: {iqr:.2f}\n- Lower fence: {low:.2f} | Upper fence: {high:.2f}\n- Flagged rows: train={tr_out}, test={te_out} (fences learned from training data only; rows kept)\n"  # Returns section text


def format_imputation_section(train_df, test_df, train_imp, test_imp):  # Builds Markdown summary of training-only imputation
    medians, w_mode = get_imputation_values(train_df)  # Gets numeric medians and weather mode from train only
    med_text = ", ".join(f"{c}: {medians[c]:.2f}" for c in ["distance_km", "prep_time_min", "rider_load"])  # Formats key numeric medians
    before = f"train={int(train_df.isna().sum().sum())}, test={int(test_df.isna().sum().sum())}"  # Counts missing cells before imputation
    after = f"train_imputed={int(train_imp.isna().sum().sum())}, test_imputed={int(test_imp.isna().sum().sum())}"  # Counts missing cells after
    return f"\n## 4. Imputation Results (Training-Only)\n- Numeric medians: {med_text}\n- Weather mode: {w_mode}\n- Missing cells before imputation: {before}\n- Missing cells after imputation: {after}\n"  # Returns section text


def combined_cleaning_table(train_df, test_df, train_imp, test_imp):
    _, _, table = read_cleaning_table().partition("\n")
    heading = (
        "## Cleaning Audit\n\n"
        "Missing cells are counted across `distance_km`, `prep_time_min`, "
        "`rider_load` and `weather`.\n\n"
    )
    table = table.strip()
    rows = []
    for stage, train, test in (
        ("After outlier flagging", train_df, test_df),
        ("After imputation", train_imp, test_imp),
    ):
        for split, frame in (("train", train), ("test", test)):
            flagged = int(frame["is_value_outlier"].sum())
            rows.append(
                f"| {stage} ({split}, {flagged:,} flagged rows retained) "
                f"| {len(frame):,} | {count_missing_cells(frame):,} |"
            )
    if not table:
        table = "| Cleaning Stage | Rows | Missing Cells |\n|---|---:|---:|"
    return heading + "\n".join([table, *rows]) + "\n"


def write_audit_report(cleaned_df, train_df, test_df, train_imp, test_imp):  # Writes validation, split, outlier, and imputation results to Markdown
    os.makedirs("reports", exist_ok=True)  # Creates reports folder if it does not exist yet
    sections = ["# Zomato Order Intelligence Platform · Part A – Data Audit Report\n", combined_cleaning_table(train_df, test_df, train_imp, test_imp), format_validation_section(cleaned_df), format_split_section(cleaned_df, train_df, test_df), format_outlier_section(train_df, test_df), format_imputation_section(train_df, test_df, train_imp, test_imp)]  # Collects all sections
    with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:  # Opens audit report file for writing
        f.write("\n".join(sections))  # Saves complete audit report to disk


def print_final_summary(train_df, test_df, train_imp, test_imp):  # Prints final row, outlier, and missing counts
    print(f"Final rows -> train: {len(train_df)}, test: {len(test_df)}")  # Shows split row counts
    print(f"Imputed rows -> train_imputed: {len(train_imp)}, test_imputed: {len(test_imp)}")  # Shows imputed row counts
    print(f"Outliers -> train: {int(train_df['is_value_outlier'].sum())}, test: {int(test_df['is_value_outlier'].sum())}")  # Shows outlier counts
    print(f"Missing after imputation -> train: {int(train_imp.isna().sum().sum())}, test: {int(test_imp.isna().sum().sum())}")  # Shows zero nulls


def run_split_and_prepare(df):  # Runs split, outlier flagging, saving, and training-only imputation
    train_df, test_df = flag_outliers(*split_data(df))  # Splits 80:20 and adds training-only outlier flags
    save_datasets(train_df, test_df)  # Saves un-imputed train.csv and test.csv
    train_imp, test_imp = impute_train_test(train_df, test_df)  # Imputes both splits using training statistics only
    save_imputed_datasets(train_imp, test_imp)  # Saves zero-missing train_imputed.csv and test_imputed.csv
    return train_df, test_df, train_imp, test_imp  # Returns all four split DataFrames


def main():  # Coordinates the complete Part A validation, split, and audit workflow
    cleaned_df = load_cleaned_data()  # Loads data/orders_cleaned.csv created by src/cleaning.py
    validate_data(cleaned_df)  # Verifies all data quality assertions before splitting
    train_df, test_df, train_imp, test_imp = run_split_and_prepare(cleaned_df)  # Runs split, flagging, and imputation
    write_audit_report(cleaned_df, train_df, test_df, train_imp, test_imp)  # Writes audit results to reports/partA_data_audit.md
    print_final_summary(train_df, test_df, train_imp, test_imp)  # Prints final summary counts to console


if __name__ == "__main__":  # Runs main only when executed directly or via python -m src.data_audit
    main()  # Starts the Part A data audit and split pipeline
