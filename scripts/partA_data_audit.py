# ==================================================
# Script Name : partA_data_audit.py
# Owner       : Ganesh Sharma
# Purpose     : Coordinate Part A cleaning, validation, splitting, and outlier flagging
# Used In     : Part A end-to-end data preparation script under scripts/
# ==================================================

import os  # Helps Python locate the repository root directory
import sys  # Lets Python add the project root to import paths

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Finds the repository root folder
if ROOT_DIR not in sys.path:  # Checks if repository root is missing from import paths
    sys.path.insert(0, ROOT_DIR)  # Adds repository root so src imports resolve cleanly

from src.cleaning import (  # Reuses existing cleaning and outlier functions from src/cleaning.py
    clean_orders,  # Runs the four ordered data-cleaning steps
    flag_outliers,  # Learns IQR outlier fences from training data and flags both splits
    load_orders,  # Loads raw orders.csv while keeping text NA intact
    log_cleaning_step,  # Records row and missing counts after each cleaning step
    save_outputs,  # Saves cleaned orders CSV and cleaning audit report
)  # Ends imports from src.cleaning
from src.data_audit import (  # Reuses validation, split, and save functions from src/data_audit.py
    save_datasets,  # Saves train.csv and test.csv with outlier flags intact
    split_data,  # Performs the stratified 80:20 train-test split with seed 42
    validate_data,  # Runs all pre-split data quality assertions
)  # Ends imports from src.data_audit


def run_cleaning_step():  # Loads raw orders, runs cleaning, and saves orders_cleaned.csv
    logs = []  # Creates a list to store row and missing counts per step
    raw_df = log_cleaning_step(logs, "Raw dataset", load_orders())  # Loads raw orders without modifying original file
    cleaned_df = clean_orders(raw_df, logs)  # Executes all four cleaning steps in exact order
    save_outputs(cleaned_df, logs)  # Saves data/orders_cleaned.csv and cleaning report
    return cleaned_df  # Returns cleaned DataFrame for validation and splitting


def run_split_and_flag(cleaned_df):  # Validates cleaned data, splits 80:20, and flags outliers
    validate_data(cleaned_df)  # Confirms all Part A data quality assertions pass
    train_df, test_df = split_data(cleaned_df)  # Splits 80:20 with seed 42 stratified on cancelled
    train_df, test_df = flag_outliers(train_df, test_df)  # Computes fences on train only and flags both sets
    save_datasets(train_df, test_df)  # Saves data/train.csv and data/test.csv before imputation
    return train_df, test_df  # Returns flagged training and testing DataFrames


def print_completion_summary(cleaned_df, train_df, test_df):  # Displays final row, outlier, and completion summary
    print(f"Cleaned rows: {len(cleaned_df)}")  # Prints total cleaned order count
    print(f"Train rows: {len(train_df)} | Test rows: {len(test_df)}")  # Prints 80:20 split row counts
    print(f"Train outliers: {int(train_df['is_value_outlier'].sum())} | Test outliers: {int(test_df['is_value_outlier'].sum())}")  # Prints outlier counts
    print("Part A data preparation is complete.")  # Confirms Part A workflow finished successfully


def main():  # Coordinates Step 1 through Step 6 of Part A data preparation
    cleaned_df = run_cleaning_step()  # Step 1: loads, cleans, and saves cleaned orders
    train_df, test_df = run_split_and_flag(cleaned_df)  # Steps 2-5: validates, splits, flags outliers, saves splits
    print_completion_summary(cleaned_df, train_df, test_df)  # Step 6: displays final summary counts


if __name__ == "__main__":  # Runs main only when this script is executed directly
    main()  # Starts the Part A data audit orchestration script
