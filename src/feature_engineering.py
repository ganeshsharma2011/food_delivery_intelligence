# ==================================================
# Script Name : feature_engineering.py
# Owner       : Ganesh Sharma
# Purpose     : Expose and run leak-free feature engineering from src/features.py
# Used In     : Part B Commit 6 feature engineering workflow
# ==================================================

import os  # Helps locate the repository root directory
import sys  # Lets Python add the project root to import paths
import pandas as pd  # Loads Part A split CSV files

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Finds repository root directory
if ROOT_DIR not in sys.path:  # Checks if repository root is missing from import paths
    sys.path.insert(0, ROOT_DIR)  # Adds repository root so src imports resolve cleanly

from src.features import (  # Reuses feature builder and validation helpers from src/features.py
    CATEGORICAL_FEATURES,  # Lists categorical columns produced by build_features
    NUMERIC_FEATURES,  # Lists numeric columns produced by build_features
    build_features,  # Builds leak-free feature DataFrame without mutating input
    compute_restaurant_freq,  # Computes training-only restaurant frequency dictionary
    validate_feature_outputs,  # Runs all 12 feature engineering validation checks
)  # Ends imports from src.features


def load_split_data():  # Loads Part A training and testing splits from disk
    train_df = pd.read_csv(os.path.join(ROOT_DIR, "data", "train.csv"))  # Reads training split
    test_df = pd.read_csv(os.path.join(ROOT_DIR, "data", "test.csv"))  # Reads testing split
    return train_df, test_df  # Returns both split DataFrames


def create_train_test_features(train_df, test_df):  # Computes training-only frequencies and engineered features
    freq_counts = compute_restaurant_freq(train_df)  # Learns restaurant frequencies on train only
    x_train = build_features(train_df, freq_counts)  # Builds features for training rows
    x_test = build_features(test_df, freq_counts)  # Applies same feature logic to test rows
    return x_train, x_test, freq_counts  # Returns engineered feature tables and frequency map


def main():  # Runs feature engineering and prints verified feature shape summary
    train_df, test_df = load_split_data()  # Loads Part A train and test splits
    x_train, x_test, freq_counts = create_train_test_features(train_df, test_df)  # Builds engineered features
    validate_feature_outputs(train_df, test_df, freq_counts)  # Verifies all 12 validation rules pass
    print(f"Feature engineering ready: train={x_train.shape}, test={x_test.shape}, num={len(NUMERIC_FEATURES)}, cat={len(CATEGORICAL_FEATURES)}")  # Prints summary


if __name__ == "__main__":  # Runs main only when executed directly
    main()  # Starts feature engineering check
