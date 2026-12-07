# ==================================================
# Script Name : model_preprocessing.py
# Owner       : Ganesh Sharma
# Purpose     : Build FunctionTransformer and ColumnTransformer preprocessing pipelines
# Used In     : Part B Commit 6 preprocessing and downstream model/API pipelines
# ==================================================

import os  # Helps locate the repository root directory
import sys  # Lets Python add the project root to import paths
import numpy as np  # Checks design matrix rank and verifies zero NaNs
import pandas as pd  # Loads Part A split datasets for verification
from sklearn.compose import ColumnTransformer  # Applies separate preprocessing to numeric and categorical columns
from sklearn.impute import SimpleImputer  # Fills missing values inside training folds only
from sklearn.pipeline import Pipeline  # Chains feature engineering, preprocessing, and model steps
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler  # Wraps build_features and encodes/scales columns

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Finds repository root directory
if ROOT_DIR not in sys.path:  # Checks if repository root is missing from import paths
    sys.path.insert(0, ROOT_DIR)  # Adds repository root so src imports resolve cleanly

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features, compute_restaurant_freq  # Imports feature builder and column lists


def make_numeric_pipeline():  # Builds median imputation and standard scaling pipeline for numeric columns
    steps = [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]  # Defines numeric transforms
    return Pipeline(steps)  # Returns numeric preprocessing pipeline


def make_categorical_pipeline(drop_first=True):  # Builds most-frequent imputation and one-hot encoding pipeline
    drop_val = "first" if drop_first else None  # Drops first dummy for linear models to prevent multicollinearity
    enc = OneHotEncoder(drop=drop_val, handle_unknown="ignore", sparse_output=False)  # Configures one-hot encoder
    return Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", enc)])  # Returns categorical pipeline


def make_column_transformer(drop_first=True):  # Combines numeric and categorical preprocessing pipelines
    num_step = ("num", make_numeric_pipeline(), NUMERIC_FEATURES)  # Applies numeric pipeline to numeric columns
    cat_step = ("cat", make_categorical_pipeline(drop_first), CATEGORICAL_FEATURES)  # Applies categorical pipeline to text columns
    return ColumnTransformer([num_step, cat_step], remainder="drop")  # Returns combined ColumnTransformer


def build_preprocessor(freq_counts, drop_first=True):  # Builds full preprocessing pipeline starting with build_features
    feat_step = ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}))  # Embeds training freq_counts
    prep_step = ("preprocess", make_column_transformer(drop_first))  # Attaches column transformer after feature engineering
    return Pipeline([feat_step, prep_step])  # Returns reusable preprocessing Pipeline


def build_model_pipeline(freq_counts, estimator, drop_first=True):  # Attaches an estimator after preprocessing in one Pipeline
    prep = build_preprocessor(freq_counts, drop_first)  # Builds feature engineering + column preprocessing steps
    steps = prep.steps + [("model", estimator)]  # Appends estimator as final step
    return Pipeline(steps)  # Returns complete end-to-end model Pipeline


def verify_linear_full_rank(preprocessor, train_df):  # Fits linear preprocessor on train only and checks full column rank
    x_dense = preprocessor.fit_transform(train_df)  # Fits preprocessing on training rows and transforms to dense array
    design = np.column_stack([np.ones(len(x_dense)), x_dense])  # Adds intercept column to design matrix
    rank = int(np.linalg.matrix_rank(design))  # Computes numerical rank of linear design matrix
    assert rank == design.shape[1] and not np.isnan(x_dense).any(), f"Rank {rank} != {design.shape[1]}"  # Ensures full rank and no NaNs
    print(f"Linear design matrix full rank verified: rank={rank}, columns={design.shape[1]}")  # Prints rank check result


def verify_tree_preprocessor(freq_counts, train_df, test_df):  # Verifies full one-hot preprocessor transforms train and test cleanly
    tree_prep = build_preprocessor(freq_counts, drop_first=False)  # Builds full one-hot preprocessor for tree models
    x_tr, x_te = tree_prep.fit_transform(train_df), tree_prep.transform(test_df)  # Fits on train only and transforms both
    assert not np.isnan(x_tr).any() and not np.isnan(x_te).any(), "NaNs remain after preprocessing!"  # Confirms zero NaNs
    print(f"Tree preprocessor verified: train={x_tr.shape}, test={x_te.shape}")  # Prints transformed shapes


def main():  # Loads Part A split and verifies both linear and tree preprocessing pipelines
    train_df = pd.read_csv(os.path.join(ROOT_DIR, "data", "train.csv"))  # Loads training split
    test_df = pd.read_csv(os.path.join(ROOT_DIR, "data", "test.csv"))  # Loads testing split
    freq_counts = compute_restaurant_freq(train_df)  # Computes restaurant frequencies from training data only
    verify_linear_full_rank(build_preprocessor(freq_counts, drop_first=True), train_df)  # Verifies linear drop='first' rank
    verify_tree_preprocessor(freq_counts, train_df, test_df)  # Verifies tree full one-hot preprocessing


if __name__ == "__main__":  # Runs main only when executed directly
    main()  # Starts preprocessing verification
