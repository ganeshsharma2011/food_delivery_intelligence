# ==================================================  # Marks the start of the required script header
# Script Name : eta_model.py  # Names the ETA modelling module
# Owner       : Ganesh Sharma  # Identifies the project owner
# Purpose     : Train, compare, evaluate, and save the ETA model  # Summarizes the module's job
# Used In     : Part B Commit 7 ETA modelling workflow  # Shows where the module is used
# ==================================================  # Marks the end of the required script header

import hashlib  # Calculates reproducible data and model fingerprints
import json  # Stores model settings in the experiment log
import os  # Builds paths and creates output folders
import sys  # Lets direct execution find the repository package
import joblib  # Saves and reloads the final model pipeline
import numpy as np  # Calculates ranks, errors, and importance values
import pandas as pd  # Reads source data and writes result tables
from sklearn.base import clone
from sklearn.dummy import DummyRegressor  # Creates the training-mean baseline
from sklearn.ensemble import RandomForestRegressor  # Trains the requested forest model
from sklearn.inspection import permutation_importance  # Measures feature importance by shuffling values
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge  # Provides linear and regularized models
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error  # Measures prediction quality
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score, train_test_split  # Splits data and evaluates models
from sklearn.neighbors import KNeighborsRegressor  # Trains the requested distance-based model
from sklearn.pipeline import Pipeline  # Combines fitted feature steps with the XGBoost model
from xgboost import XGBRegressor  # Trains the requested boosted-tree model

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Finds the repository root
if ROOT_DIR not in sys.path:  # Checks whether direct execution can find the project package
    sys.path.insert(0, ROOT_DIR)  # Adds the project root for src imports

from src.features import (
    CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES,
    build_eta_framing_report, compute_restaurant_freq, parse_order_timestamps, validate_feature_outputs,
)
from src.model_preprocessing import build_model_pipeline, build_preprocessor  # Reuses the approved preprocessing pipeline

TRAIN_PATH = os.path.join(ROOT_DIR, "data", "train.csv")  # Points to the original training split
TEST_PATH = os.path.join(ROOT_DIR, "data", "test.csv")  # Points to the untouched Part A test split
REPORT_PATH = os.path.join(ROOT_DIR, "reports", "partB_eta_model.md")  # Points to the existing consolidated report
LOG_PATH = os.path.join(ROOT_DIR, "experiments", "experiment_log.csv")  # Points to the experiment log
MODEL_PATH = os.path.join(ROOT_DIR, "models", "eta_pipeline.joblib")  # Points to the final saved pipeline
CV_SPLITS = 5  # Uses the requested five validation folds
RANDOM_SEED = 42  # Keeps all project splits and searches reproducible
K_VALUES = list(range(3, 32, 2))  # Tests each requested odd neighbour count
ALPHA_VALUES = [0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000]  # Tests eight logarithmic penalty strengths
LOG_COLUMNS = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std", "val_rmse", "test_rmse", "test_mae", "test_r2", "notes"]  # Keeps the required experiment columns
REGULARIZED_MODELS = [("Ridge", Ridge()), ("Lasso", Lasso(max_iter=10000)), ("ElasticNet", ElasticNet(max_iter=10000))]  # Lists all regularization models
RF_SEARCH_SPACE = {"model__n_estimators": [60, 100, 140], "model__max_depth": [8, 12, 16], "model__min_samples_leaf": [2, 3, 4], "model__max_features": ["sqrt", 1.0]}  # Gives 54 distinct forest settings

COMMIT7_MARKER = "## Commit 7 – ETA Prediction Modelling"  # Marks the replaceable Commit 7 report section
BUSINESS_TEMPLATE = (  # Holds the ETA problem and target explanation
    """### 1. ETA Business Problem and Target
The model estimates delivery time in minutes as a supervised regression task. The target is `delivery_time_min`; it is never an input feature.
"""
)  # Ends the business section template
DATA_TEMPLATE = (  # Holds the observed data split details
    """### 2. Dataset and Validation Split
- Existing training rows: {train_rows:,}; development rows: {development_rows:,}; ETA validation rows: {validation_rows:,}.
- Original Part A test rows: {test_rows:,}; they were kept separate until final model evaluation.
- One `train_test_split(test_size=0.2, random_state=42)` created the shared development and validation sets.
"""
)  # Ends the data section template
FEATURE_TEMPLATE = (  # Holds the feature pipeline details
    """### 3. Feature Engineering Pipeline Integration
The saved pipeline begins with `build_features` inside a FunctionTransformer and embeds counts for {restaurant_count} restaurant IDs. The counts use the full training CSV because they are target-independent. Imputation, scaling and one-hot encoding are fitted within each development CV fold or development fit, and refitted on all training rows for the selected model. The feature output has {feature_count} columns ({numeric_count} numeric and {categorical_count} categorical).
"""
)  # Ends the feature section template
BASELINE_TEMPLATE = (  # Holds baseline metric placeholders
    """### 4. Baseline Results
The baseline predicts the development-training mean ({baseline_mean:.3f} minutes) for every ETA validation order. Validation RMSE: {rmse:.3f}; MAE: {mae:.3f}; R²: {r2:.3f}.
"""
)  # Ends the baseline section template
LINEAR_TEMPLATE = (  # Holds Linear Regression results
    """### 5. Linear Regression Results
Validation RMSE: {rmse:.3f}; MAE: {mae:.3f}; R²: {r2:.3f}; five-fold CV RMSE: {cv_mean:.3f} ± {cv_std:.3f}.

### 8. Linear Model Coefficient Interpretation
The three largest coefficients by absolute value are listed below. Numeric coefficients describe the change per scaled feature unit; categorical coefficients compare a category with its dropped baseline.
{coefficient_table}
"""
)  # Ends the linear model section template
KNN_TEMPLATE = (  # Holds KNN results
    """### 6. KNN Results and Selected k
The selected value of k is {best_k}, which had the lowest mean five-fold CV RMSE with scaled numeric features. Its validation RMSE is {rmse:.3f}, MAE is {mae:.3f}, and R² is {r2:.3f}.
{knn_table}
"""
)  # Ends the KNN section template
REGULARIZATION_TEMPLATE = (  # Holds regularization results
    """### 7. Ridge, Lasso, and ElasticNet Results
{regularization_table}

### Lasso and Ridge Coefficient Notes
Lasso uses L1 regularization and can set coefficients exactly to zero. Ridge uses L2 regularization and usually reduces coefficient sizes without making them exactly zero.
"""
)  # Ends the regularization section template
LASSO_TEMPLATE = (  # Holds the Lasso zero-coefficient analysis
    """The selected Lasso model has {zero_count} coefficients equal to zero. Zero-valued coefficients: {zero_names}.
For a one-hot feature, a zero coefficient means the fitted model estimates no difference from that feature's dropped baseline category.
"""
)  # Ends the Lasso analysis template
RANK_TEMPLATE = (  # Holds the design-matrix rank result
    """### 9. Linear Design-Matrix Rank Check
The full-training design matrix has {rows:,} rows and {columns} columns including the intercept. Rank is {rank}/{columns}, so the columns are linearly independent. This diagnostic uses only training data and does not supply preprocessing to cross-validation or the development fits.
"""
)  # Ends the rank section template
FOREST_TEMPLATE = (  # Holds Random Forest results
    """### 10. Random Forest Results and OOB Comparison
Validation RMSE: {rmse:.3f}; MAE: {mae:.3f}; R²: {r2:.3f}; five-fold CV RMSE: {cv_mean:.3f} ± {cv_std:.3f}.
OOB R²: {oob:.3f}; estimators: {estimators}; maximum depth: {depth}; minimum leaf size: {leaf}.
OOB R² uses development rows left out of individual bootstrap samples. Validation R² uses the separate 20% holdout. Validation R² minus OOB R² is {r2_gap:+.4f}, which shows how closely the two estimates agree on this split.
"""
)  # Ends the forest results template
IMPORTANCE_TEMPLATE = (  # Holds the two feature-importance tables
    """### 11. Random Forest Feature Importance
Impurity-based importance:
{impurity_table}

Permutation importance:
{permutation_table}

The methods can disagree because split-based importance measures tree impurity reduction, while permutation importance measures the change in validation error after shuffling a feature.
"""
)  # Ends the feature importance template
XGBOOST_TEMPLATE = (  # Holds XGBoost validation results
    """### 12. XGBoost Results and Best Iteration
Best iteration: {best_iteration}; validation RMSE: {rmse:.3f}; MAE: {mae:.3f}; R²: {r2:.3f}; five-fold CV RMSE: {cv_mean:.3f} ± {cv_std:.3f}.
Parameters: `{parameters}`. Early stopping used only the shared ETA validation set, not any cross-validation estimator.
"""
)  # Ends the XGBoost results template
SEARCH_TEMPLATE = (  # Holds the grid and randomized search summaries
    """### 13. Grid Search and Randomized Search
Exhaustive Ridge GridSearchCV: {grid_count} configurations; best parameters `{grid_params}`; best mean CV RMSE {grid_rmse:.3f}.
Random Forest RandomizedSearchCV: {random_count} distinct configurations; best parameters `{random_params}`; best mean CV RMSE {random_rmse:.3f}.
Both searches used only the 80% development data and the shared shuffled five-fold cross-validation.
"""
)  # Ends the search section template
TRACKING_TEMPLATE = (  # Holds experiment tracking details
    """### 15. Experiment Tracking and Data Version
The experiment log has {experiment_count} rows and the exact requested columns. Training CSV SHA-256: `{data_hash}`. Exactly one `FINAL` row contains test metrics; every other row has empty test metric fields.
"""
)  # Ends the tracking section template
SELECTION_TEMPLATE = (  # Holds final model selection details
    """### 16. Final Selected Model
Selected model: **{model}** with parameters `{params}`. It was chosen using development cross-validation and ETA validation RMSE/MAE only; test results did not influence selection.
"""
)  # Ends the selection section template
TEST_TEMPLATE = (  # Holds final test metrics
    """### 17. Final Test Metrics
The selected full-training pipeline achieved test RMSE {rmse:.6f} min, MAE {mae:.6f} min, and R² {r2:.6f}.
The reporting baseline predicts the full-training mean of {train_mean:.6f} min and has test RMSE {baseline_rmse:.6f} min. The model reduced RMSE by {rmse_reduction:.2f}% ({target_result} the 30% target). Test results are used for final reporting.
"""
)  # Ends the test results template
RESIDUAL_TEMPLATE = (  # Holds overall test residual results
    """### 18. Test Residual Analysis
Residual is actual delivery time minus predicted delivery time. Mean residual is {mean:.6f} min, sample residual standard deviation (ddof=1) is {std:.6f} min, test RMSE is {rmse:.3f} min, and test MAE is {mae:.3f} min.
"""
)  # Ends the residual template
CITY_TEMPLATE = (  # Holds city-level test results
    """### 19. Test RMSE by City
{city_table}
"""
)  # Ends the city table template
DISTANCE_TEMPLATE = (  # Holds distance-level test results
    """### 20. Test RMSE by Distance
Fixed boundaries are Short (0–3 km), Medium (>3–7 km), and Long (>7 km); missing distances are reported separately.
{distance_table}
"""
)  # Ends the distance table template
INTERPRETATION_TEMPLATE = (  # Holds business interpretation and model limitations
    """### 21. Business Interpretation and Limitations
A typical ETA prediction is approximately {mae:.2f} minutes away from the actual delivery time. The least reliable distance segment is {weakest_segment}; error spread {error_pattern}.

Show a wider ETA window for the segments with larger errors, especially when distance is missing. The model learns from historical records and may be less reliable when weather, traffic, rider availability, or restaurant operations change. Orders in the least reliable segment have larger observed errors, which limits the precision of an ETA for those orders.
"""
)  # Ends the interpretation template
ARTIFACT_TEMPLATE = (  # Holds saved pipeline details and its safety note
    """### Saved Model Pipeline
File: `models/eta_pipeline.joblib`. Size: {size_bytes:,} bytes (limit 25 MB). SHA-256: `{model_hash}`.

{reload_evidence}

Joblib files can execute code when loaded. Load model files only from trusted sources.
"""
)  # Ends the artifact template


def load_model_data():  # Reads and checks the existing Part A data
    train_df, test_df = pd.read_csv(TRAIN_PATH), pd.read_csv(TEST_PATH)  # Reads the existing splits
    validate_model_data(train_df, test_df)  # Checks required columns and target values
    return train_df, test_df  # Returns the unchanged source data


def validate_model_data(train_df, test_df):  # Stops early if required model data is missing
    required = {"delivery_time_min", "restaurant_id", "order_ts", "distance_km", "city"}  # Lists essential source columns
    assert required.issubset(train_df.columns) and required.issubset(test_df.columns), "Required ETA columns are missing."  # Checks both data files
    assert train_df["delivery_time_min"].notna().all() and test_df["delivery_time_min"].notna().all(), "Target values must be present."  # Checks target values


def hash_file(file_path):  # Calculates a stable SHA-256 fingerprint for a file
    with open(file_path, "rb") as source_file: return hashlib.sha256(source_file.read()).hexdigest()  # Hashes the exact file bytes


def make_validation_split(train_df):  # Creates the one required shared 80/20 split
    return train_test_split(train_df, test_size=0.2, random_state=RANDOM_SEED)  # Reuses the requested seed and split size


def make_cv():  # Creates the shared shuffled five-fold cross-validation plan
    return KFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_SEED)  # Uses the same folds for each model search


def make_model_state():  # Loads data and prepares shared ETA workflow values
    train_df, test_df = load_model_data()  # Reads and validates the original files
    freq_counts = compute_restaurant_freq(train_df)  # Learns restaurant frequencies from training data only
    development, validation = make_validation_split(train_df)  # Creates the single ETA validation split
    return make_state_record(train_df, test_df, freq_counts, development, validation)  # Returns shared workflow values


def make_state_record(train_df, test_df, freq_counts, development, validation):  # Stores data and workflow tracking values
    return {"train": train_df, "test": test_df, "freq_counts": freq_counts, "development": development, "validation": validation, "cv": make_cv(), "data_hash": hash_file(TRAIN_PATH), "candidates": [], "experiments": [], "searches": {}}  # Shares data without duplicating files


def check_timestamp_features(state):  # Confirms all supplied timestamps are parsed by Commit 6
    for frame in [state["train"], state["test"]]:  # Checks the existing training and test rows
        parsed = parse_order_timestamps(frame)  # Uses the shared timestamp parser
        assert parsed.notna().sum() == frame["order_ts"].notna().sum(), "A supplied order timestamp could not be parsed."  # Prevents empty hour features


def calculate_design_rank(values):  # Measures the linear design matrix including its intercept
    design = np.column_stack([np.ones(len(values)), values])  # Adds the model intercept column
    rank = int(np.linalg.matrix_rank(design))  # Calculates the numeric matrix rank
    assert rank == design.shape[1] and np.isfinite(values).all(), "Linear design matrix is not full rank or contains invalid values."  # Verifies the required condition
    return rank, design.shape[1]  # Returns rank and total columns


def check_linear_rank(state):  # Checks the full training design separately from development fits
    preprocessor = build_preprocessor(state["freq_counts"], drop_first=True)  # Creates the linear feature pipeline
    values = preprocessor.fit_transform(state["train"])
    state["rank"] = calculate_design_rank(values)
    rank, columns = state["rank"]
    print(f"Full-training ETA design rank: {rank}/{columns} across {len(values):,} rows, with the intercept included.")


def make_experiment(run_id, model, data_hash, params, cv_mean=None, cv_std=None, val_metrics=None, notes=""):  # Builds one log row with blank test scores
    validation_rmse = val_metrics["rmse"] if val_metrics else ""  # Stores validation RMSE when it was measured
    return {"run_id": run_id, "model": model, "data_version": data_hash, "params_json": json.dumps(params, sort_keys=True, default=str), "cv_rmse_mean": cv_mean if cv_mean is not None else "", "cv_rmse_std": cv_std if cv_std is not None else "", "val_rmse": validation_rmse, "test_rmse": "", "test_mae": "", "test_r2": "", "notes": notes}  # Leaves all nonfinal test fields empty


def make_candidate(name, params, pipeline, cv_scores, metrics):  # Stores comparable validation and cross-validation results
    return {"name": name, "params": params, "pipeline": pipeline, "cv_mean": cv_scores[0], "cv_std": cv_scores[1], "val_metrics": metrics}  # Keeps the fitted candidate together


def measure_model(pipeline, data_frame):  # Measures predictions on one validation split
    prediction = pipeline.predict(data_frame)  # Predicts without changing the source rows
    target = data_frame["delivery_time_min"]  # Reads the matching true delivery times
    return {"rmse": float(root_mean_squared_error(target, prediction)), "mae": float(mean_absolute_error(target, prediction)), "r2": float(r2_score(target, prediction))}  # Returns the three required scores


def cross_validation_scores(pipeline, state):  # Measures five-fold RMSE using development data only
    scores = cross_val_score(pipeline, state["development"], state["development"]["delivery_time_min"], scoring="neg_root_mean_squared_error", cv=state["cv"], n_jobs=1)  # Fits all transforms inside each fold
    return float(-scores.mean()), float(scores.std())  # Converts negative scorer values to RMSE


def fit_candidate(name, estimator, params, drop_first, state):  # Fits and scores one ordinary regression model
    pipeline = build_model_pipeline(state["freq_counts"], estimator, drop_first).fit(state["development"], state["development"]["delivery_time_min"])  # Fits preprocessing and model on development rows
    cv_scores = cross_validation_scores(pipeline, state)  # Measures the same model with shared five-fold CV
    metrics = measure_model(pipeline, state["validation"])  # Evaluates only on the ETA validation rows
    return make_candidate(name, params, pipeline, cv_scores, metrics)  # Returns the complete validation result


def record_candidate(state, candidate):  # Saves a model result and its nonfinal experiment row
    state["candidates"].append(candidate)  # Adds it to validation-based model selection
    state["experiments"].append(make_experiment(candidate["name"], candidate["name"], state["data_hash"], candidate["params"], candidate["cv_mean"], candidate["cv_std"], candidate["val_metrics"], "Validation and development CV only."))  # Keeps test fields blank


def run_baseline_and_linear(state):  # Measures the baseline and ordinary linear model
    baseline = fit_candidate("Baseline", DummyRegressor(strategy="mean"), {"strategy": "mean"}, True, state)  # Learns the mean from development targets
    record_candidate(state, baseline)  # Adds the baseline metrics and log row
    linear = fit_candidate("Linear Regression", LinearRegression(), {}, True, state)  # Fits the scaled linear regression model
    record_candidate(state, linear)  # Adds the linear model metrics and log row


def make_grid_search(pipeline, parameter_grid, state):  # Creates a reproducible RMSE grid search
    return GridSearchCV(pipeline, parameter_grid, scoring="neg_root_mean_squared_error", cv=state["cv"], n_jobs=1, refit=True)  # Uses development data only


def run_grid_search(pipeline, parameter_grid, state):  # Fits the requested exhaustive grid
    search = make_grid_search(pipeline, parameter_grid, state)  # Creates the shared cross-validation search
    return search.fit(state["development"], state["development"]["delivery_time_min"])  # Fits every parameter setting


def run_knn_search(state):  # Tests all required odd KNN neighbour counts
    pipeline = build_model_pipeline(state["freq_counts"], KNeighborsRegressor(), drop_first=False)  # Scales numeric inputs and keeps full one-hot categories
    return run_grid_search(pipeline, {"model__n_neighbors": K_VALUES}, state)  # Selects k by lowest five-fold CV RMSE


def clean_search_params(params):  # Removes pipeline prefixes from selected model settings
    return {name.split("__", 1)[1]: value for name, value in params.items()}  # Keeps settings easy to read in reports


def candidate_from_search(name, search, state):  # Scores the best cross-validated configuration on validation data
    metrics = measure_model(search.best_estimator_, state["validation"])  # Evaluates the selected configuration once
    scores = (-float(search.best_score_), float(search.cv_results_["std_test_score"][search.best_index_]))  # Stores positive CV RMSE values
    return make_candidate(name, clean_search_params(search.best_params_), search.best_estimator_, scores, metrics)  # Returns the selected configuration


def make_search_experiment(name, search, index, state, selected_metrics):  # Converts one search configuration to a log row
    params = search.cv_results_["params"][index]  # Reads this configuration's model settings
    mean_score, std_score = search_scores(search, index)  # Reads its measured cross-validation results
    metrics = selected_metrics
    if index != search.best_index_:
        pipeline = clone(search.estimator).set_params(**params)
        development = state["development"]
        pipeline.fit(development, development["delivery_time_min"])
        metrics = measure_model(pipeline, state["validation"])
    return make_experiment(f"{name}_{index + 1:02d}", name, state["data_hash"], clean_search_params(params), mean_score, std_score, metrics, "Development CV and shared ETA validation.")


def search_scores(search, index):  # Returns positive mean and standard deviation of CV RMSE
    mean_score = -float(search.cv_results_["mean_test_score"][index])  # Flips the negative RMSE scorer
    std_score = float(search.cv_results_["std_test_score"][index])  # Keeps the fold variation positive
    return mean_score, std_score  # Returns both measured values


def add_search_rows(state, name, search, selected_metrics):  # Logs every tried search configuration
    for index in range(len(search.cv_results_["params"])):  # Walks through each tested parameter combination
        state["experiments"].append(make_search_experiment(name, search, index, state, selected_metrics))  # Records CV and selected validation values


def record_search_results(state, name, search, candidate):  # Stores the best model and each search result
    state["candidates"].append(candidate)  # Makes the best configuration eligible for final selection
    state["searches"][name] = search  # Keeps the full search results for the report
    add_search_rows(state, name, search, candidate["val_metrics"])  # Logs all attempted configurations


def run_knn(state):  # Trains and records the selected KNN configuration
    search = run_knn_search(state)  # Selects k with the shared five-fold CV
    candidate = candidate_from_search("KNN", search, state)  # Scores the best k on ETA validation data
    record_search_results(state, "KNN", search, candidate)  # Saves every k and the selected validation result


def regularization_grid(name):  # Builds the required penalty grid
    grid = {"model__alpha": ALPHA_VALUES}  # Shares eight logarithmic penalty strengths
    if name == "ElasticNet": grid["model__l1_ratio"] = [0.1, 0.5, 0.9]  # Checks three L1/L2 mixtures
    return grid  # Returns the exact search settings


def run_regularized_search(name, estimator, state):  # Tunes one regularized linear model
    pipeline = build_model_pipeline(state["freq_counts"], estimator, drop_first=True)  # Uses drop-first one-hot encoding for linear models
    return run_grid_search(pipeline, regularization_grid(name), state)  # Selects settings using development CV


def run_regularized_models(state):  # Tunes Ridge, Lasso, and ElasticNet
    for name, estimator in REGULARIZED_MODELS:  # Applies the same process to each requested model
        search = run_regularized_search(name, estimator, state)  # Searches the model's penalty grid
        candidate = candidate_from_search(name, search, state)  # Scores the best settings on validation data
        record_search_results(state, name, search, candidate)  # Saves the selected candidate and all search rows


def randomized_search(pipeline, state):  # Creates the required seeded Random Forest search
    return RandomizedSearchCV(pipeline, RF_SEARCH_SPACE, n_iter=20, scoring="neg_root_mean_squared_error", cv=state["cv"], random_state=RANDOM_SEED, n_jobs=1, refit=True)  # Samples 20 distinct settings


def run_random_forest_search(state):  # Fits the Random Forest search on development data only
    estimator = RandomForestRegressor(random_state=RANDOM_SEED, oob_score=True, n_jobs=1)  # Enables OOB scoring for the forest
    pipeline = build_model_pipeline(state["freq_counts"], estimator, drop_first=False)  # Uses full one-hot encoding for trees
    search = randomized_search(pipeline, state)  # Creates the randomized parameter search
    return search.fit(state["development"], state["development"]["delivery_time_min"])  # Trains and refits the best setting


def rf_importance_data(candidate, state):  # Gets the fitted forest and prepared validation matrix
    pipeline = candidate["pipeline"]  # Reads the fitted feature and model pipeline
    names = pipeline.named_steps["preprocess"].get_feature_names_out()  # Gets names for encoded features
    values = pipeline[:-1].transform(state["validation"])  # Builds validation features before transforming columns
    return pipeline.named_steps["model"], names, values  # Returns the forest and matching matrix


def get_permutation_scores(model, values, state):  # Measures feature importance on validation data only
    result = permutation_importance(model, values, state["validation"]["delivery_time_min"], scoring="neg_root_mean_squared_error", n_repeats=5, random_state=RANDOM_SEED, n_jobs=1)  # Shuffles each feature five times
    return result.importances_mean  # Returns average validation importance


def top_importance(names, scores):  # Keeps the five most important feature names and values
    order = np.argsort(scores)[::-1][:5]  # Sorts scores from largest to smallest
    return [(str(names[index]), float(scores[index])) for index in order]  # Returns a short report-ready list


def calculate_rf_importance(candidate, state):  # Calculates both required Random Forest importance methods
    model, names, values = rf_importance_data(candidate, state)  # Gets the fitted model and validation matrix
    permutation = get_permutation_scores(model, values, state)  # Measures validation changes after shuffling
    return {"impurity": top_importance(names, model.feature_importances_), "permutation": top_importance(names, permutation)}  # Returns both ranked tables


def add_forest_diagnostics(candidate, state):  # Adds out-of-bag and validation importance results
    candidate["oob_r2"] = float(candidate["pipeline"].named_steps["model"].oob_score_)  # Stores its out-of-bag score
    candidate["importance"] = calculate_rf_importance(candidate, state)  # Calculates both feature importance methods
    return candidate  # Returns the enriched result


def record_random_forest(state):  # Saves Random Forest metrics and importance values
    search = run_random_forest_search(state)  # Trains the 20-configuration development search
    candidate = candidate_from_search("Random Forest", search, state)  # Evaluates the best CV configuration on validation data
    candidate = add_forest_diagnostics(candidate, state)  # Adds out-of-bag and feature importance results
    record_search_results(state, "Random Forest", search, candidate)  # Saves all search configurations


def xgb_parameters(tree_count=500, use_early_stopping=False):  # Builds supported XGBoost settings for the installed version
    params = {"n_estimators": tree_count, "max_depth": 5, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "objective": "reg:squarederror", "random_state": RANDOM_SEED, "n_jobs": 1}  # Sets stable ETA model values
    if use_early_stopping: params["early_stopping_rounds"] = 30  # Enables validation-only stopping in XGBoost 3
    return params  # Returns constructor arguments


def transform_validation_split(preprocessor, state):  # Fits transformations on development data and applies them to validation data
    development_values = preprocessor.fit_transform(state["development"])  # Learns preprocessing only from development rows
    validation_values = preprocessor.transform(state["validation"])  # Reuses the fitted steps on validation rows
    return development_values, validation_values  # Returns the aligned matrices


def fit_xgb_estimator(development_values, validation_values, state):  # Fits XGBoost with its supported early-stopping API
    model = XGBRegressor(**xgb_parameters(use_early_stopping=True))  # Sets early stopping in the estimator constructor
    model.fit(development_values, state["development"]["delivery_time_min"], eval_set=[(validation_values, state["validation"]["delivery_time_min"])], verbose=False)  # Uses the separate validation matrix
    return model  # Returns the fitted boosted-tree estimator


def fit_xgb_validation(state):  # Trains XGBoost on the shared development and validation split
    preprocessor = build_preprocessor(state["freq_counts"], drop_first=False)  # Creates full one-hot tree preprocessing
    development_values, validation_values = transform_validation_split(preprocessor, state)  # Fits and applies preprocessing
    model = fit_xgb_estimator(development_values, validation_values, state)  # Stops using only ETA validation data
    return Pipeline(preprocessor.steps + [("model", model)]), int(model.best_iteration)  # Keeps all steps in one pipeline


def xgb_cv_scores(best_iteration, state):  # Measures the selected tree count without early stopping in CV
    model = XGBRegressor(**xgb_parameters(tree_count=best_iteration + 1))  # Uses a fixed tree count for each fold
    pipeline = build_model_pipeline(state["freq_counts"], model, drop_first=False)  # Places the model after feature preprocessing
    return cross_validation_scores(pipeline, state)  # Reports five-fold development RMSE only


def fit_xgb_candidate(state):  # Creates the XGBoost validation candidate and its CV measurements
    pipeline, best_iteration = fit_xgb_validation(state)  # Trains with the separate validation set
    cv_scores = xgb_cv_scores(best_iteration, state)  # Runs CV without early stopping
    metrics = measure_model(pipeline, state["validation"])  # Measures the best-iteration validation predictions
    return make_candidate("XGBoost", xgb_parameters(best_iteration + 1), pipeline, cv_scores, metrics), best_iteration  # Returns model and iteration


def record_xgboost(state):  # Adds the XGBoost candidate and its experiment row
    candidate, best_iteration = fit_xgb_candidate(state)  # Fits and measures the boosted-tree model
    candidate["best_iteration"] = best_iteration  # Stores the validation-selected iteration for reporting
    record_candidate(state, candidate)  # Adds the measured result with blank test metrics


def run_classical_models(state):  # Runs baseline, Linear Regression, and KNN
    run_baseline_and_linear(state)  # Fits the two linear reference models
    run_knn(state)  # Tunes KNN using the shared folds


def run_ensemble_models(state):  # Runs both requested tree-based models
    record_random_forest(state)  # Fits Random Forest with OOB scoring and importance
    record_xgboost(state)  # Fits XGBoost with validation-only early stopping


def check_model_inputs(state):  # Checks timestamp and linear design matrix inputs
    check_timestamp_features(state)  # Confirms the dataset's timestamp values are usable
    check_linear_rank(state)


def make_model_comparison(state):  # Runs model checks and all required comparisons
    check_model_inputs(state)  # Validates timestamps and design matrix
    run_classical_models(state)  # Runs baseline, linear, and distance-based models
    run_regularized_models(state)  # Runs Ridge, Lasso, and ElasticNet searches
    run_ensemble_models(state)  # Runs Random Forest and XGBoost


def candidate_score(candidate):  # Orders candidates by validation performance and CV stability
    return (candidate["val_metrics"]["rmse"], candidate["cv_mean"], candidate["cv_std"], candidate["val_metrics"]["mae"])  # Uses no test results


def choose_final_candidate(state):  # Selects the best validation candidate without consulting test data
    return min(state["candidates"], key=candidate_score)  # Chooses lowest validation RMSE with CV and MAE tie breaks


def make_regularized_estimator(name, params):  # Builds a fresh final linear-family estimator
    if name == "Ridge": return Ridge(**params)  # Creates Ridge with selected settings
    if name == "Lasso": return Lasso(**params, max_iter=10000)  # Creates Lasso with enough solver iterations
    if name == "ElasticNet": return ElasticNet(**params, max_iter=10000)  # Creates ElasticNet with enough solver iterations
    raise ValueError(f"Unknown regularized model: {name}")  # Reports unsupported model names clearly


def make_tree_estimator(name, params):  # Builds a fresh final tree-family estimator
    if name == "Random Forest": return RandomForestRegressor(**params, random_state=RANDOM_SEED, oob_score=True, n_jobs=1)  # Recreates the selected forest
    if name == "XGBoost": return XGBRegressor(**params)  # Uses the selected fixed number of trees without early stopping
    raise ValueError(f"Unknown tree model: {name}")  # Reports unsupported model names clearly


def make_basic_estimator(name):  # Recreates a baseline or ordinary linear estimator
    if name == "Baseline": return DummyRegressor(strategy="mean")  # Recreates the mean baseline
    if name == "Linear Regression": return LinearRegression()  # Recreates ordinary linear regression
    raise ValueError(f"Unknown basic model: {name}")  # Reports unsupported model names clearly


def make_final_estimator(candidate):  # Recreates the selected estimator for full-data refitting
    if candidate["name"] in ["Baseline", "Linear Regression"]: return make_basic_estimator(candidate["name"])  # Recreates simple linear models
    if candidate["name"] == "KNN": return KNeighborsRegressor(**candidate["params"])  # Recreates the selected neighbour count
    if candidate["name"] in ["Ridge", "Lasso", "ElasticNet"]: return make_regularized_estimator(candidate["name"], candidate["params"])  # Recreates a tuned linear model
    return make_tree_estimator(candidate["name"], candidate["params"])  # Recreates a selected tree model


def uses_drop_first(candidate):  # Applies the requested dummy-variable rule to linear-family models
    return candidate["name"] in ["Baseline", "Linear Regression", "Ridge", "Lasso", "ElasticNet"]  # Keeps full categories for distance and tree models


def fit_full_pipeline(candidate, state):  # Refits the selected complete pipeline on all original training rows
    estimator = make_final_estimator(candidate)  # Creates a new model with validation-selected settings
    pipeline = build_model_pipeline(state["freq_counts"], estimator, uses_drop_first(candidate))  # Keeps feature steps and counts in the pipeline
    return pipeline.fit(state["train"], state["train"]["delivery_time_min"])  # Refits only after model selection


def fit_and_predict_final(state):  # Selects, refits, and predicts the original test rows once
    candidate = choose_final_candidate(state)  # Selects using development and validation measurements
    pipeline = fit_full_pipeline(candidate, state)  # Fits the final pipeline on all original training data
    predictions = pipeline.predict(state["test"])  # Evaluates the untouched Part A test rows
    return candidate, pipeline, predictions  # Returns final model and predictions for reporting


def make_residual_frame(test_df, predictions):  # Stores actual errors alongside city and distance fields
    frame = test_df[["city", "distance_km"]].copy()  # Keeps only segment information
    frame["residual"] = test_df["delivery_time_min"].to_numpy() - predictions  # Defines residual as actual minus predicted
    return frame  # Returns test diagnostics without changing the source data


def summarize_residuals(frame):  # Calculates mean and sample spread of test residuals
    return {"mean": float(frame["residual"].mean()), "std": float(frame["residual"].std()), "rmse": float(root_mean_squared_error(frame["residual"], np.zeros(len(frame)))), "mae": float(frame["residual"].abs().mean())}  # Summarizes overall test error


def make_distance_groups(frame):  # Applies the fixed training-time business boundaries
    frame["distance_group"] = pd.cut(frame["distance_km"], bins=[0, 3, 7, np.inf], labels=["Short", "Medium", "Long"], include_lowest=True).astype(object).fillna("Distance Missing")  # Preserves missing distances
    order = ["Short", "Medium", "Long", "Distance Missing"]  # Keeps report rows in business order
    frame["distance_group"] = pd.Categorical(frame["distance_group"], categories=order, ordered=True)  # Orders groups without dropping missing rows
    return frame  # Returns the grouped copy


def group_metrics(frame, group_name):  # Calculates count, RMSE, and residual spread for each segment
    rows = []  # Starts an empty result table
    for label, group in frame.groupby(group_name, observed=True, sort=True): rows.append({"group": str(label), "count": len(group), "rmse": float(root_mean_squared_error(group["residual"], np.zeros(len(group)))), "residual_std": float(group["residual"].std())})  # Measures each segment
    return rows  # Returns the summary rows


def test_segment_results(test_df, predictions):  # Summarizes overall, city, and distance test errors
    frame = make_residual_frame(test_df, predictions)  # Computes actual-minus-predicted errors
    distance_frame = make_distance_groups(frame.copy())  # Adds fixed distance categories and a missing group
    return {"overall": summarize_residuals(frame), "city": group_metrics(frame, "city"), "distance": group_metrics(distance_frame, "distance_group")}  # Keeps test diagnostics together


def distance_error_pattern(distance_rows):  # Checks whether residual spread consistently grows by distance group
    values = [row["residual_std"] for row in distance_rows if row["group"] in ["Short", "Medium", "Long"]]  # Reads only known-distance groups
    return "increased with distance" if len(values) == 3 and values[0] <= values[1] <= values[2] else "did not increase consistently with distance"  # Reports the measured pattern


def weakest_distance_segment(distance_rows):  # Finds the distance segment with the largest measured RMSE
    known_rows = [row for row in distance_rows if row["rmse"] == row["rmse"]]  # Skips groups with undefined scores
    weakest = max(known_rows, key=lambda row: row["rmse"])  # Selects the largest error group
    return f"{weakest['group']} (RMSE {weakest['rmse']:.2f} minutes)"  # Returns a business-readable segment label


def evaluate_final_model(state):  # Computes the one final test evaluation and its segment diagnostics
    candidate, pipeline, predictions = fit_and_predict_final(state)  # Selects and refits before test evaluation
    metrics = {"rmse": float(root_mean_squared_error(state["test"]["delivery_time_min"], predictions)), "mae": float(mean_absolute_error(state["test"]["delivery_time_min"], predictions)), "r2": float(r2_score(state["test"]["delivery_time_min"], predictions))}  # Calculates final test metrics
    metrics["baseline_rmse"] = test_baseline_rmse(state)  # Measures baseline test error only for reporting
    state["final"] = {"candidate": candidate, "pipeline": pipeline, "predictions": predictions, "metrics": metrics, "segments": test_segment_results(state["test"], predictions)}  # Stores measured final results


def test_baseline_rmse(state):  # Measures the full-training-mean baseline on test rows for reporting only
    target = state["test"]["delivery_time_min"]  # Reads test targets after model selection is complete
    mean_value = state["train"]["delivery_time_min"].mean()
    predictions = np.full(len(target), mean_value)  # Predicts the same development mean for every test order
    return float(root_mean_squared_error(target, predictions))  # Returns a reporting-only baseline score


def save_pipeline(pipeline):  # Saves and checks the final compressed model file
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)  # Creates the model folder when needed
    joblib.dump(pipeline, MODEL_PATH, compress=3)  # Saves preprocessing, counts, and model together
    size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)  # Measures the actual compressed size
    return check_model_size(size_mb)  # Checks the limit and returns artifact details


def check_model_size(size_mb):  # Stops if the saved file exceeds the requested limit
    if size_mb >= 25: raise ValueError(f"Saved ETA model is too large: {size_mb:.2f} MB")  # Reports the measured size
    return {"path": MODEL_PATH, "size_mb": size_mb, "sha256": hash_file(MODEL_PATH)}  # Returns size and file hash


def verify_loaded_predictions(original, loaded, test_df):  # Checks a trusted reload against the original pipeline
    sample = test_df.head(5)  # Uses five test rows only for a serialization check
    original_values, loaded_values = original.predict(sample), loaded.predict(sample)
    np.testing.assert_allclose(original_values, loaded_values, rtol=0, atol=1e-9)
    return float(np.max(np.abs(original_values - loaded_values)))


def save_and_check_pipeline(pipeline, test_df):  # Saves, reloads, and verifies the final model
    artifact = save_pipeline(pipeline)  # Writes and size-checks the model file
    loaded = joblib.load(MODEL_PATH)  # Reloads the file created by this workflow
    difference = verify_loaded_predictions(pipeline, loaded, test_df)
    return {**artifact, "reload_evidence": f"Five test predictions matched before serialization and after reload (maximum absolute difference {difference:.3g} min)."}


def make_final_experiment(candidate, metrics, data_hash):  # Creates the only experiment row allowed to contain test metrics
    row = make_experiment("FINAL", candidate["name"], data_hash, candidate["params"], candidate["cv_mean"], candidate["cv_std"], candidate["val_metrics"], "Selected without test results; test metrics recorded after final refit.")  # Builds the selected model row
    row.update({"test_rmse": metrics["rmse"], "test_mae": metrics["mae"], "test_r2": metrics["r2"]})  # Adds final-only test scores
    return row  # Returns the completed FINAL row


def add_final_experiment(state):  # Appends exactly one final test result row
    final = state["final"]  # Reads the selected model and its measured scores
    state["experiments"].append(make_final_experiment(final["candidate"], final["metrics"], state["data_hash"]))  # Adds test values only to FINAL
    assert sum(row["run_id"] == "FINAL" for row in state["experiments"]) == 1, "Experiment log must have one FINAL row."  # Enforces the final-row rule


def verify_experiment_rows(state):  # Checks test-score and data-hash discipline before writing
    final_rows = [row for row in state["experiments"] if row["run_id"] == "FINAL"]  # Finds final test metrics
    assert len(state["experiments"]) >= 12 and len(final_rows) == 1, "Experiment log needs at least 12 rows and one FINAL row."  # Checks required row counts
    assert all(row["data_version"] == state["data_hash"] for row in state["experiments"]), "Experiment data hashes do not match."  # Checks one training version
    assert len({row["run_id"] for row in state["experiments"]}) == len(state["experiments"]), "Run IDs must be unique."
    for field in ("cv_rmse_mean", "cv_rmse_std", "val_rmse"):
        assert all(np.isfinite(float(row[field])) for row in state["experiments"]), f"Missing or invalid {field}."
    assert all(np.isfinite(float(final_rows[0][field])) for field in ("test_rmse", "test_mae", "test_r2")), "FINAL must have finite test metrics."
    assert all(not row["test_rmse"] and not row["test_mae"] and not row["test_r2"] for row in state["experiments"] if row["run_id"] != "FINAL"), "Only FINAL may contain test metrics."  # Protects test discipline


def write_experiment_log(state):  # Writes the experiment file using the exact requested columns
    verify_experiment_rows(state)  # Checks row count, hash, and test-metric rules
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)  # Creates the experiment folder
    pd.DataFrame(state["experiments"], columns=LOG_COLUMNS).to_csv(LOG_PATH, index=False)  # Writes only the required fields


def format_metric(value):  # Formats a measured value for a readable report table
    return f"{value:.3f}" if value is not None else "—"  # Shows missing CV values clearly


def format_model_comparison(state):  # Builds the eight-model comparison table
    rows = ["| Model | CV RMSE | Validation RMSE | Validation MAE | Validation R² |", "|---|---:|---:|---:|---:|"]  # Starts the required table
    for candidate in state["candidates"]: rows.append(f"| {candidate['name']} | {format_metric(candidate['cv_mean'])} | {format_metric(candidate['val_metrics']['rmse'])} | {format_metric(candidate['val_metrics']['mae'])} | {format_metric(candidate['val_metrics']['r2'])} |")  # Adds measured candidate scores
    return "\n".join(rows)  # Returns a Markdown table


def format_knn_table(search):  # Builds the CV table for every tested KNN value
    rows = ["| K | Mean CV RMSE |", "|---:|---:|"]  # Starts the requested KNN table
    for params, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"]): rows.append(f"| {params['model__n_neighbors']} | {-score:.3f} |")  # Adds each measured k result
    return "\n".join(rows)  # Returns the KNN Markdown table


def format_regularization_table(state):  # Builds the best-parameter summary for three linear penalties
    rows = ["| Model | Best Penalty | CV RMSE | Validation RMSE | Validation MAE | Validation R² |", "|---|---:|---:|---:|---:|---:|"]  # Starts the comparison table
    for name in ["Ridge", "Lasso", "ElasticNet"]: rows.append(format_regularization_row(find_candidate(state, name)))  # Adds each selected setting
    return "\n".join(rows)  # Returns the regularization table


def format_regularization_row(candidate):  # Formats one selected regularization model
    scores = candidate["val_metrics"]  # Reads validation metrics
    return f"| {candidate['name']} | {candidate['params']} | {candidate['cv_mean']:.3f} ± {candidate['cv_std']:.3f} | {scores['rmse']:.3f} | {scores['mae']:.3f} | {scores['r2']:.3f} |"  # Adds measured results


def find_candidate(state, name):  # Finds a model by its report name
    return next(candidate for candidate in state["candidates"] if candidate["name"] == name)  # Returns the matching candidate


def top_linear_coefficients(state):  # Finds the three largest fitted linear coefficients
    names = find_candidate(state, "Linear Regression")["pipeline"].named_steps["preprocess"].get_feature_names_out()  # Gets encoded feature names
    values = find_candidate(state, "Linear Regression")["pipeline"].named_steps["model"].coef_  # Reads fitted coefficients
    order = np.argsort(np.abs(values))[::-1][:3]  # Sorts by absolute coefficient size
    return [(str(names[index]), float(values[index])) for index in order]  # Returns the three strongest terms


def coefficient_baselines(state):  # Gets the category dropped by each linear encoder
    encoder = find_candidate(state, "Linear Regression")["pipeline"].named_steps["preprocess"].named_transformers_["cat"].named_steps["encoder"]  # Finds the fitted category encoder
    return {name: str(values[0]) for name, values in zip(CATEGORICAL_FEATURES, encoder.categories_)}  # Maps each feature to its baseline


def coefficient_note(name, baselines):  # Explains a linear coefficient in plain language
    for feature, baseline in baselines.items():  # Checks whether the term is one-hot encoded
        if name.startswith(f"cat__{feature}_"): return f"Difference from `{baseline}`, the dropped baseline for `{feature}`."  # Explains a category comparison
    return "Minutes per one scaled feature unit."  # Explains a scaled numeric feature


def format_coefficient_table(state):  # Creates a simple coefficient interpretation table
    baselines = coefficient_baselines(state)  # Reads dropped categories from the fitted encoder
    rows = ["| Feature | Coefficient | Interpretation |", "|---|---:|---|"]  # Starts the coefficient table
    for name, value in top_linear_coefficients(state): rows.append(f"| `{name}` | {value:.4f} | {coefficient_note(name, baselines)} |")  # Adds actual values and meaning
    return "\n".join(rows)  # Returns the coefficient table


def lasso_zero_coefficients(state):  # Finds features removed by the fitted Lasso model
    pipeline = find_candidate(state, "Lasso")["pipeline"]  # Reads the selected Lasso pipeline
    names = pipeline.named_steps["preprocess"].get_feature_names_out()  # Gets the matching transformed feature names
    values = pipeline.named_steps["model"].coef_  # Reads fitted Lasso coefficients
    return [str(name) for name, value in zip(names, values) if value == 0]  # Returns exact zeros as required


def format_importance_table(rows):  # Formats a five-feature importance result
    table = ["| Feature | Importance |", "|---|---:|"]  # Starts an importance table
    for name, score in rows: table.append(f"| `{name}` | {score:.6f} |")  # Adds one measured feature
    return "\n".join(table)  # Returns the Markdown table


def format_segment_table(rows, distance=False):  # Formats city or distance group metrics
    if distance: header = ["| Distance Group | Number of Orders | RMSE | Residual Standard Deviation |", "|---|---:|---:|---:|"]  # Starts distance columns
    else: header = ["| City | Number of Orders | RMSE |", "|---|---:|---:|"]  # Starts city columns
    for row in rows: header.append(segment_table_row(row, distance))  # Adds each observed segment
    return "\n".join(header)  # Returns the segment table


def segment_table_row(row, distance):  # Formats a city or distance result row
    if distance: return f"| {row['group']} | {row['count']} | {row['rmse']:.3f} | {row['residual_std']:.3f} |"  # Includes distance residual spread
    return f"| {row['group']} | {row['count']} | {row['rmse']:.3f} |"  # Includes city order count and RMSE


def search_summary(state, name):  # Returns selected search settings and CV score
    search = state["searches"][name]  # Reads the fitted search object
    return search.best_params_, -float(search.best_score_)  # Returns best settings and positive RMSE


def format_search_section(state):  # Formats both required hyperparameter search results
    grid_params, grid_score = search_summary(state, "Ridge")  # Reads the exhaustive Ridge search
    random_params, random_score = search_summary(state, "Random Forest")  # Reads the randomized forest search
    return SEARCH_TEMPLATE.format(grid_count=len(ALPHA_VALUES), grid_params=grid_params, grid_rmse=grid_score, random_count=20, random_params=random_params, random_rmse=random_score)  # Reports actual search results


def format_business_section(state):  # Adds the business and target description
    return BUSINESS_TEMPLATE  # Reuses the approved problem framing


def format_data_section(state):  # Adds actual row counts and split sizes
    return DATA_TEMPLATE.format(train_rows=len(state["train"]), development_rows=len(state["development"]), validation_rows=len(state["validation"]), test_rows=len(state["test"]))  # Reports observed split sizes


def format_feature_section(state):  # Adds the reused feature and preprocessing description
    return FEATURE_TEMPLATE.format(feature_count=len(FEATURE_COLUMNS), numeric_count=len(NUMERIC_FEATURES), categorical_count=len(CATEGORICAL_FEATURES), restaurant_count=len(state["freq_counts"]))  # Reports actual feature counts


def format_baseline_section(state):  # Adds measured baseline validation scores
    metrics = find_candidate(state, "Baseline")["val_metrics"]  # Reads baseline validation scores
    mean_value = state["development"]["delivery_time_min"].mean()  # Uses development targets only
    return BASELINE_TEMPLATE.format(baseline_mean=mean_value, rmse=metrics["rmse"], mae=metrics["mae"], r2=metrics["r2"])  # Writes actual baseline results


def format_linear_section(state):  # Adds Linear Regression results and coefficient analysis
    candidate = find_candidate(state, "Linear Regression")  # Reads the fitted linear candidate
    scores = candidate["val_metrics"]  # Reads its validation results
    return LINEAR_TEMPLATE.format(rmse=scores["rmse"], mae=scores["mae"], r2=scores["r2"], cv_mean=candidate["cv_mean"], cv_std=candidate["cv_std"], coefficient_table=format_coefficient_table(state))  # Writes measured coefficients


def format_knn_section(state):  # Adds the KNN comparison and chosen neighbour count
    candidate = find_candidate(state, "KNN")  # Reads the selected KNN candidate
    scores = candidate["val_metrics"]  # Reads its validation metrics
    return KNN_TEMPLATE.format(best_k=candidate["params"]["n_neighbors"], rmse=scores["rmse"], mae=scores["mae"], r2=scores["r2"], knn_table=format_knn_table(state["searches"]["KNN"]))  # Writes all K results


def format_regularization_section(state):  # Adds regularization and Lasso sparsity results
    table = format_regularization_table(state)  # Builds the measured model comparison
    grids = (
        f"All three families searched alpha values `{ALPHA_VALUES}`. ElasticNet also "
        "searched L1 ratios `[0.1, 0.5, 0.9]`. The [experiment log](../experiments/experiment_log.csv) lists five-fold "
        "mean and standard deviation of CV RMSE and shared validation RMSE for every combination."
    )
    return REGULARIZATION_TEMPLATE.format(regularization_table=table) + "\n" + grids + "\n\n" + format_lasso_section(state)


def format_lasso_section(state):  # Adds Lasso's exact-zero coefficient results
    names = lasso_zero_coefficients(state)  # Finds all zero-valued transformed coefficients
    return LASSO_TEMPLATE.format(zero_count=len(names), zero_names=", ".join(f"`{name}`" for name in names) or "None")  # Reports measured sparsity


def format_rank_section(state):  # Adds the development design matrix rank check
    rank, columns = state["rank"]  # Reads the observed matrix values
    return RANK_TEMPLATE.format(rank=rank, columns=columns, rows=len(state["train"]))


def format_forest_section(state):  # Adds Random Forest metrics and OOB results
    candidate = find_candidate(state, "Random Forest")  # Reads the best randomized forest
    metrics = candidate["val_metrics"]  # Reads its validation metrics
    params = candidate["params"]  # Reads its selected tree settings
    return FOREST_TEMPLATE.format(rmse=metrics["rmse"], mae=metrics["mae"], r2=metrics["r2"], cv_mean=candidate["cv_mean"], cv_std=candidate["cv_std"], oob=candidate["oob_r2"], r2_gap=metrics["r2"] - candidate["oob_r2"], estimators=params["n_estimators"], depth=params["max_depth"], leaf=params["min_samples_leaf"])


def format_importance_section(state):  # Adds impurity and permutation importance tables
    importance = find_candidate(state, "Random Forest")["importance"]  # Reads measured forest importance
    impurity = format_importance_table(importance["impurity"])  # Formats split-based scores
    permutation = format_importance_table(importance["permutation"])  # Formats validation permutation scores
    return IMPORTANCE_TEMPLATE.format(impurity_table=impurity, permutation_table=permutation)  # Shows both methods


def format_xgboost_section(state):  # Adds measured XGBoost results and settings
    candidate = find_candidate(state, "XGBoost")  # Reads the early-stopped model
    metrics = candidate["val_metrics"]  # Reads validation scores
    params = json.dumps(candidate["params"], sort_keys=True)  # Shows the model settings clearly
    return XGBOOST_TEMPLATE.format(best_iteration=candidate["best_iteration"], rmse=metrics["rmse"], mae=metrics["mae"], r2=metrics["r2"], cv_mean=candidate["cv_mean"], cv_std=candidate["cv_std"], parameters=params)  # Writes actual results


def format_comparison_section(state):  # Adds the consolidated model comparison
    return "### 14. Model Comparison\n" + format_model_comparison(state)  # Shows all eight measured candidates


def format_tracking_section(state):  # Adds experiment log count and data hash
    return TRACKING_TEMPLATE.format(experiment_count=len(state["experiments"]), data_hash=state["data_hash"])  # Reports the actual log size


def format_selection_section(state):  # Explains the validation-selected final model
    candidate = choose_final_candidate(state)  # Selects without looking at test results
    return SELECTION_TEMPLATE.format(model=candidate["name"], params=json.dumps(candidate["params"], sort_keys=True))  # Reports model and settings


def format_test_section(state):  # Adds final selected model test metrics
    metrics = state["final"]["metrics"]  # Reads the one final test evaluation
    reduction = 100 * (1 - metrics["rmse"] / metrics["baseline_rmse"])  # Compares test errors without affecting model selection
    return TEST_TEMPLATE.format(
        **metrics, train_mean=state["train"]["delivery_time_min"].mean(),
        rmse_reduction=reduction, target_result="met" if reduction >= 30 else "missed",
    )


def format_residual_section(state):  # Adds overall test residual statistics
    summary = state["final"]["segments"]["overall"]  # Reads residual summary values
    return RESIDUAL_TEMPLATE.format(mean=summary["mean"], std=summary["std"], rmse=summary["rmse"], mae=summary["mae"])  # Writes measured error statistics


def format_city_section(state):  # Adds city-level test performance
    table = format_segment_table(state["final"]["segments"]["city"])  # Builds the city RMSE table
    return CITY_TEMPLATE.format(city_table=table)  # Inserts the measured table


def format_distance_section(state):  # Adds distance-level performance including missing values
    table = format_segment_table(state["final"]["segments"]["distance"], distance=True)  # Keeps missing-distance orders visible
    return DISTANCE_TEMPLATE.format(distance_table=table)  # Inserts all distance groups


def format_interpretation_section(state):  # Adds actual error pattern, weakest segment, and limitations
    segments = state["final"]["segments"]  # Reads test diagnostics
    weakest = weakest_distance_segment(segments["distance"])  # Finds the largest distance-group RMSE
    pattern = distance_error_pattern(segments["distance"])  # Checks residual spread across known distances
    return INTERPRETATION_TEMPLATE.format(mae=state["final"]["metrics"]["mae"], weakest_segment=weakest, error_pattern=pattern)  # Writes business interpretation


def format_artifact_section(state):  # Adds model size, fingerprint, and safe-loading note
    artifact = state["final"]["artifact"]  # Reads the saved pipeline details
    return ARTIFACT_TEMPLATE.format(
        size_bytes=os.path.getsize(artifact["path"]), model_hash=artifact["sha256"],
        reload_evidence=artifact["reload_evidence"],
    )


REPORT_SECTIONS = [format_business_section, format_data_section, format_feature_section, format_baseline_section, format_linear_section, format_knn_section, format_regularization_section, format_rank_section, format_forest_section, format_importance_section, format_xgboost_section, format_search_section, format_comparison_section, format_tracking_section, format_selection_section, format_test_section, format_residual_section, format_city_section, format_distance_section, format_interpretation_section, format_artifact_section]  # Keeps report sections in blueprint order


def build_commit7_report(state):  # Builds all Commit 7 report sections from measured results
    return "\n\n".join(section(state) for section in REPORT_SECTIONS)  # Combines sections in the documented order


def update_eta_report(state):
    train, test, counts = state["train"], state["test"], state["freq_counts"]
    train_features, _ = validate_feature_outputs(train, test, counts)
    base_report = build_eta_framing_report(train, test, train_features, counts).rstrip()
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    report_text = base_report + "\n\n" + COMMIT7_MARKER + "\n\n" + build_commit7_report(state)  # Adds fresh measured results
    with open(REPORT_PATH, "w", encoding="utf-8") as report_file: report_file.write(report_text)  # Replaces only the report output


def prepare_final_artifacts(state):  # Saves and reload-checks the final selected pipeline
    artifact = save_and_check_pipeline(state["final"]["pipeline"], state["test"])  # Creates and verifies the compressed model
    state["final"]["artifact"] = artifact  # Saves its size and hash for reporting
    add_final_experiment(state)  # Adds final test scores to the single FINAL row


def write_outputs(state):  # Writes the experiment log and updated consolidated report
    write_experiment_log(state)  # Saves all model runs and final-only test metrics
    update_eta_report(state)  # Adds the actual Commit 7 results to the report


def complete_model_evaluation(state):  # Runs comparisons and final test evaluation in order
    make_model_comparison(state)  # Runs checks, models, and development-only searches
    evaluate_final_model(state)  # Selects, refits, and evaluates the final model once


def save_and_write_outputs(state):  # Saves the final artifact and result files
    prepare_final_artifacts(state)  # Saves and verifies the final pipeline and FINAL log row
    write_outputs(state)  # Writes the requested log and report


def print_final_summary(state):  # Prints the selected model and saved file details
    print(f"Selected {state['final']['candidate']['name']}; test RMSE={state['final']['metrics']['rmse']:.3f}, MAE={state['final']['metrics']['mae']:.3f}, R2={state['final']['metrics']['r2']:.3f}")  # Prints final measured results
    print(f"Saved model: {MODEL_PATH} ({state['final']['artifact']['size_mb']:.3f} MB)")  # Confirms the model file location and size


def run_eta_modelling():  # Runs Commit 7 without changing the Part A splits
    state = make_model_state()  # Loads the original files and shared validation split
    complete_model_evaluation(state)  # Runs comparisons and evaluates the selected model
    save_and_write_outputs(state)  # Saves the model, experiment log, and report
    print_final_summary(state)  # Shows final measured results


if __name__ == "__main__":  # Starts the workflow when this module is run directly
    run_eta_modelling()  # Runs the same workflow as the scripts/partB_eta.py entry point
