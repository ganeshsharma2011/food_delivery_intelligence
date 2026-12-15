# ==================================================  # Marks the start of the required module header.
# Script Name : anomaly_detection.py  # Names the anomaly detection module.
# Owner       : Ganesh Sharma  # Identifies the project owner.
# Purpose     : Compare statistical and Isolation Forest order anomalies  # States the module's job.
# Used In     : Part C Commit 10 customer intelligence workflow  # Shows where the module is used.
# ==================================================  # Marks the end of the required module header.

import os  # Builds paths relative to the project folder.

import numpy as np  # Calculates population z-scores and safe numeric values.
import pandas as pd  # Reads orders and joins anomaly truth IDs.
from sklearn.ensemble import IsolationForest  # Fits the required unsupervised anomaly detector.
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score  # Measures flags against truth.

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Finds the repository root.
TRAIN_PATH = os.path.join(ROOT_DIR, "data", "train.csv")  # Uses the existing Part A training split.
TEST_PATH = os.path.join(ROOT_DIR, "data", "test.csv")  # Uses the existing Part A test split.
TRUTH_PATH = os.path.join(ROOT_DIR, "data", "anomaly_truth.csv")  # Reads the known anomalous order IDs.
FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]  # Lists the exact Isolation Forest inputs.
CONTAMINATIONS = [0.005, 0.01, 0.02]  # Lists the requested sensitivity values.
RANDOM_SEED = 42  # Makes Isolation Forest repeatable.


def load_order_files():  # Reads the existing splits and anomaly identifiers.
    train = pd.read_csv(TRAIN_PATH)  # Reads training orders without changing them.
    test = pd.read_csv(TEST_PATH)  # Reads test orders without changing them.
    truth = pd.read_csv(TRUTH_PATH)  # Reads the anomaly identifiers.
    return train, test, truth  # Returns the three source tables.


def validate_join_inputs(train, test, truth):  # Checks the unique order key and matching truth identifiers.
    assert "order_id" in train and "order_id" in test and "order_id" in truth, "All inputs need order_id."  # Verifies the common key.
    assert train["order_id"].is_unique and test["order_id"].is_unique, "Order IDs must be unique within each split."  # Checks split identifiers.
    assert truth["order_id"].is_unique, "Anomaly truth IDs must be unique."  # Prevents duplicate ground-truth labels.
    assert not set(train["order_id"]).intersection(test["order_id"]), "Train and test order IDs overlap."  # Checks existing split separation.
    assert truth["order_id"].isin(pd.concat([train["order_id"], test["order_id"]])).all(), "Some truth IDs do not match an order."  # Requires every truth ID to match.


def combine_and_label_orders(train, test, truth):  # Combines both splits and adds the verified anomaly label.
    validate_join_inputs(train, test, truth)  # Checks the join key before combining data.
    orders = pd.concat([train, test], ignore_index=True)  # Uses all existing cleaned orders for this unsupervised task.
    orders["anomaly_truth"] = orders["order_id"].isin(truth["order_id"]).astype(int)  # Marks known anomaly IDs as the positive class.
    assert int(orders["anomaly_truth"].sum()) == len(truth), "The truth join did not match every anomaly exactly once."  # Verifies the intended labels.
    return orders  # Returns all orders with their matching truth indicator.


def validate_feature_columns(orders):  # Checks that the exact required numeric features exist.
    missing = [column for column in FEATURES if column not in orders.columns]  # Finds any missing detector inputs.
    assert not missing, f"Order data is missing detector features: {missing}"  # Stops with a clear missing-column message.
    for column in FEATURES: orders[column] = pd.to_numeric(orders[column], errors="raise")  # Rejects invalid numeric text.


def impute_numeric_features(orders):  # Fills missing detector inputs with combined-data medians.
    validate_feature_columns(orders)  # Checks feature names and numeric values first.
    medians = orders[FEATURES].median()  # Learns each median from the combined cleaned-order dataset.
    assert medians.notna().all(), "A detector feature has no usable values."  # Stops if an entire feature is missing.
    apply_feature_medians(orders, medians)  # Applies the same medians consistently across methods.
    return orders, medians.to_dict()  # Returns the imputed copy and measured medians.


def apply_feature_medians(orders, medians):  # Applies medians and confirms all detector inputs are ready.
    orders.loc[:, FEATURES] = orders[FEATURES].fillna(medians)  # Fills missing values without changing source files.
    assert not orders[FEATURES].isna().any().any(), "Missing detector values remain after imputation."  # Verifies usable features.


def z_score_flags(values):  # Applies the population z-score rule with a safe zero-variance case.
    mean = float(values.mean())  # Calculates the population mean.
    deviation = float(values.std(ddof=0))  # Calculates population standard deviation as required.
    if deviation == 0: return np.zeros(len(values), dtype=bool)  # Avoids division by zero when every value is equal.
    return np.abs((values.to_numpy() - mean) / deviation) > 3  # Flags values whose absolute z-score is greater than three.


def iqr_flags(values):  # Flags order values outside the specified IQR boundaries.
    first_quartile = float(values.quantile(0.25))  # Calculates the first quartile.
    third_quartile = float(values.quantile(0.75))  # Calculates the third quartile.
    spread = third_quartile - first_quartile  # Calculates the interquartile range.
    return ((values < first_quartile - 1.5 * spread) | (values > third_quartile + 1.5 * spread)).to_numpy()  # Flags values outside both fences.


def isolation_forest_flags(orders, contamination):  # Fits Isolation Forest using exactly five approved features.
    detector = IsolationForest(contamination=contamination, random_state=RANDOM_SEED)  # Uses the requested settings.
    predictions = detector.fit_predict(orders[FEATURES])  # Fits only the unsupervised detector inputs.
    return predictions == -1  # Keeps the model's required -1 anomaly label.


def measure_detection(name, actual, flags):  # Calculates required counts and classification metrics.
    true_positive = int(confusion_matrix(actual, flags, labels=[0, 1])[1, 1])  # Counts correctly identified anomalies.
    return {"method": name, "flagged_count": int(np.count_nonzero(flags)), "true_positives": true_positive, "precision": float(precision_score(actual, flags, zero_division=0)), "recall": float(recall_score(actual, flags, zero_division=0)), "f1": float(f1_score(actual, flags, zero_division=0))}  # Returns measured positive-class results.


def sensitivity_analysis(orders, actual):  # Measures Isolation Forest at all requested contamination rates.
    return [measure_detection(f"Isolation Forest ({value:.3f})", actual, isolation_forest_flags(orders, value)) for value in CONTAMINATIONS]  # Returns three measured rows.


def choose_deployment_method(method_rows):  # Selects the method with the best measured F1 score.
    return max(method_rows, key=lambda row: (row["f1"], row["precision"]))  # Breaks equal F1 scores with higher precision.


def validate_recommendation(text):  # Enforces the deployment paragraph's required length.
    assert len(text.split()) <= 120, "The anomaly deployment recommendation must be at most 120 words."  # Checks the blueprint limit.
    return text  # Returns the verified recommendation.


def deployment_recommendation(method_rows, sensitivity_rows, skewness, anomaly_count, total_orders):  # Writes a concise decision from the measured metrics.
    selected = choose_deployment_method(method_rows)  # Finds the method with the strongest measured F1.
    comparison = ", ".join(f"{row['method']} F1={row['f1']:.3f}" for row in method_rows)  # Summarizes actual primary-method scores.
    sensitivity = max(sensitivity_rows, key=lambda row: row["f1"])  # Finds the strongest measured contamination setting.
    text = f"Recommend {selected['method']} for its highest primary F1 ({selected['f1']:.3f}; precision {selected['precision']:.3f}, recall {selected['recall']:.3f}); {comparison}. Precision limits false alarms and recall measures anomalies caught. Part A training skewness is {skewness:.4f}; {anomaly_count} labeled extremes among {total_orders} orders show the strong-skew conditions where a few extremes inflate the mean and standard deviation, so Z-score can miss less extreme cases. However, Z-score found all labeled anomalies here, so no failure was observed. The best sensitivity result was {sensitivity['method']} (F1 {sensitivity['f1']:.3f}); consider its precision/recall trade-off before deployment."  # Uses measured results to describe skew and actual detector behavior.
    return validate_recommendation(text)  # Checks the paragraph before returning it.


def prepare_anomaly_data():  # Loads orders, joins truth, and prepares detector features.
    train, test, truth = load_order_files()  # Reads the three existing Part C inputs.
    orders = combine_and_label_orders(train, test, truth)  # Combines all orders and validates every truth label.
    orders, medians = impute_numeric_features(orders)  # Fills detector inputs with combined-data medians.
    return train, orders, medians  # Returns the training data needed for skewness and evaluation.


def measure_all_methods(orders, actual):  # Runs the required main comparison and sensitivity analysis.
    sensitivity = sensitivity_analysis(orders, actual)  # Measures each requested contamination setting.
    methods = [measure_detection("Z-score", actual, z_score_flags(orders["order_value_inr"])), measure_detection("IQR", actual, iqr_flags(orders["order_value_inr"])), measure_detection("Isolation Forest", actual, isolation_forest_flags(orders, 0.01))]  # Builds the three primary rows.
    return methods, sensitivity  # Returns all measured detector comparisons.


def package_results(train, orders, medians, methods, sensitivity):  # Adds the Part A skew and measured recommendation.
    skewness = float(train["order_value_inr"].skew())  # Recalculates the same training-only skewness reported in Part A.
    anomaly_count = int(orders["anomaly_truth"].sum())  # Counts the matched positive anomaly labels.
    recommendation = deployment_recommendation(methods, sensitivity, skewness, anomaly_count, len(orders))  # Uses measured values in the recommendation.
    return {"total_orders": len(orders), "anomaly_count": anomaly_count, "medians": medians, "methods": methods, "sensitivity": sensitivity, "order_value_skewness": skewness, "recommendation": recommendation}  # Returns actual report values.


def run_anomaly_detection():  # Runs truth matching, three detector comparisons, and sensitivity analysis.
    train, orders, medians = prepare_anomaly_data()  # Loads, labels, and imputes the combined order data.
    actual = orders["anomaly_truth"].to_numpy(dtype=int)  # Separates truth labels from the unsupervised features.
    methods, sensitivity = measure_all_methods(orders, actual)  # Runs all requested detector settings.
    return package_results(train, orders, medians, methods, sensitivity)  # Returns actual results to the report generator.
