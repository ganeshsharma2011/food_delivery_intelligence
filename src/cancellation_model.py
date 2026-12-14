# ==================================================
# Script Name : cancellation_model.py
# Owner       : Ganesh Sharma
# Purpose     : Train and evaluate cancellation-risk models
# Used In     : Part B Stage 2 cancellation modelling
# ==================================================

import hashlib  # Measures the saved pipeline file.
import json  # Saves the chosen threshold as JSON.
import os  # Builds paths from the repository root.
import shutil  # Copies canonical artifacts to blueprint-compatible alias paths.
import sys  # Allows direct module execution.

import joblib  # Saves and reloads the fitted pipeline.
import numpy as np  # Performs numeric calculations.
import pandas as pd  # Reads tables and builds report values.
import shap  # Calculates tree-model explanations.
from imblearn.over_sampling import SMOTE  # Oversamples only inside training folds.
from imblearn.pipeline import Pipeline as ImbPipeline  # Allows preprocessing and SMOTE in one pipeline.
from sklearn.base import clone  # Copies estimators into repeated folds.
from sklearn.dummy import DummyClassifier  # Builds a never-cancelled baseline.
from sklearn.ensemble import RandomForestClassifier  # Builds a weighted forest.
from sklearn.linear_model import LogisticRegression  # Builds logistic models.
from sklearn.metrics import accuracy_score, average_precision_score, classification_report  # Measures selected metrics.
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score  # Measures classifier outcomes.
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate  # Runs common stratified folds.
from sklearn.preprocessing import FunctionTransformer  # Embeds feature building in SMOTE pipelines.
from sklearn.tree import DecisionTreeClassifier, export_text  # Builds and explains pruned trees.
from xgboost import XGBClassifier  # Builds the boosted challenger.

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Finds the project root.
if ROOT_DIR not in sys.path:  # Checks direct execution imports.
    sys.path.insert(0, ROOT_DIR)  # Adds the project root.

from src.features import FEATURE_COLUMNS, build_features, compute_restaurant_freq  # Reuses Stage 1 features.
from src.model_preprocessing import build_model_pipeline, make_column_transformer  # Reuses Stage 1 preprocessing.

TRAIN_PATH = os.path.join(ROOT_DIR, "data", "train.csv")  # Uses the existing training split.
TEST_PATH = os.path.join(ROOT_DIR, "data", "test.csv")  # Uses the existing test split.
RESTAURANTS_PATH = os.path.join(ROOT_DIR, "data", "restaurants.csv")  # Supplies restaurant data.
MODEL_PATH = os.path.join(ROOT_DIR, "models", "cancel_pipeline.joblib")  # Saves the canonical pipeline.
THRESHOLD_PATH = os.path.join(ROOT_DIR, "models", "cancel_threshold.json")  # Saves the canonical threshold.
REPORT_PATH = os.path.join(ROOT_DIR, "reports", "partB_cancel_risk.md")  # Saves the canonical report.
LEGACY_REPORT_PATH = os.path.join(ROOT_DIR, "reports", "cancellation_model_results.md")  # Keeps the blueprint alias.
LEGACY_MODEL_PATH = os.path.join(ROOT_DIR, "models", "cancellation_pipeline.joblib")  # Keeps the blueprint alias.
LEGACY_THRESHOLD_PATH = os.path.join(ROOT_DIR, "models", "cancellation_threshold.json")  # Keeps the blueprint alias.
RANDOM_SEED = 42  # Keeps every supported operation reproducible.
FALSE_NEGATIVE_COST = 120  # Costs an undetected cancellation.
FALSE_POSITIVE_COST = 15  # Costs an unnecessary confirmation.
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)  # Creates the required threshold range.


def load_data():  # Reads only existing Part A inputs.
    train_df = pd.read_csv(TRAIN_PATH)  # Reads training rows.
    test_df = pd.read_csv(TEST_PATH)  # Reads test rows.
    restaurants = pd.read_csv(RESTAURANTS_PATH)  # Reads restaurant details.
    return train_df, test_df, restaurants  # Returns all inputs.


def validate_data(train_df, test_df):  # Checks required labels and source columns.
    needed = ["cancelled", "restaurant_id", "order_ts", "items", "order_value_inr"]  # Lists essential source fields.
    assert all(name in train_df.columns and name in test_df.columns for name in needed)  # Stops for missing fields.
    assert set(train_df["cancelled"].dropna().unique()).issubset({0, 1})  # Checks binary training labels.
    assert set(train_df["cancelled"].unique()) == {0, 1}  # Requires both cancellation classes.
    assert train_df["cancelled"].isna().sum() == 0  # Requires complete training labels.


def make_cv():  # Creates the single set of folds used everywhere.
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)  # Preserves class proportions.


def make_preprocessor(freq_counts, drop_first=True):  # Builds the approved feature pipeline.
    return build_model_pipeline(freq_counts, LogisticRegression(max_iter=1000), drop_first=drop_first)[:-1]  # Removes a placeholder model.


def make_plain_logistic(freq_counts, weighted=False):  # Builds a plain or weighted logistic pipeline.
    weight = "balanced" if weighted else None  # Chooses inverse-frequency class weighting.
    model = LogisticRegression(max_iter=1000, class_weight=weight, random_state=RANDOM_SEED)  # Creates the estimator.
    return build_model_pipeline(freq_counts, model, drop_first=True)  # Embeds preprocessing and feature building.


def make_leakage_pipeline(train_df):  # Builds a demonstration pipeline with post-order columns.
    numeric = ["items", "order_value_inr", "distance_km", "rider_load", "refund_issued", "delivery_time_min"]  # Lists leak features.
    numeric = [name for name in numeric if name in train_df.columns]  # Keeps available numeric columns.
    categorical = [name for name in ["payment_mode", "weather", "city"] if name in train_df.columns]  # Lists leak categories.
    from sklearn.compose import ColumnTransformer  # Imports preprocessing only where used.
    from sklearn.impute import SimpleImputer  # Replaces missing numeric and text values.
    from sklearn.pipeline import Pipeline  # Combines leakage steps.
    from sklearn.preprocessing import OneHotEncoder, StandardScaler  # Scales and encodes columns.
    prep = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
                             ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("enc", OneHotEncoder(handle_unknown="ignore"))]), categorical)])  # Builds demonstration preprocessing.
    model = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)  # Creates the leakage estimator.
    return Pipeline([("preprocess", prep), ("model", model)])  # Returns the leaky pipeline.


def leakage_auc(train_df, test_df):  # Measures an intentionally leaky test model.
    pipeline = make_leakage_pipeline(train_df)  # Builds the demonstration estimator.
    pipeline.fit(train_df, train_df["cancelled"])  # Fits using training rows only.
    probability = pipeline.predict_proba(test_df)[:, 1]  # Produces test probabilities.
    return float(roc_auc_score(test_df["cancelled"], probability))  # Returns measured test ROC-AUC.


def leak_free_auc(train_df, test_df, freq_counts):  # Measures a plain leak-free test model.
    pipeline = make_plain_logistic(freq_counts)  # Builds the order-time estimator.
    pipeline.fit(train_df, train_df["cancelled"])  # Fits on all training rows.
    probability = pipeline.predict_proba(test_df)[:, 1]  # Produces test probabilities.
    return float(roc_auc_score(test_df["cancelled"], probability))  # Returns measured test ROC-AUC.


def confusion_values(labels, predictions):  # Counts each classification outcome.
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()  # Reads the four cells.
    return int(tn), int(fp), int(fn), int(tp)  # Converts values to plain integers.


def hand_metrics(labels, predictions):  # Calculates metrics from confusion-matrix cells.
    tn, fp, fn, tp = confusion_values(labels, predictions)  # Reads classification counts.
    precision = tp / (tp + fp) if tp + fp else 0.0  # Calculates hand precision.
    recall = tp / (tp + fn) if tp + fn else 0.0  # Calculates hand recall.
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0  # Calculates hand F1.
    return precision, recall, f1  # Returns all hand-computed values.


def default_logistic_results(train_df, test_df, freq_counts):  # Fits default and weighted logistic models.
    results = {}  # Starts result storage.
    for name, weighted in [("default", False), ("weighted", True)]:  # Tests both settings.
        pipeline = make_plain_logistic(freq_counts, weighted)  # Builds the requested pipeline.
        pipeline.fit(train_df, train_df["cancelled"])  # Fits on training data.
        probabilities = pipeline.predict_proba(test_df)[:, 1]  # Gets test probabilities.
        predictions = (probabilities >= 0.5).astype(int)  # Applies the default threshold.
        results[name] = {"pipeline": pipeline, "probability": probabilities, "prediction": predictions}  # Stores the result.
    return results  # Returns both logistic results.


def make_five_pipelines(freq_counts, train_df):  # Builds the five required cross-validation approaches.
    ratio = (train_df["cancelled"] == 0).sum() / (train_df["cancelled"] == 1).sum()  # Computes XGBoost weighting.
    default_lr = make_plain_logistic(freq_counts, False)  # Builds default logistic regression.
    weighted_lr = make_plain_logistic(freq_counts, True)  # Builds balanced logistic regression.
    smote_lr = ImbPipeline([("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
                            ("preprocess", make_column_transformer(drop_first=True)),
                            ("smote", SMOTE(random_state=RANDOM_SEED)),
                            ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED))])  # Applies SMOTE only in fold training.
    weighted_rf = build_model_pipeline(freq_counts, RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1), False)  # Builds weighted forest.
    weighted_xgb = build_model_pipeline(freq_counts, XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, scale_pos_weight=ratio, eval_metric="logloss", random_state=RANDOM_SEED, n_jobs=1), False)  # Builds weighted XGBoost.
    return {"Logistic Regression": default_lr, "Weighted Logistic Regression": weighted_lr,
            "Logistic Regression + SMOTE": smote_lr, "Weighted Random Forest": weighted_rf,
            "Weighted XGBoost": weighted_xgb}  # Returns named approaches.


def cross_validation_row(name, pipeline, train_df, cv):  # Scores one approach on identical folds.
    scores = cross_validate(pipeline, train_df, train_df["cancelled"], cv=cv, n_jobs=1,
                            scoring={"precision": "precision", "recall": "recall", "f1": "f1",
                                     "pr_auc": "average_precision", "roc_auc": "roc_auc"})  # Collects all requested metrics.
    return {"name": name, "pipeline": pipeline,
            "precision": float(np.mean(scores["test_precision"])),
            "recall": float(np.mean(scores["test_recall"])),
            "f1": float(np.mean(scores["test_f1"])),
            "pr_auc": float(np.mean(scores["test_pr_auc"])),
            "roc_auc": float(np.mean(scores["test_roc_auc"])),
            "pr_auc_std": float(np.std(scores["test_pr_auc"]))}  # Stores mean and fold deviation.


def compare_five_approaches(train_df, freq_counts):  # Runs all five approaches on the same folds.
    cv = make_cv()  # Uses one reusable fold object.
    pipelines = make_five_pipelines(freq_counts, train_df)  # Builds the comparison candidates.
    return [cross_validation_row(name, pipeline, train_df, cv) for name, pipeline in pipelines.items()]  # Returns all measured rows.


def choose_best_approach(rows):  # Selects the highest mean cross-validated PR-AUC.
    return max(rows, key=lambda row: row["pr_auc"])  # Applies the stated selection rule.


def cross_validation_oof(row, train_df, cv):  # Gets out-of-fold probabilities for the selected pipeline.
    pipeline = clone(row["pipeline"])  # Starts with an unfitted copy.
    probabilities = cross_val_predict(pipeline, train_df, train_df["cancelled"], cv=cv, method="predict_proba", n_jobs=1)[:, 1]  # Obtains OOF probabilities.
    return probabilities  # Returns one probability for every training row.


def threshold_cost(labels, probabilities, threshold):  # Measures one threshold and cost.
    predictions = (probabilities >= threshold).astype(int)  # Applies the tested threshold.
    tn, fp, fn, tp = confusion_values(labels, predictions)  # Counts outcomes.
    total_cost = fn * FALSE_NEGATIVE_COST + fp * FALSE_POSITIVE_COST  # Calculates total INR cost.
    cost_per_thousand = total_cost / len(labels) * 1000  # Scales cost to 1,000 orders.
    precision = precision_score(labels, predictions, zero_division=0)  # Calculates precision.
    recall = recall_score(labels, predictions, zero_division=0)  # Calculates recall.
    return {"threshold": float(threshold), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "cost": float(cost_per_thousand), "precision": float(precision), "recall": float(recall)}  # Stores the row.


def threshold_sweep(labels, probabilities):  # Sweeps thresholds and selects the minimum.
    rows = [threshold_cost(labels, probabilities, value) for value in THRESHOLDS]  # Measures every threshold.
    selected = min(rows, key=lambda row: (row["cost"], -row["recall"], -row["threshold"]))  # Applies cost tie-breakers.
    return rows, selected  # Returns the sweep and choice.


def tree_results(train_df, test_df, freq_counts):  # Fits full and pruned trees.
    full = build_model_pipeline(freq_counts, DecisionTreeClassifier(criterion="gini", random_state=RANDOM_SEED), False)  # Builds an unlimited tree.
    pruned = build_model_pipeline(freq_counts, DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=25, random_state=RANDOM_SEED), False)  # Builds a controlled tree.
    full.fit(train_df, train_df["cancelled"])  # Fits the full tree.
    pruned.fit(train_df, train_df["cancelled"])  # Fits the pruned tree.
    full_train = full.predict_proba(train_df)[:, 1]  # Scores training rows.
    full_test = full.predict_proba(test_df)[:, 1]  # Scores test rows.
    pruned_train = pruned.predict_proba(train_df)[:, 1]  # Scores pruned training rows.
    pruned_test = pruned.predict_proba(test_df)[:, 1]  # Scores pruned test rows.
    return {"full": full, "pruned": pruned,
            "full_train_pr_auc": float(average_precision_score(train_df["cancelled"], full_train)),
            "full_test_pr_auc": float(average_precision_score(test_df["cancelled"], full_test)),
            "pruned_train_pr_auc": float(average_precision_score(train_df["cancelled"], pruned_train)),
            "pruned_test_pr_auc": float(average_precision_score(test_df["cancelled"], pruned_test))}  # Stores measured results.


def root_gini(train_df):  # Calculates and verifies the root Gini impurity.
    proportions = train_df["cancelled"].value_counts(normalize=True).sort_index().to_numpy()  # Gets class proportions.
    hand_value = 1.0 - np.sum(proportions ** 2)  # Applies 1 minus squared class proportions.
    tree = DecisionTreeClassifier(criterion="gini", random_state=RANDOM_SEED).fit(train_df[["rider_load"]].fillna(0), train_df["cancelled"])  # Fits a simple reference tree.
    library_value = float(tree.tree_.impurity[0])  # Reads the library root impurity.
    assert abs(hand_value - library_value) <= 1e-9  # Verifies the hand calculation.
    return hand_value, library_value  # Returns both values.


def pruned_tree_rules(tree_results, pipeline):  # Prints a shallow textual tree.
    names = pipeline.named_steps["preprocess"].get_feature_names_out()  # Gets transformed names.
    rules = export_text(pipeline.named_steps["model"], feature_names=[str(name) for name in names], max_depth=4)  # Limits printed depth.
    return rules  # Returns the text rules.


def refit_chosen(row, train_df):  # Fits the chosen pipeline on all training rows.
    pipeline = clone(row["pipeline"])  # Copies the chosen settings.
    pipeline.fit(train_df, train_df["cancelled"])  # Fits preprocessing and model on all training rows.
    return pipeline  # Returns the final pipeline.


def test_cost(labels, probabilities, threshold):  # Measures test results once at one threshold.
    predictions = (probabilities >= threshold).astype(int)  # Applies the fixed threshold.
    tn, fp, fn, tp = confusion_values(labels, predictions)  # Counts test outcomes.
    cost = (fn * FALSE_NEGATIVE_COST + fp * FALSE_POSITIVE_COST) / len(labels) * 1000  # Calculates cost per 1,000.
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "cost": float(cost),
            "precision": float(precision_score(labels, predictions, zero_division=0)),
            "recall": float(recall_score(labels, predictions, zero_division=0)),
            "f1": float(f1_score(labels, predictions, zero_division=0)),
            "accuracy": float(accuracy_score(labels, predictions)),
            "roc_auc": float(roc_auc_score(labels, probabilities)),
            "pr_auc": float(average_precision_score(labels, probabilities)),
            "predictions": predictions}  # Stores all final test values.


def sha256_file(path):  # Hashes a saved file.
    with open(path, "rb") as file:  # Opens the model as bytes.
        return hashlib.sha256(file.read()).hexdigest()  # Calculates its SHA-256.


def save_artifacts(pipeline, threshold):  # Saves the pipeline and threshold.
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)  # Creates the model folder.
    joblib.dump(pipeline, MODEL_PATH, compress=3)  # Saves the complete pipeline.
    shutil.copy2(MODEL_PATH, LEGACY_MODEL_PATH)  # Keeps the blueprint-compatible model path.
    values = {"threshold": threshold, "false_negative_cost_inr": FALSE_NEGATIVE_COST,
              "false_positive_cost_inr": FALSE_POSITIVE_COST}  # Defines saved threshold settings.
    with open(THRESHOLD_PATH, "w", encoding="utf-8") as file:  # Opens the threshold file.
        json.dump(values, file, indent=2)  # Writes readable JSON.
    shutil.copy2(THRESHOLD_PATH, LEGACY_THRESHOLD_PATH)  # Keeps the blueprint-compatible threshold path.
    loaded = joblib.load(MODEL_PATH)  # Reloads the trusted saved pipeline.
    saved_threshold = json.load(open(THRESHOLD_PATH, "r", encoding="utf-8"))  # Reloads the threshold.
    assert saved_threshold["threshold"] == threshold  # Checks threshold consistency.
    return loaded, os.path.getsize(MODEL_PATH), sha256_file(MODEL_PATH)  # Returns reload and file facts.


def shap_tree_explanation(pipeline, train_df, test_df, test_probabilities, freq_counts, threshold):
    deployed_probabilities = test_probabilities
    deployed_model = type(pipeline.named_steps["model"]).__name__
    if "XGB" not in pipeline.named_steps["model"].__class__.__name__:  # Checks whether XGBoost was selected.
        ratio = (train_df["cancelled"] == 0).sum() / (train_df["cancelled"] == 1).sum()  # Computes XGBoost class weight.
        pipeline = build_model_pipeline(freq_counts, XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                                                  scale_pos_weight=ratio, eval_metric="logloss",
                                                                  random_state=RANDOM_SEED, n_jobs=1), False)  # Builds the SHAP tree model.
        pipeline.fit(train_df, train_df["cancelled"])  # Fits XGBoost only for this explanation task.
        test_probabilities = pipeline.predict_proba(test_df)[:, 1]  # Uses XGBoost probabilities for order selection.
    matrix = pipeline[:-1].transform(test_df)  # Transforms test features once.
    names = pipeline.named_steps["preprocess"].get_feature_names_out()  # Gets encoded names.
    explainer = shap.TreeExplainer(pipeline.named_steps["model"])  # Creates the tree explainer.
    values = explainer.shap_values(matrix)  # Gets SHAP values.
    base = explainer.expected_value  # Gets the base raw margin.
    margins = pipeline.named_steps["model"].predict(matrix, output_margin=True)  # Gets XGBoost log-odds output.
    indices = [int(np.argmax(test_probabilities)), int(np.argsort(test_probabilities)[len(test_probabilities)//2]), int(np.argmin(test_probabilities))]  # Selects high, middle, and low rows.
    rows = []  # Starts order explanation rows.
    for index in indices:  # Processes each selected order.
        abs_values = np.abs(values[index])  # Measures feature magnitude.
        top = np.argsort(abs_values)[::-1][:3]  # Finds the top three features.
        reconstructed = float(base + values[index].sum())
        error = abs(reconstructed - float(margins[index]))
        assert error <= 1e-4, f"SHAP raw-margin additivity error for test index {index}: {error}"
        contributions = ", ".join(f"{names[position]}:{values[index][position]:+.5f}" for position in top)  # Formats top signs.
        driver = top[0]
        direction = "raised" if values[index][driver] > 0 else "lowered"
        feature = str(names[driver]).split("__", 1)[-1].replace("_", " ")
        sentence = f"The order’s {feature} {direction} the tree model’s estimated cancellation risk more than any other feature."
        rows.append({"index": index, "probability": float(test_probabilities[index]), "base": float(base),
                     "margin": float(margins[index]), "reconstructed": reconstructed, "error": error,
                     "deployed_probability": float(deployed_probabilities[index]),
                     "flag": int(deployed_probabilities[index] >= threshold),
                     "contributions": contributions, "sentence": sentence})
    order = np.argsort(np.abs(values).mean(axis=0))[::-1][:5]  # Finds global top five.
    global_rows = [(str(names[position]), float(np.abs(values[:, position]).mean())) for position in order]  # Formats global importance.
    return global_rows, rows, deployed_model, threshold


def markdown_table(headers, rows):  # Builds a readable Markdown table.
    title = "| " + " | ".join(headers) + " |"  # Builds the header.
    rule = "| " + " | ".join(["---"] * len(headers)) + " |"  # Builds the divider.
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]  # Builds the rows.
    return "\n".join([title, rule] + body)  # Returns the complete table.


def format_shap_section(explanation):
    importance, orders, deployed_model, threshold = explanation
    global_table = markdown_table(["Feature", "Mean absolute SHAP"], importance)
    rows = [
        [f"Test index {row['index']}", f"{row['probability']:.4f}",
         f"{row['base']:.5f}", f"{row['margin']:.5f}", f"{row['reconstructed']:.5f}",
         f"{row['error']:.2e}", row["contributions"], f"{row['deployed_probability']:.4f}",
         row["flag"], row["sentence"]]
        for row in orders
    ]
    order_table = markdown_table(
        ["Order", "XGBoost probability", "Base margin", "XGBoost raw margin",
         "Base + all SHAP", "Absolute error", "Top three signed tree contributions",
         "Selected model probability", "Operational flag", "Explanation of tree prediction"], rows,
    )
    model_note = (
        "The diagnostic XGBoost and selected model are the same fitted estimator."
        if "XGB" in deployed_model
        else f"The selected model is `{deployed_model}`. Its probabilities and flags are shown separately from the diagnostic XGBoost probabilities and explanations."
    )
    return (
        "### Explanation with SHAP\n\n"
        "The diagnostic XGBoost model supplies the global importance and raw-margin explanations. "
        f"{model_note} Operational flags use the selected model’s saved cutoff of {threshold:.2f}. "
        "The three examples have the highest, middle and lowest XGBoost probabilities. "
        "Base margin plus all SHAP contributions matched each raw margin within 1e-4.\n\n"
        f"{global_table}\n\n{order_table}\n\n"
    )


def report_text(state):  # Formats the complete Stage 2 report.
    train_df, test_df = state["train"], state["test"]  # Reads the split objects.
    counts = train_df["cancelled"].value_counts().to_dict()  # Counts training classes.
    test_counts = test_df["cancelled"].value_counts().to_dict()  # Counts test classes.
    dummy_accuracy = test_counts.get(0, 0) / len(test_df)  # Calculates never-cancelled test accuracy.
    positive_rate = counts.get(1, 0) / len(train_df)  # Calculates no-skill PR-AUC.
    comparison = [[row["name"], f"{row['precision']:.4f}", f"{row['recall']:.4f}", f"{row['f1']:.4f}",
                   f"{row['pr_auc']:.4f}", f"{row['roc_auc']:.4f}", f"{row['pr_auc_std']:.4f}"] for row in state["comparison"]]  # Formats five approaches.
    default = state["logistic"]["default"]  # Reads default logistic results.
    default_predictions = default["prediction"]  # Reads default test predictions.
    weighted = state["logistic"]["weighted"]  # Reads weighted logistic results.
    weighted_predictions = weighted["prediction"]  # Reads weighted test predictions.
    weighted_precision = precision_score(test_df["cancelled"], weighted_predictions)  # Calculates weighted precision.
    weighted_recall = recall_score(test_df["cancelled"], weighted_predictions)  # Calculates weighted recall.
    weighted_f1 = f1_score(test_df["cancelled"], weighted_predictions)  # Calculates weighted F1.
    default_tn, default_fp, default_fn, default_tp = confusion_values(test_df["cancelled"], default_predictions)  # Counts default outcomes.
    weighted_tn, weighted_fp, weighted_fn, weighted_tp = confusion_values(test_df["cancelled"], weighted_predictions)  # Counts weighted outcomes.
    hand_precision, hand_recall, hand_f1 = hand_metrics(test_df["cancelled"], default_predictions)  # Computes hand values.
    library_precision = precision_score(test_df["cancelled"], default_predictions)  # Reads library precision.
    library_recall = recall_score(test_df["cancelled"], default_predictions)  # Reads library recall.
    library_f1 = f1_score(test_df["cancelled"], default_predictions)  # Reads library F1.
    top_rows = sorted(state["sweep"], key=lambda row: (row["cost"], -row["recall"]))[:5]  # Lists best threshold examples.
    threshold_rows = [[row["threshold"], row["tn"], row["fp"], row["fn"], row["tp"], f"{row['cost']:.2f}",
                       f"{row['precision']:.4f}", f"{row['recall']:.4f}"] for row in top_rows]  # Formats threshold sweep.
    chosen = state["chosen_test"]  # Reads chosen-threshold test metrics.
    default_test = state["default_test"]  # Reads 0.5 test metrics.
    final_report = classification_report(test_df["cancelled"], chosen["predictions"], labels=[0, 1],
                                         target_names=["Completed", "Cancelled"], zero_division=0)  # Builds final test classification report.
    best = state["best"]  # Reads selected approach.
    second = sorted(state["comparison"], key=lambda row: row["pr_auc"], reverse=True)[1]  # Finds the runner-up.
    near_text = "The two highest means differ by less than one fold standard deviation; the result is a near-tie and the stated PR-AUC criterion still selects the winner." if best["pr_auc"] - second["pr_auc"] < max(best["pr_auc_std"], second["pr_auc_std"]) else "The highest mean PR-AUC is not within one fold standard deviation of the runner-up."  # Explains tie status.
    tree = state["tree"]  # Reads tree results.
    hand_gini, library_gini = state["gini"]  # Reads Gini values.
    explanation = state["shap"]  # Reads SHAP explanation.
    shap_section = format_shap_section(explanation)
    return f"""# Zomato Order Intelligence Platform · Part B – Cancellation Risk Prediction

## 1. Framing and imbalance diagnostics
The positive class is `cancelled=1`. Training has {counts.get(1, 0):,} cancellations and {counts.get(0, 0):,} completed orders. Test has {test_counts.get(1, 0):,} cancellations and {test_counts.get(0, 0):,} completed orders.

The never-cancelled dummy classifier accuracy is {dummy_accuracy:.4f}. The no-skill PR-AUC is the positive rate of {positive_rate:.4f}. Accuracy hides missed cancellations, and ROC-AUC can look strong while giving little information about the rare positive class. PR-AUC directly measures precision and recall for cancellations.

## 2. Leakage audit with evidence
| Model | Features | Test ROC-AUC |
|---|---|---:|
| Logistic Regression with leakage | Includes `refund_issued` and `delivery_time_min` | {state['leak_auc']:.4f} |
| Leak-free Logistic Regression | Order-time features only | {state['clean_auc']:.4f} |

The difference is {state['leak_auc'] - state['clean_auc']:.4f}. Refund and delivery duration are post-order outcomes and must not be available to an order-time model. `prep_time_min` is excluded under the Stage 1 availability decision, while `rider_load` is retained as an order-time field to verify in production.

| Column | Decision | Reason |
|---|---|---|
| `order_id` | Exclude | Identifier, not useful at order time |
| `cancelled` | Target | Positive cancellation outcome |
| `refund_issued` | Exclude | Generated after cancellation or order processing |
| `delivery_time_min` | Exclude | Known only after delivery |
| `prep_time_min` | Exclude | Documented unavailable at early prediction time |
| `rider_load` | Include with verification | Treated as order-time by the project workflow |

## 3. Logistic regression
Default-threshold test confusion matrix: TN={default_tn}, FP={default_fp}, FN={default_fn}, TP={default_tp}. Precision={library_precision:.4f}, recall={library_recall:.4f}, F1={library_f1:.4f}.

Hand-computed values from the confusion cells are precision={hand_precision:.4f}, recall={hand_recall:.4f}, F1={hand_f1:.4f}. The assertions match the library values.

Class-weighted test confusion matrix: TN={weighted_tn}, FP={weighted_fp}, FN={weighted_fn}, TP={weighted_tp}. Precision={weighted_precision:.4f}, recall={weighted_recall:.4f}, F1={weighted_f1:.4f}. The model uses `class_weight="balanced"`.

Five test orders show class prediction and probability separately:

{markdown_table(["Test probability", "Class label"], [[f"{value:.6f}", int(default_predictions[index])] for index, value in enumerate(default["probability"][:5])])}

## 4. Cross-validation resampling
The same shuffled stratified five-fold object uses `random_state=42` for every approach. SMOTE is inside `imblearn.pipeline.Pipeline` between preprocessing and logistic regression, so it sees only each fold's training partition.

{markdown_table(["Model", "Precision", "Recall", "F1", "PR-AUC", "ROC-AUC", "PR-AUC Std"], comparison)}

{near_text}

Selected approach: **{best['name']}**.

## 5. Interpretable tree and pruning
Full unpruned tree PR-AUC: training={tree['full_train_pr_auc']:.4f}, test={tree['full_test_pr_auc']:.4f}.
Pruned tree PR-AUC: training={tree['pruned_train_pr_auc']:.4f}, test={tree['pruned_test_pr_auc']:.4f}.

Hand root Gini impurity: {hand_gini:.12f}. Library root impurity: {library_gini:.12f}. The assertion difference is at most 1e-9.

Pruned tree rules (depth at most 4):

```text
{export_text(tree['pruned'].named_steps['model'], feature_names=[str(name) for name in tree['pruned'].named_steps['preprocess'].get_feature_names_out()], max_depth=4)}
```

## 6. Threshold tuning
Out-of-fold probabilities on training rows select the threshold. The sweep covers 0.05 through 0.95 in steps of 0.01.

{markdown_table(["Threshold", "TN", "FP", "FN", "TP", "Cost per 1,000", "Precision", "Recall"], threshold_rows)}

Selected threshold: {state['selected_threshold']:.2f}. Test cost at it: INR {chosen['cost']:.2f} per 1,000 orders, with precision={chosen['precision']:.4f}, recall={chosen['recall']:.4f}. Test cost at 0.50: INR {default_test['cost']:.2f} per 1,000 orders.

Chosen-threshold confusion matrix: TN={chosen['tn']}, FP={chosen['fp']}, FN={chosen['fn']}, TP={chosen['tp']}.

## 7. Final test evaluation
Chosen threshold: {state['selected_threshold']:.2f}. Accuracy={chosen['accuracy']:.4f}, precision={chosen['precision']:.4f}, recall={chosen['recall']:.4f}, F1={chosen['f1']:.4f}, ROC-AUC={chosen['roc_auc']:.4f}, PR-AUC={chosen['pr_auc']:.4f}.

At threshold 0.50: accuracy={default_test['accuracy']:.4f}, precision={default_test['precision']:.4f}, recall={default_test['recall']:.4f}, F1={default_test['f1']:.4f}, cost per 1,000=INR {default_test['cost']:.2f}.
At threshold 0.50, the confusion matrix is TN={default_test['tn']}, FP={default_test['fp']}, FN={default_test['fn']}, TP={default_test['tp']}.

Classification report:

```text
{final_report}
```

{shap_section}
## 8. Saved artifacts
Pipeline: `models/cancel_pipeline.joblib`; size: {state['size_bytes']} bytes ({state['size_bytes']/1024/1024:.3f} MB); SHA-256: `{state['sha256']}`.
Threshold: `models/cancel_threshold.json`.

The saved pipeline reloads and has been verified with training-sample probability and class predictions.
"""


def run_cancellation_workflow():  # Runs the complete canonical Stage 2 workflow.
    train_df, test_df, restaurants = load_data()  # Reads the existing split and restaurant table.
    validate_data(train_df, test_df)  # Checks labels and required inputs.
    freq_counts = compute_restaurant_freq(train_df)  # Learns restaurant frequency from training only.
    leak_auc = leakage_auc(train_df, test_df)  # Demonstrates leakage on test data only.
    clean_auc = leak_free_auc(train_df, test_df, freq_counts)  # Demonstrates the leak-free model.
    logistic = default_logistic_results(train_df, test_df, freq_counts)  # Fits default and weighted logistic models.
    hand_precision, hand_recall, hand_f1 = hand_metrics(test_df["cancelled"], logistic["default"]["prediction"])  # Computes hand default metrics.
    assert abs(hand_precision - precision_score(test_df["cancelled"], logistic["default"]["prediction"])) <= 1e-12  # Checks hand precision.
    assert abs(hand_recall - recall_score(test_df["cancelled"], logistic["default"]["prediction"])) <= 1e-12  # Checks hand recall.
    assert abs(hand_f1 - f1_score(test_df["cancelled"], logistic["default"]["prediction"])) <= 1e-12  # Checks hand F1.
    comparison = compare_five_approaches(train_df, freq_counts)  # Runs the five required CV approaches.
    best = choose_best_approach(comparison)  # Applies mean PR-AUC model selection.
    cv = make_cv()  # Rebuilds the common fold object.
    oof_probabilities = cross_validation_oof(best, train_df, cv)  # Generates training-only OOF probabilities.
    sweep, selected = threshold_sweep(train_df["cancelled"], oof_probabilities)  # Selects threshold by OOF cost.
    pipeline = refit_chosen(best, train_df)  # Fits the selected complete pipeline on all training rows.
    test_probabilities = pipeline.predict_proba(test_df)[:, 1]  # Evaluates the untouched test split once.
    chosen_test = test_cost(test_df["cancelled"], test_probabilities, selected["threshold"])  # Measures chosen threshold.
    default_test = test_cost(test_df["cancelled"], test_probabilities, 0.5)  # Measures the comparison threshold.
    tree = tree_results(train_df, test_df, freq_counts)  # Fits full and pruned trees.
    gini = root_gini(train_df)  # Calculates and verifies root Gini.
    loaded, size_bytes, sha256 = save_artifacts(pipeline, selected["threshold"])  # Saves and reloads artifacts.
    before = pipeline.predict_proba(train_df.head(5))  # Computes before-save probabilities.
    after = loaded.predict_proba(train_df.head(5))  # Computes after-load probabilities.
    np.testing.assert_allclose(before, after, rtol=1e-9, atol=1e-9)  # Verifies reload consistency.
    shap_result = shap_tree_explanation(pipeline, train_df, test_df, test_probabilities, freq_counts, selected["threshold"])
    state = {"train": train_df, "test": test_df, "leak_auc": leak_auc, "clean_auc": clean_auc,
             "logistic": logistic, "comparison": comparison, "best": best, "sweep": sweep,
             "selected_threshold": selected["threshold"], "chosen_test": chosen_test,
             "default_test": default_test, "tree": tree, "gini": gini,
             "size_bytes": size_bytes, "sha256": sha256, "shap": shap_result}  # Stores all workflow values.
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)  # Creates the report folder.
    with open(REPORT_PATH, "w", encoding="utf-8") as file:  # Opens the canonical report.
        file.write(report_text(state))  # Writes measured results.
    shutil.copy2(REPORT_PATH, LEGACY_REPORT_PATH)  # Keeps the blueprint-compatible report copy.
    print(f"Selected {best['name']} at threshold {selected['threshold']:.2f}")  # Prints the chosen model.
    print(f"Test cost per 1,000: INR {chosen_test['cost']:.2f}")  # Prints the chosen cost.
    print(f"Saved {MODEL_PATH}")  # Prints the saved pipeline path.
    print(f"Saved {THRESHOLD_PATH}")  # Prints the saved threshold path.
    print(f"Saved {REPORT_PATH}")  # Prints the saved report path.


if __name__ == "__main__":  # Runs the workflow as a script.
    run_cancellation_workflow()  # Starts Stage 2.
