# ==================================================  # Marks the start of the required script header.
# Script Name : partC_customer_intelligence.py  # Names the runnable Part C script.
# Owner       : Ganesh Sharma  # Identifies the project owner.
# Purpose     : Run customer, anomaly, and restaurant intelligence analyses  # States the script's job.
# Used In     : Part C Commit 10 command-line execution  # Shows where the script is used.
# ==================================================  # Marks the end of the required script header.

import os  # Creates the report folder and builds project paths.
import sys  # Makes source modules importable when run as a script.

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Finds the repository root.
if ROOT_DIR not in sys.path:  # Checks whether project imports will work.
    sys.path.insert(0, ROOT_DIR)  # Adds the repository root to the Python search path.

from src.anomaly_detection import run_anomaly_detection  # Imports the measured anomaly workflow.
from src.customer_segmentation import run_customer_segmentation  # Imports the customer grouping and PCA workflow.
from src.restaurant_recommender import run_restaurant_recommender  # Imports the collaborative filtering workflow.

REPORT_PATH = os.path.join(ROOT_DIR, "reports", "partC_customer_intelligence.md")  # Sets the required final report location.


def run_all_analyses():  # Runs the three independent Part C analyses.
    customers = run_customer_segmentation()  # Segments customers and calculates PCA.
    anomalies = run_anomaly_detection()  # Evaluates anomaly methods against known truth.
    restaurants = run_restaurant_recommender()  # Evaluates restaurant recommendations and builds final lists.
    return {"customers": customers, "anomalies": anomalies, "restaurants": restaurants}  # Collects report-ready results.


def markdown_table(headers, rows):  # Formats a Markdown table from measured rows.
    heading = "| " + " | ".join(headers) + " |"  # Creates the table headings.
    divider = "| " + " | ".join(["---"] * len(headers)) + " |"  # Creates the Markdown divider.
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]  # Formats each data row.
    return "\n".join([heading, divider] + body)  # Returns the complete Markdown table.


def segment_label(profile):  # Combines a cluster number with its measured business name.
    return f"{profile['segment']} – {profile['business_name']}"  # Makes each segment easy to identify.


def format_dunn(value):  # Displays a defined or degenerate Dunn result clearly.
    return "Undefined (zero diameter)" if value is None else f"{value:.4f}"  # Avoids showing a misleading number.


def kmeans_table(customers):  # Builds the required K-Means comparison table.
    rows = [[row["k"], f"{row['wcss']:.2f}", format_dunn(row["dunn"])] for row in customers["evaluations"]]  # Formats all six measured candidates.
    return markdown_table(["K", "WCSS", "Dunn Index"], rows)  # Returns the WCSS and Dunn table.


def selection_explanation(customers):  # Explains the actual elbow-and-Dunn selection.
    selected = next(row for row in customers["evaluations"] if row["k"] == customers["selected_k"])  # Reads the selected candidate's results.
    candidates = [row for row in customers["evaluations"] if abs(row["k"] - customers["elbow_k"]) <= 1]  # Reads the elbow neighborhood.
    return f"The endpoint-line distance method places the WCSS elbow at K={customers['elbow_k']}. Among that K and its immediate neighbors, K={customers['selected_k']} has the largest Dunn index ({format_dunn(selected['dunn'])}); its WCSS is {selected['wcss']:.2f}. The rule balances the visible WCSS bend with separation instead of choosing the largest Dunn value across every K."  # States the measured selection rule and result.


def profile_table(customers):  # Formats original-scale profile means and business actions.
    rows = [[segment_label(row), row["customer_count"], f"{row['monthly_orders']:.2f}", f"{row['avg_order_value_inr']:.2f}", f"{row['promo_share']:.3f}", f"{row['late_night_share']:.3f}", row["business_name"], row["recommended_action"]] for row in customers["profiles"]]  # Uses unscaled customer values.
    return markdown_table(["Segment", "Customer Count", "Monthly Orders", "Average Order Value (INR)", "Promo Share", "Late-Night Share", "Business Name", "Recommended Action"], rows)  # Returns the required segment profile table.


def business_action_lines(customers):  # Lists the actions separately for quick business use.
    return [f"- **{segment_label(row)}:** {row['recommended_action']}" for row in customers["profiles"]]  # Reuses each measured profile action.


def pca_variance_table(customers):  # Formats variance results for all four components.
    rows = [[row["component"], f"{row['explained_variance_ratio']:.4f}", f"{row['cumulative_variance']:.4f}"] for row in customers["variance_rows"]]  # Formats actual PCA values.
    return markdown_table(["Component", "Explained Variance Ratio", "Cumulative Variance"], rows)  # Returns the required variance table.


def centroid_table(customers):  # Formats the first two PCA coordinates of final cluster centers.
    rows = [[segment_label(customers["profiles"][index]), f"{row['pc1']:.4f}", f"{row['pc2']:.4f}"] for index, row in enumerate(customers["centroid_rows"])]  # Uses fitted PCA coordinates.
    return markdown_table(["Segment", "PC1 Coordinate", "PC2 Coordinate"], rows)  # Returns the centroid table.


def pca_limitations(customers):  # Writes exactly two PCA limitation sentences using measured variance.
    retained = sum(row["explained_variance_ratio"] for row in customers["variance_rows"][:2]) * 100  # Calculates variance retained by the first two components.
    discarded = 100 - retained  # Calculates the remaining variance.
    return f"PCA is a linear dimensionality-reduction method and may not preserve nonlinear customer relationships; the first two components retain {retained:.2f}% of the variance. The first two components may discard the remaining {discarded:.2f}% of information represented by later components."  # Returns exactly two sentences.


def segmentation_lines(customers):  # Builds every customer segmentation and PCA report section.
    introduction = f"### 1.1 Dataset and Methodology\nThe dataset contains {len(customers['customers']):,} customers and uses the four required behavioral features. Missing feature values before optional median imputation: {customers['missing_feature_values']}. StandardScaler was fitted once on all customers; the scaled values were used for K-Means and PCA, while the profile table uses original values.\n"  # Reports the actual dataset and preparation.
    cluster_part = ["### 1.2 K-Means Evaluation", kmeans_table(customers), "", "### 1.3 Selection of K", selection_explanation(customers), ""]  # Adds candidate scores and selection rationale.
    profile_part = ["### 1.4 Customer Segment Profiles", profile_table(customers), "", "### 1.5 Business Actions"] + business_action_lines(customers) + [""]  # Adds profile and action tables.
    pca_part = ["### 1.6 PCA Results", pca_variance_table(customers), f"\nComponents needed to retain at least 95% of variance: {customers['components_for_95_percent']}.", "", "Cluster centroid coordinates:", centroid_table(customers), "", "### 1.7 PCA Limitations", pca_limitations(customers)]  # Adds PCA results and two limitations.
    return ["## 1. Customer Segmentation", "", introduction, *cluster_part, *profile_part, *pca_part, ""]  # Returns all segmentation report lines.


def anomaly_table(anomalies):  # Formats primary detector counts and metrics.
    rows = [[row["method"], row["flagged_count"], row["true_positives"], f"{row['precision']:.4f}", f"{row['recall']:.4f}", f"{row['f1']:.4f}"] for row in anomalies["methods"]]  # Uses measured predictions.
    return markdown_table(["Method", "Flagged Count", "True Positives", "Precision", "Recall", "F1"], rows)  # Returns the comparison table.


def sensitivity_table(anomalies):  # Formats the three Isolation Forest contamination results.
    rows = [[row["method"].split("(")[1].rstrip(")"), row["flagged_count"], row["true_positives"], f"{row['precision']:.4f}", f"{row['recall']:.4f}", f"{row['f1']:.4f}"] for row in anomalies["sensitivity"]]  # Uses actual sensitivity measurements.
    return markdown_table(["Contamination", "Flagged Count", "True Positives", "Precision", "Recall", "F1"], rows)  # Returns the sensitivity table.


def anomaly_lines(anomalies):  # Builds every anomaly detection report section.
    method = f"### 2.1 Dataset and Methodology\nThe combined existing splits contain {anomalies['total_orders']:,} orders. Ground truth was joined by the verified unique `order_id`; {anomalies['anomaly_count']:,} orders are labeled anomalous. Missing values in the five Isolation Forest inputs were filled with combined-data medians: {', '.join(f'{name}={value:.2f}' for name, value in anomalies['medians'].items())}. The Z-score uses population standard deviation and |Z| > 3; IQR uses the 1.5×IQR fences.\n"  # Documents joined labels and detector preparation.
    primary = ["### 2.2 Three-Method Comparison", anomaly_table(anomalies), "", "### 2.3 Isolation Forest Sensitivity Analysis", sensitivity_table(anomalies), ""]  # Adds both required anomaly tables.
    recommendation = ["### 2.4 Deployment Recommendation", anomalies["recommendation"]]  # Adds the measured deployment decision with Part A skewness evidence.
    return ["## 2. Anomaly Detection", "", method, *primary, *recommendation, ""]  # Returns all anomaly report lines.


def sparsity_table(recommender):  # Formats the measured interaction matrix size.
    values = recommender["sparsity"]  # Reads actual user, restaurant, and rating counts.
    rows = [[values["user_count"], values["restaurant_count"], values["observed_ratings"], values["possible_pairs"], f"{values['sparsity'] * 100:.2f}%"]]  # Calculates display percentage from measured sparsity.
    return markdown_table(["Users", "Restaurants", "Observed Ratings", "Possible Pairs", "Sparsity"], rows)  # Returns the matrix summary.


def rmse_table(recommender):  # Formats the shared held-out RMSE evaluation.
    values = recommender["rmse"]  # Reads both measured test scores.
    rows = [["Global Mean Predictor", f"{values['global_mean_rmse']:.6f}"], ["Item-Based Collaborative Filtering", f"{values['item_based_rmse']:.6f}"]]  # Pairs each model with its RMSE.
    return markdown_table(["Model", "Test RMSE"], rows)  # Returns the required RMSE table.


def rmse_improvement_sentence(recommender):  # Describes the measured item-based improvement or lack of improvement.
    baseline = recommender["rmse"]["global_mean_rmse"]  # Reads the global-mean test error.
    item_score = recommender["rmse"]["item_based_rmse"]  # Reads the item-based test error.
    change = (baseline - item_score) / baseline * 100  # Measures relative improvement against the baseline.
    if item_score < baseline: return f"Item-based filtering lowers held-out RMSE by {change:.2f}% versus the global-mean predictor, showing a useful improvement on this split."  # Describes observed improvement.
    return "Item-based filtering did not improve held-out RMSE over the global-mean predictor on this split."  # Describes observed lack of improvement.


def rmse_interpretation(recommender):  # Explains sparsity and the measured RMSE comparison.
    sparsity = recommender["sparsity"]["sparsity"] * 100  # Converts measured sparsity to percent.
    return f"The matrix is {sparsity:.2f}% sparse, so most user-restaurant ratings are unknown and fewer shared ratings can limit similarity estimates. {rmse_improvement_sentence(recommender)}"  # Connects sparse data to measured performance.


def recommendation_table(rows):  # Formats one user's ranked top-five list.
    values = [[row["rank"], row["restaurant_id"], f"{row['predicted_rating']:.6f}"] for row in rows]  # Displays the six-decimal scores used for ordering.
    return markdown_table(["Rank", "Restaurant ID", "Predicted Rating"], values)  # Returns the user's recommendation table.


def recommendation_lines(recommender):  # Creates a heading and table for each requested user.
    return [line for user, rows in recommender["recommendations"].items() for line in (f"**User {user}**", recommendation_table(rows), "")]  # Keeps each user list clearly separated.


def recommender_methodology(recommender):  # Documents the training split, prediction, and refit procedure.
    counts = recommender["sparsity"]  # Reads matrix counts for the methodology.
    return f"### 3.2 Collaborative Filtering Methodology\nThe rating rows were split into {recommender['train_rating_count']:,} training and {recommender['test_rating_count']:,} held-out ratings with random state 42. User means and restaurant cosine similarities were fitted on training ratings only; known ratings were mean-centered and unknown entries set to zero. Predictions use up to 10 positive-similarity neighbors, tie-breaking by smaller restaurant ID, absolute-similarity denominators, and the specified user/global-mean fallbacks. After evaluation, the model was refitted on all {counts['observed_ratings']:,} ratings and each user's known restaurants were excluded from recommendations.\n"  # Documents the exact fitting and prediction rules.


def recommender_lines(recommender):  # Builds all restaurant recommendation report sections.
    sparsity = ["### 3.1 Interaction Matrix Sparsity", sparsity_table(recommender), ""]  # Adds actual matrix size and sparsity.
    method = recommender_methodology(recommender)  # Reads the exact fitted recommendation steps.
    rmse = ["### 3.3 RMSE Comparison", rmse_table(recommender), rmse_interpretation(recommender), ""]  # Adds RMSE values and measured interpretation.
    top = ["### 3.4 Top Five Recommendations", *recommendation_lines(recommender)]  # Adds all three final recommendation lists.
    return ["## 3. Restaurant Recommendation", "", *sparsity, method, *rmse, *top, ""]  # Returns the complete recommendation section.


def conclusion_lines(results):  # Summarizes the three measured outcomes without adding new claims.
    customers = results["customers"]  # Reads the selected segment count.
    anomalies = results["anomalies"]  # Reads the selected anomaly detector.
    restaurants = results["restaurants"]  # Reads the item-based RMSE comparison.
    return ["## 4. Conclusion", f"Customer analysis selected K={customers['selected_k']} using the measured WCSS elbow and neighboring Dunn values. The anomaly recommendation is {max(anomalies['methods'], key=lambda row: (row['f1'], row['precision']))['method']} by primary F1. The item-based recommendation RMSE was {restaurants['rmse']['item_based_rmse']:.6f}, compared with {restaurants['rmse']['global_mean_rmse']:.6f} for the global-mean baseline.", ""]  # Returns a concise data-backed conclusion.


def build_report(results):  # Combines all analysis sections into the final Markdown report.
    sections = ["# Zomato Order Intelligence Platform · Part C – Customer Intelligence", ""] + segmentation_lines(results["customers"]) + anomaly_lines(results["anomalies"]) + recommender_lines(results["restaurants"]) + conclusion_lines(results)  # Collects every required report section.
    return "\n".join(sections)  # Produces the final Markdown text.


def save_report(report_text):  # Writes the generated report without changing source datasets.
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)  # Creates the reports folder if needed.
    with open(REPORT_PATH, "w", encoding="utf-8") as report_file: report_file.write(report_text)  # Saves all measured results as Markdown.


def print_summary(results):  # Prints a concise summary of the three completed analyses.
    print(f"Customer segmentation selected K={results['customers']['selected_k']}.")  # Shows the chosen cluster count.
    print(f"Best anomaly F1: {max(row['f1'] for row in results['anomalies']['methods']):.3f}.")  # Shows the best measured detector score.
    print(f"Item-based RMSE: {results['restaurants']['rmse']['item_based_rmse']:.6f}.")  # Shows the held-out recommender score.
    print(f"Saved report: {REPORT_PATH}")  # Shows the generated report location.


def main():  # Runs the full Part C workflow and creates the report.
    results = run_all_analyses()  # Executes segmentation, anomaly detection, and recommendations.
    report = build_report(results)  # Builds all report tables and explanations from actual results.
    save_report(report)  # Writes the report to the requested path.
    print_summary(results)  # Prints a short run summary.


if __name__ == "__main__":  # Runs only when executed as a script or with python -m.
    main()  # Starts the complete Part C workflow.
