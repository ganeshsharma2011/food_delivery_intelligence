# ================================================== 
# Script Name : customer_segmentation.py  # Names the customer segmentation module.
# Owner       : Ganesh Sharma  # Identifies the project owner.
# Purpose     : Segment customers and summarize their behavior with PCA  # States the module's job.
# Used In     : Part C Commit 10 customer intelligence workflow  # Shows where the module is used.
# ==================================================  

import os  # Builds paths relative to the project folder.

import numpy as np  # Calculates distances, explained variance, and safe numeric values.
import pandas as pd  # Reads customer data and builds profile tables.
from scipy.spatial.distance import cdist  # Calculates pairwise Euclidean distances once for Dunn scores.
from sklearn.cluster import KMeans  # Groups customers using the required K-Means method.
from sklearn.decomposition import PCA  # Summarizes standardized behavior in fewer dimensions.
from sklearn.preprocessing import StandardScaler  # Scales behavior features before clustering and PCA.

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Finds the repository root.
CUSTOMERS_PATH = os.path.join(ROOT_DIR, "data", "customers.csv")  # Points to the existing customer data.
FEATURES = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]  # Lists the four requested behaviors.
K_VALUES = range(2, 8)  # Tests each required cluster count from two through seven.
RANDOM_SEED = 42  # Makes K-Means results repeatable.


def validate_columns(customers):  # Checks the required columns and usable customer rows.
    missing = [name for name in FEATURES if name not in customers.columns]  # Finds any missing behavior columns.
    assert not missing, f"Customer data is missing columns: {missing}"  # Stops with a clear message if columns are absent.
    assert not customers.empty, "Customer data has no rows."  # Prevents fitting models to an empty file.


def convert_feature_column(customers, column):  # Converts one behavior column and rejects invalid text values.
    converted = pd.to_numeric(customers[column], errors="coerce")  # Converts numeric text and marks invalid text as missing.
    invalid = customers[column].notna() & converted.isna()  # Finds values that were present but could not become numbers.
    assert not invalid.any(), f"{column} contains values that are not numeric."  # Reports invalid values instead of hiding them.
    customers[column] = converted  # Stores the verified numeric feature.


def load_customers():  # Reads and validates the customer segmentation dataset.
    customers = pd.read_csv(CUSTOMERS_PATH)  # Reads the existing customer file.
    validate_columns(customers)  # Confirms all required behavior columns are present.
    for column in FEATURES: convert_feature_column(customers, column)  # Converts each behavior feature to numeric values.
    assert customers["customer_id"].is_unique, "Customer IDs must be unique."  # Prevents accidental duplicate customer profiles.
    return customers  # Returns every customer without dropping rows.


def impute_customer_features(customers):  # Fills missing behavior values without removing customers.
    for column in FEATURES:  # Checks each required numeric feature.
        median = customers[column].median()  # Calculates that feature's median from the customer dataset.
        assert pd.notna(median), f"{column} contains no usable numeric values."  # Stops if an entire feature is missing.
        customers[column] = customers[column].fillna(median)  # Uses the documented median approach only when needed.
    return customers  # Returns all customers with usable model inputs.


def standardize_features(customers):  # Scales behavior features once for clustering and PCA.
    scaler = StandardScaler()  # Creates the requested standard scaler.
    standardized = scaler.fit_transform(customers[FEATURES])  # Fits on the complete segmentation dataset exactly once.
    return scaler, standardized  # Returns the fitted scaler and scaled feature matrix.


def maximum_cluster_diameter(labels, distance_matrix):  # Finds the largest within-cluster distance.
    groups = np.unique(labels)  # Finds the cluster labels produced by K-Means.
    diameters = [distance_matrix[np.ix_(labels == group, labels == group)].max() for group in groups]  # Measures each cluster's diameter.
    return float(max(diameters))  # Selects the largest within-cluster diameter.


def minimum_intercluster_distance(labels, distance_matrix):  # Finds the closest pair from different clusters.
    return float(distance_matrix[labels[:, None] != labels].min())  # Reads the minimum distance across cluster boundaries.


def calculate_dunn_index(labels, distance_matrix):  # Calculates the Dunn index from its exact distance definition.
    maximum_diameter = maximum_cluster_diameter(labels, distance_matrix)  # Reads the largest within-cluster diameter.
    if maximum_diameter == 0: return None  # Marks the index undefined when its denominator is zero.
    minimum_separation = minimum_intercluster_distance(labels, distance_matrix)  # Finds the closest points from different clusters.
    return minimum_separation / maximum_diameter  # Returns minimum separation divided by maximum diameter.


def evaluate_one_k(k, standardized, distance_matrix):  # Fits one K-Means candidate and measures both requested values.
    model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED).fit(standardized)  # Fits with the exact requested settings.
    dunn = calculate_dunn_index(model.labels_, distance_matrix)  # Uses the precomputed distances for the exact Dunn index.
    return {"k": k, "wcss": float(model.inertia_), "dunn": dunn}  # Stores measured WCSS and Dunn index.


def evaluate_cluster_counts(standardized, distance_matrix):  # Measures every required K value.
    return [evaluate_one_k(k, standardized, distance_matrix) for k in K_VALUES]  # Returns results for K=2 through K=7.


def find_elbow_k(results):  # Finds the elbow as the point farthest from the WCSS endpoint line.
    x_values = np.array([row["k"] for row in results], dtype=float)  # Uses cluster counts as horizontal coordinates.
    y_values = np.array([row["wcss"] for row in results], dtype=float)  # Uses WCSS as vertical coordinates.
    numerator = np.abs((y_values[-1] - y_values[0]) * x_values - (x_values[-1] - x_values[0]) * y_values + x_values[-1] * y_values[0] - y_values[-1] * x_values[0])  # Measures point-to-line distances.
    denominator = np.hypot(y_values[-1] - y_values[0], x_values[-1] - x_values[0])  # Scales distances by the endpoint line length.
    return int(x_values[np.argmax(numerator / denominator)])  # Returns the K with the largest elbow distance.


def dunn_selection_score(row):  # Gives undefined Dunn values the lowest selection priority.
    return float("-inf") if row["dunn"] is None else row["dunn"]  # Keeps zero-diameter candidates out of the Dunn win.


def select_cluster_count(results):  # Combines the WCSS elbow with Dunn values from neighboring candidates.
    elbow_k = find_elbow_k(results)  # Finds the reproducible WCSS elbow.
    candidates = [row for row in results if abs(row["k"] - elbow_k) <= 1]  # Keeps the elbow and its immediate neighbors.
    selected = max(candidates, key=lambda row: (dunn_selection_score(row), -abs(row["k"] - elbow_k), -row["k"]))  # Applies the approved Dunn and tie rules.
    assert selected["dunn"] is not None, "All elbow-neighbor Dunn indices are undefined."  # Requires a usable separation measure.
    return elbow_k, selected["k"]  # Returns the elbow and the chosen cluster count.


def segment_name(profile, overall):  # Names a cluster using its measured behavior relative to all customers.
    if profile["promo_share"] >= overall["promo_share"]: return "Promotion-Responsive Customers"  # Identifies above-average promotion use.
    if profile["late_night_share"] >= overall["late_night_share"]: return "Late-Night Customers"  # Identifies above-average late-night activity.
    if profile["monthly_orders"] >= overall["monthly_orders"] and profile["avg_order_value_inr"] >= overall["avg_order_value_inr"]: return "Frequent High-Value Customers"  # Identifies frequent, high-value customers.
    if profile["monthly_orders"] < overall["monthly_orders"]: return "Occasional Customers"  # Identifies below-average order frequency.
    return "Steady Mainstream Customers"  # Names the remaining balanced customer group.


def segment_action(name):  # Gives each measured segment a practical business action.
    if name == "Frequent High-Value Customers": return "Offer a loyalty tier and early access to premium restaurant deals."  # Rewards repeat high-value business.
    if name == "Promotion-Responsive Customers": return "Test targeted coupons and track margin before expanding discounts."  # Uses promotions while protecting margin.
    if name == "Late-Night Customers": return "Highlight late-night menus and confirm restaurant availability."  # Supports demand at the measured time.
    if name == "Occasional Customers": return "Send a relevant reactivation offer after a quiet period."  # Encourages a return visit.
    return "Use broad discovery messages and monitor changes in order frequency."  # Supports customers without a dominant behavior.


def profile_one_segment(customers, labels, cluster, overall):  # Summarizes one cluster using original customer values.
    group = customers.loc[labels == cluster, FEATURES]  # Selects unscaled behavior values for this cluster.
    profile = group.mean().to_dict()  # Calculates the four required original-scale means.
    name = segment_name(profile, overall)  # Assigns a name from observed behavior.
    return {"segment": f"Segment {cluster}", "customer_count": len(group), **profile, "business_name": name, "recommended_action": segment_action(name)}  # Returns one report-ready profile.


def profile_segments(customers, labels):  # Creates one profile and action for every final cluster.
    overall = customers[FEATURES].mean().to_dict()  # Calculates complete-dataset means for behavior comparisons.
    return [profile_one_segment(customers, labels, cluster, overall) for cluster in sorted(np.unique(labels))]  # Returns profiles in cluster order.


def pca_summary(standardized):  # Fits PCA and summarizes all four components.
    pca = PCA(n_components=len(FEATURES)).fit(standardized)  # Fits PCA on the standardized behavior matrix.
    ratios = pca.explained_variance_ratio_  # Reads the measured variance share of every component.
    cumulative = np.cumsum(ratios)  # Adds explained variance from the first component onward.
    assert abs(float(ratios.sum()) - 1.0) <= 1e-6, "PCA explained variance does not sum to one."  # Checks the full-component result.
    return pca, ratios, cumulative, pca_component_count(cumulative)  # Returns the fitted PCA and measured variance summary.


def pca_component_count(cumulative):  # Finds how many components retain at least 95 percent variance.
    return int(np.argmax(cumulative >= 0.95) + 1)  # Returns the first qualifying component count.


def pca_variance_rows(ratios, cumulative):  # Formats the explained and cumulative variance for the report.
    return [{"component": f"PC{index + 1}", "explained_variance_ratio": float(ratios[index]), "cumulative_variance": float(cumulative[index])} for index in range(len(ratios))]  # Returns one row per component.


def centroid_pca_rows(model, pca, profiles):  # Transforms fitted cluster centers into PCA coordinates.
    coordinates = pca.transform(model.cluster_centers_)[:, :2]  # Projects standardized centers onto the first two components.
    return [{"segment": profiles[index]["segment"], "pc1": float(coordinates[index, 0]), "pc2": float(coordinates[index, 1])} for index in range(len(profiles))]  # Returns actual PCA coordinates.


def build_cluster_results(standardized):  # Evaluates candidate K values and fits the selected final model.
    distances = cdist(standardized, standardized, metric="euclidean")  # Calculates pairwise distances once for all Dunn scores.
    evaluations = evaluate_cluster_counts(standardized, distances)  # Measures WCSS and Dunn for each requested K.
    elbow_k, selected_k = select_cluster_count(evaluations)  # Selects K using both the elbow and Dunn index.
    model = KMeans(n_clusters=selected_k, n_init=10, random_state=RANDOM_SEED).fit(standardized)  # Fits the final required K-Means model.
    return evaluations, elbow_k, selected_k, model  # Returns all measured clustering results.


def load_standardized_customers():  # Reads customers and fits the single approved scaler.
    customers = load_customers()  # Reads all customers and checks their feature columns.
    missing_values = int(customers[FEATURES].isna().sum().sum())  # Counts feature values before any optional imputation.
    customers = impute_customer_features(customers)  # Fills only missing values without dropping customers.
    scaler, standardized = standardize_features(customers)  # Fits one scaler on the complete segmentation dataset.
    return customers, scaler, standardized, missing_values  # Returns original values, scaled values, and missing count.


def assemble_results(customers, scaler, clustering, profiles, pca_data, missing_values):  # Packages all measured segmentation results.
    evaluations, elbow_k, selected_k, model = clustering  # Names the clustering outputs.
    pca, ratios, cumulative, needed = pca_data  # Names the PCA outputs.
    return {"customers": customers, "scaler": scaler, "evaluations": evaluations, "elbow_k": elbow_k, "selected_k": selected_k, "profiles": profiles, "pca": pca, "variance_rows": pca_variance_rows(ratios, cumulative), "components_for_95_percent": needed, "centroid_rows": centroid_pca_rows(model, pca, profiles), "missing_feature_values": missing_values}  # Returns actual results to the report generator.


def run_customer_segmentation():  # Runs customer validation, clustering, profiling, and PCA.
    customers, scaler, standardized, missing_values = load_standardized_customers()  # Reads values and fits the shared scaler.
    clustering = build_cluster_results(standardized)  # Evaluates K and fits the final model.
    profiles = profile_segments(customers, clustering[3].labels_)  # Builds original-scale profiles and actions.
    pca_data = pca_summary(standardized)  # Measures PCA variance and the 95 percent component count.
    return assemble_results(customers, scaler, clustering, profiles, pca_data, missing_values)  # Returns all report-ready results.
