# ==================================================
# Script Name : data_analysis.py
# Owner       : Ganesh Sharma
# Purpose     : Run training-only EDA, Pandas/NumPy checks, skewness, and correlations
# Used In     : Part A Commit 4 exploratory data analysis and audit report
# ==================================================

import os  # Helps us locate folders and manage report paths
import sys  # Lets Python add the project root to import paths
import numpy as np  # Provides vectorized arrays, masks, log1p, and allclose checks
import pandas as pd  # Loads, merges, and aggregates training datasets

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Finds the repository root directory
if ROOT_DIR not in sys.path:  # Checks if repository root is missing from import paths
    sys.path.insert(0, ROOT_DIR)  # Adds repository root so src imports work directly

from src.cleaning import load_orders, parse_mixed_dates  # Reuses raw loader and date parser for quality counts


def load_data():  # Loads imputed training data, restaurants, and customers tables
    train_df = pd.read_csv("data/train_imputed.csv")  # Reads imputed training orders only (never test data)
    rest_df = pd.read_csv("data/restaurants.csv")  # Reads restaurant metadata table
    cust_df = pd.read_csv("data/customers.csv")  # Reads customer metadata table
    return train_df, rest_df, cust_df  # Returns all three loaded DataFrames


def merge_data(train_df, rest_df, cust_df):  # Left-joins restaurants and customers onto training orders
    merged = train_df.merge(rest_df, on="restaurant_id", how="left", indicator="_merge_restaurant")  # Joins restaurant columns
    merged = merged.merge(cust_df.drop(columns=["city"]), on="customer_id", how="left", indicator="_merge_customer")  # Joins customer columns without duplicate city
    assert (merged["_merge_restaurant"] != "left_only").all(), "Unmatched restaurant_id found."  # Ensures every order matched a restaurant
    assert (merged["_merge_customer"] != "left_only").all(), "Unmatched customer_id found."  # Ensures every order matched a customer
    return merged  # Returns the merged training DataFrame


def build_city_weather_table(df):  # Computes mean delivery time, count, and cancel rate by city and weather
    agg_map = {"mean_delivery_time": ("delivery_time_min", "mean"), "order_count": ("order_id", "count"), "cancel_rate": ("cancelled", "mean")}  # Defines group metrics
    grouped = df.groupby(["city", "weather"], as_index=False).agg(**agg_map)  # Aggregates metrics for each city-weather pair
    return grouped.sort_values(["city", "weather"]).reset_index(drop=True)  # Returns sorted Table A


def build_delay_table(df):  # Computes total orders, delayed count (>60 min), and delay percentage per city
    work = df.assign(is_delayed=(df["delivery_time_min"] > 60).astype(int))  # Flags orders taking over 60 minutes
    grouped = work.groupby("city", as_index=False).agg(total_orders=("order_id", "count"), delayed_orders=("is_delayed", "sum"))  # Totals orders and delays per city
    grouped["pct_above_60"] = 100.0 * grouped["delayed_orders"] / grouped["total_orders"]  # Calculates percentage delayed per city
    return grouped.sort_values("city").reset_index(drop=True)  # Returns sorted Table B


def pandas_analysis(merged_df):  # Builds both Pandas aggregation tables on the merged training set
    table_a = build_city_weather_table(merged_df)  # Computes city and weather summary metrics
    table_b = build_delay_table(merged_df)  # Computes city-wise delayed-order percentages
    return table_a, table_b  # Returns both Pandas tables


def compute_numpy_metrics(df, cities, weathers):  # Computes delay % and 5x3 mean ETA matrix using NumPy masks
    eta, city_arr, w_arr = df["delivery_time_min"].to_numpy(), df["city"].to_numpy(), df["weather"].to_numpy()  # Extracts 1D NumPy arrays
    c_mask = city_arr[:, None] == np.array(cities)[None, :]  # Builds (N, 5) Boolean mask for cities without loops
    pair_mask = c_mask[:, :, None] & (w_arr[:, None] == np.array(weathers)[None, :])[:, None, :]  # Builds (N, 5, 3) city-weather mask
    pct_60 = 100.0 * ((eta[:, None] > 60) & c_mask).sum(axis=0) / c_mask.sum(axis=0)  # Computes percentage above 60 min per city
    return pct_60, (eta[:, None, None] * pair_mask).sum(axis=0) / pair_mask.sum(axis=0)  # Returns delay % array and 5x3 matrix


def compare_numpy_pandas(np_pct, pd_pct, np_mat, pd_mat):  # Asserts NumPy and Pandas outputs match within 1e-6 tolerance
    np.testing.assert_allclose(np_pct, pd_pct, atol=1e-6)  # Verifies per-city delay percentages agree
    np.testing.assert_allclose(np_mat, pd_mat, atol=1e-6)  # Verifies 5x3 mean delivery time matrix agrees
    max_diff = float(max(np.max(np.abs(np_pct - pd_pct)), np.max(np.abs(np_mat - pd_mat))))  # Finds largest absolute difference
    print(f"NumPy vs Pandas agreement passed (max diff: {max_diff:.2e})")  # Prints comparison verification result
    return max_diff  # Returns maximum absolute difference


def numpy_analysis(merged_df, table_a, table_b):  # Runs NumPy calculations and compares them against Pandas tables
    cities, weathers = sorted(merged_df["city"].unique()), sorted(merged_df["weather"].unique())  # Fixes sorted city and weather order
    np_pct, np_mat = compute_numpy_metrics(merged_df, cities, weathers)  # Computes vectorized NumPy metrics
    pd_pct = table_b.sort_values("city")["pct_above_60"].to_numpy()  # Extracts Pandas city delay percentages
    pd_mat = table_a.pivot(index="city", columns="weather", values="mean_delivery_time").loc[cities, weathers].to_numpy()  # Extracts Pandas 5x3 matrix
    return compare_numpy_pandas(np_pct, pd_pct, np_mat, pd_mat), np_mat, cities, weathers  # Checks agreement and returns values


def calculate_skewness(merged_df):  # Computes skewness before and after np.log1p on training data
    rows = []  # Stores skewness rows for both target variables
    for col in ["delivery_time_min", "order_value_inr"]:  # Loops over the two numeric columns to inspect
        orig, log_val = float(merged_df[col].skew()), float(np.log1p(merged_df[col]).skew())  # Calculates raw and log-transformed skewness
        rows.append({"feature": col, "original_skew": round(orig, 4), "log1p_skew": round(log_val, 4), "change": round(log_val - orig, 4)})  # Appends result
    return pd.DataFrame(rows)  # Returns skewness comparison table


def correlation_analysis(merged_df):  # Identifies top 3 numeric features most correlated with delivery_time_min
    corrs = merged_df.select_dtypes(include="number").corr()["delivery_time_min"].drop("delivery_time_min")  # Computes correlations excluding target itself
    top_idx = corrs.abs().sort_values(ascending=False).head(3).index  # Selects top 3 features by absolute correlation
    top_df = pd.DataFrame({"feature": top_idx, "correlation": [round(float(corrs[f]), 4) for f in top_idx]})  # Builds correlation summary table
    return top_df  # Returns top three correlated features


def count_accuracy_and_completeness(raw):  # Counts accuracy and completeness defect rows in raw orders
    acc = int(((raw["items"] == 0) | (raw["distance_km"] < 0)).sum())  # Counts impossible zero-item and negative-distance rows
    has_null = raw[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().any(axis=1)  # Finds rows with missing numeric or weather cells
    has_na_str = raw["weather"].astype(str).str.strip() == "NA"  # Finds rows where missing weather was stored as text NA
    return acc, int((has_null | has_na_str).sum())  # Returns affected row counts for accuracy and completeness


def count_consistency_and_timeliness(raw):  # Counts consistency and timeliness defect rows in raw orders
    bad_city = raw["city"] != raw["city"].str.strip().str.title().replace("Bangalore", "Bengaluru")  # Finds inconsistent city casing/spaces/spelling
    bad_fmt = raw["order_ts"].astype(str).str.contains("/", na=False) | raw["order_value_inr"].astype(str).str.contains("INR", na=False)  # Finds mixed dates and INR text
    ts = parse_mixed_dates(raw["order_ts"])  # Parses both explicit date formats to check range
    bad_time = int(((ts < pd.Timestamp("2026-01-01 00:00")) | (ts > pd.Timestamp("2026-04-30 23:59")) | ts.isna()).sum())  # Counts out-of-window timestamps
    return int((bad_city | bad_fmt).sum()), bad_time  # Returns affected row counts for consistency and timeliness


def data_quality_analysis():  # Builds the four-dimension data-quality table using actual counts
    raw = load_orders()  # Reads raw orders.csv read-only while keeping text NA intact
    acc, comp = count_accuracy_and_completeness(raw)  # Counts accuracy and completeness defect rows
    cons, time_cnt = count_consistency_and_timeliness(raw)  # Counts consistency and timeliness defect rows
    rows = [("Accuracy", "Impossible item counts and negative distances", acc, "Step 4"), ("Completeness", "Missing values and text NA", comp, "Steps 1-2"), ("Consistency", "Date formats, city spelling/case, text order values", cons, "Steps 2-3"), ("Timeliness", "Timestamps outside 2026-01-01 to 2026-04-30 window", time_cnt, "Step 3 / validation")]  # Defines 4-dimension rows
    return pd.DataFrame(rows, columns=["Dimension", "Defect", "Affected Rows", "Cleaning Step"])  # Returns quality assessment table


def format_df_table(title, df):  # Converts a DataFrame into a Markdown section with a formatted table
    cols = list(df.columns)  # Reads column names for the table header
    head = "| " + " | ".join(cols) + " |\n| " + " | ".join(["---"] * len(cols)) + " |"  # Builds Markdown header and separator
    body = "\n".join("| " + " | ".join(str(round(v, 4) if isinstance(v, float) else v) for v in row) + " |" for row in df.to_numpy())  # Formats each row
    return f"\n## {title}\n\n{head}\n{body}\n"  # Returns complete Markdown section


def format_numpy_section(np_mat, cities, weathers, max_diff):  # Formats NumPy 5x3 matrix and Pandas comparison check
    mat_df = pd.DataFrame(np_mat, columns=weathers)  # Wraps 5x3 NumPy array with weather columns
    mat_df.insert(0, "city", cities)  # Inserts city names as the first column
    text = format_df_table("5c. NumPy 5x3 Mean Delivery Time Matrix", mat_df)  # Formats the 5x3 matrix as Markdown
    return text + f"\n- NumPy vs Pandas max absolute difference: `{max_diff:.2e}` (within `1e-6`)\n"  # Appends verification line


def read_audit_prefix(path):  # Reads existing Part A audit report before any prior EDA appendix
    if not os.path.isfile(path):  # Checks if audit report already exists
        return ""  # Returns empty text when starting a new report
    with open(path, "r", encoding="utf-8") as f:  # Opens existing audit report safely
        return f.read().split("\n## 5a.")[0].rstrip()  # Keeps existing cleaning, validation, split, outlier, and imputation sections


def save_report(sections):  # Appends Part A exploratory analysis tables to reports/partA_data_audit.md
    os.makedirs("reports", exist_ok=True)  # Creates reports folder if it does not exist yet
    prefix = read_audit_prefix("reports/partA_data_audit.md")  # Preserves earlier Part A sections without overwriting
    with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:  # Opens audit report for updating
        f.write((prefix + "\n\n" if prefix else "") + "\n".join(sections))  # Writes preserved sections plus new EDA tables


def build_all_sections(merged_df):  # Runs all EDA calculations and builds Markdown report sections
    table_a, table_b = pandas_analysis(merged_df)  # Runs Pandas city-weather and delay aggregations
    max_diff, np_mat, cities, weathers = numpy_analysis(merged_df, table_a, table_b)  # Runs vectorized NumPy verification
    s1 = format_df_table("5a. City and Weather Analysis (Training Only)", table_a) + format_df_table("5b. City-wise Delayed Orders (>60 min)", table_b)  # Formats Pandas tables
    s2 = format_numpy_section(np_mat, cities, weathers, max_diff) + format_df_table("5d. Skewness Before and After log1p", calculate_skewness(merged_df))  # Formats NumPy and skew
    return [s1, s2, format_df_table("5e. Top 3 Correlations with delivery_time_min", correlation_analysis(merged_df)), format_df_table("5f. Data Quality Assessment (Raw Orders)", data_quality_analysis())]  # Returns all sections


def main():  # Coordinates Part A exploratory data analysis on training data only
    merged_df = merge_data(*load_data())  # Loads and merges imputed training data with restaurants and customers
    sections = build_all_sections(merged_df)  # Computes all tables, NumPy check, skewness, correlations, and quality counts
    save_report(sections)  # Appends formatted analysis sections to reports/partA_data_audit.md
    print("Part A exploratory data analysis completed and saved to reports/partA_data_audit.md.")  # Prints completion message


if __name__ == "__main__":  # Runs main only when executed directly or as a module
    main()  # Starts Part A exploratory data analysis
