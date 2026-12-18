# ==================================================
# Script Name : hypothesis_testing.py
# Owner       : Ganesh Sharma
# Purpose     : Run Part A statistical hypothesis tests and 95% CI on training data
# Used In     : Part A Commit 5 statistical audit and report generation
# ==================================================

import os  # Helps us check and update report file paths
import sys  # Lets Python add the project root to import paths
import numpy as np  # Provides mean, std, sqrt, and numeric array helpers
import pandas as pd  # Loads training data and builds contingency tables
from scipy import stats  # Provides Shapiro-Wilk, t-test, Mann-Whitney, ANOVA, Kruskal, and chi-square

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Finds the repository root directory
if ROOT_DIR not in sys.path:  # Checks if repository root is missing from import paths
    sys.path.insert(0, ROOT_DIR)  # Adds repository root so imports work cleanly


def load_data():  # Loads imputed training dataset and verifies required columns exist
    df = pd.read_csv("data/train_imputed.csv")  # Reads imputed training orders only (never test data)
    needed = {"delivery_time_min", "weather", "city", "payment_mode", "cancelled"}  # Lists required columns
    missing = needed - set(df.columns)  # Checks whether any required column is absent
    assert not missing, f"Missing required columns: {sorted(missing)}"  # Stops loudly if required columns are missing
    return df  # Returns validated training DataFrame


def sample_weather_group(df, label):  # Samples 500 delivery times for one weather group with seed 42
    group = df.loc[df["weather"] == label, "delivery_time_min"]  # Selects delivery times for this weather category
    assert len(group) >= 500, f"Weather group '{label}' has fewer than 500 rows."  # Verifies sufficient sample size
    return group.sample(n=500, random_state=42)  # Returns reproducible 500-row sample


def weather_normality_test(df):  # Runs Shapiro-Wilk normality tests on 500 clear and 500 rain orders
    clear_s, rain_s = sample_weather_group(df, "clear"), sample_weather_group(df, "rain")  # Draws 500-row samples
    w_c, p_c = stats.shapiro(clear_s)  # Runs Shapiro-Wilk normality test on clear weather sample
    w_r, p_r = stats.shapiro(rain_s)  # Runs Shapiro-Wilk normality test on rain weather sample
    both_normal = bool(p_c >= 0.05 and p_r >= 0.05)  # Checks whether both samples look normal at alpha=0.05
    return {"clear_stat": float(w_c), "clear_p": float(p_c), "rain_stat": float(w_r), "rain_p": float(p_r), "both_normal": both_normal}  # Returns normality results


def weather_delivery_test(df, is_normal):  # Compares clear vs rain delivery times with t-test or Mann-Whitney U
    g_clear, g_rain = df.loc[df["weather"] == "clear", "delivery_time_min"], df.loc[df["weather"] == "rain", "delivery_time_min"]  # Splits weather groups
    name, (stat, p_val) = ("Independent two-sample t-test", stats.ttest_ind(g_clear, g_rain, equal_var=False)) if is_normal else ("Mann-Whitney U test", stats.mannwhitneyu(g_clear, g_rain, alternative="two-sided"))  # Picks test from normality result
    comparison = "mean delivery times" if is_normal else "delivery-time rank distributions"
    if p_val < 0.05:
        decision = f"Reject H0. The test provides evidence that {comparison} differ between clear and rainy weather."
    else:
        decision = f"Fail to reject H0. There is insufficient evidence at α = 0.05 that {comparison} differ between clear and rainy weather."
    descriptives = (
        f"Median delivery times in the imputed training set were {g_clear.median():.2f} min "
        f"for clear weather (n={len(g_clear):,}) and {g_rain.median():.2f} min "
        f"for rainy weather (n={len(g_rain):,})."
    )
    return {
        "name": name,
        "h0": f"Clear and rainy weather have the same {comparison}.",
        "h1": f"Clear and rainy weather have different {comparison}.",
        "stat": float(stat), "p": float(p_val), "decision": decision,
        "descriptives": descriptives,
    }


def city_delivery_test(df, is_normal):  # Compares delivery times across all five cities with ANOVA or Kruskal-Wallis
    groups = [df.loc[df["city"] == c, "delivery_time_min"] for c in sorted(df["city"].unique())]  # Collects delivery times per city
    assert len(groups) == 5 and all(len(g) > 0 for g in groups), "Missing city groups for comparison."  # Verifies all 5 cities exist
    name, (stat, p_val) = ("One-way ANOVA", stats.f_oneway(*groups)) if is_normal else ("Kruskal-Wallis test", stats.kruskal(*groups))  # Picks parametric or non-parametric test
    comparison = "mean delivery times" if is_normal else "delivery-time rank distributions"
    if p_val < 0.05:
        decision = f"Reject H0. The test provides evidence that {comparison} differ across cities."
    else:
        decision = f"Fail to reject H0. There is insufficient evidence at α = 0.05 that {comparison} differ across the five cities."
    return {
        "name": name,
        "h0": f"All five cities have the same {comparison}.",
        "h1": f"At least one city differs in its {comparison}.",
        "stat": float(stat), "p": float(p_val), "decision": decision,
    }


def payment_cancellation_test(df):  # Tests independence between payment_mode and cancelled using chi-square
    obs = pd.crosstab(df["payment_mode"], df["cancelled"])  # Creates observed frequency contingency table
    chi2, p_val, _, exp_arr = stats.chi2_contingency(obs)  # Computes chi-square statistic, p-value, and expected counts
    exp = pd.DataFrame(exp_arr, index=obs.index, columns=obs.columns).round(2)  # Formats expected table with matching labels
    decision = "Reject H0: payment mode and cancellation are significantly associated, though observational association alone does not prove that payment mode causes cancellation because customer behaviour or promos may confound both." if p_val < 0.05 else "Fail to reject H0: no significant association between payment mode and cancellation; statistical association never proves causation."  # Writes decision and causation note
    return {"name": "Chi-square test of independence", "h0": "Payment mode and cancellation are independent.", "h1": "Payment mode and cancellation are associated.", "stat": float(chi2), "p": float(p_val), "obs": obs, "exp": exp, "decision": decision}  # Returns chi-square summary and tables


def confidence_interval(df):  # Calculates 95% confidence interval for mean delivery_time_min
    vals = df["delivery_time_min"].to_numpy()  # Extracts delivery times as a NumPy array
    n, mean_v, std_v = len(vals), float(np.mean(vals)), float(np.std(vals, ddof=1))  # Computes sample count, mean, and std
    margin = 1.96 * (std_v / np.sqrt(n))  # Computes 95% confidence margin using 1.96 * s / sqrt(n)
    interp = "If we repeated this sampling process many times, 95% of the intervals built this way would contain the true population mean delivery time."  # Explains 95% CI meaning
    return {"n": n, "mean": mean_v, "std": std_v, "low": float(mean_v - margin), "high": float(mean_v + margin), "interp": interp}  # Returns CI summary


def error_interpretation():  # Returns plain-English Type I and Type II error definitions for Test 1
    type1 = "Type I Error (False Positive): Concluding that clear and rainy weather have different delivery times when no real difference exists."  # Defines Type I error
    type2 = "Type II Error (False Negative): Failing to detect a real difference in delivery times between clear and rainy weather."  # Defines Type II error
    return {"type1": type1, "type2": type2}  # Returns both error definitions


def format_normality_block(norm):
    choice = "Welch's t-test and ANOVA" if norm["both_normal"] else "Mann–Whitney U and Kruskal–Wallis"
    lines = [
        "## 6a. Weather Normality Check (Shapiro-Wilk, n=500 per group, seed=42)",
        "",
        "- **H0:** Delivery times in the weather group follow a normal distribution.",
        "- **H1:** Delivery times in the weather group depart from normality.",
        "- **Significance level:** 0.05 for each group.",
        "",
        "| Group | Statistic | p-value | Normality decision |",
        "|---|---:|---:|---|",
    ]
    for group in ("clear", "rain"):
        statistic, p_value = norm[f"{group}_stat"], norm[f"{group}_p"]
        decision = "Reject H0" if p_value < 0.05 else "Fail to reject H0"
        lines.append(f"| {group} | {statistic:.4f} | {p_value:.4e} | {decision} |")
    rationale = (
        "Neither group's test rejects normality" if norm["both_normal"]
        else "At least one group's test rejects normality"
    )
    lines.extend(["", f"- **Test choice:** {rationale}, so the comparisons use **{choice}**.", ""])
    return "\n".join(lines)


def format_test_block(title, res):  # Formats H0, H1, test name, statistic, p-value, alpha, and decision
    lines = [f"\n## {title}", f"- **Test:** {res['name']}", f"- **H0:** {res['h0']}", f"- **H1:** {res['h1']}"]  # Writes test metadata lines
    lines.append(f"- **Statistic:** `{res['stat']:.4f}` | **p-value:** `{res['p']:.4e}` | **Significance level:** `0.05`")  # Writes numeric statistics
    lines.append(f"- **Decision:** {res['decision']}")  # Writes business interpretation
    if "descriptives" in res:
        lines.append(f"- **Observed direction:** {res['descriptives']}")
    return "\n".join(lines) + "\n"  # Returns formatted Markdown block


def format_freq_table(title, df):  # Formats a contingency DataFrame as a Markdown table
    cols = ["payment_mode"] + [f"cancelled={c}" for c in df.columns]  # Labels row index and cancellation columns
    head = "| " + " | ".join(cols) + " |\n| " + " | ".join(["---"] * len(cols)) + " |"  # Builds Markdown table header
    body = "\n".join("| " + str(idx) + " | " + " | ".join(str(v) for v in row) + " |" for idx, row in df.iterrows())  # Formats each row
    return f"\n### {title}\n\n{head}\n{body}\n"  # Returns Markdown contingency table


def format_ci_and_errors(ci, errs):  # Formats 95% confidence interval and Type I / II error explanations
    lines = ["\n## 6e. 95% Confidence Interval for Mean Delivery Time", f"- **Sample size (n):** {ci['n']:,} | **Mean (x̄):** `{ci['mean']:.4f}` min | **Std (s):** `{ci['std']:.4f}` min"]  # Adds sample stats
    lines.append(f"- **95% CI:** `[{ci['low']:.4f}, {ci['high']:.4f}]` min")  # Adds lower and upper bounds
    lines.append(f"- **Interpretation:** {ci['interp']}")  # Adds 95% CI interpretation sentence
    lines.extend(["\n## 6f. Type I and Type II Error Interpretation (Weather Test)", f"- **{errs['type1']}**", f"- **{errs['type2']}**"])  # Adds error definitions
    return "\n".join(lines) + "\n"  # Returns formatted section


def format_hypothesis_report(norm, w_res, c_res, p_res, ci, errs):  # Combines all hypothesis testing sections into Markdown
    sec_norm = format_normality_block(norm)  # Formats Shapiro-Wilk table
    sec_w = format_test_block("6b. Clear vs Rain Delivery Time Test", w_res)  # Formats weather comparison test
    sec_c = format_test_block("6c. Five-City Delivery Time Test", c_res)  # Formats five-city test
    sec_p = format_test_block("6d. Payment Mode vs Cancellation Independence Test", p_res) + format_freq_table("Observed Frequencies", p_res["obs"]) + format_freq_table("Expected Frequencies", p_res["exp"])  # Formats chi-square and tables
    return "\n".join(["# 6. Hypothesis Testing (Training Set Only)\n", sec_norm, sec_w, sec_c, sec_p, format_ci_and_errors(ci, errs)])  # Returns full Markdown block


def read_prior_audit(path):  # Reads existing Part A audit report before Section 6 so prior findings stay intact
    if not os.path.isfile(path):  # Checks whether the audit report file exists
        return ""  # Returns empty text if starting a fresh file
    with open(path, "r", encoding="utf-8") as f:  # Opens existing report safely for reading
        return f.read().split("\n# 6. Hypothesis Testing")[0].rstrip()  # Preserves Sections 1 through 5 untouched


def save_results(report_text):  # Appends hypothesis testing results to reports/partA_data_audit.md
    os.makedirs("reports", exist_ok=True)  # Ensures reports folder exists before writing
    prefix = read_prior_audit("reports/partA_data_audit.md")  # Reads existing Part A report sections
    with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:  # Writes existing sections plus Section 6
        f.write((prefix + "\n\n" if prefix else "") + report_text)  # Saves updated audit report without overwriting prior sections
    print("Appended Part A hypothesis testing results to reports/partA_data_audit.md.")  # Confirms report update


def run_all_tests(df):  # Executes all statistical tests and computes confidence interval and errors
    norm = weather_normality_test(df)  # Runs Shapiro-Wilk normality check on weather samples
    w_res = weather_delivery_test(df, norm["both_normal"])  # Runs clear vs rain test based on normality
    c_res = city_delivery_test(df, norm["both_normal"])  # Runs 5-city test based on normality
    p_res = payment_cancellation_test(df)  # Runs chi-square independence test on payment vs cancelled
    return norm, w_res, c_res, p_res, confidence_interval(df), error_interpretation()  # Returns all computed results


def main():  # Runs complete Part A hypothesis testing pipeline on training data only
    df = load_data()  # Loads data/train_imputed.csv and checks required columns
    norm, w_res, c_res, p_res, ci, errs = run_all_tests(df)  # Computes all hypothesis tests and 95% CI
    save_results(format_hypothesis_report(norm, w_res, c_res, p_res, ci, errs))  # Appends formatted results to audit report
    print(f"Weather ({w_res['name']} p={w_res['p']:.4e}) | Cities ({c_res['name']} p={c_res['p']:.4e}) | Chi2 (p={p_res['p']:.4e}) | 95% CI=[{ci['low']:.2f}, {ci['high']:.2f}]")  # Prints summary
    print("Part A hypothesis testing completed.")  # Prints final completion confirmation


if __name__ == "__main__":  # Runs main only when executed directly or as a module
    main()  # Starts Part A hypothesis testing
