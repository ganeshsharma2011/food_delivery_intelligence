"""Compare train and test distributions using KS and PSI."""

import numpy as np
from scipy.stats import ks_2samp

from mlops.artifacts import RAW_INPUTS

NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER = ["clear", "rain", "heavy_rain", "missing"]


def population_stability(expected_counts, actual_counts):
    expected = np.asarray(expected_counts) / sum(expected_counts)
    actual = np.asarray(actual_counts) / sum(actual_counts)
    expected = np.where(expected == 0, 1e-4, expected)
    actual = np.where(actual == 0, 1e-4, actual)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def drift_status(psi):
    if psi > 0.20:
        return "Significant drift"
    if psi >= 0.10:
        return "Monitor"
    return "No drift"


def numeric_comparison(reference, comparison, feature):
    expected = reference[feature].dropna().to_numpy()
    actual = comparison[feature].dropna().to_numpy()
    quantiles = np.unique(np.quantile(expected, np.linspace(0, 1, 11)))
    edges = np.r_[-np.inf, quantiles[1:-1], np.inf]
    expected_counts = np.histogram(expected, edges)[0]
    actual_counts = np.histogram(actual, edges)[0]
    ks = ks_2samp(expected, actual)
    return len(edges) - 1, float(ks.statistic), float(ks.pvalue), population_stability(expected_counts, actual_counts)


def weather_counts(data):
    counts = data.weather.fillna("missing").value_counts()
    unexpected = counts.index.difference(WEATHER)
    if len(unexpected):
        raise ValueError("Unexpected categories in weather column.")
    return counts.reindex(WEATHER, fill_value=0).tolist()


def compare(reference, comparison):
    rows = []
    for feature in NUMERIC:
        bins, ks, p_value, psi = numeric_comparison(reference, comparison, feature)
        status = "Both models" if feature in RAW_INPUTS else "Not a model feature (both models)"
        rows.append([feature, status, bins, ks, p_value, psi, drift_status(psi)])
    psi = population_stability(weather_counts(reference), weather_counts(comparison))
    rows.append(["weather", "Both models", len(WEATHER), None, None, psi, drift_status(psi)])
    return rows


def shift_test(test):
    shifted = test.copy()
    shifted["distance_km"] += 4
    target = round(len(test) * 0.25)
    heavy_rain = test.weather.fillna("missing").eq("heavy_rain")
    original = int(heavy_rain.sum())
    needed = target - original
    if needed < 0:
        raise ValueError("Heavy rain already exceeds the target. The simulation only adds heavy rain.")
    selected = test.loc[~heavy_rain].sample(n=needed, random_state=42).index
    shifted.loc[selected, "weather"] = "heavy_rain"
    final = int(shifted.weather.eq("heavy_rain").sum())
    assert final == target
    return shifted, {"test_rows": len(test), "original_heavy_rain": original, "relabelled": needed, "final_heavy_rain": final}

