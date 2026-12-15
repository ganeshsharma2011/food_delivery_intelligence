# Zomato Order Intelligence Platform · Part C – Customer Intelligence

## 1. Customer Segmentation

### 1.1 Dataset and Methodology
The dataset contains 1,800 customers and uses the four required behavioral features. Missing feature values before optional median imputation: 0. StandardScaler was fitted once on all customers; the scaled values were used for K-Means and PCA, while the profile table uses original values.

### 1.2 K-Means Evaluation
| K | WCSS | Dunn Index |
| --- | --- | --- |
| 2 | 3587.04 | 0.1740 |
| 3 | 900.64 | 0.3342 |
| 4 | 811.79 | 0.0108 |
| 5 | 741.75 | 0.0138 |
| 6 | 702.15 | 0.0282 |
| 7 | 667.21 | 0.0282 |

### 1.3 Selection of K
The endpoint-line distance method places the WCSS elbow at K=3. Among that K and its immediate neighbors, K=3 has the largest Dunn index (0.3342); its WCSS is 900.64. The rule balances the visible WCSS bend with separation instead of choosing the largest Dunn value across every K.

### 1.4 Customer Segment Profiles
| Segment | Customer Count | Monthly Orders | Average Order Value (INR) | Promo Share | Late-Night Share | Business Name | Recommended Action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Segment 0 – Late-Night Customers | 338 | 5.08 | 647.27 | 0.150 | 0.402 | Late-Night Customers | Highlight late-night menus and confirm restaurant availability. |
| Segment 1 – Occasional Customers | 842 | 3.06 | 280.62 | 0.101 | 0.054 | Occasional Customers | Send a relevant reactivation offer after a quiet period. |
| Segment 2 – Promotion-Responsive Customers | 620 | 9.01 | 421.31 | 0.451 | 0.097 | Promotion-Responsive Customers | Test targeted coupons and track margin before expanding discounts. |

### 1.5 Business Actions
- **Segment 0 – Late-Night Customers:** Highlight late-night menus and confirm restaurant availability.
- **Segment 1 – Occasional Customers:** Send a relevant reactivation offer after a quiet period.
- **Segment 2 – Promotion-Responsive Customers:** Test targeted coupons and track margin before expanding discounts.

### 1.6 PCA Results
| Component | Explained Variance Ratio | Cumulative Variance |
| --- | --- | --- |
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

Components needed to retain at least 95% of variance: 3.

Cluster centroid coordinates:
| Segment | PC1 Coordinate | PC2 Coordinate |
| --- | --- | --- |
| Segment 0 – Late-Night Customers | 1.4340 | 2.2305 |
| Segment 1 – Occasional Customers | -1.5106 | 0.0398 |
| Segment 2 – Promotion-Responsive Customers | 1.2697 | -1.2700 |

### 1.7 PCA Limitations
PCA is a linear dimensionality-reduction method and may not preserve nonlinear customer relationships; the first two components retain 93.87% of the variance. The first two components may discard the remaining 6.13% of information represented by later components.

## 2. Anomaly Detection

### 2.1 Dataset and Methodology
The combined existing splits contain 11,960 orders. Ground truth was joined by the verified unique `order_id`; 120 orders are labeled anomalous. Missing values in the five Isolation Forest inputs were filled with combined-data medians: items=4.00, order_value_inr=710.00, distance_km=3.55, prep_time_min=18.20, rider_load=2.00. The Z-score uses population standard deviation and |Z| > 3; IQR uses the 1.5×IQR fences.

### 2.2 Three-Method Comparison
| Method | Flagged Count | True Positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Z-score | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation Forest | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

### 2.3 Isolation Forest Sensitivity Analysis
| Contamination | Flagged Count | True Positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.010 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.020 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

### 2.4 Deployment Recommendation
Recommend Z-score for its highest primary F1 (1.000; precision 1.000, recall 1.000); Z-score F1=1.000, IQR F1=0.870, Isolation Forest F1=0.975. Precision limits false alarms and recall measures anomalies caught. Part A training skewness is 10.5778; 120 labeled extremes among 11960 orders show the strong-skew conditions where a few extremes inflate the mean and standard deviation, so Z-score can miss less extreme cases. However, Z-score found all labeled anomalies here, so no failure was observed. The best sensitivity result was Isolation Forest (0.010) (F1 0.975); consider its precision/recall trade-off before deployment.

## 3. Restaurant Recommendation

### 3.1 Interaction Matrix Sparsity
| Users | Restaurants | Observed Ratings | Possible Pairs | Sparsity |
| --- | --- | --- | --- | --- |
| 2996 | 80 | 19694 | 239680 | 91.78% |

### 3.2 Collaborative Filtering Methodology
The rating rows were split into 15,755 training and 3,939 held-out ratings with random state 42. User means and restaurant cosine similarities were fitted on training ratings only; known ratings were mean-centered and unknown entries set to zero. Predictions use up to 10 positive-similarity neighbors, tie-breaking by smaller restaurant ID, absolute-similarity denominators, and the specified user/global-mean fallbacks. After evaluation, the model was refitted on all 19,694 ratings and each user's known restaurants were excluded from recommendations.

### 3.3 RMSE Comparison
| Model | Test RMSE |
| --- | --- |
| Global Mean Predictor | 1.175105 |
| Item-Based Collaborative Filtering | 1.005450 |
The matrix is 91.78% sparse, so most user-restaurant ratings are unknown and fewer shared ratings can limit similarity estimates. Item-based filtering lowers held-out RMSE by 14.44% versus the global-mean predictor, showing a useful improvement on this split.

### 3.4 Top Five Recommendations
**User 1**
| Rank | Restaurant ID | Predicted Rating |
| --- | --- | --- |
| 1 | 71 | 2.469076 |
| 2 | 58 | 2.343936 |
| 3 | 56 | 2.288605 |
| 4 | 46 | 2.282392 |
| 5 | 6 | 2.278685 |

**User 2**
| Rank | Restaurant ID | Predicted Rating |
| --- | --- | --- |
| 1 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 3 | 10 | 4.698831 |
| 4 | 8 | 4.680101 |
| 5 | 59 | 4.644614 |

**User 3**
| Rank | Restaurant ID | Predicted Rating |
| --- | --- | --- |
| 1 | 1 | 4.000000 |
| 2 | 11 | 4.000000 |
| 3 | 12 | 4.000000 |
| 4 | 13 | 4.000000 |
| 5 | 14 | 4.000000 |


## 4. Conclusion
Customer analysis selected K=3 using the measured WCSS elbow and neighboring Dunn values. The anomaly recommendation is Z-score by primary F1. The item-based recommendation RMSE was 1.005450, compared with 1.175105 for the global-mean baseline.
