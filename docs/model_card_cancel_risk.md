# Zomato Order Intelligence Platform · Cancellation risk model card

Logistic Regression 1.0.0 prioritizes order confirmation and follow-up. Automatic cancellation, denial of service and customer scoring outside the active order are out of scope.

Training used 9,568 synthetic orders with 626 actual cancellations (6.54%). Evaluation used 2,392 held-out orders. Inputs are `restaurant_id`, `order_ts`, `city`, `items`, `order_value_inr`, `distance_km`, `rider_load`, `weather`, `payment_mode`, `promo_used`. The fitted pipeline uses the shared feature builder and preprocessing. Actual preparation time, cancellation, delivery time and refunds are excluded to avoid leakage.

The saved cutoff is 0.1. The loss model assigns INR 120 to each missed cancellation and INR 15 to each unnecessary flag. The Stage 2 logistic regression achieved 0.3374 average precision and INR 5,229.93 per 1,000 orders on the held-out comparison. The neural challenger achieved 0.2953 and INR 13,143.81 with higher recall (0.9936 versus 0.6051). Logistic regression was retained for lower measured cost, higher average precision and simpler coefficient interpretation. See [Part B neural challenger](../reports/partB_neural_challenger.md).

| Test metric | Value |
| --- | --- |
| Accuracy | 0.832776 |
| F1 | 0.322034 |
| ROC-AUC | 0.805352 |
| Average precision (PR-AUC) | 0.337409 |
| Precision | 0.2194 |
| Recall | 0.605096 |
| Classification cost per 1,000 (INR) | 5229.93 |

## Results by city

| City | Orders | Actual cancellations | Flagged | TP | FP | Selection rate | TPR | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 97 | 19 | 78 | 0.187259 | 0.575758 | 0.160825 | 0.195876 |
| Delhi | 450 | 25 | 68 | 14 | 54 | 0.151111 | 0.56 | 0.127059 | 0.205882 |
| Hyderabad | 426 | 29 | 75 | 20 | 55 | 0.176056 | 0.689655 | 0.138539 | 0.266667 |
| Mumbai | 525 | 29 | 114 | 19 | 95 | 0.217143 | 0.655172 | 0.191532 | 0.166667 |
| Pune | 473 | 41 | 79 | 23 | 56 | 0.167019 | 0.560976 | 0.12963 | 0.291139 |

| Fairness measure | Value |
| --- | --- |
| Demographic parity difference | 0.0660317 |
| Equal-opportunity difference | 0.129655 |
| Selection ratio | 0.695906 |

Mumbai had the highest selection rate (21.7%) and Delhi had the lowest (15.1%). Cities had 25 to 41 actual cancellations, so a few orders can materially change recall. Selection ratio is below the 0.80 investigation threshold. City estimates from one test split carry statistical uncertainty, and the ratio alone cannot establish discrimination or fairness. Collect more labelled orders in smaller city cohorts and re-evaluate group metrics with confidence intervals before changing the policy. That delays any threshold change while improving the reliability of the investigation.

The synthetic split and small city cohorts limit deployment conclusions. A risk flag can lead to unnecessary contact, and low scores can miss genuine cancellations. Monitor precision, recall, live cancellation rates, group differences and interaction burden. Staff should confirm the customer's intent before acting on high-risk orders.
