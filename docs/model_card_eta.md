# Zomato Order Intelligence Platform · ETA model card

ElasticNet 1.0.0 estimates delivery time at order placement. Use it to communicate an estimated wait. Guaranteed arrival times, courier performance scoring and punitive decisions are out of scope.

The model was fitted on 9,568 synthetic orders from `data/train.csv` and evaluated on 2,392 held-out orders from `data/test.csv`. Part B used an 80/20 development and validation split inside training, plus five-fold development cross-validation. ElasticNet with alpha 0.01 and l1 ratio 0.9 won on validation RMSE before refitting on all training rows.

Raw inputs are `restaurant_id`, `order_ts`, `city`, `items`, `order_value_inr`, `distance_km`, `rider_load`, `weather`, `payment_mode`, `promo_used`. The shared pipeline joins restaurant history, looks up training-only frequency, derives cyclical and peak-hour features, calculates a rainy-distance interaction and groups distance. It imputes, scales and one-hot encodes inputs. Actual preparation and delivery times are excluded.

| Metric | Value |
| --- | --- |
| Test RMSE (minutes) | 5.58064 |
| Test MAE (minutes) | 4.15083 |
| Test R² | 0.856834 |
| Validation RMSE (minutes) | 5.41 |

## By city

| Segment | Orders | RMSE (minutes) | Residual SD (minutes) |
| --- | --- | --- | --- |
| Bengaluru | 518 | 5.2871 | 5.2922 |
| Delhi | 450 | 5.4799 | 5.48317 |
| Hyderabad | 426 | 5.4356 | 5.44148 |
| Mumbai | 525 | 5.42362 | 5.42527 |
| Pune | 473 | 6.24934 | 6.24946 |

## By distance

| Segment | Orders | RMSE (minutes) | Residual SD (minutes) |
| --- | --- | --- | --- |
| Short | 950 | 4.3534 | 4.35411 |
| Medium | 1021 | 4.96408 | 4.95708 |
| Long | 330 | 6.30896 | 6.31289 |
| Distance Missing | 91 | 14.1408 | 14.1419 |

The synthetic split cannot establish live accuracy. Extreme weather, unseen restaurants and new cities may increase errors. Customer-facing estimates should communicate uncertainty and operators should avoid using ETA error to assign blame. Monitor error and calibration of ETA ranges when labels arrive, segmented by city and distance, plus input drift and tail latency. The validation RMSE is a historical error scale in minutes.
