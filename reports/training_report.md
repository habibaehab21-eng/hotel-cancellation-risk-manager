# Training, evaluation and XAI report

## 04 Preprocessing


**Time-aware split by arrival date (no shuffling: the future never trains the past)**

|            | period             |   rows |   cancel rate |
|:-----------|:-------------------|-------:|--------------:|
| train      | 2015-07 .. 2016-12 |  78589 |        0.3622 |
| validation | 2017-01 .. 2017-04 |  18442 |        0.3653 |
| test       | 2017-05 .. 2017-08 |  22177 |        0.4057 |

- Scaling and one-hot encoding live inside the Pipeline, so they are fitted on training folds only.
- Rare categories (<50 rows in train) fall into an `infrequent` bucket; unseen ones are blocked by the app.
- Created features: total_nights, weekend_share, total_guests, adr_per_guest, est_revenue, prev_cancel_rate, log_lead_time, month_sin, month_cos, arrival_dow, has_kids, is_direct.
- Removed for leakage: reservation_status, reservation_status_date, assigned_room_type, required_car_parking_spaces, booking_changes, country.

### Leakage experiment


**Validation scores with and without leaky columns (LightGBM defaults)**

|                            |   roc_auc |   pr_auc |     f1 |
|:---------------------------|----------:|---------:|-------:|
| honest (final feature set) |    0.8692 |   0.8280 | 0.6758 |
| + country only             |    0.8999 |   0.8568 | 0.7187 |
| + all check-in fields      |    0.9149 |   0.8719 | 0.7432 |

The jump in AUC comes from information the hotel only has at check-in, so it would vanish in production. The honest model is the one we ship.

### With vs without engineered features


**Feature ablation on validation**

|                                            |   roc_auc |   pr_auc |     f1 |   brier |
|:-------------------------------------------|----------:|---------:|-------:|--------:|
| ('LogisticRegression', 'raw only')         |    0.8436 |   0.8105 | 0.6478 |  0.1456 |
| ('LogisticRegression', 'raw + engineered') |    0.8503 |   0.8147 | 0.6663 |  0.1428 |
| ('LightGBM', 'raw only')                   |    0.8661 |   0.8252 | 0.6750 |  0.1387 |
| ('LightGBM', 'raw + engineered')           |    0.8692 |   0.8280 | 0.6758 |  0.1377 |

## 05 Models

Three meaningfully different learners, same pipeline and features:
- **Logistic Regression**: linear, calibrated-ish by design, coefficients are directly interpretable.
- **Random Forest**: bagging of deep trees, captures interactions, low variance.
- **LightGBM**: gradient boosting, sequentially corrects errors; state of the art on tabular data.
- A **Dummy** (always predicts the training cancel rate) is the floor every model must beat.


**Default baselines: forward-chaining CV on train (cv_auc) and validation scores**

|                    |   cv_auc |   cv_std |   roc_auc |   pr_auc |     f1 |   brier |   fit_s | complexity                  |
|:-------------------|---------:|---------:|----------:|---------:|-------:|--------:|--------:|:----------------------------|
| Dummy (prior)      | nan      | nan      |    0.5000 |   0.3653 | 0.0000 |  0.2319 |  0.0000 | -                           |
| LogisticRegression |   0.8330 |   0.0087 |    0.8503 |   0.8147 | 0.6663 |  0.1428 |  4.7105 | 178 coefficients            |
| RandomForest       |   0.8292 |   0.0176 |    0.8567 |   0.8123 | 0.6591 |  0.1426 |  6.5860 | 4,681,884 nodes / 200 trees |
| LightGBM           |   0.8292 |   0.0164 |    0.8692 |   0.8280 | 0.6758 |  0.1377 |  1.7099 | 3,100 leaves / 100 trees    |


**Class imbalance check (37% positives)**

|                       |   roc_auc |   pr_auc |   recall |     f1 |   brier |
|:----------------------|----------:|---------:|---------:|-------:|--------:|
| no weighting          |    0.8692 |   0.8280 |   0.5724 | 0.6758 |  0.1377 |
| class_weight=balanced |    0.8677 |   0.8262 |   0.6568 | 0.7081 |  0.1392 |

Weighting barely moves ranking quality (AUC) but distorts probabilities (worse Brier). Imbalance is mild, so we do **not** reweight; the decision threshold is tuned instead, which is cleaner.

### Hyperparameter tuning (RandomizedSearchCV, forward-chaining CV on train only)


**Default vs tuned**

|                    |   default val_auc |   tuned cv_auc |   tuned val_auc |   tuned val_pr_auc |   search_s | complexity                | best params                                                                                                                                                                          |
|:-------------------|------------------:|---------------:|----------------:|-------------------:|-----------:|:--------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| LogisticRegression |            0.8503 |         0.8336 |          0.8524 |             0.8161 |   129.0119 | 178 coefficients          | {"alpha": 11.4358, "class_weight": null}                                                                                                                                             |
| RandomForest       |            0.8567 |         0.8390 |          0.8651 |             0.8236 |   310.5484 | 549,824 nodes / 256 trees | {"max_depth": 24, "max_features": "sqrt", "min_samples_leaf": 15, "n_estimators": 256}                                                                                               |
| LightGBM           |            0.8692 |         0.8409 |          0.8652 |             0.8241 |   590.7996 | 5,310 leaves / 295 trees  | {"colsample_bytree": 0.5539, "learning_rate": 0.011, "min_child_samples": 61, "n_estimators": 295, "num_leaves": 18, "reg_lambda": 4.2684, "subsample": 0.6997, "subsample_freq": 1} |


**All six candidates**

|                              |   validation PR-AUC |
|:-----------------------------|--------------------:|
| LightGBM (default)           |              0.8280 |
| LightGBM (tuned)             |              0.8241 |
| RandomForest (tuned)         |              0.8236 |
| LogisticRegression (tuned)   |              0.8161 |
| LogisticRegression (default) |              0.8147 |
| RandomForest (default)       |              0.8123 |


**Selected: LightGBM (default)** (highest validation PR-AUC; PR-AUC is chosen because the business acts on the positive class). Tuning maximised forward-chaining CV AUC on 2015-16; when a tuned model does not also win on the 2017 validation period, the more recent evidence decides. The test set has not been touched yet.

## 06 Evaluation, reliability and error analysis


![calibration.png](figures/calibration.png)

Raw scores are not probabilities by default. Isotonic regression fitted on the validation period maps them to observed frequencies: test ECE 0.075 -> 0.045, Brier 0.1736 -> 0.1679. That is what justifies showing a percentage in the app and using expected-value thresholds.


![thresholds.png](figures/thresholds.png)

Threshold chosen on validation: cost-optimal **0.17** (theory for calibrated probs: FP/(FP+FN) = 0.17), F1-optimal 0.35. The app lets the manager change both costs.

### Final test (May-Aug 2017, used exactly once)


**Test metrics (selected model at F1 threshold 0.35; others at 0.5)**

|                                  |   accuracy |   precision |   recall |     f1 |   roc_auc |   pr_auc |   brier |    ece |
|:---------------------------------|-----------:|------------:|---------:|-------:|----------:|---------:|--------:|-------:|
| selected (calibrated)            |     0.7422 |      0.6828 |   0.6809 | 0.6818 |    0.8193 |   0.7769 |  0.1679 | 0.0446 |
| Dummy (prior)                    |     0.5943 |      0.0000 |   0.0000 | 0.0000 |    0.5000 |   0.4057 |  0.2430 | 0.0435 |
| LogisticRegression (default) raw |     0.7442 |      0.7948 |   0.4981 | 0.6124 |    0.8044 |   0.7760 |  0.1730 | 0.0557 |
| RandomForest (default) raw       |     0.7441 |      0.7884 |   0.5048 | 0.6155 |    0.8084 |   0.7753 |  0.1737 | 0.0586 |
| LightGBM (default) raw           |     0.7474 |      0.7961 |   0.5076 | 0.6199 |    0.8194 |   0.7864 |  0.1736 | 0.0754 |
| LogisticRegression (tuned) raw   |     0.7459 |      0.8034 |   0.4949 | 0.6125 |    0.8048 |   0.7763 |  0.1725 | 0.0522 |
| RandomForest (tuned) raw         |     0.7473 |      0.8078 |   0.4948 | 0.6137 |    0.8193 |   0.7839 |  0.1703 | 0.0536 |
| LightGBM (tuned) raw             |     0.7464 |      0.8139 |   0.4861 | 0.6087 |    0.8155 |   0.7813 |  0.1714 | 0.0562 |


![test_curves.png](figures/test_curves.png)

### Error analysis


**Performance by segment (test). Big gaps = where the model is least trustworthy**

| segment                       |          n |   cancel rate |   mean predicted |    auc |   recall |   precision |
|:------------------------------|-----------:|--------------:|-----------------:|-------:|---------:|------------:|
| hotel=City Hotel              | 15191.0000 |        0.4258 |           0.4060 | 0.8253 |   0.6888 |      0.7018 |
| hotel=Resort Hotel            |  6986.0000 |        0.3620 |           0.2928 | 0.8092 |   0.6607 |      0.6366 |
| market_segment=Complementary  |   102.0000 |        0.1471 |           0.1143 | 0.5536 |   0.0667 |      0.3333 |
| market_segment=Corporate      |   593.0000 |        0.2580 |           0.1993 | 0.8244 |   0.3137 |      0.5854 |
| market_segment=Direct         |  2469.0000 |        0.1871 |           0.2012 | 0.7084 |   0.3095 |      0.3657 |
| market_segment=Groups         |  2317.0000 |        0.6767 |           0.6579 | 0.9780 |   0.9241 |      0.9725 |
| market_segment=Offline TA/TO  |  3551.0000 |        0.3396 |           0.2952 | 0.8481 |   0.5929 |      0.9572 |
| market_segment=Online TA      | 13074.0000 |        0.4266 |           0.3826 | 0.7406 |   0.6755 |      0.6027 |
| deposit_type=No Deposit       | 20129.0000 |        0.3453 |           0.3071 | 0.7674 |   0.5890 |      0.5899 |
| deposit_type=Non Refund       |  2027.0000 |        0.9995 |           0.9998 | 0.9995 |   1.0000 |      0.9995 |
| customer_type=Contract        |   497.0000 |        0.1288 |           0.0671 | 0.6223 |   0.0000 |      0.0000 |
| customer_type=Group           |   112.0000 |        0.0982 |           0.0830 | 0.7754 |   0.0000 |      0.0000 |
| customer_type=Transient       | 18797.0000 |        0.4501 |           0.4097 | 0.8071 |   0.7034 |      0.6885 |
| customer_type=Transient-Party |  2771.0000 |        0.1671 |           0.1696 | 0.8077 |   0.3801 |      0.5382 |
| lead_bucket=0-7               |  2227.0000 |        0.1109 |           0.1134 | 0.6678 |   0.1943 |      0.6000 |
| lead_bucket=8-30              |  2750.0000 |        0.3055 |           0.2471 | 0.6924 |   0.2976 |      0.4673 |
| lead_bucket=31-90             |  3716.0000 |        0.3940 |           0.3365 | 0.7183 |   0.5505 |      0.5729 |
| lead_bucket=91-180            |  6953.0000 |        0.4703 |           0.4652 | 0.8235 |   0.7792 |      0.6905 |
| lead_bucket=181-365           |  5473.0000 |        0.5003 |           0.4383 | 0.8247 |   0.7659 |      0.7304 |
| lead_bucket=365+              |  1058.0000 |        0.4149 |           0.3756 | 0.9759 |   0.8610 |      0.9668 |


**Most confident mistakes**

|    | error   |      p |   lead_time |      adr | deposit_type   | market_segment   | customer_type   |   previous_cancellations |   total_of_special_requests |
|---:|:--------|-------:|------------:|---------:|:---------------|:-----------------|:----------------|-------------------------:|----------------------------:|
|  0 | FP      | 1.0000 |          80 | 195.0000 | No Deposit     | Direct           | Transient       |                        1 |                           0 |
|  1 | FN      | 0.0000 |         263 |  95.0000 | No Deposit     | Groups           | Transient-Party |                        0 |                           1 |
|  2 | FN      | 0.0000 |           4 |   0.0000 | No Deposit     | Complementary    | Transient       |                        0 |                           2 |
|  3 | FN      | 0.0205 |           1 |   0.0000 | No Deposit     | Complementary    | Transient       |                        1 |                           2 |
|  4 | FN      | 0.0205 |          75 | 112.6700 | No Deposit     | Groups           | Transient-Party |                        0 |                           1 |
|  5 | FN      | 0.0205 |         409 | 112.6700 | No Deposit     | Groups           | Transient-Party |                        0 |                           1 |
|  6 | FN      | 0.0205 |           0 |  95.0000 | No Deposit     | Aviation         | Transient       |                        0 |                           0 |
|  7 | FN      | 0.0205 |         462 | 112.6700 | No Deposit     | Groups           | Transient-Party |                        0 |                           1 |
|  8 | FN      | 0.0205 |          31 | 135.0000 | No Deposit     | Direct           | Transient       |                        0 |                           2 |
|  9 | FN      | 0.0205 |           1 |  65.0000 | No Deposit     | Corporate        | Transient       |                        0 |                           1 |

Missed cancellations (FN, n=2871) have median lead time 88 days vs 150 for all cancellations, and 72% made special requests: they *look* like committed guests, so booking-time data alone cannot catch them.
False alarms (FP, n=2847): median lead time 130 days, 87% Online TA, 66% without special requests: risk-type profiles that happened to arrive.


**Stability over the test months**

| arrival_date   |         n |    auc |   actual |   predicted |
|:---------------|----------:|-------:|---------:|------------:|
| 2017-05        | 6305.0000 | 0.8518 |   0.4381 |      0.3891 |
| 2017-06        | 5639.0000 | 0.8222 |   0.4323 |      0.4012 |
| 2017-07        | 5310.0000 | 0.7904 |   0.3736 |      0.3436 |
| 2017-08        | 4923.0000 | 0.8045 |   0.3685 |      0.3400 |


**Distribution drift (PSI; >0.2 = significant)**

|                           |   PSI train->test |
|:--------------------------|------------------:|
| lead_time                 |            0.1961 |
| adr                       |            0.9319 |
| total_of_special_requests |            0.0797 |
| days_in_waiting_list      |            0.0000 |
| stays_in_week_nights      |            0.0340 |
| previous_cancellations    |            0.0000 |
| model score               |            0.0517 |

## 07 Explainable AI


![shap_global.png](figures/shap_global.png)


![shap_beeswarm.png](figures/shap_beeswarm.png)


![shap_lead_adr.png](figures/shap_lead_adr.png)

- **Lead time**: SHAP rises steeply over the first ~50 days (strongly negative for last-minute bookings) then plateaus: far-ahead bookings are cheap options guests can drop. This matches revenue-management experience.
- **Price (ADR)**: higher nightly rates push risk up, turning positive above roughly 110-120 per night: expensive bookings are the ones guests keep shopping around for after booking.


**Two explanation methods agree? (SHAP on engineered features vs permutation on raw inputs)**

|                                |   SHAP rank |   permutation AUC drop |
|:-------------------------------|------------:|-----------------------:|
| deposit_type                   |      1.0000 |                 0.1576 |
| total_of_special_requests      |      2.0000 |                 0.0488 |
| lead_time                      |      3.0000 |                 0.0678 |
| market_segment                 |      4.0000 |                 0.0443 |
| agent                          |      6.0000 |                 0.0281 |
| customer_type                  |      7.0000 |                 0.0288 |
| adr                            |      8.0000 |                 0.0025 |
| previous_bookings_not_canceled |      9.0000 |                 0.0105 |
| arrival_date_day_of_month      |     13.0000 |                 0.0003 |
| hotel                          |     14.0000 |                -0.0004 |
| arrival_date_month             |     17.0000 |                 0.0009 |
| has_company                    |     19.0000 |                 0.0036 |

### Local explanations


![shap_local.png](figures/shap_local.png)

Red bars push towards cancellation, blue towards a kept booking. The FN case shows the limit of the model: every booking-time signal said 'safe'.

**Bias and limitations.** Explanations show what the model learned from two Portuguese hotels in 2015-2017, not causal effects: lowering the price will not by itself make a guest show up. The Non Refund pattern is a dataset artefact. No protected attributes are used (country was removed for leakage, which also removes nationality-based treatment of guests).
