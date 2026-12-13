# EDA and cleaning report

## 01 Data understanding

Shape: **119,390 rows x 32 columns**

**Five random records**

|                                | 5627          | 119322     | 75310           | 90032      | 75368           |
|:-------------------------------|:--------------|:-----------|:----------------|:-----------|:----------------|
| hotel                          | Resort Hotel  | City Hotel | City Hotel      | City Hotel | City Hotel      |
| is_canceled                    | 0             | 0          | 1               | 0          | 1               |
| lead_time                      | 354           | 142        | 304             | 5          | 313             |
| arrival_date_year              | 2016          | 2017       | 2015            | 2016       | 2015            |
| arrival_date_month             | May           | August     | August          | May        | August          |
| arrival_date_week_number       | 19            | 35         | 34              | 22         | 35              |
| arrival_date_day_of_month      | 6             | 31         | 17              | 28         | 26              |
| stays_in_weekend_nights        | 2             | 0          | 1               | 2          | 0               |
| stays_in_week_nights           | 5             | 3          | 1               | 2          | 2               |
| adults                         | 2             | 2          | 2               | 2          | 2               |
| children                       | 0.0           | 0.0        | 0.0             | 0.0        | 0.0             |
| babies                         | 0             | 0          | 0               | 0          | 0               |
| meal                           | BB            | BB         | BB              | BB         | BB              |
| country                        | GBR           | DEU        | PRT             | MAR        | PRT             |
| market_segment                 | Offline TA/TO | Online TA  | Groups          | Online TA  | Groups          |
| distribution_channel           | TA/TO         | TA/TO      | TA/TO           | TA/TO      | TA/TO           |
| is_repeated_guest              | 0             | 0          | 0               | 0          | 0               |
| previous_cancellations         | 0             | 0          | 1               | 0          | 1               |
| previous_bookings_not_canceled | 0             | 0          | 0               | 0          | 0               |
| reserved_room_type             | A             | A          | A               | D          | A               |
| assigned_room_type             | A             | A          | A               | D          | A               |
| booking_changes                | 0             | 0          | 0               | 0          | 0               |
| deposit_type                   | No Deposit    | No Deposit | Non Refund      | No Deposit | Non Refund      |
| agent                          | 40.0          | 85.0       | 1.0             | 9.0        | 1.0             |
| company                        | nan           | nan        | nan             | nan        | nan             |
| days_in_waiting_list           | 0             | 0          | 0               | 0          | 0               |
| customer_type                  | Transient     | Transient  | Transient-Party | Transient  | Transient-Party |
| adr                            | 37.56         | 86.1       | 62.0            | 133.1      | 62.0            |
| required_car_parking_spaces    | 0             | 0          | 0               | 0          | 0               |
| total_of_special_requests      | 0             | 0          | 0               | 1          | 0               |
| reservation_status             | Check-Out     | Check-Out  | Canceled        | Check-Out  | Canceled        |
| reservation_status_date        | 2016-05-13    | 2017-09-03 | 2015-07-02      | 2016-06-01 | 2015-07-02      |

**Types and unique counts**

|                                | dtype   |   unique |
|:-------------------------------|:--------|---------:|
| hotel                          | str     |        2 |
| is_canceled                    | int64   |        2 |
| lead_time                      | int64   |      479 |
| arrival_date_year              | int64   |        3 |
| arrival_date_month             | str     |       12 |
| arrival_date_week_number       | int64   |       53 |
| arrival_date_day_of_month      | int64   |       31 |
| stays_in_weekend_nights        | int64   |       17 |
| stays_in_week_nights           | int64   |       35 |
| adults                         | int64   |       14 |
| children                       | float64 |        5 |
| babies                         | int64   |        5 |
| meal                           | str     |        5 |
| country                        | str     |      177 |
| market_segment                 | str     |        8 |
| distribution_channel           | str     |        5 |
| is_repeated_guest              | int64   |        2 |
| previous_cancellations         | int64   |       15 |
| previous_bookings_not_canceled | int64   |       73 |
| reserved_room_type             | str     |       10 |
| assigned_room_type             | str     |       12 |
| booking_changes                | int64   |       21 |
| deposit_type                   | str     |        3 |
| agent                          | float64 |      333 |
| company                        | float64 |      352 |
| days_in_waiting_list           | int64   |      128 |
| customer_type                  | str     |        4 |
| adr                            | float64 |     8879 |
| required_car_parking_spaces    | int64   |        5 |
| total_of_special_requests      | int64   |        6 |
| reservation_status             | str     |        3 |
| reservation_status_date        | str     |      926 |

**Numeric statistics**

|                                |   count |    mean |    std |     min |     25% |     50% |   75% |   max |
|:-------------------------------|--------:|--------:|-------:|--------:|--------:|--------:|------:|------:|
| is_canceled                    |  119390 |    0.37 |   0.48 |    0    |    0    |    0    |     1 |     1 |
| lead_time                      |  119390 |  104.01 | 106.86 |    0    |   18    |   69    |   160 |   737 |
| arrival_date_year              |  119390 | 2016.16 |   0.71 | 2015    | 2016    | 2016    |  2017 |  2017 |
| arrival_date_week_number       |  119390 |   27.17 |  13.61 |    1    |   16    |   28    |    38 |    53 |
| arrival_date_day_of_month      |  119390 |   15.8  |   8.78 |    1    |    8    |   16    |    23 |    31 |
| stays_in_weekend_nights        |  119390 |    0.93 |   1    |    0    |    0    |    1    |     2 |    19 |
| stays_in_week_nights           |  119390 |    2.5  |   1.91 |    0    |    1    |    2    |     3 |    50 |
| adults                         |  119390 |    1.86 |   0.58 |    0    |    2    |    2    |     2 |    55 |
| children                       |  119386 |    0.1  |   0.4  |    0    |    0    |    0    |     0 |    10 |
| babies                         |  119390 |    0.01 |   0.1  |    0    |    0    |    0    |     0 |    10 |
| is_repeated_guest              |  119390 |    0.03 |   0.18 |    0    |    0    |    0    |     0 |     1 |
| previous_cancellations         |  119390 |    0.09 |   0.84 |    0    |    0    |    0    |     0 |    26 |
| previous_bookings_not_canceled |  119390 |    0.14 |   1.5  |    0    |    0    |    0    |     0 |    72 |
| booking_changes                |  119390 |    0.22 |   0.65 |    0    |    0    |    0    |     0 |    21 |
| agent                          |  103050 |   86.69 | 110.77 |    1    |    9    |   14    |   229 |   535 |
| company                        |    6797 |  189.27 | 131.66 |    6    |   62    |  179    |   270 |   543 |
| days_in_waiting_list           |  119390 |    2.32 |  17.59 |    0    |    0    |    0    |     0 |   391 |
| adr                            |  119390 |  101.83 |  50.54 |   -6.38 |   69.29 |   94.58 |   126 |  5400 |
| required_car_parking_spaces    |  119390 |    0.06 |   0.25 |    0    |    0    |    0    |     0 |     8 |
| total_of_special_requests      |  119390 |    0.57 |   0.79 |    0    |    0    |    0    |     1 |     5 |

**Target balance (1 = cancelled)**

|   is_canceled |   count |   share |
|--------------:|--------:|--------:|
|             0 |   75166 |    0.63 |
|             1 |   44224 |    0.37 |

**Leakage audit: columns removed from X**

|                             | why it leaks                                                                             |
|:----------------------------|:-----------------------------------------------------------------------------------------|
| reservation_status          | is the outcome itself (Canceled / No-Show / Check-Out)                                   |
| reservation_status_date     | date the final status was set: after the outcome                                         |
| assigned_room_type          | assigned at check-in; cancelled bookings never get a real assignment                     |
| required_car_parking_spaces | recorded on arrival: 0% of bookings with parking > 0 cancel                              |
| booking_changes             | keeps growing until arrival; cancelled bookings stop being changed                       |
| country                     | often only confirmed at check-in; unknown guests default to PRT (57% vs 24% cancel rate) |

No personal identifiers (names, emails, card numbers) exist. `agent` and `company` are IDs of intermediaries, not people.


## 02 Data cleaning

**Missing values BEFORE cleaning**

|          |   missing |   pct |
|:---------|----------:|------:|
| children |         4 |  0    |
| country  |       488 |  0.41 |
| agent    |     16340 | 13.69 |
| company  |    112593 | 94.31 |

**Cleaning log**

|                       |   value |
|:----------------------|--------:|
| rows_in               |  119390 |
| meal_undefined_merged |   11819 |
| dropped_zero_guests   |     180 |
| dropped_invalid_adr   |       2 |
| exact_duplicates_kept |   31980 |
| rows_out              |  119208 |

Exact duplicates: **31,980** kept on purpose. The dataset has no booking ID, so identical rows are most likely separate rooms of one group booking (same agent, date, price). Dropping them would under-count group cancellations. The time-based split keeps those twins in the same split, so they cannot leak from train to test.

**Outliers (after removing impossible values)**

| feature                 |   IQR outliers |   |z|>3 |   skew |   kurtosis |
|:------------------------|---------------:|--------:|-------:|-----------:|
| lead_time               |           2981 |    1453 |   1.35 |       1.69 |
| adr                     |           3863 |    1434 |   1.03 |       2.15 |
| stays_in_week_nights    |           3330 |    1652 |   2.75 |      22.25 |
| stays_in_weekend_nights |            258 |    2181 |   1.32 |       6.37 |
| days_in_waiting_list    |           3693 |    1867 |  11.95 |     186.89 |
| previous_cancellations  |           6479 |     317 |  24.44 |     673.21 |

Decision: remaining outliers are **kept**. Long lead times and long stays are real business (tour operators book a year ahead). Tree models are insensitive to scale; for logistic regression `log_lead_time` and standard scaling reduce their pull. Only physically impossible values were removed (zero guests, negative price, one ADR of 5,400).

Missing AFTER cleaning (model inputs): **0**


## 03.A Univariate analysis

![Numeric distributions: all right-skewed; lead_time and adr have long tails](eda/hist_numeric.png)

*Numeric distributions: all right-skewed; lead_time and adr have long tails*

![Boxplots by hotel type: City Hotel charges more; Resort has longer stays](eda/box_by_hotel.png)

*Boxplots by hotel type: City Hotel charges more; Resort has longer stays*

![Count plots: Online TA dominates; Non Refund deposits are a sizeable minority](eda/count_categorical.png)

*Count plots: Online TA dominates; Non Refund deposits are a sizeable minority*


## 03.B Bivariate analysis

![Spearman correlations (robust to skew). lead_time has the strongest link to cancellation](eda/corr_heatmap.png)

*Spearman correlations (robust to skew). lead_time has the strongest link to cancellation*

![Lead time vs price: cancellations concentrate at long lead times](eda/scatter_lead_adr.png)

*Lead time vs price: cancellations concentrate at long lead times*

![Cancellation rate climbs from ~10% (last-minute) to >55% (booked 6+ months ahead)](eda/lead_time_vs_target.png)

*Cancellation rate climbs from ~10% (last-minute) to >55% (booked 6+ months ahead)*

![Price and season: higher ADR and summer arrivals cancel more (City Hotel)](eda/adr_and_season_vs_target.png)

*Price and season: higher ADR and summer arrivals cancel more (City Hotel)*

**Cancellation rate by deposit_type**

| deposit_type   |   rate |      n |
|:---------------|-------:|-------:|
| Non Refund     |  0.994 |  14586 |
| No Deposit     |  0.284 | 104460 |
| Refundable     |  0.222 |    162 |

**Cancellation rate by market_segment**

| market_segment   |   rate |     n |
|:-----------------|-------:|------:|
| Undefined        |  1     |     2 |
| Groups           |  0.611 | 19790 |
| Online TA        |  0.368 | 56408 |
| Offline TA/TO    |  0.343 | 24181 |
| Aviation         |  0.221 |   235 |
| Corporate        |  0.188 |  5282 |
| Direct           |  0.154 | 12582 |
| Complementary    |  0.122 |   728 |

**Cancellation rate by customer_type**

| customer_type   |   rate |     n |
|:----------------|-------:|------:|
| Transient       |  0.408 | 89475 |
| Contract        |  0.31  |  4072 |
| Transient-Party |  0.255 | 25087 |
| Group           |  0.101 |   574 |

**Cancellation rate by hotel**

| hotel        |   rate |     n |
|:-------------|-------:|------:|
| City Hotel   |  0.418 | 79162 |
| Resort Hotel |  0.278 | 40046 |


## 03.C Multivariate and quality checks

**Variance inflation factors**

|                                |        VIF |
|:-------------------------------|-----------:|
| lead_time                      | 1.11       |
| adr                            | 1.23       |
| stays_in_weekend_nights        | 1.0008e+15 |
| stays_in_week_nights           | 1.0008e+15 |
| adults                         | 3.14       |
| total_of_special_requests      | 1.07       |
| previous_cancellations         | 1.04       |
| previous_bookings_not_canceled | 1.05       |
| days_in_waiting_list           | 1.04       |
| total_nights                   | 1.0008e+15 |
| total_guests                   | 3.44       |

total_nights = weekend + week nights (and total_guests ~ adults) are exact sums, so their VIF is infinite/high. Trees do not care; for logistic regression L2 regularisation absorbs it. This was kept because the ratios built on them carry new information.

**Unusual / suspicious combinations**

|                                         |   rows |
|:----------------------------------------|-------:|
| 0-night stays                           |    645 |
| children without adults                 |    223 |
| repeated guest with 0 previous bookings |    922 |
| Non Refund deposit but cancelled        |  14493 |

**Rare categories**

| feature              |   levels |   levels with <50 rows |   rows in rare levels |
|:---------------------|---------:|-----------------------:|----------------------:|
| agent                |      334 |                    215 |                  2835 |
| market_segment       |        8 |                      1 |                     2 |
| reserved_room_type   |        9 |                      1 |                     6 |
| distribution_channel |        5 |                      1 |                     5 |
| meal                 |        4 |                      0 |                     0 |

Rare levels are merged into an `infrequent` bucket by the OneHotEncoder (min_frequency=50, learned on train only), so the model never memorises a 3-row agent.

![Cancellation rate and volume over time: non-stationary, so a random split would be optimistic](eda/time_drift.png)

*Cancellation rate and volume over time: non-stationary, so a random split would be optimistic*


## 03.D Evidence-based findings


1. **Lead time is the strongest single signal.** Bookings made 0-7 days ahead cancel 10% of the time;
   bookings made 365+ days ahead cancel 68%. -> created `log_lead_time` for the linear model.
2. **Non-refundable deposits cancel 99% of the time vs 28% for no deposit.**
   This is counter-intuitive and is a known quirk of this dataset (bulk tour-operator blocks booked as Non Refund and
   released later). It is a legitimate booking-time field, so it is kept, but the app warns that the model learned
   a dataset-specific pattern, not a law of economics.
3. **Engagement lowers risk.** Guests with at least one special request cancel 22% vs 48%;
   repeated guests cancel 15% vs 38%. -> kept both, added `prev_cancel_rate`.
4. **Price and season matter together.** Cancellation rises with ADR and peaks in spring/summer arrivals for the City
   Hotel. -> `adr_per_guest`, `est_revenue` and cyclical month encoding.
5. **The data drifts over time** (see time_drift.png). -> train on 2015-2016, validate on Jan-Apr 2017, test once on
   May-Aug 2017; forward-chaining CV inside train.
6. **Leakage is easy to fall into.** `required_car_parking_spaces > 0` has a 0% cancellation rate and `country == PRT`
   57% vs 24%: both are filled in at check-in. They are removed (ablation in the training report).
