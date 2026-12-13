# Hotel Cancellation Risk Manager

**Live app:** https://hotel-cancellation-risk-manager.streamlit.app

Predict, at booking time, the probability that a hotel reservation will be cancelled, explain why, and turn the
scores into actions: who to contact, how much revenue is at risk, and how many rooms can be safely overbooked.

## 1. Problem and users

| | |
|---|---|
| Problem | ~37% of bookings cancel. Empty rooms are lost revenue; blind overbooking angers guests. |
| Users | Revenue managers (overbooking, pricing) and reservations staff (who to call / ask for a deposit). |
| Why ML | Risk depends on interactions (lead time x price x channel x season) that fixed rules miss. |
| Task | Binary classification, target `is_canceled`. |
| Output | Calibrated probability + risk band + recommended action + SHAP explanation. |
| Success criteria | On future months (test): ROC-AUC >= 0.80 with no leaky fields, PR-AUC well above the dummy (0.41), calibration error (ECE) < 0.05. |

## Results at a glance (test = May-Aug 2017, used once)

| | Value |
|---|---|
| Selected model | LightGBM (defaults beat the tuned version on the 2017 validation period) + isotonic calibration |
| ROC-AUC / PR-AUC | 0.819 / 0.777 (dummy: 0.500 / 0.406) |
| F1 / precision / recall @ 0.35 | 0.682 / 0.683 / 0.681 |
| Calibration (ECE) | 0.075 raw -> 0.045 calibrated |
| Validation -> test drop | AUC 0.869 -> 0.819: test months have more cancellations (41% vs 36%) and prices rose sharply (ADR PSI 0.93) |
| Leakage experiment | adding check-in fields inflates validation AUC 0.869 -> 0.915: fake accuracy we refused |
| Top drivers (SHAP + permutation agree) | deposit type, special requests, lead time, market segment, agent |

## 2. Data provenance

*Hotel Booking Demand*, Antonio, Almeida & Nunes, *Data in Brief* 22 (2019). Real bookings from a resort hotel and
a city hotel in Portugal, arrivals July 2015 - August 2017, 119,390 rows, extracted from the hotels' PMS databases
and anonymised by the authors (no personal data). Licence: CC BY 4.0. Distributed on Kaggle
(jessemostipak/hotel-booking-demand); this project downloads the identical TidyTuesday mirror (`data/hotel_bookings.csv`).
Limitations: two hotels in one country, pre-COVID, some fields filled at check-in (see leakage audit).

## 3. What goes beyond the brief

- **Leakage audit with proof**: six post-outcome / check-in columns removed, and an experiment shows how much
  fake accuracy they would add (`reports/training_report.md` -> Leakage experiment).
- **Time-aware evaluation**: train 2015-16, validate Jan-Apr 2017, test May-Aug 2017 once; forward-chaining CV.
- **Calibration** (isotonic) with reliability diagram and ECE, so "37%" really means 37 in 100.
- **Cost-sensitive decisions**: the action threshold comes from the business cost of a missed cancellation vs an
  unnecessary intervention (editable in the app), not a magic 0.5.
- **Overbooking planner**: Poisson-binomial bound on how many cancellations are 90% certain per arrival day.
- **Drift monitoring**: Population Stability Index train -> test for key features and the model score.
- **Segment reliability**: AUC / recall per hotel, segment, deposit type, lead-time bucket.
- **Two XAI methods compared**: SHAP (global, dependence, local) vs permutation importance.
- **One source of truth**: cleaning, features and schema live in `src/features.py`, shared by training and app;
  the saved pipeline includes feature engineering, so the app sends raw inputs only.

## 4. Project layout

```
data/hotel_bookings.csv        raw data
src/features.py                cleaning, feature engineering, schema, input validation
src/eda.py                     sections 01-03 -> reports/eda_summary.md + reports/eda/*.png
src/train.py                   sections 04-07 -> models/, reports/training_report.md, reports/figures/
src/explain.py                 SHAP helpers (one-hot merged back to original features)
src/app_common.py              cached loaders + scoring for the app
streamlit_app.py, app_pages/   Streamlit app (4 pages)
tests/test_app.py              headless app tests
notebooks/                     Hotel_Cancellation_Risk.ipynb: the full story, sections 01-08 (runs in ~2 min)
```

## 5. Run it

### In VS Code (easiest)

1. File > Open Folder > this folder. VS Code picks `.venv` as the interpreter automatically.
2. **Run and Debug** (Ctrl+Shift+D) -> choose one and press F5:
   *Run Streamlit app*, *Run EDA*, *Train models - full (~25 min)* or *Train models - quick check (~3 min)*.
3. Open `notebooks/Hotel_Cancellation_Risk.ipynb` -> **Run All** (kernel: `.venv`).
4. **Testing** tab (flask icon) -> run the 3 app tests.

### From a terminal

```powershell
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.eda          # ~1 min
python -m src.train        # ~25 min (tuning 3 models); set SMOKE=1 for a 3-minute check
streamlit run streamlit_app.py
python -m pytest tests     # optional
# open notebooks/Hotel_Cancellation_Risk.ipynb in VS Code (kernel: .venv) or Jupyter
```

## 6. Reports

- `reports/eda_summary.md`: data understanding, cleaning before/after, EDA and findings.
- `reports/training_report.md`: preprocessing, leakage experiment, feature ablation, baselines, tuning,
  calibration, thresholds, final test, error analysis, drift, XAI.
- `reports/metrics.json`: every number in machine-readable form.
