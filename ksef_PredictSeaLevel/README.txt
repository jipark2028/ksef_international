MONTHLY SEA-LEVEL MODEL REVISION AND INCHEON RESEARCH DIRECTION
Prepared 21 November 2026. English results package.

OPEN FIRST
monthly_sea_level_improved.ipynb opens with actual before/after scores, fallback
counts and embedded figures. Tables, images, and saved inspection outputs can
be viewed from the notebook alone, with no execution. The full ZIP is needed to
rerun inspections or training. A compatible Python environment is listed in
requirements.txt; exact completed-run versions are in results/metadata.json.

STATUS
This is a retrospective DEVELOPMENT comparison, not a fresh untouched test.
The same 34 dates, March 2023-December 2025, were inspected in the original study.
The revised protocol was frozen before fitting the new models. It retains 154
eligible 12-month cases supported by 285 raw-calendar months (April 2002-December
2025), with 250 observed ice months and 35 missing months. At each origin, at
least 120 earlier eligible cases and more than ten years of historical target
coverage are required. Overlapping windows are correlated, not 154 independent
observations.

MAIN RESULTS (seed 42; monthly-change errors in mm)
**XGBoost FULL:** RMSE 2.043 mm (+26.6% improvement versus the original), above the seasonal baseline.
**LSTM FULL:** RMSE 1.977 mm (+35.8% improvement versus the original), below the seasonal baseline.

| Model | MAE (mm) | RMSE (mm) | R-squared |
| :--- | ---: | ---: | ---: |
| Seasonal baseline | 1.616 | 2.030 | 0.597 |
| Original XGBoost | 2.105 | 2.783 | 0.244 |
| Original LSTM | 2.483 | 3.078 | 0.075 |
| Revised XGBoost FULL | 1.599 | 2.043 | 0.592 |
| Revised LSTM FULL | 1.603 | 1.977 | 0.618 |

FULL climate hybrids are the predeclared main models. Sea/calendar-only variants
are diagnostic ablations and must not be selected as winners using the same 34
development scores. Alpha=0 reproduces the causal seasonal baseline exactly;
that is fallback, not learned AI skill. See results/variant_diagnostics.csv and
selected_alpha_frequency.csv for actual fallback counts.

The LSTM improvement over baseline is small and is not consistent across seeds.
All predeclared seeds are shown; the main seed remains 42 rather than the best
development-score seed. Original diagnostics found strong calendar seasonality,
compressed prediction amplitude and frequent one-epoch LSTM selection; these are
descriptive clues, not proof of a single error cause.

METHOD
For every historical case j, B_j uses only earlier same-calendar-month sea-level
changes. The models learn r_j=y_j-B_j and predict B_t+alpha*correction_t. Added
features use known calendar phase and observed prior sea-level changes/residuals.
Climate FULL variants add temperature and ice-sheet-window change information,
without absolute ice-mass levels or an added t-13 input. The last 24 eligible
historical cases jointly select training length and alpha from 0, 0.25, 0.5, 1.
Fresh models then refit on all earlier eligible cases; scalers fit only historical
training partitions. Six final FULL fits use 130 inner-training plus 24 validation
cases for selection, then all 154 cases for refitting. Final-fit training rows are
not treated as held-out evidence. The separate fixed-model check below uses later
targets without changing fitted models.

RESULT FILES
results/metrics.csv and predictions.csv contain all main-seed comparisons.
results/seed_metrics.csv and seed_predictions.csv contain all three new-model seeds.
results/selection_audit.csv records historical dates, selected alpha, steps and files.
results/full_history_fit_audit.csv describes six final all-154-case FULL models.
results/causal_seasonal_history.csv preserves every historical prior-only baseline.
frozen_protocol.json defines the revision before fitting; its hash is verified.
results/model_diagnosis.json records the original descriptive diagnosis.
modeling.py and run_study.py contain implementation; model/config files store fits.
results/holdout_2026_metrics.csv and holdout_2026_predictions.csv contain the
separate January-June 2026 fixed-model check. Both revised FULL models reduce RMSE
but worsen MAE versus the seasonal baseline. Six correlated months are too few to
establish broad generalization. No weights, scalers, alpha or model choices change;
only observed prior inputs and the causal seasonal baseline advance. This is not
a single-issue six-month free-running forecast. The main raw/fitting cohort stays
unchanged. Hashes and the no-update record are in holdout_2026_audit.json.

REPEAT
Run from the full package folder. Notebook RERUN_TRAINING=False reads the actual
completed results. To retrain, restart the kernel and set that flag True, or run
python run_study.py. Retraining replaces model/result files. Reading saved tables
and figures never requires retraining. Source vintages and release delays were
not reconstructed, so this is not an operational real-time backtest.

INCHEON: PLANNED EXTENSION ONLY
The present target is GLOBAL monthly sea-level change, not Incheon water level.
No local models, flood probabilities, exposure areas, asset losses or warning
thresholds have been calculated. The candidate PSMSL Incheon 956 table contains
1960-2024 monthly relative sea level: 780 rows, 753 observed and 27 missing.
Local quality/datum flags and exact predictor overlap need checking. A next study
can compare local-history and seasonal baselines with global-climate additions
on the same local cohort. Official REGIONAL SSP projections, verified terrain and
defense data, aligned vertical datums and ocean connectivity belong in a separate
potential-exposure stage. Monthly means are not storm-surge peaks; do not
extrapolate the global one-month AI forecast to 2100 or apply it directly to an
Incheon flood map. The notebook's final section contains verified source links.
