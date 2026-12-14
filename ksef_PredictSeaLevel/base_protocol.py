"""Shared unchanged cohort and scoring definitions from the full-period study."""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES = ('temperature_anomaly_c', 'greenland_mass_anomaly_gt', 'antarctica_mass_anomaly_gt')

LOOKBACK = 12

MIN_TRAIN_SAMPLES = 120

MIN_TRAIN_CALENDAR_YEARS = 10

PRIMARY_BASELINE = 'Seasonal month mean'

PERIODS = {
    'primary_2023_03_2025_12': ('2023-03-01', '2025-12-01'),
    'subgroup_2023_03_2023_12': ('2023-03-01', '2023-12-01'),
    'extension_2024_2025': ('2024-01-01', '2025-12-01'),
}

def validate_and_build(primary, core):
    primary = primary.copy()
    core = core.copy()
    for frame in (primary, core):
        frame['date'] = pd.to_datetime(frame['date'])
        if frame.date.duplicated().any():
            raise ValueError('Duplicate month keys.')
        frame.sort_values('date', inplace=True)
        expected = pd.date_range(frame.date.min(), frame.date.max(), freq='MS')
        if frame.date.tolist() != expected.tolist():
            raise ValueError('Calendar rows must be retained, including missing observations.')
    assert primary.date.tolist() == pd.date_range('2002-04-01', '2025-12-01', freq='MS').tolist()
    assert len(primary) == 285
    core = core.set_index('date', drop=False)
    primary = primary.set_index('date', drop=False)
    assert np.allclose(primary.sea_level_anomaly_mm, core.loc[primary.index, 'sea_level_anomaly_mm'])
    assert np.allclose(core.sea_level_anomaly_mm.diff().iloc[1:], core.sea_level_change_mm.iloc[1:], atol=1e-7)
    for region in ('greenland', 'antarctica'):
        assert primary[f'{region}_has_observation'].eq(primary[f'{region}_mass_anomaly_gt'].notna()).all()
    assert primary[FEATURES[0]].notna().all()
    assert primary.sea_level_change_mm.notna().all()
    dates, inputs, targets = [], [], []
    for pos in range(LOOKBACK, len(primary)):
        previous = primary.iloc[pos-LOOKBACK:pos]
        values = previous[list(FEATURES)].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            continue
        target_date = primary.index[pos]
        assert previous.index.tolist() == pd.date_range(target_date-pd.DateOffset(months=LOOKBACK), periods=LOOKBACK, freq='MS').tolist()
        assert previous.index.max() < target_date
        dates.append(target_date)
        inputs.append(values)
        targets.append(float(primary.iloc[pos].sea_level_change_mm))
    inputs = np.stack(inputs)
    targets = np.asarray(targets)
    dates = pd.DatetimeIndex(dates)
    assert len(dates) == 154
    assert inputs.shape == (154, 12, 3)
    predictions = []
    for date in dates:
        historical_dates = dates[dates < date]
        if len(historical_dates) < MIN_TRAIN_SAMPLES:
            continue
        if historical_dates.max() <= historical_dates.min()+pd.DateOffset(years=MIN_TRAIN_CALENDAR_YEARS):
            continue
        predictions.append(date)
    predictions = pd.DatetimeIndex(predictions)
    assert len(predictions) == 34
    assert predictions.tolist() == pd.date_range('2023-03-01', '2025-12-01', freq='MS').tolist()
    return primary, core, dates, inputs, targets, predictions

def period_for(date):
    return 'subgroup_2023_03_2023_12' if date < pd.Timestamp('2024-01-01') else 'extension_2024_2025'

def prediction_record(primary, core, date, model, prediction, seed):
    actual = float(primary.loc[date, 'sea_level_change_mm'])
    previous = float(core.loc[date-pd.DateOffset(months=1), 'sea_level_anomaly_mm'])
    return dict(period=period_for(date), target_month=date.strftime('%Y-%m-%d'), model=model,
                actual_change_mm=actual, predicted_change_mm=float(prediction), error_mm=float(prediction-actual),
                previous_observed_level_mm=previous, actual_level_mm=float(primary.loc[date, 'sea_level_anomaly_mm']),
                predicted_level_mm=previous+float(prediction), seed=seed,
                input_start_month=(date-pd.DateOffset(months=LOOKBACK)).strftime('%Y-%m-%d'),
                input_end_month=(date-pd.DateOffset(months=1)).strftime('%Y-%m-%d'))

def score_predictions(predictions):
    rows = []
    frame = predictions.copy()
    frame['target_month'] = pd.to_datetime(frame.target_month)
    for period, (start, end) in PERIODS.items():
        selected = frame.loc[frame.target_month.between(start, end)]
        groups = selected.groupby(['model', 'seed'], dropna=False)
        expected_count = 34 if period.startswith('primary') else 24 if period.startswith('extension') else 10
        for (model, seed), group in groups:
            assert len(group) == expected_count
            actual = group.actual_change_mm.to_numpy()
            predicted = group.predicted_change_mm.to_numpy()
            rows.append(dict(period=period, model=model, seed=seed, n=len(group),
                             start_month=group.target_month.min().strftime('%Y-%m-%d'),
                             end_month=group.target_month.max().strftime('%Y-%m-%d'),
                             mae_mm=float(mean_absolute_error(actual, predicted)),
                             rmse_mm=float(np.sqrt(mean_squared_error(actual, predicted))),
                             r2=float(r2_score(actual, predicted)), bias_mm=float(np.mean(predicted-actual)),
                             is_preselected_primary_baseline=model == PRIMARY_BASELINE))
    return pd.DataFrame(rows)
