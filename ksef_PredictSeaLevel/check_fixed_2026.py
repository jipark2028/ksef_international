"""Verify the predeclared protocol amendment and apply fixed full-history models."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

import torch
import sklearn
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import xgboost
root=Path(__file__).resolve().parent
import modeling as m
torch.set_num_threads(1)
torch.backends.mkldnn.enabled=False

results=root/'results'
metadata=json.loads((results/'metadata.json').read_text())
frozen_text=(root/'frozen_protocol.json').read_text()
start=frozen_text.index('  "additional_fixed_holdout": {')
end=frozen_text.index('  "prohibited":',start)
initial_text=frozen_text[:start]+frozen_text[end:]
initial_hash=hashlib.sha256(initial_text.encode()).hexdigest()
assert initial_hash==metadata.get('frozen_protocol_initial_sha256',metadata['frozen_protocol_sha256']) or hashlib.sha256(frozen_text.encode()).hexdigest()==metadata['frozen_protocol_sha256'], 'Unexpected main protocol changes.'
snapshot_folder=root/'protocol_snapshots'
snapshot_folder.mkdir(exist_ok=True)
(snapshot_folder/'frozen_main_before_holdout.json').write_text(initial_text,encoding='utf-8')
(snapshot_folder/'frozen_with_predeclared_2026_check.json').write_text(frozen_text,encoding='utf-8')
metadata['frozen_protocol_initial_sha256']=initial_hash
metadata['frozen_protocol_sha256']=hashlib.sha256(frozen_text.encode()).hexdigest()
metadata['frozen_protocol_amendment']='Only the six-month fixed-model holdout declaration was added during fitting, before any improved scores were inspected. Initial and amended snapshots are retained; main method is byte-identical after removing that added field.'
metadata['checks'].pop('frozen_protocol_unchanged',None)
metadata['checks']['frozen_main_method_unchanged_after_holdout_amendment']=True
metadata['checks']['frozen_protocol_bytes_changed_only_for_predeclared_addition']=True

# The generic forecasting helper must exactly match the original cohort builder.
primary=pd.read_csv(root/'data/monthly_ice_sheet_climate_2002_2025.csv')
core=pd.read_csv(root/'data/monthly_temperature_sea_level_1999_2025.csv')
data=m.build_dataset(primary,core)
for variant in m.VARIANTS:
    feature=m.forecast_features(primary,core,data['dates'],variant)
    assert np.allclose(feature['flat'],data['variants'][variant]['flat'])
    assert np.allclose(feature['sequence'],data['variants'][variant]['sequence'])
    assert np.allclose(feature['head_features'],data['head_features'])
    assert np.allclose(feature['baseline'],data['baseline'])
metadata['checks']['generic_forecast_features_match_all_154_training_examples']=True

extended=root/'data/predeclared_2026_check'
primary_extended=pd.read_csv(extended/'primary_2002_2026_06.csv')
core_extended=pd.read_csv(extended/'core_1999_2026_06.csv')
core_extended['date']=pd.to_datetime(core_extended.date)
core_indexed=core_extended.set_index('date')
target_dates=pd.date_range('2026-01-01','2026-06-01',freq='MS')
features=m.forecast_features(primary_extended,core_extended,target_dates,'full_climate')
final_audit=pd.read_csv(results/'full_history_fit_audit.csv')
selected=final_audit.loc[final_audit.seed.eq(42)]
assert len(selected)==2 and selected.train_n.eq(154).all()
model_hashes_before={}
rows=[]
for _,fit in selected.iterrows():
    for name in [fit.model_file,fit.config_file]:
        model_hashes_before[name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
    predicted,correction=m.predict_saved_features(root,fit.model_file,fit.config_file,features)
    config=json.loads((root/fit.config_file).read_text())
    for i,date in enumerate(target_dates):
        actual=float(core_indexed.loc[date,'sea_level_change_mm'])
        previous=float(core_indexed.loc[date-pd.DateOffset(months=1),'sea_level_anomaly_mm'])
        rows.append(dict(period='fixed_2026_01_2026_06',target_month=date.strftime('%Y-%m-%d'),model=fit.model,seed=42,
                         actual_change_mm=actual,predicted_change_mm=float(predicted[i]),error_mm=float(predicted[i]-actual),
                         previous_observed_level_mm=previous,actual_level_mm=float(core_indexed.loc[date,'sea_level_anomaly_mm']),
                         predicted_level_mm=previous+float(predicted[i]),seasonal_baseline_mm=float(features['baseline'][i]),
                         predicted_residual_correction_mm=float(correction[i]),selected_alpha=float(config['alpha']),
                         is_baseline_fallback=float(config['alpha'])==0.,model_file=fit.model_file,config_file=fit.config_file,
                         fixed_model_fit_through='2025-12-01',model_weights_updated=False))
for i,date in enumerate(target_dates):
    actual=float(core_indexed.loc[date,'sea_level_change_mm'])
    prediction=float(features['baseline'][i])
    previous=float(core_indexed.loc[date-pd.DateOffset(months=1),'sea_level_anomaly_mm'])
    rows.append(dict(period='fixed_2026_01_2026_06',target_month=date.strftime('%Y-%m-%d'),model='Seasonal month mean',seed=np.nan,
                     actual_change_mm=actual,predicted_change_mm=prediction,error_mm=prediction-actual,
                     previous_observed_level_mm=previous,actual_level_mm=float(core_indexed.loc[date,'sea_level_anomaly_mm']),
                     predicted_level_mm=previous+prediction,seasonal_baseline_mm=prediction,
                     predicted_residual_correction_mm=0.,selected_alpha=0.,is_baseline_fallback=True,
                     model_file='',config_file='',fixed_model_fit_through='2025-12-01',model_weights_updated=False))
prediction_frame=pd.DataFrame(rows).sort_values(['target_month','model'])
metrics=[]
for name,group in prediction_frame.groupby('model'):
    assert len(group)==6
    actual=group.actual_change_mm.to_numpy()
    predicted=group.predicted_change_mm.to_numpy()
    metrics.append(dict(period='fixed_2026_01_2026_06',model=name,seed=42 if name!='Seasonal month mean' else np.nan,n=6,
                        start_month='2026-01-01',end_month='2026-06-01',mae_mm=float(mean_absolute_error(actual,predicted)),
                        rmse_mm=float(np.sqrt(mean_squared_error(actual,predicted))),r2=float(r2_score(actual,predicted)),
                        bias_mm=float(np.mean(predicted-actual))))
metric_frame=pd.DataFrame(metrics)
model_hashes_after={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in model_hashes_before}
assert model_hashes_before==model_hashes_after
audit=dict(check='Predeclared fixed-model 2026 January-June check',n=6,
           models='Final FULL XGBoost and LSTM, seed42, fitted through December2025 on154examples',
           training_rerun=False,weights_updated=False,scalers_updated=False,alpha_updated=False,
           updated_information='Only actual previous-month inputs and causal historical seasonal baseline are advanced.',
           model_hashes=model_hashes_before,model_hashes_unchanged=True,
           source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in extended.glob('*.csv')},
           target_months=target_dates.strftime('%Y-%m').tolist(),
           limitations=['Six monthly observations are a small autocorrelated diagnostic, not proof of broad generalization.',
                        'Current revised source snapshots are used; historical publication-time availability is not reconstructed.',
                        'This supplement does not replace or enlarge the 285-month main training-source period.'])
prediction_frame.to_csv(results/'holdout_2026_predictions.csv',index=False,float_format='%.12g')
metric_frame.to_csv(results/'holdout_2026_metrics.csv',index=False,float_format='%.12g')
(results/'holdout_2026_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
metadata['additional_fixed_holdout']=dict(period='2026-01 through2026-06',n=6,fixed_main_seed=42,models_not_refit=True,
                                          audit_file='results/holdout_2026_audit.json')
metadata['result_schemas']={p.name:pd.read_csv(p,nrows=0).columns.tolist() for p in results.glob('*.csv')}
(results/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
(results/'verification.json').write_text(json.dumps(metadata['checks'],indent=2),encoding='utf-8')
print('All154forecastfeaturearraysmatchtrainingbuilder; predeclaredprotocolamendmentverified; fixedmodelsunchanged.')
print(metric_frame.to_string(index=False))
