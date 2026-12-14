"""Frozen causal seasonal-residual hybrids; development retrospective comparison.

FULL climate variants are the predeclared main models. Sea/calendar variants
are diagnostic ablations on exactly the same eligible cases, never a route to
choose the headline model from the already-seen 34 development months.
"""
from __future__ import annotations
import hashlib
import json
import platform
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
import xgboost as xgb
from base_protocol import validate_and_build, score_predictions, prediction_record, PERIODS, FEATURES

SEEDS = (42, 7, 123)
MAIN_SEED = 42
INNER_VALIDATION_COUNT = 24
ALPHAS = (0., .25, .5, 1.)
VARIANTS = ('full_climate', 'sea_calendar_ablation')
XGB_PARAMETERS = dict(objective='reg:squarederror', tree_method='hist', n_estimators=200,
                      max_depth=2, learning_rate=.03, min_child_weight=1, reg_lambda=20,
                      subsample=.8, colsample_bytree=1., n_jobs=1)
LSTM_PARAMETERS = dict(hidden_size=4, layers=1, learning_rate=.005, weight_decay=.01,
                       max_epochs=250, patience=30, min_delta=1e-6, gradient_clip_norm=1.)


def model_name(family, variant):
    suffix = 'full climate' if variant == 'full_climate' else 'sea/calendar ablation'
    return f'Hybrid {family} ({suffix})'


def month_harmonics(dates):
    month = np.asarray(pd.DatetimeIndex(dates).month, dtype=float)
    return np.column_stack([np.sin(2*np.pi*month/12), np.cos(2*np.pi*month/12),
                            np.sin(4*np.pi*month/12), np.cos(4*np.pi*month/12)])


def causal_seasonal_frame(core):
    """Each B_j uses only same-calendar-month observed changes strictly before j."""
    frame = core.copy()
    if 'date' in frame:
        frame['date'] = pd.to_datetime(frame.date)
        frame = frame.set_index('date', drop=False)
    frame = frame.sort_index()
    changes = frame.sea_level_change_mm
    sums = np.zeros(13)
    counts = np.zeros(13, dtype=int)
    baseline, history_count = [], []
    for date, value in changes.items():
        month = date.month
        baseline.append(float(sums[month]/counts[month]) if counts[month] else np.nan)
        history_count.append(int(counts[month]))
        if np.isfinite(value):
            sums[month] += value
            counts[month] += 1
    frame['causal_seasonal_baseline_mm'] = baseline
    frame['causal_seasonal_history_count'] = history_count
    frame['causal_seasonal_residual_mm'] = changes-frame.causal_seasonal_baseline_mm
    return frame


def build_dataset(primary, core):
    primary, core, dates, climate_windows, targets, origins = validate_and_build(primary, core)
    causal = causal_seasonal_frame(core)
    flat_names = []
    for prefix in ('sea_change', 'causal_residual'):
        flat_names.extend(f'{prefix}_lag_{lag}' for lag in (1,2,3,6,12))
        flat_names.extend(f'{prefix}_{stat}_{length}' for length in (3,12) for stat in ('mean','std_population'))
    flat_names += ['target_month_sin1','target_month_cos1','target_month_sin2','target_month_cos2']
    climate_names = ['temperature_last','temperature_mean3','temperature_last_minus_window_first',
                     'greenland_last_minus_window_first','greenland_last_minus_previous',
                     'antarctica_last_minus_window_first','antarctica_last_minus_previous']
    base_flat, full_flat, sea_sequences, full_sequences = [], [], [], []
    heads = month_harmonics(dates)
    for i, date in enumerate(dates):
        calendar = pd.date_range(date-pd.DateOffset(months=12), periods=12, freq='MS')
        historical = causal.loc[calendar]
        delta = historical.sea_level_change_mm.to_numpy(float)
        residual = historical.causal_seasonal_residual_mm.to_numpy(float)
        row = []
        for values in (delta, residual):
            row.extend(float(values[-lag]) for lag in (1,2,3,6,12))
            for length in (3,12):
                row.extend([float(values[-length:].mean()), float(values[-length:].std(ddof=0))])
        row.extend(heads[i])
        climate = climate_windows[i]
        temperature, greenland, antarctica = climate.T
        additions = [temperature[-1],temperature[-3:].mean(),temperature[-1]-temperature[0],
                     greenland[-1]-greenland[0],greenland[-1]-greenland[-2],
                     antarctica[-1]-antarctica[0],antarctica[-1]-antarctica[-2]]
        base_flat.append(row)
        full_flat.append(row+additions)
        month = calendar.month.to_numpy(float)
        sea_sequence = np.column_stack([residual,delta,np.sin(2*np.pi*month/12),np.cos(2*np.pi*month/12)])
        sea_sequences.append(sea_sequence)
        full_sequences.append(np.column_stack([sea_sequence,temperature,greenland-greenland[0],antarctica-antarctica[0]]))
    datasets = {
        'full_climate': {'flat':np.asarray(full_flat), 'sequence':np.asarray(full_sequences),
                         'flat_names':flat_names+climate_names,
                         'sequence_names':['causal_seasonal_residual','sea_level_change','sin_input_month','cos_input_month',
                                           'temperature_anomaly','greenland_minus_window_first','antarctica_minus_window_first']},
        'sea_calendar_ablation': {'flat':np.asarray(base_flat), 'sequence':np.asarray(sea_sequences),
                                  'flat_names':flat_names,
                                  'sequence_names':['causal_seasonal_residual','sea_level_change','sin_input_month','cos_input_month']},
    }
    baseline = causal.loc[dates,'causal_seasonal_baseline_mm'].to_numpy(float)
    residual_targets = targets-baseline
    assert np.isfinite(baseline).all() and np.isfinite(residual_targets).all()
    for variant, dataset in datasets.items():
        assert np.isfinite(dataset['flat']).all() and np.isfinite(dataset['sequence']).all()
        assert dataset['flat'].shape == (154,29 if variant=='full_climate' else 22)
        assert dataset['sequence'].shape == (154,12,7 if variant=='full_climate' else 4)
    return dict(primary=primary,core=core,dates=dates,targets=targets,origins=origins,baseline=baseline,
                residual_targets=residual_targets,head_features=heads,variants=datasets,causal_frame=causal)


def forecast_features(primary,core,target_dates,variant='full_climate'):
    """Build frozen features for specified future/holdout dates, without refitting.

    All predictor values are from the 12 calendar months strictly before each
    target. The target's actual change is not read as a predictor. B_t is causal.
    This helper permits an extended data snapshot without changing the original
    154-case training cohort or fitting any additional model.
    """
    primary=primary.copy()
    primary['date']=pd.to_datetime(primary.date)
    primary=primary.set_index('date',drop=False).sort_index()
    causal=causal_seasonal_frame(core)
    target_dates=pd.DatetimeIndex(target_dates)
    head=month_harmonics(target_dates)
    flat,sequences=[],[]
    for i,date in enumerate(target_dates):
        calendar=pd.date_range(date-pd.DateOffset(months=12),periods=12,freq='MS')
        climate=primary.loc[calendar,list(FEATURES)].to_numpy(float)
        history=causal.loc[calendar]
        delta=history.sea_level_change_mm.to_numpy(float)
        residual=history.causal_seasonal_residual_mm.to_numpy(float)
        assert np.isfinite(climate).all() and np.isfinite(delta).all() and np.isfinite(residual).all()
        row=[]
        for values in (delta,residual):
            row.extend(float(values[-lag]) for lag in (1,2,3,6,12))
            for length in (3,12):
                row.extend([float(values[-length:].mean()),float(values[-length:].std(ddof=0))])
        row.extend(head[i])
        temperature,greenland,antarctica=climate.T
        month=calendar.month.to_numpy(float)
        sequence=np.column_stack([residual,delta,np.sin(2*np.pi*month/12),np.cos(2*np.pi*month/12)])
        if variant=='full_climate':
            row.extend([temperature[-1],temperature[-3:].mean(),temperature[-1]-temperature[0],
                        greenland[-1]-greenland[0],greenland[-1]-greenland[-2],
                        antarctica[-1]-antarctica[0],antarctica[-1]-antarctica[-2]])
            sequence=np.column_stack([sequence,temperature,greenland-greenland[0],antarctica-antarctica[0]])
        elif variant!='sea_calendar_ablation':
            raise ValueError('Unknown frozen variant.')
        flat.append(row)
        sequences.append(sequence)
    baseline=causal.loc[target_dates,'causal_seasonal_baseline_mm'].to_numpy(float)
    return dict(flat=np.asarray(flat),sequence=np.asarray(sequences),head_features=head,baseline=baseline)


def predict_saved_features(root,model_file,config_file,features):
    """Apply fixed checkpoint/scalers/alpha; no training or selection occurs."""
    root=Path(root)
    config=json.loads((root/config_file).read_text())
    if config['model_family']=='XGBoost':
        model=xgb.XGBRegressor()
        model.load_model(root/model_file)
        correction=model.predict(features['flat']).astype(float)
    else:
        checkpoint=torch.load(root/model_file,map_location='cpu',weights_only=True)
        model=ResidualLSTM(checkpoint['input_size'],checkpoint['hidden_size'])
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        scaled=(features['sequence']-np.asarray(checkpoint['feature_mean']))/np.asarray(checkpoint['feature_scale'])
        with torch.no_grad():
            value=model(torch.tensor(scaled,dtype=torch.float32),torch.tensor(features['head_features'],dtype=torch.float32)).numpy()
        correction=value*np.asarray(checkpoint['target_scale'])[0]+np.asarray(checkpoint['target_mean'])[0]
    prediction=features['baseline']+float(config['alpha'])*correction
    return prediction,correction


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def alpha_candidates(actual_residual, predicted_residual, step):
    values = [(float(np.mean((actual_residual-alpha*predicted_residual)**2)),float(alpha),int(step)) for alpha in ALPHAS]
    return min(values), {f'validation_rmse_alpha_{alpha:g}':float(np.sqrt(loss)) for loss,alpha,_ in values}


def fit_xgboost(flat, residual_targets, seed):
    split = len(residual_targets)-INNER_VALIDATION_COUNT
    probe = xgb.XGBRegressor(**XGB_PARAMETERS, random_state=seed)
    probe.fit(flat[:split], residual_targets[:split], verbose=False)
    best, history = (float('inf'),0.,1), []
    for trees in range(1, XGB_PARAMETERS['n_estimators']+1):
        predicted = probe.predict(flat[split:], iteration_range=(0,trees))
        candidate, losses = alpha_candidates(residual_targets[split:], predicted, trees)
        best = min(best,candidate)
        history.append(dict(step=trees, **losses))
    loss, alpha, selected = best
    final = xgb.XGBRegressor(**{**XGB_PARAMETERS,'n_estimators':selected}, random_state=seed)
    final.fit(flat,residual_targets,verbose=False)
    return final, selected, alpha, float(np.sqrt(loss)), history


class ResidualLSTM(nn.Module):
    def __init__(self,input_size,hidden_size=4):
        super().__init__()
        self.lstm = nn.LSTM(input_size,hidden_size,num_layers=1,batch_first=True)
        self.output = nn.Linear(hidden_size+4+1,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,sequence,calendar_head):
        recurrent,_ = self.lstm(sequence)
        combined = torch.cat([recurrent[:,-1,:],calendar_head,sequence[:,-1,0:1]],dim=1)
        return self.output(combined).squeeze(-1)


def scale_sequence(sequence,residual_targets,fit_count):
    channels = sequence.shape[-1]
    sx = StandardScaler().fit(sequence[:fit_count].reshape(-1,channels))
    sy = StandardScaler().fit(residual_targets[:fit_count,None])
    scaled_x = sx.transform(sequence.reshape(-1,channels)).reshape(sequence.shape)
    scaled_y = sy.transform(residual_targets[:,None]).ravel()
    return torch.tensor(scaled_x,dtype=torch.float32),torch.tensor(scaled_y,dtype=torch.float32),sx,sy


def make_optimizer(model):
    return torch.optim.Adam(model.parameters(),lr=LSTM_PARAMETERS['learning_rate'],weight_decay=LSTM_PARAMETERS['weight_decay'])


def train_epoch(model,optimizer,x,head,y):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = nn.functional.mse_loss(model(x,head),y)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(),LSTM_PARAMETERS['gradient_clip_norm'])
    optimizer.step()


def fit_lstm(sequence,head,residual_targets,seed):
    split = len(residual_targets)-INNER_VALIDATION_COUNT
    x,y,sx,sy = scale_sequence(sequence,residual_targets,split)
    head_tensor = torch.tensor(head,dtype=torch.float32)
    seed_all(seed)
    probe = ResidualLSTM(sequence.shape[-1])
    optimizer = make_optimizer(probe)
    best = (float('inf'),0.,1)
    patience_loss,stale = float('inf'),0
    history = []
    for epoch in range(1,LSTM_PARAMETERS['max_epochs']+1):
        train_epoch(probe,optimizer,x[:split],head_tensor[:split],y[:split])
        probe.eval()
        with torch.no_grad():
            scaled_prediction = probe(x[split:],head_tensor[split:]).numpy()
        prediction = sy.inverse_transform(scaled_prediction[:,None]).ravel()
        candidate,losses = alpha_candidates(residual_targets[split:],prediction,epoch)
        best = min(best,candidate)
        history.append(dict(step=epoch,**losses))
        if candidate[0] < patience_loss-LSTM_PARAMETERS['min_delta']:
            patience_loss,stale = candidate[0],0
        else:
            stale += 1
        if stale >= LSTM_PARAMETERS['patience']:
            break
    loss,alpha,selected = best
    x,y,sx,sy = scale_sequence(sequence,residual_targets,len(residual_targets))
    seed_all(seed)
    final = ResidualLSTM(sequence.shape[-1])
    optimizer = make_optimizer(final)
    for _ in range(selected):
        train_epoch(final,optimizer,x,head_tensor,y)
    final.eval()
    return final,sx,sy,selected,alpha,float(np.sqrt(loss)),history


def predict_lstm(model,sx,sy,sequence,head):
    channels = sequence.shape[-1]
    scaled = sx.transform(sequence.reshape(-1,channels)).reshape(sequence.shape)
    with torch.no_grad():
        values = model(torch.tensor(scaled,dtype=torch.float32),torch.tensor(head,dtype=torch.float32)).numpy()
    return float(sy.inverse_transform(values[:,None])[0,0])


def save_fit(root,prefix,family,variant,model,selected,alpha,seed,dataset,sx=None,sy=None,phase='evaluation'):
    model_folder = root/'models'
    config_folder = model_folder/'configs'
    config_folder.mkdir(exist_ok=True,parents=True)
    config = dict(model_family=family,variant=variant,seed=seed,selected_iterations=selected,alpha=alpha,
                  zero_alpha_is_baseline_fallback=alpha==0.,phase=phase,
                  flat_feature_names=dataset['flat_names'],sequence_feature_names=dataset['sequence_names'],
                  input_size=dataset['sequence'].shape[-1],hidden_size=4,
                  head='concat last hidden, four target-month harmonics, last scaled residual')
    extension = '.json' if family=='XGBoost' else '.pt'
    model_file = model_folder/(prefix+extension)
    if family=='XGBoost':
        model.save_model(model_file)
    else:
        checkpoint = dict(state_dict=model.state_dict(),**config,
                          feature_mean=sx.mean_.tolist(),feature_scale=sx.scale_.tolist(),
                          target_mean=sy.mean_.tolist(),target_scale=sy.scale_.tolist())
        torch.save(checkpoint,model_file)
    config_file = config_folder/(prefix+'.json')
    config_file.write_text(json.dumps(config,indent=2),encoding='utf-8')
    return model_file.relative_to(root).as_posix(),config_file.relative_to(root).as_posix()


def audit_record(date,family,variant,seed,historical_dates,selected,alpha,validation_rmse,model_file,config_file,phase='evaluation'):
    split = len(historical_dates)-INNER_VALIDATION_COUNT
    return dict(target_month=date.strftime('%Y-%m-%d') if date is not None else '',
                model=model_name(family,variant),model_family=family,variant=variant,seed=seed,phase=phase,
                train_n=len(historical_dates),inner_train_n=split,validation_n=INNER_VALIDATION_COUNT,
                training_first_month=historical_dates.min().strftime('%Y-%m-%d'),
                training_last_month=historical_dates.max().strftime('%Y-%m-%d'),
                inner_training_last_month=historical_dates[split-1].strftime('%Y-%m-%d'),
                validation_first_month=historical_dates[split].strftime('%Y-%m-%d'),
                validation_last_month=historical_dates.max().strftime('%Y-%m-%d'),
                selected_iterations=selected,selected_alpha=alpha,is_baseline_fallback=alpha==0.,
                selected_validation_rmse_mm=validation_rmse,model_file=model_file,config_file=config_file)


def run_experiment(root):
    root = Path(root)
    started = time.perf_counter()
    frozen_path = root/'frozen_protocol.json'
    frozen = json.loads(frozen_path.read_text())
    frozen_hash = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    assert frozen['main_variant']=='full_climate' and frozen['alpha_grid']==list(ALPHAS)
    results = root/'results'
    results.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.enabled = False
    primary = pd.read_csv(root/'data/monthly_ice_sheet_climate_2002_2025.csv')
    core = pd.read_csv(root/'data/monthly_temperature_sea_level_1999_2025.csv')
    data = build_dataset(primary,core)
    dates,origins = data['dates'],data['origins']
    records,audits,histories = [],[],[]
    for seed in SEEDS:
        for ordinal,date in enumerate(origins,1):
            mask = dates<date
            historical = dates[mask]
            future_mask = dates==date
            assert len(historical)>=120 and historical.max()>historical.min()+pd.DateOffset(years=10)
            for variant in VARIANTS:
                dataset = data['variants'][variant]
                for family in ('XGBoost','LSTM'):
                    sx=sy=None
                    if family=='XGBoost':
                        model,selected,alpha,val_rmse,history = fit_xgboost(dataset['flat'][mask],data['residual_targets'][mask],seed)
                        correction = float(model.predict(dataset['flat'][future_mask])[0])
                    else:
                        model,sx,sy,selected,alpha,val_rmse,history = fit_lstm(dataset['sequence'][mask],data['head_features'][mask],data['residual_targets'][mask],seed)
                        correction = predict_lstm(model,sx,sy,dataset['sequence'][future_mask],data['head_features'][future_mask])
                    baseline = float(data['baseline'][future_mask][0])
                    prediction = baseline+alpha*correction
                    assert np.isfinite(prediction)
                    prefix=f'{family.lower()}_{variant}_{date:%Y_%m}_seed_{seed}'
                    model_file,config_file=save_fit(root,prefix,family,variant,model,selected,alpha,seed,dataset,sx,sy)
                    record=prediction_record(data['primary'],data['core'],date,model_name(family,variant),prediction,seed)
                    record.update(variant=variant,model_family=family,seasonal_baseline_mm=baseline,
                                  predicted_residual_correction_mm=correction,selected_alpha=alpha,
                                  is_baseline_fallback=alpha==0.)
                    records.append(record)
                    audits.append(audit_record(date,family,variant,seed,historical,selected,alpha,val_rmse,model_file,config_file))
                    histories.extend(dict(target_month=date.strftime('%Y-%m-%d'),model=model_name(family,variant),variant=variant,
                                          seed=seed,**entry) for entry in history)
            if ordinal%5==0 or ordinal in (1,len(origins)):
                print(f'Seed {seed}: {ordinal}/{len(origins)} origins (FULL + ablation, two families); elapsed={time.perf_counter()-started:.1f}s',flush=True)
    seed_predictions=pd.DataFrame(records).sort_values(['seed','target_month','model'])
    original=pd.read_csv(root/'data/original_predictions.csv')
    assert len(original)==238 and set(pd.to_datetime(original.target_month))==set(origins)
    original_baseline=original.loc[original.model.eq('Seasonal month mean')].sort_values('target_month')
    assert np.allclose(original_baseline.predicted_change_mm,data['baseline'][dates.isin(origins)],atol=1e-10)
    predictions=pd.concat([original,seed_predictions.loc[seed_predictions.seed.eq(MAIN_SEED)]],ignore_index=True).sort_values(['target_month','model'])
    assert len(predictions)==374 and len(seed_predictions)==408
    metrics=score_predictions(predictions)
    seed_metrics=score_predictions(seed_predictions)
    audit=pd.DataFrame(audits)
    final_audits=[]
    for seed in SEEDS:
        dataset=data['variants']['full_climate']
        for family in ('XGBoost','LSTM'):
            sx=sy=None
            if family=='XGBoost':
                model,selected,alpha,val_rmse,_=fit_xgboost(dataset['flat'],data['residual_targets'],seed)
            else:
                model,sx,sy,selected,alpha,val_rmse,_=fit_lstm(dataset['sequence'],data['head_features'],data['residual_targets'],seed)
            prefix=f'{family.lower()}_full_climate_final_all_154_seed_{seed}'
            model_file,config_file=save_fit(root,prefix,family,'full_climate',model,selected,alpha,seed,dataset,sx,sy,phase='final_full_history')
            final_audits.append(audit_record(None,family,'full_climate',seed,dates,selected,alpha,val_rmse,model_file,config_file,phase='final_full_history'))
    final_audit=pd.DataFrame(final_audits)
    frequency=audit.groupby(['model','model_family','variant','seed','selected_alpha'],as_index=False).size().rename(columns={'size':'origin_count'})
    frequency['fraction_of_34_origins']=frequency.origin_count/34
    diagnostic=[]
    primary_metrics=metrics.loc[metrics.period.eq('primary_2023_03_2025_12')]
    baseline_rmse=float(primary_metrics.loc[primary_metrics.model.eq('Seasonal month mean'),'rmse_mm'].iloc[0])
    for family in ('XGBoost','LSTM'):
        for variant in VARIANTS:
            name=model_name(family,variant)
            selection=audit.loc[audit.model.eq(name)&audit.seed.eq(MAIN_SEED)]
            metric=primary_metrics.loc[primary_metrics.model.eq(name)].iloc[0]
            diagnostic.append(dict(model=name,variant=variant,model_family=family,main_model=variant=='full_climate',
                                   n=34,rmse_mm=metric.rmse_mm,mae_mm=metric.mae_mm,r2=metric.r2,
                                   baseline_rmse_mm=baseline_rmse,rmse_difference_vs_baseline_mm=metric.rmse_mm-baseline_rmse,
                                   rmse_skill_vs_baseline=1-metric.rmse_mm/baseline_rmse,
                                   mean_selected_alpha=selection.selected_alpha.mean(),baseline_fallback_origins=int(selection.is_baseline_fallback.sum()),
                                   interpretation='Development comparison; alpha=0 origins reproduce baseline, not learned AI skill.'))
    for frame,name in [(predictions,'predictions.csv'),(seed_predictions,'seed_predictions.csv'),(metrics,'metrics.csv'),
                       (seed_metrics,'seed_metrics.csv'),(audit,'selection_audit.csv'),(audit,'origin_audit.csv'),
                       (pd.DataFrame(histories),'probe_histories.csv'),(frequency,'selected_alpha_frequency.csv'),
                       (pd.DataFrame(diagnostic),'variant_diagnostics.csv'),(final_audit,'full_history_fit_audit.csv')]:
        frame.to_csv(results/name,index=False,float_format='%.12g')
    causal_export=data['causal_frame'][['date','sea_level_change_mm','causal_seasonal_baseline_mm','causal_seasonal_residual_mm','causal_seasonal_history_count']]
    causal_export.to_csv(results/'causal_seasonal_history.csv',index=False,date_format='%Y-%m-%d',float_format='%.12g')
    checks=dict(raw_calendar_months=285,observed_ice_months=250,missing_ice_months=35,eligible_examples=154,
                test_origins=34,minimum_outer_training_examples=int(audit.train_n.min()),maximum_outer_training_examples=int(audit.train_n.max()),
                validation_examples=24,minimum_inner_training_examples=int(audit.inner_train_n.min()),
                evaluation_models=408,final_full_history_models=6,primary_prediction_rows=374,seed_prediction_rows=408,
                baseline_identity_checked=True,same_full_and_ablation_cohort=True,no_outer_test_tuning=True,
                frozen_protocol_unchanged=hashlib.sha256(frozen_path.read_bytes()).hexdigest()==frozen_hash)
    metadata=dict(prepared_date_kst='2026-11-21',comparison_status=frozen['comparison_status'],main_variant='full_climate',
                  evaluation_actual_primary='2023-03 through 2025-12; 34 monthly development origins',
                  raw_period='2002-04 through 2025-12; all 285 rows retained',eligible_examples=154,
                  minimum_training_cases=120,minimum_training_calendar_years=10,lookback_months=12,
                  inner_validation_examples=24,final_full_history_refit=dict(n=154,inner_train_n=130,validation_n=24,scored_as_test=False),
                  main_seed=42,seeds=list(SEEDS),alpha_grid=list(ALPHAS),frozen_protocol_sha256=frozen_hash,
                  feature_names={v:dict(flat=d['flat_names'],sequence=d['sequence_names']) for v,d in data['variants'].items()},
                  xgboost_parameters=XGB_PARAMETERS,lstm_parameters=LSTM_PARAMETERS,
                  seasonal_baseline='Mean historical monthly CU change from same calendar month strictly before each historical or forecast month.',
                  baseline_fallback='alpha=0 returns the causal seasonal baseline exactly; report separately from AI skill.',
                  final_model_purpose='All 154-case FULL refits are for future use and have no held-out score of their own.',
                  packages=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,xgboost=xgb.__version__,torch=torch.__version__),
                  data_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'data').glob('*.csv')},
                  modeling_source_sha256=hashlib.sha256((root/'modeling.py').read_bytes()).hexdigest(),
                  run_seconds=time.perf_counter()-started,checks=checks,
                  limitations=['These are revised retrospective source snapshots; publication-time vintages are not reconstructed.',
                               'The same 34 months were inspected in the previous study, so new scores are development evidence.',
                               'Lag windows and monthly targets are autocorrelated; 34 is not 34 independent trials.',
                               'FULL climate models remain the main models regardless of ablation scores.',
                               'Alpha fallback or improved predictive error does not establish physical causality or Incheon flood-warning validity.'])
    metadata['result_schemas']={p.name:pd.read_csv(p,nrows=0).columns.tolist() for p in results.glob('*.csv')}
    (results/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    (results/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print(primary_metrics.to_string(index=False),flush=True)
    print(pd.DataFrame(diagnostic).to_string(index=False),flush=True)
    return dict(predictions=predictions,metrics=metrics,seed_predictions=seed_predictions,seed_metrics=seed_metrics,
                origin_audit=audit,selection_audit=audit,variant_diagnostics=pd.DataFrame(diagnostic),full_history_fit_audit=final_audit,metadata=metadata)


if __name__=='__main__':
    run_experiment(Path(__file__).resolve().parent)
