"""Generate the frozen-protocol improvement report and regional research plan."""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.utils import ImageReader

HERE=Path(__file__).resolve().parent
ROOT=HERE if (HERE/'frozen_protocol.json').exists() else HERE.parent/'outputs/monthly_model_improved'
FIG=ROOT/'figures'; FIG.mkdir(exist_ok=True)
P=pd.read_csv(ROOT/'results/predictions.csv',parse_dates=['target_month'])
M=pd.read_csv(ROOT/'results/metrics.csv'); S=pd.read_csv(ROOT/'results/seed_metrics.csv')
AUD=pd.read_csv(ROOT/'results/selection_audit.csv')
HM=pd.read_csv(ROOT/'results/holdout_2026_metrics.csv')
HP=pd.read_csv(ROOT/'results/holdout_2026_predictions.csv',parse_dates=['target_month'])
BASE='Seasonal month mean'; X='Hybrid XGBoost (full climate)'; L='Hybrid LSTM (full climate)'
XA='Hybrid XGBoost (sea/calendar ablation)'; LA='Hybrid LSTM (sea/calendar ablation)'
PERIOD='primary_2023_03_2025_12'
PRETTY={BASE:'Seasonal mean','XGBoost':'Original XGBoost','LSTM':'Original LSTM',X:'Hybrid XGBoost',L:'Hybrid LSTM',XA:'XGBoost: sea/calendar',LA:'LSTM: sea/calendar'}
COL={BASE:'#7661AA','XGBoost':'#D5A579','LSTM':'#86BABC',X:'#D8752E',L:'#138D90','Observed':'#152B43'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#C8D2DC','text.color':'#152B43','axes.labelcolor':'#33465C','figure.facecolor':'white','savefig.facecolor':'white'})
def get(model,period=PERIOD): return M.loc[(M.period==period)&(M.model==model)].iloc[0]
def save(fig,name):
    fig.savefig(FIG/name,dpi=185,bbox_inches='tight'); plt.close(fig)
comparison=[BASE,'XGBoost',X,'LSTM',L]
fig,ax=plt.subplots(figsize=(8.8,2.75))
vals=[get(m).rmse_mm for m in comparison]
bars=ax.barh([PRETTY[m] for m in comparison],vals,color=[COL[m] for m in comparison],height=.6)
ax.invert_yaxis(); ax.set_xlim(0,max(vals)*1.18); ax.set_xlabel('RMSE of monthly sea-level change (mm)'); ax.grid(axis='x',color='#E8EDF1');ax.set_axisbelow(True)
for b,v in zip(bars,vals):ax.text(v+.03,b.get_y()+b.get_height()/2,f'{v:.3f}',va='center')
fig.tight_layout();save(fig,'01_before_after_rmse.png')
def lineplot(frame,name):
    fig,ax=plt.subplots(figsize=(8.8,3.0)); actual=frame.loc[frame.model==X].sort_values('target_month')
    ax.plot(actual.target_month,actual.actual_change_mm,'o-',color=COL['Observed'],label='Observed',lw=1.8,ms=3)
    for m in [BASE,X,L]:
        r=frame.loc[frame.model==m].sort_values('target_month')
        ax.plot(r.target_month,r.predicted_change_mm,color=COL[m],ls='--' if m==BASE else '-',lw=1.5,label=PRETTY[m])
    ax.axhline(0,color='#9EADBA',lw=.7);ax.grid(axis='y',color='#E8EDF1');ax.set_ylabel('Monthly change (mm)')
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4 if len(actual)>12 else 1));ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,1.18),frameon=False,fontsize=8.5);fig.autofmt_xdate(rotation=25);fig.tight_layout();save(fig,name)
lineplot(P,'02_improved_predictions.png');lineplot(HP,'04_2026_fixed_model_check.png')
fig,ax=plt.subplots(figsize=(8.8,2.3))
xx=np.arange(2); full=[get(X).rmse_mm,get(L).rmse_mm]; abl=[get(XA).rmse_mm,get(LA).rmse_mm]
ax.bar(xx-.17,full,.34,label='Full climate: predeclared main',color='#138D90')
ax.bar(xx+.17,abl,.34,label='Sea/calendar ablation',color='#A6B3C1')
ax.axhline(get(BASE).rmse_mm,color=COL[BASE],ls='--',label='Seasonal mean')
ax.set_xticks(xx,['XGBoost','LSTM']);ax.set_ylabel('RMSE (mm)');ax.grid(axis='y',color='#E8EDF1');ax.set_axisbelow(True)
ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,1.25),ncol=3,fontsize=8);fig.tight_layout();save(fig,'03_climate_ablation.png')
fig,ax=plt.subplots(figsize=(8.8,2.55));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
def box(x,y,w,h,text,color='#EAF3F3'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.012',facecolor=color,edgecolor='#8AABB2',lw=.8))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9,color='#152B43')
def arrow(x1,y1,x2,y2):ax.annotate('',(x2,y2),(x1,y1),arrowprops={'arrowstyle':'->','color':'#56677A','lw':1.2})
box(.02,.60,.27,.30,'Local tide-gauge history\n1960-2024 / PSMSL\nLocal ML skill + ablation')
box(.365,.60,.27,.30,'Known seasonality\nLocal sea history\nGlobal climate additions')
box(.71,.60,.27,.30,'Validated local monthly\nbackground sea level\nNot a surge warning')
arrow(.30,.75,.35,.75);arrow(.65,.75,.70,.75)
box(.02,.08,.27,.30,'Official local SSP\nscenario increments\n2050 / 2100 where supplied','#F2EEF8')
box(.365,.08,.27,.30,'Datum-aligned DEM\nCoastal connectivity\nDefense assumptions','#F2EEF8')
box(.71,.08,.27,.30,'Potential asset exposure\nSensitivity and freeboard\nAdaptation priorities','#F2EEF8')
arrow(.30,.23,.35,.23);arrow(.65,.23,.70,.23)
fig.tight_layout();save(fig,'05_incheon_research_design.png')
local=pd.read_csv(ROOT/'incheon/incheon_monthly_rlr_1960_2024.csv',parse_dates=['date'])
fig,ax=plt.subplots(figsize=(8.8,2.8))
ax.plot(local.date,local.relative_sea_level_rlr_mm,color='#138D90',lw=.65,alpha=.65,label='Monthly mean')
annual=local.groupby(local.date.dt.year).relative_sea_level_rlr_mm.agg(['mean','count'])
annual.loc[annual['count']<12,'mean']=np.nan
ax.plot(pd.to_datetime(annual.index.astype(str)+'-07-01'),annual['mean'],color='#152B43',lw=1.5,label='Annual mean (12 valid months only)')
ax.set_ylabel('RLR sea level (mm)');ax.set_title('Incheon station956: candidate local target,1960-2024',fontsize=10)
ax.grid(axis='y',color='#E8EDF1');ax.legend(frameon=False,fontsize=8)
fig.text(.13,.005,'Arbitrary local reference, not terrain elevation. No local model or flood exposure has been calculated.',fontsize=7.5,color='#56677A')
fig.tight_layout(rect=(0,.035,1,1));save(fig,'06_incheon_observed_record.png')

W,H=595.276,841.89;LEFT=43;WIDTH=W-86;RIGHT=W-43
NAVY=HexColor('#152B43');MUTED=HexColor('#56677A');TEAL=HexColor('#138D90');PALE=HexColor('#F0F5F7')
styles={k:ParagraphStyle(k,fontName='Helvetica-Bold' if k=='head' else 'Helvetica',fontSize=fs,leading=lead,textColor=white if k=='head' else MUTED if k=='small' else NAVY)
        for k,fs,lead in [('body',10,14),('small',8.6,11.8),('cell',9,12),('head',8.5,11)]}
c=canvas.Canvas(str(ROOT/'improvement_report.pdf'),pagesize=(W,H));c.setTitle('Improved Sea-Level Models and Incheon Research Extension')
def readable(text):
    text=str(text)
    text=re.sub(r'\b(Same|same|Seed|seed|The|the|Before|before|explain|is|retains|at|of|Only|only|about|last|from|depth|rate|penalty|most|one|decay|on|plus|all|and|final|station|Prepared|main|through|with|Boulder|SAME|or|includes|yields|improved)(?=\d)',r'\1 ',text)
    text=re.sub(r'(January|February|March|April|May|June|July|August|September|October|November|December)(?=20\d\d)',r'\1 ',text)
    text=re.sub(r'(?<=\d)(?=mm\b|epochs\b|cases\b)', ' ', text)
    text=text.replace('months,753','months, 753').replace('station 956:1960','station 956: 1960')
    return text
def para(text,y,style='body'):
    p=Paragraph(readable(text),styles[style]);_,hh=p.wrap(WIDTH,H);p.drawOn(c,LEFT,y-hh);return y-hh-8
def sec(text,y):
    y-=7;c.setFillColor(NAVY);c.setFont('Helvetica-Bold',12);c.drawString(LEFT,y,text);return y-18
def page(n,title,sub):
    c.setFillColor(TEAL);c.rect(0,H-9,W,9,fill=1,stroke=0);c.setFont('Helvetica-Bold',9);c.drawString(LEFT,H-37,'MODEL IMPROVEMENT / INCHEON RESEARCH EXTENSION')
    c.setFont('Helvetica',8);c.setFillColor(MUTED);c.drawRightString(RIGHT,H-37,'21 NOV 2026')
    c.setFont('Helvetica-Bold',22);c.setFillColor(NAVY);c.drawString(LEFT,H-74,title)
    y=para(sub,H-89,'small');c.setStrokeColor(HexColor('#D7E0E7'));c.line(LEFT,42,RIGHT,42)
    c.setFont('Helvetica',8);c.setFillColor(MUTED);c.drawString(LEFT,28,'Retrospective development comparison / global monthly target');c.drawRightString(RIGHT,28,f'{n} / 6');return y-12
def image(name,y,maxh):
    im=ImageReader(str(FIG/name));iw,ih=im.getSize();w=min(WIDTH,maxh*iw/ih);hh=w*ih/iw
    c.drawImage(im,LEFT+(WIDTH-w)/2,y-hh,width=w,height=hh,mask='auto');return y-hh-10
def table(rows,widths,y):
    data=[[Paragraph(readable(v),styles['head' if i==0 else 'cell']) for v in row] for i,row in enumerate(rows)]
    t=Table(data,colWidths=widths);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),NAVY),('ROWBACKGROUNDS',(0,1),(-1,-1),[white,PALE]),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7)]))
    _,hh=t.wrap(WIDTH,H);assert y-hh>52;t.drawOn(c,LEFT,y-hh);return y-hh-12
def scores(models,y):
    rows=[['Method','MAE (mm)','RMSE (mm)','R2']]
    for m in models:
        r=get(m);rows.append([PRETTY[m],f'{r.mae_mm:.3f}',f'{r.rmse_mm:.3f}',f'{r.r2:.3f}'])
    return table(rows,[240,90,94,WIDTH-424],y)
def finish():c.showPage()

y=page(1,'Before and after model improvement','Same34 development target months: March2023-December2025. Main seed42; complete-case cohort and source period unchanged.')
y=scores(comparison,y);y=image('01_before_after_rmse.png',y,183)
base=get(BASE).rmse_mm
lines=[]
for old,new in [('XGBoost',X),('LSTM',L)]:
    improvement=100*(1-get(new).rmse_mm/get(old).rmse_mm)
    vs=100*(1-get(new).rmse_mm/base)
    lines.append(f'<b>{old}:</b> RMSE changes from {get(old).rmse_mm:.3f} to {get(new).rmse_mm:.3f}mm ({improvement:+.1f}% improvement). It is {abs(vs):.1f}% {"lower" if vs>=0 else "higher"} than the seasonal baseline.')
y=sec('Measured change',y)
for line in lines:y=para(line,y)
y=para('The new methods are <b>seasonal-baseline plus ML residual correction</b>, not the original climate-only models. '
       'The34-month period was previously inspected, so these before/after scores are a development comparison rather than a new untouched test.',y)
finish()

y=page(2,'Why the original models lagged','Diagnostics support the redesign; they do not prove a single causal explanation for prediction errors.')
y=table([['Evidence','Interpretation'],['Strong historical seasonality','Before March2023, calendar-month means explain65.5% of monthly-change variance in-sample. The prior-only expanding seasonal predictor has R2=0.595.'],
 ['Prediction amplitude too small','On the34 scored months, original XGBoost prediction SD is41% of observed SD; original LSTM is29%. Seasonal mean retains76%.'],
 ['Weak LSTM validation signal','The original seed42 model selects only one epoch at14 of34 origins. Training longer without validation evidence could overfit.'],
 ['Limited and shifting inputs','Only154 complete windows remain. Absolute ice-mass anomalies trend; Greenland lag values fall outside prior training ranges about17% of the time. This is a distribution-shift warning, not a causal proof.']], [150,WIDTH-150],y)
y=sec('What changed',y)
y=para('The old models received temperature and absolute ice-mass anomalies without explicit forecast-month encoding or past sea level. '
       'The new models start with the known seasonal pattern and learn its residual error using lagged sea-level change, strictly causal seasonal residuals, and known month harmonics. '
       'Ice inputs describe changes inside the12-month window, avoiding absolute-level extrapolation.',y)
y=image('02_improved_predictions.png',y,220)
finish()

y=page(3,'Frozen selection and climate ablation','All training decisions use earlier data. The full climate variant was declared main before viewing new comparison scores.')
y=para('<b>Prediction:</b> seasonal mean B[t] + alpha x ML residual correction. Each historical residual is y[j]-B[j], where B[j] uses only earlier observations for that calendar month. '
       'The last24 eligible historical targets select training length and alpha from0,0.25,0.5,1. Models are reinitialized and refitted on all earlier eligible cases.',y)
y=para('XGBoost uses depth2, learning rate0.03, L2 penalty20 and at most200 trees. LSTM has one4-unit layer, known-month terms and a lagged-residual skip at its head; Adam learning rate0.005, weight decay0.01, at most250epochs. '
       'Scalers see inner training only during selection. Final full-history fits select on130 training plus24 validation cases, then refit all154.',y)
y=image('03_climate_ablation.png',y,160)
y=scores([BASE,X,XA,L,LA],y)
rows=[['Main method','Seed7 RMSE','Seed42 RMSE','Seed123 RMSE','alpha=0 /34']]
for m in [X,L]:
    r=AUD.loc[(AUD.model==m)&(AUD.seed==42)]
    count=int(np.isclose(r.selected_alpha,0).sum())
    values=[S.loc[(S.period==PERIOD)&(S.model==m)&(S.seed==seed),'rmse_mm'].iloc[0] for seed in [7,42,123]]
    rows.append([PRETTY[m],*[f'{value:.3f}' for value in values],count])
y=table(rows,[145,90,90,100,WIDTH-425],y)
y=para('The sea/calendar ablation uses the SAME154 cases and34 evaluation months. Its results diagnose incremental climate information; it is not selected as main from development scores. '
       'An alpha of0 demonstrates fallback, not learned AI improvement. The small LSTM baseline advantage is not stable across all three seeds.',y,'small')
finish()

y=page(4,'Additional fixed-model 2026 check','Predeclared January-June2026 diagnostic: final154-case models and selected weights remain fixed. No refitting or tuning on these targets.')
rows=[['Method','n','MAE (mm)','RMSE (mm)','R2']]
for m in [BASE,X,L]:
    r=HM.loc[HM.model==m].iloc[0];rows.append([PRETTY[m],int(r.n),f'{r.mae_mm:.3f}',f'{r.rmse_mm:.3f}',f'{r.r2:.3f}'])
y=table(rows,[205,30,90,94,WIDTH-419],y);y=image('04_2026_fixed_model_check.png',y,230)
y=sec('How to interpret these six months',y)
y=para('Only preceding observed inputs and the causal seasonal baseline are updated from one month to the next. '
       'This is a conditional rolling one-month-ahead check, not an open-loop six-month forecast. '
       'It uses additional values in the same fixed source snapshots; the main training period remains April2002-December2025.',y)
y=para('Six outcomes are too few to establish stable generalization or issue a public warning. Historical publication delays and original real-time vintages are still not reconstructed. '
       'The check is reported once under its frozen rules and is not used to modify the models. Both hybrid RMSE scores are slightly lower than the baseline here, while both MAE scores are higher.',y)
finish()

y=page(5,'Connecting the research to Incheon','Proposed regional extension. No Incheon ML model, flood map, exposed area or flood probability has been computed in this package.')
y=para('<b>Research question:</b> Do global temperature and ice-sheet variables improve Incheon monthly relative sea-level forecasts beyond local history and seasonality? '
       'Under independent official regional sea-level scenarios, which coastal assets have the least elevation or protection margin?',y)
y=table([['Component','Verified feasibility / remaining task'],['Local observed target','PSMSL/KHOA Incheon station956:1960-2024. Prepared780 calendar months,753 values and27 missing months; original flags retained.'],
 ['Long-term scenarios','Use official local SSP projections and verify their baseline, time horizon and grid cell. Global monthly model outputs are not Incheon flood heights or2100 projections.'],
 ['Spatial exposure','Select bounded candidate sites such as Songdo, Cheongna or an airport-adjacent coast. Align DEM, coastal connectivity, defense heights and assets before calculating exposure.']], [140,WIDTH-140],y)
y=image('05_incheon_research_design.png',y,157)
y=sec('Testable contributions for the Incheon study',y)
y=para('Test the incremental predictive value of global climate inputs for a LOCAL target, then quantify how vertical-datum, terrain and defense uncertainty change asset-exposure rankings. '
       'Existing official coastal risk maps provide a comparison framework. Candidate sites are not assumed to be exposed.',y)
y=para('PSMSL RLR values use an arbitrary local reference, not elevation above ground. The prepared RLR series must not receive a second datum correction. '
       'Monthly mean sea level describes background conditions; tide, surge, waves and drainage are needed for acute flood-warning probabilities.',y,'small')
finish()

y=page(6,'Limits, sources and reproducibility','Model improvement and a local warning research design are separate claims with different evidence requirements.')
y=para('The main285-month source calendar includes35 missing ice months and yields154 complete windows. Overlapping windows are not independent. '
       'Original and improved34-month scores are retrospective development results. The extra six-month check is small and uses revised snapshots. '
       'Feature ablation measures predictive associations under this protocol; it does not identify physical causality.',y)
y=para('All reported model families, seeds, alpha weights, selection histories, predictions and saved configurations are included. '
       'Final six full-history models are fitted on all154 cases and have no held-out training-set score. '
       'The Incheon files establish source availability only; exact local scenario increments, DEM/defense alignment and asset exposure remain to be computed.',y)
y=sec('Primary sources',y)
sources=[('NASA GISTEMP monthly anomalies','https://data.giss.nasa.gov/gistemp/data_v4.html'),
 ('GFZ GravIS Greenland and Antarctic mass products','https://gravis.gfz.de/gis'),
 ('CU Boulder2026_rel2 raw ASCII, seasonal signals retained','https://sealevel.colorado.edu/data/2026rel2-0'),
 ('Time-series benchmarks and evaluation','https://otexts.com/fpp3/toolbox.html'),
 ('Incheon PSMSL station956 and data authority KHOA','https://psmsl.org/data/obtaining/stations/956.php'),
 ('Incheon RLR datum history','https://psmsl.org/data/obtaining/rlr.diagrams/956.php'),
 ('KHOA ocean-climate scenario service','https://www.khoa.go.kr/oceandata/oceaninfo/map.do?oceaninfoId=climate'),
 ('Existing MOF coastal mapping and risk framework','https://coast.mof.go.kr/map/map.do'),
 ('NGII elevation catalogue','https://www.data.go.kr/data/15059920/fileData.do')]
for label,url in sources:y=para(f'{label}<br/><link href="{url}" color="#138D90">{url}</link>',y,'small')
assert y>52,f'Overflow final page{y}';c.save()
summary={'pages':6,'main_development_n':34,'main_rmse_mm':{m:float(get(m).rmse_mm) for m in comparison},'holdout_n':6,'local_analysis_status':'Planned; candidate source data only','figures':[p.name for p in sorted(FIG.glob('*.png'))]}
(ROOT/'results/report_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
