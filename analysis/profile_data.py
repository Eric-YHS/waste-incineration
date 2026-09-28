from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis'
files = sorted((ROOT / '14#炉8月历史数据').rglob('*.csv'))
profiles, series = [], {}
for i, p in enumerate(files):
    if p.stat().st_size < 1000:
        print('SMALL', p.name, p.read_bytes(), flush=True)
        continue
    d = pd.read_csv(p, skiprows=1, encoding='utf-8-sig')
    t = pd.to_datetime(d.iloc[:, 0], errors='coerce')
    x = pd.to_numeric(d.iloc[:, 1], errors='coerce')
    q = d.iloc[:, 2].astype(str)
    dt = t.diff().dt.total_seconds()
    runs = x.groupby(x.ne(x.shift()).cumsum()).size()
    profiles.append(dict(name=p.stem, rows=len(d), start=str(t.min()), end=str(t.max()),
        bad_time=int(t.isna().sum()), duplicate_time=int(t.duplicated().sum()),
        non_5sec=int((dt.dropna()!=5).sum()), missing=int(x.isna().sum()),
        quality=q.value_counts().to_dict(), unique=int(x.nunique()),
        min=float(x.min()), max=float(x.max()), mean=float(x.mean()), std=float(x.std()),
        zero_pct=float(x.eq(0).mean()*100), longest_constant_minutes=float(runs.max()*5/60)))
    s = pd.Series(x.where(q.eq('GOOD')).values, index=t)
    # Completed right-closed minute windows; the timestamp is when the mean becomes available.
    r = s.resample('1min', closed='right', label='right')
    series[p.stem] = r.mean().where(r.count()>=10)
    if i%20==0: print('progress', i, p.stem, flush=True)
pd.DataFrame(series).to_pickle(OUT/'minute_data.pkl')
(OUT/'profiles.json').write_text(json.dumps(profiles,ensure_ascii=False,indent=2),encoding='utf-8')
df = pd.DataFrame(series)
y = df['主蒸汽流量']
result = dict(files=len(files), signals=len(profiles), rows_distribution=pd.Series([p['rows'] for p in profiles]).value_counts().to_dict(),
    target=next(p for p in profiles if p['name']=='主蒸汽流量'),
    constants=[p['name'] for p in profiles if p['unique']<=1],
    quality_issues=[p for p in profiles if set(p['quality'])!={'GOOD'} or p['missing'] or p['non_5sec']],
    target_quantiles=y.quantile([0,.01,.05,.25,.5,.75,.95,.99,1]).to_dict(),
    daily=y.resample('1D').agg(['count','mean','std','min','max']).round(3).to_json(orient='index',date_format='iso'),
    correlations=df.corrwith(y).drop('主蒸汽流量').dropna().sort_values(key=abs,ascending=False).head(25).to_dict(),
    persistence=[])
for h in [1,5,15,30,60]:
    a=pd.concat([y,y.shift(-h)],axis=1).dropna()
    err=a.iloc[:,1]-a.iloc[:,0]
    result['persistence'].append(dict(horizon=h, n=len(a),mae=float(err.abs().mean()),rmse=float(np.sqrt((err**2).mean())), acf=float(a.iloc[:,0].corr(a.iloc[:,1]))))
(OUT/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
