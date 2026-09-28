"""Causal, compact process features; raw CSVs remain untouched."""
from pathlib import Path
import json, warnings
import numpy as np
import pandas as pd

B=Path(__file__).resolve().parent
SOURCE=B.parent/'14#炉8月历史数据'/'14#炉8月历史数据'
AIR=[f'{s}侧单元{i}一次风机流量' for s in ['左','右'] for i in range(1,6)]
SECOND=['二次风左侧流量','二次风右侧流量']
TEMP=[f'#14烟气{layer}{side}温度' for layer in ['上层','中间层','下层'] for side in ['左侧','中间','右侧']]

def spatial(raw):
    """Pure past-only construction. Group validity is retained by NaN and coverage."""
    a=raw[AIR]; left=a[AIR[:5]].sum(axis=1,min_count=5); right=a[AIR[5:]].sum(axis=1,min_count=5)
    total=left+right
    front=raw[[f'{s}侧单元{i}一次风机流量' for s in ['左','右'] for i in [1,2]]].sum(axis=1,min_count=4)
    sec=raw[SECOND]; den=sec.sum(axis=1,min_count=2)
    tmp=raw[TEMP].copy()
    # Only elapsed constant duration is used; never mark an entire run retrospectively.
    for name in TEMP:
        s=tmp[name]; run=s.groupby(s.ne(s.shift()).cumsum()).cumcount()+1
        tmp[name]=s.mask(run>=720)
    count=tmp.notna().sum(axis=1)
    def mean(cols): return tmp[cols].mean(axis=1).where(tmp[cols].notna().sum(axis=1)>=2)
    out=pd.DataFrame(index=raw.index)
    out['air_left_right']=(left-right).div(total.where(total>1))
    out['air_front_share']=front.div(total.where(total>1))
    out['secondary_left_right']=(sec.iloc[:,0]-sec.iloc[:,1]).div(den.where(den>1))
    out['thermal_median']=tmp.median(axis=1).where(count>=5)
    out['thermal_vertical']=mean(TEMP[:3])-mean(TEMP[6:])
    out['thermal_left_right']=mean(TEMP[::3])-mean(TEMP[2::3])
    return out,count

def slow(features,core):
    out=pd.DataFrame(index=features.index)
    signals={'feed':core['一般给料速度（页面设定）'],'grate':core['焚烧炉排速度COMBUSTION_SPEED'],
             'oxygen':core['锅炉出口氧量'],'thermal':features['thermal_median']}
    for name,s in signals.items():
        for minutes in [10,30]:
            width=minutes*12
            # Exactly width observations, all at or before origin; require 90% valid.
            out[f'slow_{name}_{minutes}']=s.rolling(width,min_periods=int(np.ceil(.9*width))).mean()
    return out

def main():
    out=B/'round4'; out.mkdir(exist_ok=True)
    z=np.load(B/'data.npz'); idx=pd.to_datetime(z['time'],unit='s')
    raw={}; audit=[]
    for name in AIR+SECOND+TEMP:
        p=SOURCE/(name+'.csv'); d=pd.read_csv(p,skiprows=1)
        t=pd.to_datetime(d.iloc[:,0]); v=pd.to_numeric(d.Value,errors='coerce')
        if t.duplicated().any(): raise ValueError(name+' duplicate time')
        bad=d.Quality.ne('GOOD')|~np.isfinite(v)|(v<0)
        s=pd.Series(v.mask(bad).values,index=t).reindex(idx)
        raw[name]=s
        audit.append(dict(name=name,rows=len(d),invalid=int(s.isna().sum())))
    raw=pd.DataFrame(raw); features,count=spatial(raw)
    channels=np.array([i for i,n in enumerate(z['names']) if '温度' not in n])
    core=pd.DataFrame(z['values'][:,channels],index=idx,columns=z['names'][channels])
    # Long means require genuinely observed samples rather than filling quality gaps.
    core_raw=core.mask(z['missing'][:,channels].astype(bool))
    extra=pd.concat([features,slow(features,core_raw)],axis=1)
    missing=extra.isna().to_numpy(dtype=np.float32)
    values=extra.ffill(limit=2).to_numpy(dtype=np.float32)
    np.savez_compressed(out/'features.npz',values=values,missing=missing,names=np.array(list(extra.columns),dtype=str),
        thermal_coverage=count.to_numpy(dtype=np.int16),time=z['time'])
    summaries=[]
    folds=json.loads((B/'round3_protocol.json').read_text())['folds']
    for f in folds:
        fit=(idx<pd.Timestamp(f['train_end']))&z['normal']
        summaries.append(dict(fold=f['name'],n=int(fit.sum()),features=[dict(name=n,
            observed_fraction=float(extra.loc[fit,n].notna().mean()),
            std=float(extra.loc[fit,n].std())) for n in extra.columns]))
    info=dict(raw_new_signals=len(raw.columns),derived_features=len(extra.columns),sources=audit,
        features=list(extra.columns),training_quality=summaries,
        rules='Quality GOOD, finite/nonnegative air and smoke temperature; past60min constant smoke invalid from detection onward. Air sums require all component points; temperature median needs5/9, layer means2/3. No future fill.')
    (out/'feature_audit.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    # Prefix invariance includes a long-history context and the streaming freeze rule.
    n=10000; prefix,_=spatial(raw.iloc[:n]); prefix_slow=slow(prefix,core_raw.iloc[:n])
    np.testing.assert_allclose(prefix.to_numpy(),features.iloc[:n].to_numpy(),equal_nan=True)
    np.testing.assert_allclose(prefix_slow.to_numpy(),extra.iloc[:n,6:].to_numpy(),equal_nan=True)
    print(json.dumps(dict(status='PASS causal prefix invariance',shape=values.shape,new_raw_signals=len(raw.columns),
                         file_bytes=(out/'features.npz').stat().st_size,training_quality=summaries),ensure_ascii=False),flush=True)

if __name__=='__main__': main()
