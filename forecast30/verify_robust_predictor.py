from pathlib import Path
import json,time
import numpy as np
import pandas as pd
import torch
from robust_predictor import RobustPredictor

torch.set_num_threads(2)
B=Path(__file__).resolve().parent; z=np.load(B/'data.npz'); dates=pd.to_datetime(z['time'],unit='s')
gold=json.loads((B/'round3'/'release_golden.json').read_text()); rows=[]; checks=[]
for record in gold:
    model=RobustPredictor(B/'round3',f'rates_tcn12_release_{record["seed"]}')
    for ex in record['examples']:
        i=ex['index']; idx=dates[i-68:i+1]; raw=z['values'][i-68:i+1].copy(); raw[z['missing'][i-68:i+1].astype(bool)]=np.nan
        v=pd.DataFrame(raw,index=idx,columns=z['names']); q=pd.DataFrame(np.where(np.isfinite(raw),'GOOD','BAD'),index=idx,columns=z['names'])
        start=time.perf_counter(); p=model.predict(v,q,dates[i],dates[i]+pd.Timedelta(milliseconds=100)); ms=(time.perf_counter()-start)*1000
        err=abs(p['prediction']-ex['prediction']); assert err<2e-4,(ex,p,err)
        rows.append(dict(seed=record['seed'],index=i,status=p['status'],difference=err,milliseconds=ms))
    # Explicit failure modes, including marked target failure and auxiliary corruption.
    i=record['examples'][0]['index']; idx=dates[i-68:i+1]
    v=pd.DataFrame(z['values'][i-68:i+1],index=idx,columns=z['names']); q=pd.DataFrame('GOOD',index=idx,columns=z['names']); now=dates[i]+pd.Timedelta(milliseconds=100)
    future=v.copy(); future.loc[dates[i]+pd.Timedelta(seconds=5)]=999999; future_q=q.reindex(future.index,fill_value='GOOD')
    a=model.predict(v,q,dates[i],now); b=model.predict(future,future_q,dates[i],now); assert a==b
    assert model.predict(v,q,dates[i],dates[i]+pd.Timedelta(seconds=5))['reason']=='stale_input'
    qq=q.copy(); qq.loc[dates[i],z['names'][0]]='BAD'; assert model.predict(v,qq,dates[i],now)['reason']=='invalid_flow_history'
    qq=q.copy(); qq.loc[:,'汽包压力']='BAD'; assert model.predict(v,qq,dates[i],now)['status']=='degraded'
    qq=q.copy(); qq.loc[:,model.names[1:]]='BAD'; assert model.predict(v,qq,dates[i],now)['status']=='fallback'
    vv=v.copy(); vv.loc[dates[i],z['names'][0]]=0; assert model.predict(vv,q,dates[i],now)['status']=='out_of_scope'
    vv=v.copy()
    for c in model.ps: vv.loc[dates[i],model.names[c]]+=10*model.s['std'][c]
    p=model.predict(vv,q,dates[i],now); assert p['status'] in ['degraded','fallback']
    checks.append(dict(seed=record['seed'],future_isolation=True,staleness=True,invalid_target=True,one_sensor_missing=True,all_aux_missing=True,low_flow=True,pressure_spike=True))
result=dict(replay_comparisons=rows,failure_checks=checks,median_ms=float(np.median([r['milliseconds'] for r in rows])),p95_ms=float(np.quantile([r['milliseconds'] for r in rows],.95)),torch=torch.__version__)
(B/'round3'/'local_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print('PASS',len(rows),'checkpoint/replay comparisons; failure-state and future-isolation checks; median_ms',result['median_ms'])
