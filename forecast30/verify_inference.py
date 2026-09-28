"""Verify offline/stream parity, future isolation, and failure-state behavior."""
from pathlib import Path
import numpy as np
import pandas as pd
from predict import Predictor

base=Path(__file__).resolve().parent
z=np.load(base/'data.npz'); t=pd.to_datetime(z['time'],unit='s')
# Recover the raw missing locations, rather than using filled values as observations.
raw=pd.DataFrame(z['values'],index=t,columns=z['names']).mask(z['missing'].astype(bool))
q=pd.DataFrame(np.where(raw.notna(),'GOOD','BAD'),index=t,columns=z['names'])
p=Predictor(base/'ridge_12signal_candidate.joblib'); refs=np.load(base/'cpu_predictions.npz')
ids=refs['indices']; picks=np.linspace(0,len(ids)-2,12,dtype=int)
max_diff=0.
for pick in picks:
    i=int(ids[pick]); origin=t[i]
    a=p.predict(raw.iloc[i-62:i+1],q.iloc[i-62:i+1],origin)
    assert a['status']=='ok',a
    diff=abs(a['prediction']-refs['ridge_no_temperature'][pick]); max_diff=max(max_diff,diff)
    assert diff<2e-4,(a,diff)
    later=raw.iloc[i-62:i+7].copy(); later.loc[later.index>origin]=999999
    b=p.predict(later,q.iloc[i-62:i+7],origin)
    assert a==b,'Future data changed prediction'
i=int(ids[len(ids)//2]); v=raw.iloc[i-62:i+1].copy(); qual=q.iloc[i-62:i+1].copy()
qual.iloc[-1,0]='BAD'; assert p.predict(v,qual,t[i])['status']=='unavailable'
qual=q.iloc[i-62:i+1].copy(); qual.iloc[-5:,1]='BAD'; assert p.predict(v,qual,t[i])['status']=='fallback'
qual=q.iloc[i-62:i+1].copy(); v.iloc[-1,0]=0; assert p.predict(v,qual,t[i])['status']=='out_of_scope'
print('PASS: 12 replay comparisons; max absolute difference',max_diff)
print('PASS: future isolation, invalid target, predictor outage fallback, low-flow gate')
