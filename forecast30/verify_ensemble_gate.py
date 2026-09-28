import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from research_ensemble_gate import EnsembleGatePredictor
B=Path(__file__).resolve().parent
torch.set_num_threads(2)
with np.load(B/'data.npz') as a: z={k:a[k] for k in a.files}
dates=pd.to_datetime(z['time'],unit='s'); checks=[]
for fold in ['early','pre_shutdown','post_shutdown']:
    m=EnsembleGatePredictor(B,fold); a=np.load(B/'round11'/f'{fold}_predictions.npz'); count=0
    for k in np.linspace(0,len(a['indices'])-1,100,dtype=int):
        i=int(a['indices'][k]); raw=z['values'][i-68:i+1].copy(); raw[z['missing'][i-68:i+1].astype(bool)]=np.nan
        v=pd.DataFrame(raw,index=dates[i-68:i+1],columns=z['names']); q=pd.DataFrame(np.where(np.isfinite(raw),'GOOD','BAD'),index=v.index,columns=v.columns)
        origin=dates[i]; now=origin+pd.Timedelta(milliseconds=100); p=m.predict(v,q,origin,now)
        if p['status']!='ok' or (m.gate is not None and not p['flat_gate_active']): continue
        error=abs(p['prediction']-(float(z['y'][i])+a['delta'][k])); assert error<2e-4,(fold,i,error)
        future=v.copy(); future.loc[origin+pd.Timedelta(seconds=5)]=999999
        assert m.predict(future,q.reindex(future.index,fill_value='GOOD'),origin,now)==p
        assert m.predict(v,q,origin,origin+pd.Timedelta(seconds=5))['prediction'] is None
        bad=q.copy(); bad.loc[:,m.names[1:]]='BAD'; b=m.predict(v,bad,origin,now)
        assert b['status']=='fallback' and not b['flat_gate_active'] and not b['ensemble_active']
        shifted=v.copy()
        for col in m.tcns[0].ps: shifted.loc[:,m.names[col]]+=2*m.tcns[0].s['std'][col]
        assert abs(m.predict(shifted,q,origin,now)['prediction']-p['prediction'])<2e-4
        checks.append(dict(fold=fold,index=i,parity_error=float(error))); count+=1
        if count==12: break
    assert count==12
(B/'round11'/'ensemble_interface_verification.json').write_text(json.dumps(dict(checks=checks,
    future_isolation=True,stale_rejection=True,all_aux_missing_fallback=True,positive_pressure_offset=True,
    limitation='Selected snapshots, not full continuous fault replay or operational aggregate accuracy'),indent=2),encoding='utf-8')
print('PASS',len(checks),'ensemble parity and safety branch snapshots')
