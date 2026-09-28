import json,argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from research_transformer_gate import ResearchGatePredictor
B=Path(__file__).resolve().parent
def main(seed=42):
    torch.set_num_threads(2)
    with np.load(B/'data.npz') as a: z={k:a[k] for k in a.files}
    dates=pd.to_datetime(z['time'],unit='s'); checks=[]; examples=[]
    for f in ['early','pre_shutdown','post_shutdown']:
        model=ResearchGatePredictor(B,f,seed); a=np.load(B/'round10'/f'{f}_{seed}_predictions.npz'); count=0
        for k in np.linspace(0,len(a['indices'])-1,60,dtype=int):
            i=int(a['indices'][k]); raw=z['values'][i-68:i+1].copy(); raw[z['missing'][i-68:i+1].astype(bool)]=np.nan
            v=pd.DataFrame(raw,index=dates[i-68:i+1],columns=z['names']); q=pd.DataFrame(np.where(np.isfinite(raw),'GOOD','BAD'),index=v.index,columns=v.columns)
            origin=dates[i]; now=origin+pd.Timedelta(milliseconds=100); p=model.predict(v,q,origin,now)
            if p['status']!='ok': continue
            if model.choice is not None and not p['flat_gate_active']: continue
            expected=float(z['y'][i])+float(a['delta'][k]); error=abs(p['prediction']-expected); assert error<2e-4,(f,i,error)
            checks.append(dict(fold=f,index=i,error=error)); count+=1
            future=v.copy(); future.loc[origin+pd.Timedelta(seconds=5)]=999999
            assert model.predict(future,q.reindex(future.index,fill_value='GOOD'),origin,now)==p
            bad=q.copy(); bad.loc[:,model.names[1]]='BAD'; assert not model.predict(v,bad,origin,now)['flat_gate_active']
            assert model.predict(v,q,origin,origin+pd.Timedelta(seconds=5))['prediction'] is None
            for sign in [-1,1]:
                shifted=v.copy()
                for c in model.tcn.ps: shifted.loc[:,model.names[c]]+=sign*2*model.tcn.s['std'][c]
                shifted_prediction=model.predict(shifted,q,origin,now)
                assert abs(shifted_prediction['prediction']-p['prediction'])<2e-4
            spike=v.copy()
            for c in model.tcn.ps: spike.loc[origin,model.names[c]]+=10*model.tcn.s['std'][c]
            sp=model.predict(spike,q,origin,now); assert not sp['flat_gate_active'] and sp['status'] in ['degraded','fallback']
            allbad=q.copy(); allbad.loc[:,model.names[1:]]='BAD'; ap=model.predict(v,allbad,origin,now)
            assert not ap['flat_gate_active'] and ap['status']=='fallback'
            examples.append(dict(fold=f,index=i,future_isolation=True,bad_quality_disables_gate=True,stale_rejected=True,
                positive_negative_pressure_offset_invariance=True,pressure_spike_disables_gate=True,all_aux_missing_fallback=True))
            if count>=12: break
        assert count==12
    (B/'round10'/f'research_interface_verification_{seed}.json').write_text(json.dumps(dict(comparisons=checks,checks=examples),indent=2),encoding='utf-8')
    print('PASS',len(checks),'research gate parity, future isolation and quality/staleness checks')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,default=42); main(p.parse_args().seed)
