"""Frozen candidate parity and guard branches on already-seen replay samples."""
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from frozen_research_candidate import FrozenResearchCandidate
B=Path(__file__).resolve().parent; O=B/'round17'
def main():
    manifest=json.loads((O/'frozen_manifest.json').read_text())
    for a in manifest['files']: assert hashlib.sha256((B/a['path']).read_bytes()).hexdigest()==a['sha256'],a['path']
    torch.set_num_threads(2)
    with np.load(B/'data.npz') as a: z={k:a[k] for k in a.files}
    dates=pd.to_datetime(z['time'],unit='s'); a=np.load(O/'release_predictions.npz'); m=FrozenResearchCandidate(B); checks=[]
    for k in np.linspace(0,len(a['indices'])-1,200,dtype=int):
        i=int(a['indices'][k]); raw=z['values'][i-68:i+1].copy(); raw[z['missing'][i-68:i+1].astype(bool)]=np.nan
        v=pd.DataFrame(raw,index=dates[i-68:i+1],columns=z['names']); q=pd.DataFrame(np.where(np.isfinite(raw),'GOOD','BAD'),index=v.index,columns=v.columns)
        origin=dates[i]; now=origin+pd.Timedelta(milliseconds=100); p=m.predict(v,q,origin,now)
        if p['status']!='ok' or (m.gate is not None and not p['flat_gate_active']): continue
        error=abs(p['prediction']-(float(z['y'][i])+a['delta'][k])); assert error<2e-4,(i,error)
        future=v.copy(); future.loc[origin+pd.Timedelta(seconds=5)]=1e6
        assert m.predict(future,q.reindex(future.index,fill_value='GOOD'),origin,now)==p
        assert m.predict(v,q,origin,origin+pd.Timedelta(seconds=5))['prediction'] is None
        bad=q.copy(); bad.loc[:,m.names[1:]]='BAD'; result=m.predict(v,bad,origin,now)
        assert result['status']=='fallback' and not result['flat_gate_active']
        for sign in [-1,1]:
            shifted=v.copy()
            for c in m.tcns[0].ps: shifted.loc[:,m.names[c]]+=sign*2*m.tcns[0].s['std'][c]
            assert abs(m.predict(shifted,q,origin,now)['prediction']-p['prediction'])<2e-4
        checks.append(dict(index=i,parity_error=float(error)))
        if len(checks)==36: break
    assert len(checks)==36
    (O/'verification.json').write_text(json.dumps(dict(manifest_unchanged=True,checks=checks,future_isolation=True,
        stale_rejection=True,all_aux_missing_fallback=True,positive_negative_pressure_offset=True,
        scope='Selected clean snapshots and guard branches, not full final-five-day operational accuracy'),indent=2),encoding='utf-8')
    print('PASS',len(checks),'frozen candidate parity and guard snapshots')
if __name__=='__main__': main()
