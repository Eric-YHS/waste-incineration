"""Every final-five-day origin through frozen guards; labels used after issuance."""
import argparse,json,time,os,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch
from robust_predictor import RobustPredictor
from frozen_research_candidate import FrozenResearchCandidate
from full_ensemble_replay import atomic_json
from round7_flat_gate import metrics,allowed
B=Path(__file__).resolve().parent; O=B/'round18'; O.mkdir(exist_ok=True)

def main(day):
    key=f'2026-08-{day}'; out=O/(key+'.json')
    if out.exists(): raise RuntimeError('Completed day exists')
    for item in json.loads((B/'round17'/'frozen_manifest.json').read_text())['files']:
        assert hashlib.sha256((B/item['path']).read_bytes()).hexdigest()==item['sha256'],item['path']
    torch.set_num_threads(1)
    with np.load(B/'data.npz') as a: z={k:a[k] for k in a.files}
    t=z['time']; start=int(np.datetime64(key,'s').astype('int64')); ids=np.flatnonzero((t>=start)&(t<start+86400)); dates=pd.to_datetime(t,unit='s')
    models=[RobustPredictor(B/'round5','pressure_invariant_release_42'),FrozenResearchCandidate(B)]
    names=models[0].names; channels=[list(z['names']).index(n) for n in names]
    raw=z['values'][:,channels].copy(); missing=z['missing'][:,channels].astype(bool); raw[missing]=np.nan
    v=pd.DataFrame(raw,index=dates,columns=names); q=pd.DataFrame(np.where(missing,'BAD','GOOD'),index=dates,columns=names)
    pred=np.full((2,len(ids)),np.nan); status=np.full((2,len(ids)),'pending',dtype='<U16'); gate=np.zeros(len(ids),dtype=bool); began=time.time()
    for k,i in enumerate(ids):
        for j,m in enumerate(models):
            p=m.predict(v.iloc[i-68:i+1],q.iloc[i-68:i+1],dates[i],dates[i]+pd.Timedelta(milliseconds=100))
            pred[j,k]=p['prediction'] if p['prediction'] is not None else np.nan; status[j,k]=p['status']
            if j==1: gate[k]=p['flat_gate_active']
        if (k+1)%1000==0 or k+1==len(ids):
            progress=dict(pid=os.getpid(),day=key,done=k+1,total=len(ids),seconds=time.time()-began,state='running')
            atomic_json(O/f'{key}_progress.json',progress); print(json.dumps(progress),flush=True)
    safe=np.minimum(ids+6,len(t)-1); label_ok=(ids+6<len(t))&(z['missing'][safe,0]==0)&np.isfinite(z['y'][safe])
    paired=label_ok&np.isfinite(pred).all(axis=0); current=z['y'][ids].astype('float64'); actual=z['y'][safe].astype('float64'); delta=actual-current; rows=[]
    for j,name in enumerate(['tcn42','frozen_candidate']):
        rows.append(dict(model=name,issued=int(np.isfinite(pred[j]).sum()),scored=int((label_ok&np.isfinite(pred[j])).sum()),statuses=dict(Counter(status[j])),
            paired_metrics=metrics(delta[paired],pred[j,paired]-current[paired])))
    np.savez_compressed(O/f'{key}_predictions.npz',indices=ids,prediction=pred,status=status,gate_active=gate,paired=paired,label_ok=label_ok)
    atomic_json(out,dict(day=key,origins=len(ids),rows=rows,gate_active=int(gate.sum()),passes_joint_gate=allowed(rows[0]['paired_metrics'],rows[1]['paired_metrics'])))
    atomic_json(O/f'{key}_progress.json',dict(progress,state='complete')); print('DONE',key,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--day',type=int,choices=range(26,31),required=True); main(p.parse_args().day)
