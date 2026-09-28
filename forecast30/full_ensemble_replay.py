"""Full forward intervals through unmodified protected CPU predictors.

Forecast issuance never consults future labels. Final scoring uses only labels
that arrive strictly within the evaluation interval. One process per fold.
"""
import argparse,json,time,os
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from robust_predictor import RobustPredictor
from research_ensemble_gate import EnsembleGatePredictor
from round7_flat_gate import metrics,allowed
B=Path(__file__).resolve().parent; O=B/'round16'; O.mkdir(exist_ok=True)

def atomic_json(path,value):
    temp=path.with_suffix('.tmp'); temp.write_text(json.dumps(value,indent=2),encoding='utf-8'); temp.replace(path)

def main(fold_name):
    output=O/f'{fold_name}.json'
    if output.exists(): raise RuntimeError('Completed fold exists; preserve its evidence instead of overwriting')
    torch.set_num_threads(1)
    with np.load(B/'data.npz') as a: z={k:a[k] for k in a.files}
    fold=next(f for f in json.loads((B/'round3_protocol.json').read_text())['folds'] if f['name']==fold_name)
    t=z['time']; start=int(np.datetime64(fold['tune_end'],'s').astype('int64')); end=int(np.datetime64(fold['eval_end'],'s').astype('int64'))
    ids=np.flatnonzero((t>=start)&(t<end)); dates=pd.to_datetime(t,unit='s')
    models=[RobustPredictor(B/'round5',f'pressure_invariant_{fold_name}_42'),EnsembleGatePredictor(B,fold_name)]
    names=models[0].names; channels=[list(z['names']).index(n) for n in names]
    raw=z['values'][:,channels].copy(); missing=z['missing'][:,channels].astype(bool); raw[missing]=np.nan
    v=pd.DataFrame(raw,index=dates,columns=names); q=pd.DataFrame(np.where(missing,'BAD','GOOD'),index=dates,columns=names)
    pred=np.full((2,len(ids)),np.nan); statuses=np.full((2,len(ids)),'pending',dtype='<U16'); gate=np.zeros(len(ids),dtype=bool); began=time.time()
    for k,i in enumerate(ids):
        origin=dates[i]; now=origin+pd.Timedelta(milliseconds=100)
        vv=v.iloc[i-68:i+1]; qq=q.iloc[i-68:i+1]
        for j,m in enumerate(models):
            p=m.predict(vv,qq,origin,now); pred[j,k]=p['prediction'] if p['prediction'] is not None else np.nan; statuses[j,k]=p['status']
            if j==1: gate[k]=p['flat_gate_active']
        if (k+1)%1000==0 or k+1==len(ids):
            progress=dict(pid=os.getpid(),fold=fold_name,done=k+1,total=len(ids),seconds=time.time()-began,last_origin=str(origin),state='running')
            atomic_json(O/f'{fold_name}_progress.json',progress); print(json.dumps(progress),flush=True)
    # Labels are only inspected after all forecast calls, never to filter issuance.
    label_ok=(ids+6<len(t))&(t[ids]+30<end)
    safe=np.minimum(ids+6,len(t)-1); label_ok &= (z['missing'][safe,0]==0)&np.isfinite(z['y'][safe])
    current=z['y'][ids].astype('float64'); actual=z['y'][safe].astype('float64'); change=actual-current
    paired=label_ok&np.isfinite(pred).all(axis=0); rows=[]
    for j,name in enumerate(['tcn42','ensemble_gate']):
        own=label_ok&np.isfinite(pred[j]); daily=[]
        for day in sorted(set(dates[ids].strftime('%Y-%m-%d'))):
            use=paired&(dates[ids].strftime('%Y-%m-%d')==day)
            if use.any(): daily.append(dict(day=day,**metrics(change[use],pred[j,use]-current[use])))
        rows.append(dict(model=name,statuses=dict(Counter(statuses[j])),issued=int(np.isfinite(pred[j]).sum()),scored=int(own.sum()),
            unavailable_labels=int((np.isfinite(pred[j])&~label_ok).sum()),coverage=float(np.isfinite(pred[j]).mean()),
            paired_metrics=metrics(change[paired],pred[j,paired]-current[paired]),daily=daily))
    result=dict(fold=fold_name,origins=len(ids),rows=rows,gate_active=int(gate.sum()),paired_origins=int(paired.sum()),
        passes_joint_gate=allowed(rows[0]['paired_metrics'],rows[1]['paired_metrics']),elapsed_seconds=time.time()-began,
        scope='All 5s origins in forward interval; actual protected interface. Fresh100ms arrival assumed; not real network or independent month.')
    np.savez_compressed(O/f'{fold_name}_predictions.npz',indices=ids,prediction=pred,status=statuses,gate_active=gate,paired=paired,label_ok=label_ok)
    atomic_json(output,result); atomic_json(O/f'{fold_name}_progress.json',dict(progress,state='complete')); print('DONE',fold_name,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--fold',choices=['early','pre_shutdown','post_shutdown'],required=True); main(p.parse_args().fold)
