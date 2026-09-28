"""Paired two-hour block resampling; descriptive uncertainty in seen folds.

These intervals do not account for repeated model selection on this month and
are not independent validation or guarantees under operating-regime shift.
"""
import json
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent; O=B/'round16'

def main():
    z=np.load(B/'data.npz'); y=z['y'].astype('float64'); rng=np.random.default_rng(20260928); results=[]
    for fold in ['early','pre_shutdown','post_shutdown']:
        path=O/f'{fold}_predictions.npz'
        if not (O/f'{fold}.json').exists(): raise RuntimeError(f'{fold} incomplete')
        a=np.load(path); valid=a['paired']; ids=a['indices'][valid]; p=a['prediction'][:,valid]
        actual=y[ids+6]; delta=actual-y[ids]; error=p-actual
        block=(z['time'][ids]-z['time'][a['indices'][0]])//7200; block=block.astype(int); nblocks=int(block.max()+1)
        draws=rng.integers(0,nblocks,size=(2000,nblocks)); summary={}
        for name,mask,loss in [('mae',np.ones(len(ids),dtype=bool),abs(error)),('mse',np.ones(len(ids),dtype=bool),error**2),
            ('flat_mse',abs(delta)<.2,error**2),('large_mae',abs(delta)>.5,abs(error))]:
            counts=np.bincount(block[mask],minlength=nblocks)
            sums=np.array([np.bincount(block[mask],weights=loss[j,mask],minlength=nblocks) for j in [0,1]])
            sampled_counts=counts[draws].sum(axis=1); assert (sampled_counts>0).all()
            sample=sums[:,draws].sum(axis=2)/sampled_counts
            change=sample[1]/sample[0]-1; observed=sums.sum(axis=1)/counts.sum()
            summary[name]=dict(relative_change=float(observed[1]/observed[0]-1),block_interval95=np.quantile(change,[.025,.975]).tolist())
        results.append(dict(fold=fold,block_seconds=7200,blocks=nblocks,paired_origins=len(ids),metrics=summary))
    (O/'block_uncertainty.json').write_text(json.dumps(dict(repetitions=2000,seed=20260928,results=results,
        limitation='Descriptive seen-month intervals. Does not account for selection bias, dependence beyond block or cross-month regime shift.'),indent=2),encoding='utf-8')
    print(json.dumps(results))
if __name__=='__main__': main()
