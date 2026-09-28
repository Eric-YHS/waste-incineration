"""Validation-only soft-threshold choice; no future-regime routing."""
from pathlib import Path
import json
import numpy as np
B=Path(__file__).resolve().parent
def score(d,p):
    e=p-d
    return dict(n=len(d),mae=float(abs(e).mean()),mse=float(np.mean(e**2)),p95=float(np.quantile(abs(e),.95)),
        mse_ratio=float(np.mean(e**2)/np.mean(d**2)),large_change_mae=float(abs(e[abs(d)>1]).mean()))
def main():
    out=B/'round6'; out.mkdir(exist_ok=True); y=np.load(B/'data.npz')['y'].astype('float64'); rows=[]
    for seed in [42,123]:
        for f in ['early','pre_shutdown','post_shutdown']:
            a=np.load(B/'round5'/f'pressure_invariant_{f}_{seed}_predictions.npz'); vi=a['tune_indices']; ti=a['indices']
            vd=y[vi+6]-y[vi]; vp=a['tune_prediction']-y[vi]; td=y[ti+6]-y[ti]; tp=a['prediction']-y[ti]
            shrink=lambda p,tau:np.sign(p)*np.maximum(abs(p)-tau,0)
            options=[dict(tau=tau,**score(vd,shrink(vp,tau))) for tau in [0,.02,.05,.1]]
            selected=min(options,key=lambda r:r['mse'])['tau']; pred=shrink(tp,selected)
            rows.append(dict(fold=f,seed=seed,selected_tau=selected,tuning_options=options,baseline=score(td,tp),evaluation=score(td,pred)))
    (out/'shrinkage.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print(json.dumps([dict(fold=r['fold'],seed=r['seed'],tau=r['selected_tau'],baseline=r['baseline']['mse'],mse=r['evaluation']['mse']) for r in rows]))
if __name__=='__main__': main()
