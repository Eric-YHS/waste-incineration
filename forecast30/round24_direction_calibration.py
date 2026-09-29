"""Bounded validation-only test of stable sign bias; no evaluation data read."""
import json
import numpy as np
from multihorizon_common import B,HORIZONS,load_data,labels_and_available,metric,folds

def fit_threshold(delta,pred):
    mask=delta!=0; y=delta[mask]>0; p=pred[mask]; order=np.argsort(p); p=p[order]; y=y[order]
    pos=np.r_[0,np.cumsum(y)]; neg=np.r_[0,np.cumsum(~y)]
    assert pos[-1]>0 and neg[-1]>0
    cuts=np.r_[0,np.flatnonzero(p[1:]>p[:-1])+1,len(p)]
    thresholds=np.r_[p[0]-1e-6,(p[cuts[1:-1]-1]+p[cuts[1:-1]])/2,p[-1]+1e-6]
    score=.5*((pos[-1]-pos[cuts])/pos[-1]+neg[cuts]/neg[-1])
    best=np.flatnonzero(score>=score.max()-1e-12)
    at=best[np.argmin(abs(thresholds[best]))]
    return float(thresholds[at])

def main():
    out=B/'round24'; out.mkdir(exist_ok=True); z=load_data(); target,_=labels_and_available(z)
    release=json.loads((B/'round23/release_selection.json').read_text()); config=release['selected']['config']; rows=[]
    for fold in folds()+[release['release_fold']]:
        with np.load(B/'round23'/f'{config}_{fold["name"]}_42_predictions.npz') as a:
            ids=a['tune_indices']; prediction=a['tune_prediction_delta'].astype(float)
        # Purge the maximum forecast horizon between fit and confirmation halves.
        mid=(int(np.datetime64(fold['train_end'],'s').astype('int64'))+int(np.datetime64(fold['tune_end'],'s').astype('int64')))//2
        fit=z['time'][ids]+300<mid; confirm=z['time'][ids]>=mid; shifts=[]; horizons={}
        for k,h in enumerate(HORIZONS):
            threshold=fit_threshold(target[ids[fit],k],prediction[fit,k])
            before=metric(target[ids[confirm],k],prediction[confirm,k]); after=metric(target[ids[confirm],k],prediction[confirm,k]-threshold)
            accepted=after['direction_balanced']>=before['direction_balanced']+.005 and after['mae']<=before['mae']*1.05
            shifts.append(threshold if accepted else 0.)
            horizons[str(h)]=dict(proposed_threshold=threshold,accepted=accepted,before=before,after=after)
        rows.append(dict(fold=fold,fit_n=int(fit.sum()),confirmation_n=int(confirm.sum()),shifts=shifts,horizons=horizons))
    result=dict(rule='Fit one sign threshold per horizon on first validation half; purged labels; retain that exact threshold only if second-half balanced direction improves >=0.5 percentage points and MAE worsens <=5%. Internal screening, not enterprise threshold. No refit, no evaluation data read.',rows=rows)
    (out/'validation_only.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps([dict(fold=r['fold']['name'],shifts=r['shifts'],gains={h:round((s['after']['direction_balanced']-s['before']['direction_balanced'])*100,3) for h,s in r['horizons'].items()}) for r in rows]))

if __name__=='__main__': main()
