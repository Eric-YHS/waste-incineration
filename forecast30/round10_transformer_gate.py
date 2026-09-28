import json,argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from round7_flat_gate import past_features,classifier,metrics,allowed
B=Path(__file__).resolve().parent; O=B/'round10'; O.mkdir(exist_ok=True)
def apply(p,prob,alpha,mode):
    limiter=np.clip(1-abs(p)/.5,0,1) if mode=='small_only' else 1
    return p*(1-alpha*prob*limiter)
def main(seed=42):
    with np.load(B/'data.npz') as a: z={k:a[k] for k in a.files}
    y=z['y'].astype('float64'); t=z['time']; h=past_features(z); rows=[]
    core=[i for i,n in enumerate(z['names']) if '温度' not in n]
    ok=pd.Series(z['missing'][:,core].any(axis=1)).rolling(67,min_periods=67).max().eq(0).to_numpy()
    for fold in json.loads((B/'round3_protocol.json').read_text())['folds']:
        f=fold['name']; a=np.load(B/'round9'/f'small_transformer_{f}_{seed}_predictions.npz'); b=np.load(B/'round5'/f'pressure_invariant_{f}_{seed}_predictions.npz')
        vi=a['tune_indices']; ti=a['indices']; assert np.array_equal(vi,b['tune_indices']) and np.array_equal(ti,b['indices'])
        vp=a['tune_prediction'].astype('float64')-y[vi]; tp=a['prediction'].astype('float64')-y[ti]
        vc=b['tune_prediction'].astype('float64')-y[vi]; tc=b['prediction'].astype('float64')-y[ti]; vd=y[vi+6]-y[vi]; td=y[ti+6]-y[ti]
        vx=np.column_stack([vp,abs(vp),vc,abs(vc),vp-vc,h[vi]]); tx=np.column_stack([tp,abs(tp),tc,abs(tc),tp-tc,h[ti]])
        start=int(np.datetime64(fold['train_end'],'s').astype('int64')); end=int(np.datetime64(fold['tune_end'],'s').astype('int64')); split=(start+end)//2
        fit=(t[vi]+30<split)&(vi%6==0)&ok[vi]; choice=t[vi]>=split
        assert (t[vi[fit]]+30<split).all() and (t[vi]+30<end).all()
        base=metrics(vd[choice],vc[choice]); options=[]
        for family in ['logistic','tree']:
            model=classifier(family); model.fit(vx[fit],(abs(vd[fit])<.2).astype(int)); prob=np.where(ok[vi[choice]],model.predict_proba(vx[choice])[:,1],0)
            for mode in ['full','small_only']:
                for alpha in [0,.25,.5,.75,1]:
                    pred=apply(vp[choice],prob,alpha,mode); m=metrics(vd[choice],pred)
                    options.append(dict(family=family,mode=mode,alpha=alpha,metrics=m,admissible=allowed(base,m)))
        good=[r for r in options if r['admissible']]; selected=min(good,key=lambda r:r['metrics']['mse']) if good else None
        pred=tc.copy()
        if selected:
            fit_all=(vi%6==0)&ok[vi]; model=classifier(selected['family']); model.fit(vx[fit_all],(abs(vd[fit_all])<.2).astype(int))
            prob=np.where(ok[ti],model.predict_proba(tx)[:,1],0); pred=apply(tp,prob,selected['alpha'],selected['mode'])
            joblib.dump(model,O/f'gate_{f}_{seed}.joblib')
        baseline=metrics(td,tc); evaluation=metrics(td,pred)
        rows.append(dict(fold=f,seed=seed,validation_baseline=base,validation_options=options,selected=selected,evaluation_baseline=baseline,evaluation=evaluation,transformer_raw=metrics(td,tp),passes_joint_gate=allowed(baseline,evaluation)))
        np.savez_compressed(O/f'{f}_{seed}_predictions.npz',indices=ti,delta=pred,baseline=tc)
        print(json.dumps(dict(fold=f,selected=selected,baseline=baseline,evaluation=evaluation)),flush=True)
    (O/f'results_{seed}.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,default=42); main(p.parse_args().seed)
