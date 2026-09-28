"""Fixed equal-weight seed ensemble, with chronological gate selection."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from round7_flat_gate import past_features,classifier,metrics,allowed
from round10_transformer_gate import apply
B=Path(__file__).resolve().parent; O=B/'round11'; O.mkdir(exist_ok=True)

def main(extra=None,out=None,folds=None):
    global O
    if out is not None:
        O=Path(out); O.mkdir(exist_ok=True)
    with np.load(B/'data.npz') as a: z={k:a[k] for k in a.files}
    y=z['y'].astype('float64'); t=z['time']; h=past_features(z); rows=[]
    core=[i for i,n in enumerate(z['names']) if '温度' not in n]
    ok=pd.Series(z['missing'][:,core].any(axis=1)).rolling(67,min_periods=67).max().eq(0).to_numpy()
    if extra is not None:
        assert len(extra)==len(y)
        h=np.column_stack([h,extra]); ok=ok&np.isfinite(extra).all(axis=1)
    for fold in (folds if folds is not None else json.loads((B/'round3_protocol.json').read_text())['folds']):
        f=fold['name']; models={}
        for kind,directory,config in [('tf','round9','small_transformer'),('tcn','round5','pressure_invariant')]:
            models[kind]=[dict(np.load(B/'round21'/'canonical'/f'{config}_{f}_{seed}_predictions.npz')) for seed in [777,2026]]
        vi=models['tf'][0]['tune_indices']; ti=models['tf'][0]['indices']
        for pair in models.values():
            for a in pair:
                assert np.array_equal(vi,a['tune_indices']) and np.array_equal(ti,a['indices'])
        delta={}
        for split,ids,key in [('v',vi,'tune_prediction'),('t',ti,'prediction')]:
            for kind,pair in models.items(): delta[split+kind]=np.stack([a[key].astype('float64')-y[ids] for a in pair])
        vp=delta['vtf'].mean(0); tp=delta['ttf'].mean(0); vc=delta['vtcn'].mean(0); tc=delta['ttcn'].mean(0)
        vp=.5*vp+.5*vc; tp=.5*tp+.5*tc
        vd=y[vi+6]-y[vi]; td=y[ti+6]-y[ti]
        def features(p,c,ids,s):
            return np.column_stack([p,abs(p),c,abs(c),p-c,h[ids],abs(np.diff(delta[s+'tf'],axis=0)[0]),abs(np.diff(delta[s+'tcn'],axis=0)[0])])
        vx=features(vp,vc,vi,'v'); tx=features(tp,tc,ti,'t')
        start=int(np.datetime64(fold['train_end'],'s').astype('int64')); end=int(np.datetime64(fold['tune_end'],'s').astype('int64')); split=(start+end)//2
        fit=(t[vi]+30<split)&(vi%6==0)&ok[vi]; choice=t[vi]>=split
        assert (t[vi]+30<end).all() and (t[ti]>=end).all()
        base=metrics(vd[choice],vc[choice]); options=[]
        for family in ['logistic','tree']:
            model=classifier(family); model.fit(vx[fit],(abs(vd[fit])<.2).astype(int))
            prob=np.where(ok[vi[choice]],model.predict_proba(vx[choice])[:,1],0)
            for mode in ['full','small_only']:
                for alpha in [0,.25,.5,.75,1]:
                    m=metrics(vd[choice],apply(vp[choice],prob,alpha,mode))
                    options.append(dict(family=family,mode=mode,alpha=alpha,metrics=m,admissible=allowed(base,m)))
        good=[r for r in options if r['admissible']]; selected=min(good,key=lambda r:r['metrics']['mse']) if good else None
        pred=tc.copy()
        if selected:
            fit_all=(vi%6==0)&ok[vi]; model=classifier(selected['family']); model.fit(vx[fit_all],(abs(vd[fit_all])<.2).astype(int))
            prob=np.where(ok[ti],model.predict_proba(tx)[:,1],0); pred=apply(tp,prob,selected['alpha'],selected['mode'])
            joblib.dump(model,O/f'gate_{f}.joblib')
        baseline=metrics(td,tc); original=metrics(td,delta['ttcn'][0]); evaluation=metrics(td,pred)
        diagnostics={}
        for kind in ['tf','tcn']:
            a=delta['t'+kind]; flat=abs(td)<.2
            diagnostics[kind]=dict(seed_error_correlation=float(np.corrcoef(a[0]-td,a[1]-td)[0,1]),
                flat_seed_disagreement_rmse=float(np.sqrt(np.mean((a[0,flat]-a[1,flat])**2))),
                seed_metrics=[metrics(td,p) for p in a],ensemble=metrics(td,a.mean(0)))
        row=dict(fold=f,selected=selected,validation_baseline=base,validation_options=options,baseline=baseline,original_baseline=original,evaluation=evaluation,
            passes_joint_gate=allowed(baseline,evaluation),passes_original_gate=allowed(original,evaluation),diagnostics=diagnostics)
        rows.append(row); np.savez_compressed(O/f'{f}_predictions.npz',indices=ti,delta=pred,baseline=tc)
        print(json.dumps({k:v for k,v in row.items() if k not in ['validation_options','diagnostics']}),flush=True)
    (O/'results.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
if __name__=='__main__': main()
