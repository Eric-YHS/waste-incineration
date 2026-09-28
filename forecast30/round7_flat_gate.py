"""Causal flat-probability routing fitted and selected before forward evaluation."""
import json, argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score,brier_score_loss
import joblib

B=Path(__file__).resolve().parent; O=B/'round7'; O.mkdir(exist_ok=True)
def metrics(d,p):
    e=p-d; flat=abs(d)<.2; large=abs(d)>.5
    return dict(n=len(d),mae=float(abs(e).mean()),mse=float(np.mean(e**2)),p95=float(np.quantile(abs(e),.95)),
        flat_mse=float(np.mean(e[flat]**2)),flat_n=int(flat.sum()),flat_false_movement=float(np.mean(abs(p[flat])>.2)),
        large_mae=float(abs(e[large]).mean()),large_n=int(large.sum()),large_direction=float(np.mean(np.sign(d[large])==np.sign(p[large]))))
def allowed(base,new):
    return new['flat_mse']<=.8*base['flat_mse'] and new['mse']<=base['mse'] and new['mae']<=base['mae'] and new['large_mae']<=1.02*base['large_mae']
def difference(a,k):
    r=a-np.roll(a,k); r[:k]=np.nan; return r
def past_features(z):
    y=z['y'].astype('float64'); cols=[difference(y,k) for k in [1,3,6,12]]
    past=pd.Series(y).rolling(13,min_periods=13)
    cols.extend([past.max().to_numpy()-past.min().to_numpy(),past.std(ddof=0).to_numpy()])
    for name in ['汽包压力','过热蒸汽集箱蒸汽压力']:
        a=z['values'][:,list(z['names']).index(name)].astype('float64')
        cols.extend([difference(a,k) for k in [3,6]])
    return np.column_stack(cols)
def classifier(family):
    if family=='logistic': return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=42))
    return HistGradientBoostingClassifier(max_leaf_nodes=4,max_iter=100,min_samples_leaf=200,l2_regularization=10,learning_rate=.05,early_stopping=False,random_state=42)
def main(seed):
    with np.load(B/'data.npz') as a: z={k:a[k] for k in a.files}
    y=z['y'].astype('float64'); t=z['time']; h=past_features(z); report=[]
    core=[i for i,n in enumerate(z['names']) if '温度' not in n]
    quality_ok=pd.Series(z['missing'][:,core].any(axis=1)).rolling(67,min_periods=67).max().eq(0).to_numpy()
    # Changing every future process observation leaves all earlier feature rows unchanged.
    cut=len(y)//2; future={k:v.copy() for k,v in z.items()}; future['y'][cut:]+=1000; future['values'][cut:]+=1000
    assert np.allclose(h[:cut],past_features(future)[:cut],equal_nan=True)
    folds=json.loads((B/'round3_protocol.json').read_text())['folds']
    for fold in folds:
        name=fold['name']; a=np.load(B/'round5'/f'pressure_invariant_{name}_{seed}_predictions.npz')
        vi=a['tune_indices']; ti=a['indices']; vp=a['tune_prediction'].astype('float64')-y[vi]; tp=a['prediction'].astype('float64')-y[ti]
        vd=y[vi+6]-y[vi]; td=y[ti+6]-y[ti]; vx=np.column_stack([vp,abs(vp),h[vi]]); tx=np.column_stack([tp,abs(tp),h[ti]])
        start=int(np.datetime64(fold['train_end'],'s').astype('int64')); end=int(np.datetime64(fold['tune_end'],'s').astype('int64')); split=(start+end)//2
        fit=(t[vi]+30<split)&(vi%6==0)&quality_ok[vi]; choice=t[vi]>=split
        assert (t[vi[fit]]+30<split).all() and (t[vi]+30<end).all() and (t[ti]>=end).all()
        baseline=metrics(vd[choice],vp[choice]); candidates=[]
        for family in ['logistic','tree']:
            model=classifier(family); model.fit(vx[fit],(abs(vd[fit])<.2).astype(int))
            prob=model.predict_proba(vx[choice])[:,1]; prob=np.where(quality_ok[vi[choice]],prob,0)
            auc=float(roc_auc_score(abs(vd[choice])<.2,prob)); brier=float(brier_score_loss(abs(vd[choice])<.2,prob))
            for alpha in [0,.25,.5,.75,1]:
                pred=vp[choice]*(1-alpha*prob); m=metrics(vd[choice],pred)
                candidates.append(dict(family=family,alpha=alpha,metrics=m,admissible=allowed(baseline,m),flat_auc=auc,flat_brier=brier))
        passing=[r for r in candidates if r['admissible']]
        selected=min(passing,key=lambda r:r['metrics']['mse']) if passing else dict(family='none',alpha=0)
        pred=tp.copy(); prob=np.zeros(len(tp))
        if selected['alpha']:
            fit_all=(vi%6==0)&quality_ok[vi]; model=classifier(selected['family']); model.fit(vx[fit_all],(abs(vd[fit_all])<.2).astype(int))
            prob=np.where(quality_ok[ti],model.predict_proba(tx)[:,1],0); pred=tp*(1-selected['alpha']*prob)
            joblib.dump(model,O/f'gate_{name}_{seed}.joblib')
        base=metrics(td,tp); final=metrics(td,pred)
        r=dict(fold=name,seed=seed,n_fit=int(fit.sum()),n_choice=int(choice.sum()),validation_baseline=baseline,validation_candidates=candidates,
            selected=selected,evaluation_baseline=base,evaluation=final,passes_forward_gate=allowed(base,final),future_isolation=True)
        report.append(r); np.savez_compressed(O/f'gate_{name}_{seed}_predictions.npz',indices=ti,delta=pred,prob_flat=prob,baseline_delta=tp)
        print(json.dumps(dict(fold=name,selected=selected,baseline=base,evaluation=final)),flush=True)
    (O/f'results_{seed}.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,default=42); main(p.parse_args().seed)
