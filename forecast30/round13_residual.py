import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from round7_flat_gate import metrics,allowed,past_features
B=Path(__file__).resolve().parent; O=B/'round13'; O.mkdir(exist_ok=True)

def regressor(kind):
    if kind=='ridge': return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=100))
    return HistGradientBoostingRegressor(max_leaf_nodes=4,max_iter=100,learning_rate=.05,min_samples_leaf=200,l2_regularization=10,early_stopping=False,random_state=42)

def fit_model(kind,x,r,d,weight):
    m=regressor(kind); w=np.where(abs(d)<.2,weight,1.)
    m.fit(x,r,**({'ridge__sample_weight':w} if kind=='ridge' else {'sample_weight':w}))
    return m

def correct(p,r,alpha,mode):
    if mode=='shrink': change=-np.sign(p)*np.clip(-np.sign(p)*r,0,abs(p))
    else: change=np.clip(r,-.5,.5)
    return p+alpha*change

def main(extra=None,out=None):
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
    for fold in json.loads((B/'round3_protocol.json').read_text())['folds']:
        f=fold['name']; models={}
        for kind,directory,config in [('tf','round9','small_transformer'),('tcn','round5','pressure_invariant')]:
            models[kind]=[dict(np.load(B/directory/f'{config}_{f}_{s}_predictions.npz')) for s in [42,123]]
        vi=models['tf'][0]['tune_indices']; ti=models['tf'][0]['indices']; data={}
        for phase,ids,key in [('v',vi,'tune_prediction'),('t',ti,'prediction')]:
            ds={}
            for kind,pair in models.items():
                for a in pair: assert np.array_equal(a['tune_indices' if phase=='v' else 'indices'],ids)
                ds[kind]=np.stack([a[key].astype('float64')-y[ids] for a in pair])
            p=ds['tf'].mean(0); c=ds['tcn'].mean(0)
            x=np.column_stack([p,abs(p),c,abs(c),p-c,h[ids],abs(ds['tf'][0]-ds['tf'][1]),abs(ds['tcn'][0]-ds['tcn'][1])])
            data[phase]=(p,c,x,y[ids+6]-y[ids])
        vp,vc,vx,vd=data['v']; tp,tc,tx,td=data['t']
        start=int(np.datetime64(fold['train_end'],'s').astype('int64')); end=int(np.datetime64(fold['tune_end'],'s').astype('int64')); split=(start+end)//2
        fit=(t[vi]+30<split)&(vi%6==0)&ok[vi]; choice=t[vi]>=split
        assert (t[vi]+30<end).all() and (t[ti]>=end).all()
        base=metrics(vd[choice],vc[choice]); options=[]
        for kind in ['ridge','tree']:
            for weight in [1,2]:
                m=fit_model(kind,vx[fit],vd[fit]-vp[fit],vd[fit],weight)
                residual=np.where(ok[vi[choice]],m.predict(vx[choice]),0)
                for mode in ['shrink','signed']:
                    for alpha in [0,.25,.5,1]:
                        score=metrics(vd[choice],correct(vp[choice],residual,alpha,mode))
                        options.append(dict(kind=kind,weight=weight,mode=mode,alpha=alpha,metrics=score,admissible=allowed(base,score)))
        good=[o for o in options if o['admissible']]; selected=min(good,key=lambda o:o['metrics']['mse']) if good else None
        pred=tc.copy()
        if selected:
            fit_all=(vi%6==0)&ok[vi]; s=selected
            m=fit_model(s['kind'],vx[fit_all],vd[fit_all]-vp[fit_all],vd[fit_all],s['weight'])
            r=np.where(ok[ti],m.predict(tx),0); pred=correct(tp,r,s['alpha'],s['mode']); joblib.dump(m,O/f'{f}.joblib')
        baseline=metrics(td,tc); evaluation=metrics(td,pred)
        row=dict(fold=f,validation_baseline=base,options=options,selected=selected,baseline=baseline,evaluation=evaluation,passes_joint_gate=allowed(baseline,evaluation))
        rows.append(row); np.savez_compressed(O/f'{f}_predictions.npz',indices=ti,delta=pred,baseline=tc)
        print(json.dumps({k:v for k,v in row.items() if k!='options'}),flush=True)
    (O/'results.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
if __name__=='__main__': main()
