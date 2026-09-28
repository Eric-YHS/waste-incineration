"""Chronological rolling validation, fixed-hyperparameter baselines, delay stress test."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,FunctionTransformer
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

BASE=Path(__file__).resolve().parent
def scores(y,p):
    e=np.asarray(y)-np.asarray(p)
    return dict(n=len(e),mae=float(np.mean(abs(e))),rmse=float(np.sqrt(np.mean(e**2))),
        p95=float(np.quantile(abs(e),.95)),within_05=float(np.mean(abs(e)<=.5)),within_1=float(np.mean(abs(e)<=1)))

def make_features(v,missing,names):
    d=pd.DataFrame(v,columns=names)
    f={}
    for c in d:
        for lag in [0,1,2,3,6,12,24,60]: f[f'{c}@lag{lag}']=d[c].shift(lag)
        for w in [6,12,60]: f[f'{c}@mean{w}']=d[c].rolling(w).mean()
        for lag in [1,6,12]: f[f'{c}@diff{lag}']=d[c].diff(lag)
        f[f'{c}@missing']=missing[:,list(names).index(c)]
    return pd.DataFrame(f).astype('float32')

def main():
    z=np.load(BASE/'data.npz'); dates=pd.to_datetime(z['time'],unit='s'); y=pd.Series(z['y'])
    target=y.shift(-6).to_numpy(); current=y.to_numpy()
    eligible=z['valid']&z['normal']; X=make_features(z['values'],z['missing'],z['names'])
    single=[c for c in X if c.startswith(str(z['names'][0])+'@')]
    folds=[('early','2026-08-11','2026-08-11','2026-08-14'),
           ('pre_shutdown','2026-08-14','2026-08-14','2026-08-17'),
           ('validation','2026-08-21','2026-08-21','2026-08-26'),
           ('seen_holdout','2026-08-21','2026-08-26','2026-08-31 00:00:01')]
    rows=[]; daily=[]; preds={}; models={}
    for fold,cut,start,end in folds:
        tr=eligible&((dates+pd.Timedelta(seconds=30))<pd.Timestamp(cut))&(np.arange(len(y))%3==0)
        te=eligible&(dates>=pd.Timestamp(start))&((dates+pd.Timedelta(seconds=30))<pd.Timestamp(end))
        for name in ['persistence','trend','ridge_y','ridge_multi','ridge_multi_clip','ridge_no_temperature','gbdt_multi']:
            xx=X[single] if name=='ridge_y' else X
            if name=='ridge_no_temperature': xx=X[[c for c in X if '温度' not in c]]
            if name=='persistence': p=current[te]
            elif name=='trend': p=(y+2*(y-y.shift(3))).to_numpy()[te]
            else:
                key=(cut,name)
                if key not in models:
                    if name in ['ridge_multi_clip','ridge_no_temperature']:
                        m=make_pipeline(SimpleImputer(),StandardScaler(),FunctionTransformer(np.clip,kw_args={'a_min':-8,'a_max':8}),Ridge(alpha=100))
                    else:
                        m=make_pipeline(SimpleImputer(),StandardScaler(),Ridge(alpha=100)) if name.startswith('ridge') else HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,l2_regularization=10,learning_rate=.05,early_stopping=False,random_state=42)
                    m.fit(xx.loc[tr],target[tr]-current[tr]); models[key]=m
                m=models[key]; p=current[te]+m.predict(xx.loc[te])
            row=dict(fold=fold,model=name,n_train=int(tr.sum()),**scores(target[te],p))
            moving=abs(target[te]-current[te])>1
            row['movement_gt1']=scores(target[te][moving],p[moving]) if moving.any() else None
            rows.append(row); print(json.dumps(row),flush=True)
            temp=pd.DataFrame({'y':target[te],'p':p},index=dates[te])
            for day,g in temp.groupby(temp.index.date): daily.append(dict(fold=fold,model=name,date=str(day),**scores(g.y,g.p)))
            if fold=='seen_holdout': preds[name]=p
        if fold=='seen_holdout':
            np.savez_compressed(BASE/'cpu_predictions.npz',indices=np.flatnonzero(te),**preds)
    # Evaluate a deployable availability gate: no forecasts for low-flow/history-invalid origins.
    end_model=models[('2026-08-21','gbdt_multi')]
    joblib.dump(dict(model=end_model,features=list(X.columns),names=list(z['names']),unit='t/h',horizon=30,gate_min_flow=60),BASE/'gbdt_candidate.joblib')
    joblib.dump(dict(model=models[('2026-08-21','ridge_multi_clip')],features=list(X.columns),names=list(z['names']),unit='t/h',horizon=30,gate_min_flow=60),BASE/'ridge_candidate.joblib')
    joblib.dump(dict(model=models[('2026-08-21','ridge_no_temperature')],features=[c for c in X if '温度' not in c],names=[n for n in z['names'] if '温度' not in n],unit='t/h',horizon=30,gate_min_flow=60),BASE/'ridge_12signal_candidate.joblib')
    latency=[]
    for lag in [0,1,2,3]:
        xx=X.shift(lag); base=y.shift(lag).to_numpy()
        ok=eligible&pd.Series(eligible).shift(lag,fill_value=False).to_numpy()&np.isfinite(base)
        tr=ok&((dates+pd.Timedelta(seconds=30))<pd.Timestamp('2026-08-21'))&(np.arange(len(y))%3==0)
        te=ok&(dates>=pd.Timestamp('2026-08-21'))&((dates+pd.Timedelta(seconds=30))<pd.Timestamp('2026-08-26'))
        model=make_pipeline(SimpleImputer(),StandardScaler(),Ridge(alpha=100))
        model.fit(xx.loc[tr],target[tr]-base[tr]); p=base[te]+model.predict(xx.loc[te])
        latency.append(dict(input_delay_seconds=lag*5,**scores(target[te],p)))
    (BASE/'cpu_metrics.json').write_text(json.dumps(dict(results=rows,daily=daily,latency_validation=latency),indent=2),encoding='utf-8')
    (BASE/'feature_names.json').write_text(json.dumps(list(X.columns),ensure_ascii=False,indent=2),encoding='utf-8')
    print('DONE',flush=True)
if __name__=='__main__': main()
