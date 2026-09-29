"""Historical trend and small multivariate baselines, same four-horizon origins."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,FunctionTransformer
from sklearn.linear_model import Ridge
import joblib
from multihorizon_common import B,HORIZONS,PRESSURES,load_data,split,folds,evaluate,selection_score

def features(z):
    d=pd.DataFrame(z['values'],columns=z['names']); f={}
    for c in d:
        if c not in PRESSURES: f[c+'@current']=d[c]
        for lag in [1,3,6,12,24,36,60,120,240]: f[c+'@diff'+str(lag)]=d[c]-d[c].shift(lag)
        for width in [12,60,240]:
            f[c+'@mean_relative'+str(width)]=d[c].rolling(width).mean()-d[c]
        f[c+'@missing']=z['missing'][:,list(z['names']).index(c)]
    return pd.DataFrame(f).to_numpy(dtype='float32')

def main():
    out=B/'round23'; out.mkdir(exist_ok=True); z=load_data(); X=features(z); rows=[]
    Xy=features(dict(values=z['values'][:,:1],missing=z['missing'][:,:1],names=z['names'][:1]))
    rolling_mean=pd.Series(z['y']).rolling(241,min_periods=241).mean().to_numpy()
    for fold in folds():
        target,tr,va,te,cut=split(z,fold); scales=np.maximum(target[tr].std(axis=0),.1)
        # One fixed regularization value; all imputing and scaling fit on training only.
        model=make_pipeline(SimpleImputer(),StandardScaler(),FunctionTransformer(np.clip,kw_args={'a_min':-8,'a_max':8}),Ridge(alpha=100))
        model.fit(X[tr],target[tr]); pred=model.predict(X[te]); tune=model.predict(X[va])
        target_model=make_pipeline(SimpleImputer(),StandardScaler(),FunctionTransformer(np.clip,kw_args={'a_min':-8,'a_max':8}),Ridge(alpha=100))
        target_model.fit(Xy[tr],target[tr]); target_pred=target_model.predict(Xy[te])
        past=z['y'][te]-z['y'][te-12]
        majority=np.where((target[tr]>0).sum(axis=0)>=(target[tr]<0).sum(axis=0),1.,-1.)
        methods=dict(persistence=np.zeros_like(pred),past60_trend=past[:,None]*(HORIZONS[None,:]/60),
                     train_majority_sign=np.broadcast_to(majority,pred.shape),ridge=pred,ridge_target_only=target_pred,
                     training_mean=np.broadcast_to((float(z['y'][tr].mean())-z['y'][te])[:,None],pred.shape))
        # If a historical mean is unavailable, explicitly use persistence for that origin.
        historical=np.where(np.isfinite(rolling_mean[te]),rolling_mean[te]-z['y'][te],0.)
        methods['past20min_mean']=np.broadcast_to(historical[:,None],pred.shape)
        result=dict(fold=fold,n_train=len(tr),n_validation=len(va),n_evaluation=len(te),
                    models={k:evaluate(z,te,v,target) for k,v in methods.items()},ridge_validation=evaluate(z,va,tune,target),
                    note='Majority sign is a direction-only baseline; +/-1 magnitudes are arbitrary, not a fitted flow forecast.')
        rows.append(result); print(json.dumps(result),flush=True)
        np.savez_compressed(out/('baselines_'+fold['name']+'.npz'),indices=te,tune_indices=va,ridge_tune=tune,**methods)
        joblib.dump(model,out/('ridge_'+fold['name']+'.joblib'))
    (out/'baselines.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print('DONE',flush=True)

if __name__=='__main__': main()
