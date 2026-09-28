"""Regularized baselines with the same available signal groups and chronological tuning."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
import argparse,copy,json,time
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from round4_train import dataset
from round3_train import B,epoch_seconds,metrics

LAGS=[1,3,6,12,36,60]
def raw_features(z,ids):
    v=z['values']; current=v[ids]
    return np.concatenate([current]+[current-v[ids-lag] for lag in LAGS]+[z['missing'][ids]],axis=1)

def save(method,config,fold,model,prep,z,tr,va,te,xtrain,xval,xtest,history,started):
    y=z['y']; truth=np.roll(y,-6)
    pv=y[va]+model.predict(xval); pt=y[te]+model.predict(xtest)
    sample=np.arange(0,len(tr),4); ptr=y[tr[sample]]+model.predict(xtrain[sample])
    moving=abs(truth[te]-y[te])>1
    daily=[]
    for day in np.unique(z['time'][te]//86400):
        ix=z['time'][te]//86400==day
        daily.append(dict(date=str(np.datetime64(int(day),'D')),**metrics(truth[te][ix],pt[ix])))
    result=dict(config=config,method=method,fold=fold,n_train=len(tr),n_features=xtrain.shape[1],
        train_sample=metrics(truth[tr[sample]],ptr),tune=metrics(truth[va],pv),evaluation=metrics(truth[te],pt),
        movement_gt1=metrics(truth[te][moving],pt[moving]),daily=daily,history=history,
        elapsed_seconds=time.time()-started,selected_params=model.get_params())
    stem=B/'round4'/f'{method}_{config}_{fold["name"]}_42'
    stem.with_suffix('.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    joblib.dump(dict(model=model,preprocessing=prep,config=config,lags=LAGS),stem.with_suffix('.joblib'))
    np.savez_compressed(str(stem)+'_predictions.npz',indices=te,prediction=pt,tune_indices=va,tune_prediction=pv)
    print('RESULT '+json.dumps(dict(method=method,config=config,fold=fold['name'],evaluation=result['evaluation'])),flush=True)

def main(config):
    z=dataset(config); t=z['time']; y=z['y']; truth=np.roll(y,-6); dy=truth-y
    eligible=z['valid']&z['normal']&(np.arange(len(t))>=69)
    for fold in json.loads((B/'round3_protocol.json').read_text())['folds']:
        cut=epoch_seconds(fold['train_end']); vend=epoch_seconds(fold['tune_end']); tend=epoch_seconds(fold['eval_end'])
        tr=np.flatnonzero(eligible&(t+30<cut)&(np.arange(len(t))%3==0))
        va=np.flatnonzero(eligible&(t>=cut)&(t+30<vend)); te=np.flatnonzero(eligible&(t>=vend)&(t+30<tend))
        xt=raw_features(z,tr); xv=raw_features(z,va); xe=raw_features(z,te)
        median=np.nanmedian(xt,axis=0); median=np.where(np.isfinite(median),median,0)
        xt=np.where(np.isfinite(xt),xt,median); mean=xt.mean(0); std=np.maximum(xt.std(0),1e-4)
        def transform(x): return np.clip((np.where(np.isfinite(x),x,median)-mean)/std,-10,10).astype('float32')
        xt=transform(xt); xv=transform(xv); xe=transform(xe)
        prep=dict(median=median,mean=mean,std=std)
        started=time.time(); best=float('inf'); history=[]
        for alpha in [100,1000,10000]:
            model=Ridge(alpha=alpha).fit(xt,dy[tr]); mae=float(np.abs(model.predict(xv)-dy[va]).mean())
            history.append(dict(alpha=alpha,tune_mae=mae))
            if mae<best: best=mae; chosen=model
        save('ridge',config,fold,chosen,prep,z,tr,va,te,xt,xv,xe,history,started)
        started=time.time(); best=float('inf'); history=[]
        for leaves in [12,24]:
            model=HistGradientBoostingRegressor(learning_rate=.05,max_leaf_nodes=leaves,
                min_samples_leaf=200,l2_regularization=10,early_stopping=False,warm_start=True,random_state=42)
            for it in [100,200,300]:
                model.set_params(max_iter=it); model.fit(xt,dy[tr]); mae=float(np.abs(model.predict(xv)-dy[va]).mean())
                history.append(dict(leaves=leaves,iterations=it,tune_mae=mae))
                if mae<best: best=mae; chosen=copy.deepcopy(model)
                print(json.dumps(dict(config=config,fold=fold['name'],leaves=leaves,iterations=it,tune_mae=mae)),flush=True)
        save('tree',config,fold,chosen,prep,z,tr,va,te,xt,xv,xe,history,started)
    print('DONE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); a=p.parse_args()
    with threadpool_limits(limits=2): main(a.config)
