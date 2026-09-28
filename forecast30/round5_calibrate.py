"""Small, strictly horizon-aligned residual corrections with chronological selection."""
import argparse,json
import numpy as np
from sklearn.linear_model import Ridge
from round3_train import B,epoch_seconds,metrics
from round5_train import core_dataset

def lag(x,k):
    out=np.full_like(x,np.nan,dtype='float64'); out[k:]=x[:-k]; return out
def mean_past(x,width):
    finite=np.isfinite(x); total=np.r_[0,np.cumsum(np.where(finite,x,0.),dtype='float64')]
    count=np.r_[0,np.cumsum(finite,dtype='int64')]; idx=np.arange(len(x)); start=np.maximum(0,idx-width+1)
    den=count[idx+1]-count[start]; num=total[idx+1]-total[start]
    return np.divide(num,den,out=np.full(len(x),np.nan),where=den>=int(np.ceil(.8*width)))

def features(z,base,extra=None):
    y=z['y'].astype('float64'); v=z['values'].astype('float64')
    residual=y-lag(base,6)  # At t, the forecast made at t-30s has just matured.
    feedback=np.column_stack([residual,lag(residual,6),lag(residual,12),mean_past(residual,12),mean_past(residual,60),base-y])
    process=[]; names=[]
    for c,ls in [(0,[3,6,12]),(1,[3,6,12]),(3,[3,6,12]),(4,[6]),(2,[6])]:
        for k in ls: process.append(v[:,c]-lag(v[:,c],k)); names.append(f'{z["names"][c]}_difference_{k*5}s')
    process.append((v[:,1]-v[:,3])-lag(v[:,1]-v[:,3],6)); names.append('drum_header_gap_difference_30s')
    result={'feedback':feedback,'process':np.column_stack([feedback]+process)}
    if extra is not None: result['expanded']=np.column_stack([result['process'],extra])
    return result,residual,names

def ewma(residual,base,half_life):
    alpha=1-np.exp(-np.log(2)*5/half_life); out=np.zeros(len(base)); state=0.
    for i in range(len(base)):
        if not np.isfinite(base[i]): state=0.; continue
        if np.isfinite(residual[i]): state=(1-alpha)*state+alpha*np.clip(residual[i],-1.,1.)
        out[i]=np.clip(state,-.25,.25)
    return out

def fit_ridge(x,y,ids,alpha):
    med=np.nanmedian(x[ids],axis=0); med=np.where(np.isfinite(med),med,0.)
    data=np.where(np.isfinite(x[ids]),x[ids],med); mean=data.mean(0); std=np.maximum(data.std(0),1e-4)
    model=Ridge(alpha=alpha).fit(np.clip((data-mean)/std,-10,10),y[ids])
    return dict(median=med,mean=mean,std=std,coef=model.coef_,intercept=np.array(model.intercept_))
def apply_ridge(x,p):
    complete=np.isfinite(x).all(axis=1)
    xx=np.clip((np.where(np.isfinite(x),x,p['median'])-p['mean'])/p['std'],-10,10)
    return np.where(complete,np.clip(xx@p['coef']+p['intercept'],-.25,.25),0.)

def run(config,seed,z,fold):
    out=B/'round5'; base=np.load(out/f'cache_{config}_{fold["name"]}_{seed}.npz')['prediction'].astype('float64')
    t=z['time']; y=z['y'].astype('float64'); truth=np.roll(y,-6); truth[-6:]=np.nan
    start=epoch_seconds(fold['train_end']); stop=epoch_seconds(fold['tune_end']); end=epoch_seconds(fold['eval_end']); middle=start+(stop-start)//2
    score=np.isfinite(base)&np.isfinite(truth)&z['normal']; sparse=np.arange(len(t))%6==0
    fit=np.flatnonzero(score&(t>=start)&(t+30<middle)&sparse)
    choose=np.flatnonzero(score&(t>=middle)&(t+30<stop))
    fullfit=np.flatnonzero(score&(t>=start)&(t+30<stop)&sparse)
    te=np.flatnonzero(score&(t>=stop)&(t+30<end))
    extra=np.load(B/'round4'/'features.npz')['values'][:,6:]
    xx,residual,feature_names=features(z,base,extra); correction_target=truth-base
    trials=[]; predictions={'uncorrected':base}; parameters={}
    best=float('inf')
    for half in [60,300,900]:
        c=ewma(residual,base,half); error=float(np.abs(base[choose]+c[choose]-truth[choose]).mean())
        trials.append(dict(method='ewma',half_life=half,choice_mae=error))
        if error<best: best=error; selected=half; selected_c=c
    predictions['ewma']=base+selected_c; parameters['ewma']=dict(half_life=selected,bound=.25)
    for family,x in xx.items():
        best=float('inf')
        for alpha in [100,1000,10000]:
            p=fit_ridge(x,correction_target,fit,alpha); c=apply_ridge(x,p)
            error=float(np.abs(base[choose]+c[choose]-truth[choose]).mean())
            trials.append(dict(method=family,alpha=alpha,choice_mae=error))
            if error<best: best=error; selected=alpha
        # Final calibration uses only the full earlier tuning interval, never evaluation labels.
        p=fit_ridge(x,correction_target,fullfit,selected); predictions[family]=base+apply_ridge(x,p)
        parameters[family]=dict(alpha=selected,n_features=x.shape[1],bound=.25)
        np.savez(out/f'calibration_{config}_{fold["name"]}_{seed}_{family}.npz',**p)
    scores={}
    for method,p in predictions.items():
        moving=abs(truth[te]-y[te])>1
        daily=[]
        for day in np.unique(t[te]//86400):
            ix=t[te]//86400==day; daily.append(dict(date=str(np.datetime64(int(day),'D')),**metrics(truth[te][ix],p[te][ix])))
        scores[method]=dict(evaluation=metrics(truth[te],p[te]),movement_gt1=metrics(truth[te][moving],p[te][moving]),daily=daily)
    # Altering future observations/predictions must not alter earlier correction features.
    k=int(te[len(te)//2]); zz=dict(z); zz['y']=z['y'].copy(); zz['values']=z['values'].copy()
    zz['y'][k+1:]+=100; zz['values'][k+1:]+=100; bb=base.copy(); bb[k+1:]+=100
    changed,_,_=features(zz,bb,extra)
    for name in xx: np.testing.assert_allclose(xx[name][:k+1],changed[name][:k+1],equal_nan=True)
    result=dict(config=config,seed=seed,fold=fold,calibration_fit=len(fullfit),scores=scores,parameters=parameters,trials=trials,
        causal_test='PASS future perturbation does not change earlier features',process_feature_names=feature_names,
        note='Only matured frozen-base forecast errors enter current features. Ridge coefficients fixed after earlier calibration, not fitted on evaluation labels. This is adaptive input feedback, not online gradient updates.')
    (out/f'calibration_{config}_{fold["name"]}_{seed}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    np.savez_compressed(out/f'calibration_{config}_{fold["name"]}_{seed}_predictions.npz',indices=te,**{m:p[te] for m,p in predictions.items()})
    print(json.dumps(dict(config=config,fold=fold['name'],seed=seed,mae={m:s['evaluation']['mae'] for m,s in scores.items()})),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',default='retained'); p.add_argument('--seed',type=int,default=42); a=p.parse_args()
    z=core_dataset()
    for f in json.loads((B/'round3_protocol.json').read_text())['folds']: run(a.config,a.seed,z,f)
    print('DONE',flush=True)
