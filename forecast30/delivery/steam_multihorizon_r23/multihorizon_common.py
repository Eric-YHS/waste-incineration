"""Causal availability, purged splits and honest metrics for expert horizons."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

B=Path(__file__).resolve().parent
HORIZONS=np.array([60,120,180,300])
PRESSURES=['汽包压力','过热蒸汽集箱蒸汽压力','锅炉给水压力']

def load_data():
    with np.load(B/'data.npz') as z:
        ch=np.array([i for i,n in enumerate(z['names']) if '温度' not in n])
        data={k:z[k] for k in ['y','time']}
        data.update(values=z['values'][:,ch],missing=z['missing'][:,ch],names=z['names'][ch])
    assert np.all(np.diff(data['time'])==5)
    return data

def labels_and_available(z):
    y=z['y'].astype('float64'); n=len(y)
    target=np.full((n,len(HORIZONS)),np.nan)
    for k,h in enumerate(HORIZONS): target[:-h//5,k]=y[h//5:]-y[:-h//5]
    # Availability depends on past raw target, not old valid (which includes future).
    observed=np.isfinite(y)&(z['missing'][:,0]==0)
    available=pd.Series(observed).rolling(61,min_periods=61).sum().eq(61).to_numpy()
    available &= pd.Series(y).rolling(61,min_periods=61).min().ge(60).to_numpy()
    available &= np.arange(n)>=246
    return target,available

def folds(): return json.loads((B/'round3_protocol.json').read_text())['folds']

def split(z,fold):
    target,available=labels_and_available(z)
    t=z['time']; cut=int(np.datetime64(fold['train_end'],'s').astype('int64'))
    vend=int(np.datetime64(fold['tune_end'],'s').astype('int64'))
    end=int(np.datetime64(fold['eval_end'],'s').astype('int64'))
    eligible=available&np.isfinite(target).all(axis=1)
    tr=np.flatnonzero(eligible&(t+300<cut)&(np.arange(len(t))%3==0))
    va=np.flatnonzero(eligible&(t>=cut)&(t+300<vend))
    te=np.flatnonzero(eligible&(t>=vend)&(t+300<end))
    assert t[tr].max()+300<cut and t[va].max()+300<vend and t[te].max()+300<end
    return target,tr,va,te,cut

def metric(d,p,past=None):
    d=np.asarray(d); p=np.asarray(p); assert np.isfinite(d).all() and np.isfinite(p).all()
    e=p-d; nz=d!=0; up=d>0; down=d<0; large=abs(d)>.5
    match=np.sign(d)==np.sign(p)
    mean=lambda a: float(np.mean(a)) if len(a) else None
    result=dict(n=len(d),mae=mean(abs(e)),rmse=float(np.sqrt(np.mean(e**2))),p95=float(np.quantile(abs(e),.95)),
                direction_all=mean(match),direction_nonzero=mean(match[nz]),zero_n=int((~nz).sum()),
                direction_balanced=float((match[up].mean()+match[down].mean())/2) if up.any() and down.any() else None,
                up_recall=mean(match[up]),down_recall=mean(match[down]),large_n=int(large.sum()),direction_large=mean(match[large]))
    if past is not None:
        reversal=(d*past<0)&(abs(d)>.2)&(abs(past)>.2)
        result.update(reversal_n=int(reversal.sum()),reversal_direction=mean(match[reversal]),reversal_mae=mean(abs(e[reversal])))
    return result

def evaluate(z,ids,pred,target):
    past=z['y'][ids]-z['y'][ids-12]
    return {str(h):metric(target[ids,k],pred[:,k],past) for k,h in enumerate(HORIZONS)}

def selection_score(target,pred,scales):
    scores=[metric(target[:,k],pred[:,k]) for k in range(len(HORIZONS))]
    return float(np.mean([s['direction_balanced'] for s in scores])),float(np.mean(abs(pred-target)/scales))
