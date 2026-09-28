"""Explicit safety fallback; evaluates the full stress grid without dropping difficult points."""
import argparse,json
import numpy as np
import torch
from round3_train import B,Data,epoch_seconds,MLP,Hybrid,TCN,metrics

def ar_features(history):
    base=history[:,-1:]
    cols=[history[:,[-1-k for k in list(range(1,13))+[18,24,36,60]]]-base]
    for w in [6,12,24,60]: cols.append(history[:,-w:].mean(axis=1,keepdims=True)-base)
    cols.append(history[:,-12:].std(axis=1,keepdims=True))
    return np.concatenate(cols,axis=1)
def fit_ar(y,ids):
    f=ar_features(y[ids[:,None]+np.arange(-60,1)[None,:]])
    mean=f.mean(0); std=np.maximum(f.std(0),.001); a=(f-mean)/std
    a=np.column_stack([a,np.ones(len(a))]).astype('float64'); delta=y[ids+6]-y[ids]
    penalty=np.eye(a.shape[1])*100; penalty[-1,-1]=0
    coef=np.linalg.solve(a.T@a+penalty,a.T@delta)
    return dict(mean=mean,std=std,coef=coef)
def ar_predict(y,ids,params):
    f=ar_features(y[ids[:,None]+np.arange(-60,1)[None,:]])
    a=(f-params['mean'])/params['std']
    return y[ids]+a@params['coef'][:-1]+params['coef'][-1]

def bad_channels(x,data,jumps):
    n=data.n; ps=data.pressures
    bad=(x[:,:,-n:]>0).any(dim=1)
    bad[:,0]=False
    bad[:,ps]|=jumps[:,ps]>data.jump_t[ps]
    pressure=x[:,-13:,ps]
    frozen=((pressure.max(dim=1).values-pressure.min(dim=1).values)<1e-6).all(dim=1)
    flow=x[:,-13:,0]*data.std_t[0]
    frozen&=(flow.max(dim=1).values-flow.min(dim=1).values)>.3
    bad[:,ps]|=frozen[:,None]
    return bad

def main(config,seed,release=False):
    torch.set_num_threads(2); z=np.load(B/'data.npz'); y=z['y']; t=z['time']; eligible=z['valid']&z['normal']&(np.arange(len(t))>=69)
    rows=[]; out=B/'round3'; proto=json.loads((B/'round3_protocol.json').read_text())
    folds=proto['folds'] if not release else [dict(name='release',train_end='2026-08-21',tune_end='2026-08-26',eval_end='2026-08-31T00:00:01')]
    for fold in folds:
        stem=f'{config}_{fold["name"]}_{seed}'; cp=torch.load(out/(stem+'.pt'),map_location='cpu')
        cut=epoch_seconds(fold['train_end']); tr=np.flatnonzero(eligible&(t+30<cut)&(np.arange(len(t))%3==0))
        ids=np.load(out/(stem+'_predictions.npz'))['indices']; channels=np.array([i for i,n in enumerate(z['names']) if '温度' not in n])
        data=Data(z,channels,cut,True); model=(MLP(72) if config=='rates_mlp12' else Hybrid(72) if config=='rates_hybrid12' else TCN(72)).cuda().eval(); model.load_state_dict(cp['state_dict'])
        ar=fit_ar(y,tr); np.savez(out/(stem+'_fallback.npz'),**ar)
        np.savez(out/(stem+'_guard_parameters.npz'),jump_threshold=data.jump_threshold)
        for attack in ['clean','missing_pressure','frozen_pressure','spike_pressure','missing_all_aux','bias_pressure','delay5','delay10']:
            ix=ids if attack=='clean' else ids[::12]; preds=[]; flags=[]; soft_preds=[]; counts=[]
            with torch.no_grad():
                for k in range(0,len(ix),1024):
                    ii=torch.as_tensor(ix[k:k+1024],device='cuda'); x,used,jumps=data.batch(ii,attack,return_diagnostics=True)
                    preds.append(y[used.cpu().numpy()]+model(x).cpu().numpy()*cp['scale'])
                    bad=bad_channels(x,data,jumps); counts.append(bad.sum(dim=1).cpu().numpy())
                    clean_x,_=data.batch(ii,attack,forced_missing=bad)
                    soft_preds.append(y[used.cpu().numpy()]+model(clean_x).cpu().numpy()*cp['scale'])
            pred=np.concatenate(preds); count=np.concatenate(counts); fallback=ar_predict(y,ix,ar)
            guarded=np.where(count>2,fallback,np.where(count>0,np.concatenate(soft_preds),pred))
            if attack.startswith('delay'):
                # Report rejection explicitly; do not make invalid fresh-target claims.
                row=dict(fold=fold['name'],attack=attack,coverage=0.,status='unavailable_stale',raw_model=metrics(y[ix+6],pred))
            else:
                row=dict(fold=fold['name'],attack=attack,coverage=1.,degraded_fraction=float(((count>0)&(count<=2)).mean()),fallback_fraction=float((count>2).mean()),raw_model=metrics(y[ix+6],pred),guarded=metrics(y[ix+6],guarded),fallback_only=metrics(y[ix+6],fallback))
                if attack=='clean': np.savez_compressed(out/(stem+'_guarded_v3.npz'),indices=ix,prediction=guarded,bad_channel_count=count)
            rows.append(row)
    suffix='_release' if release else ''
    (out/f'{config}_{seed}_guard_v3{suffix}.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print(json.dumps(rows),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--config',required=True); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--release',action='store_true'); a=ap.parse_args(); main(a.config,a.seed,a.release)
