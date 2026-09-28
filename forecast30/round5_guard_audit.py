"""Paired guarded evaluation, including offset onset and drift, with fixed scenarios."""
import argparse,json
import numpy as np
import torch
from round3_train import B,Data,TCN,epoch_seconds,metrics
from round3_guard import bad_channels,fit_ar,ar_predict
from round5_train import core_dataset,Model,transform,PRESSURE_NAMES

SCENARIOS=['clean','bias_positive','bias_negative','bias_drum_only','bias_header_only',
           'step_60s','ramp_330s','missing_pressure','frozen_pressure','spike_pressure','missing_all_aux']

def features(data,ids,attack):
    v=data.v[ids[:,None]+data.offset[None,:]].clone(); m=data.m[ids[:,None]+data.offset[None,:]].clone()
    ps=data.pressures
    if attack.startswith('bias_'):
        chans=ps[:1] if attack=='bias_drum_only' else ps[1:] if attack=='bias_header_only' else ps
        for c in chans: v[:,:,c]+=( -2 if attack=='bias_negative' else 2)*data.std_t[c]
    elif attack=='step_60s':
        for c in ps: v[:,-13:,c]+=2*data.std_t[c]
    elif attack=='ramp_330s':
        for c in ps: v[:,:,c]+=torch.linspace(0,2,67,device='cuda')[None,:]*data.std_t[c]
    elif attack=='missing_pressure':
        v[:,:,ps]=data.med_t[ps]; m[:,:,ps]=1
    elif attack=='missing_all_aux':
        v[:,:,1:]=data.med_t[1:]; m[:,:,1:]=1
    elif attack=='frozen_pressure':
        for c in ps: v[:,-13:,c]=v[:,-13:-12,c].clone()
    elif attack=='spike_pressure':
        for c in ps: v[:,-1,c]+=10*data.std_t[c]
    return v,m

def encode(data,v,m):
    cur=v[:,6:]; fs=[((cur-data.mean_t)/data.std_t).clamp(-10,10),((cur-v[:,-1:])/data.rates_t[2]).clamp(-10,10)]
    for k,lag in enumerate([1,3,6]): fs.append(((cur-v[:,6-lag:67-lag])/data.rates_t[k]).clamp(-10,10))
    fs.append(m[:,6:]); jumps=((cur-v[:,5:66])/data.rates_t[0]).abs().amax(dim=1)
    return torch.cat(fs,dim=-1),jumps

def main(seed,release=False,full_clean=False):
    torch.set_num_threads(2); z=core_dataset(); t=z['time']; y=z['y']; out=B/'round5'; rows=[]
    folds=([dict(name='release',train_end='2026-08-21',tune_end='2026-08-26',eval_end='2026-08-31T00:00:01')] if release else json.loads((B/'round3_protocol.json').read_text())['folds'])
    for fold in folds:
        data=Data(z,np.arange(12),epoch_seconds(fold['train_end']),True)
        valid=z['valid']&z['normal']&(np.arange(len(t))>=69)
        tr=np.flatnonzero(valid&(t+30<epoch_seconds(fold['train_end']))&(np.arange(len(t))%3==0))
        ids=np.flatnonzero(valid&(t>=epoch_seconds(fold['tune_end']))&(t+30<epoch_seconds(fold['eval_end'])))[::1 if full_clean else 12]
        ar=fit_ar(y,tr); fb=ar_predict(y,ids,ar)
        ps=[i for i,n in enumerate(data.names) if n in PRESSURE_NAMES]
        for config in (['retained','pressure_invariant'] if release else ['retained','control12','pressure_invariant']):
            stem=f'rates_tcn12_{fold["name"]}_{seed}' if config=='retained' else f'{config}_{fold["name"]}_{seed}'
            directory=B/'round3' if config=='retained' else out
            cp=torch.load(directory/(stem+'.pt'),map_location='cpu',weights_only=False)
            model=(TCN(72) if config=='retained' else Model(72,config)).cuda().eval(); model.load_state_dict(cp['state_dict'])
            np.savez(out/(stem+'_fallback.npz'),**ar)
            np.savez(out/(stem+'_guard_parameters.npz'),jump_threshold=data.jump_threshold)
            clean=None
            for attack in (['clean'] if full_clean else SCENARIOS):
                raw=[]; guarded=[]; counts=[]
                with torch.no_grad():
                    for k in range(0,len(ids),512):
                        ii=torch.tensor(ids[k:k+512],device='cuda'); v,m=features(data,ii,attack); x,jumps=encode(data,v,m)
                        bad=bad_channels(x,data,jumps); count=bad.sum(dim=1).cpu().numpy(); counts.extend(count)
                        xx=transform(x.clone(),12,config,ps); p=model(xx); p=p if config=='retained' else p[0]
                        pred=y[ii.cpu().numpy()]+p.cpu().numpy(); raw.extend(pred)
                        r,c=torch.where(bad); v[r,:,c]=data.med_t[c,None]; m[r,:,c]=1
                        x,_=encode(data,v,m); pp=model(transform(x,12,config,ps)); pp=pp if config=='retained' else pp[0]
                        soft=y[ii.cpu().numpy()]+pp.cpu().numpy()
                        guarded.extend(np.where(count>2,fb[k:k+len(ii)],np.where(count>0,soft,pred)))
                raw=np.array(raw); guarded=np.array(guarded); counts=np.array(counts)
                if clean is None: clean=raw.copy()
                rows.append(dict(fold=fold['name'],config=config,seed=seed,attack=attack,raw=metrics(y[ids+6],raw),guarded=metrics(y[ids+6],guarded),
                    max_prediction_change=float(abs(raw-clean).max()),degraded_fraction=float(((counts>0)&(counts<=2)).mean()),fallback_fraction=float((counts>2).mean()),coverage=1.))
                extra='_full_clean' if full_clean else ''
                np.savez_compressed(out/f'audit_{config}_{fold["name"]}_{seed}_{attack}{extra}.npz',indices=ids,prediction=guarded,raw=raw)
            print(json.dumps(dict(fold=fold['name'],config=config,seed=seed,done=True)),flush=True)
    suffix=('_release' if release else '')+('_full_clean' if full_clean else '')
    (out/f'guard_audit_{seed}{suffix}.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,default=42); p.add_argument('--release',action='store_true'); p.add_argument('--full-clean',action='store_true'); a=p.parse_args(); main(a.seed,a.release,a.full_clean)
