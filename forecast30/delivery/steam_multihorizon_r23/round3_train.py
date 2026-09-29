"""Locked chronological development experiments, causal features and explicit fault injection."""
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from train_sequence import TCN

B=Path(__file__).resolve().parent
class MLP(nn.Module):
    def __init__(self,n):
        super().__init__(); self.lags=[0,1,2,3,4,5,6,8,10,12,18,24,36,60]
        self.net=nn.Sequential(nn.Linear(n*len(self.lags),128),nn.ReLU(),nn.Dropout(.1),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1))
    def forward(self,x): return self.net(x[:,[-1-i for i in self.lags]].flatten(1)).squeeze(-1)
class Hybrid(nn.Module):
    def __init__(self,n):
        super().__init__(); self.tcn=TCN(n); self.skip=nn.Linear(n*7,1)
        nn.init.zeros_(self.skip.weight); nn.init.zeros_(self.skip.bias)
    def forward(self,x): return self.tcn(x)+self.skip(x[:,[-1,-2,-3,-4,-7,-13,-25]].flatten(1)).squeeze(-1)

def metrics(y,p):
    e=p-y; ae=abs(e)
    return dict(n=len(e),mae=float(ae.mean()),rmse=float(np.sqrt((e**2).mean())),bias=float(e.mean()),
        p95=float(np.quantile(ae,.95)),p99=float(np.quantile(ae,.99)),max=float(ae.max()),
        within_02=float((ae<=.2).mean()),within_05=float((ae<=.5).mean()),within_1=float((ae<=1).mean()))
def epoch_seconds(s): return int(np.datetime64(s,'s').astype('int64'))

class Data:
    def __init__(self,z,channels,cut,engineered):
        self.channels=channels; self.names=z['names'][channels]; self.n=len(channels); self.engineered=engineered
        v=z['values'][:,channels].copy(); valid=(z['time']<cut)&z['normal']; self.y=z['y']; self.t=z['time']
        self.med=np.nanmedian(v[valid],axis=0); self.mean=np.nanmean(v[valid],axis=0); self.std=np.maximum(np.nanstd(v[valid],axis=0),.001)
        v=np.where(np.isfinite(v),v,self.med).astype('float32')
        ds=[]
        for lag in [1,3,6]: ds.append(np.maximum(np.std((v[lag:]-v[:-lag])[valid[lag:]&valid[:-lag]],axis=0),.001))
        self.rates=np.array(ds)
        step=np.abs((v[1:]-v[:-1])/self.rates[0]); step_ok=valid[1:]&valid[:-1]
        self.jump_threshold=np.maximum(8.,1.1*np.quantile(step[step_ok],.9999,axis=0)).astype('float32')
        self.jump_t=torch.tensor(self.jump_threshold,device='cuda')
        self.v=torch.tensor(v,device='cuda'); self.m=torch.tensor(z['missing'][:,channels],device='cuda')
        self.med_t=torch.tensor(self.med,device='cuda'); self.mean_t=torch.tensor(self.mean,device='cuda'); self.std_t=torch.tensor(self.std,device='cuda'); self.rates_t=torch.tensor(self.rates,device='cuda')
        self.offset=torch.arange(-66,1,device='cuda'); self.pressures=[i for i,n in enumerate(self.names) if n in ['汽包压力','过热蒸汽集箱蒸汽压力']]
    def batch(self,ids,attack=None,augment=False,forced_missing=None,return_diagnostics=False):
        lag={'delay5':1,'delay10':2}.get(attack,0); ids=ids-lag
        pos=ids[:,None]+self.offset[None,:]; v=self.v[pos].clone(); m=self.m[pos].clone()
        if attack=='missing_pressure':
            v[:,:,self.pressures]=self.med_t[self.pressures]; m[:,:,self.pressures]=1
        if attack=='missing_all_aux':
            v[:,:,1:]=self.med_t[1:]; m[:,:,1:]=1
        if attack=='bias_pressure':
            for c in self.pressures: v[:,:,c]+=2*self.std_t[c]
        if attack=='frozen_pressure':
            for c in self.pressures: v[:,-13:,c]=v[:,-13:-12,c].clone()
        if attack=='spike_pressure':
            for c in self.pressures: v[:,-1,c]+=10*self.std_t[c]
        if forced_missing is not None:
            rows,chans=torch.where(forced_missing)
            v[rows,:,chans]=self.med_t[chans,None]; m[rows,:,chans]=1
        if augment:
            # Realizable signal dropout: recompute all derived features from changed signals.
            selected=torch.rand(len(ids),device='cuda')<.15
            rows=torch.where(selected)[0]; chans=torch.randint(1,self.n,(len(rows),),device='cuda')
            v[rows,:,chans]=self.med_t[chans,None]; m[rows,:,chans]=1
        # v contains 6 extra past observations so every rate uses only past values.
        current=v[:,6:]; absolute=torch.clamp((current-self.mean_t)/self.std_t,-10,10)
        relative=torch.clamp((current-v[:,-1:])/self.rates_t[2],-10,10)
        fs=[absolute,relative]
        if self.engineered:
            for k,lag in enumerate([1,3,6]): fs.append(torch.clamp((current-v[:,6-lag:67-lag])/self.rates_t[k],-10,10))
        fs.append(m[:,6:])
        if return_diagnostics:
            jumps=torch.abs((current-v[:,5:66])/self.rates_t[0]).amax(dim=1)
            return torch.cat(fs,dim=-1),ids,jumps
        return torch.cat(fs,dim=-1),ids
    def save(self,path):
        np.savez(path,channels=self.channels,names=self.names,median=self.med,mean=self.mean,std=self.std,rates=self.rates,engineered=self.engineered)

def run(config,fold,seed,z,out,max_epochs_override=None):
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    t=z['time']; y=z['y']; truth=np.roll(y,-6); cut=epoch_seconds(fold['train_end']); tune_end=epoch_seconds(fold['tune_end']); eval_end=epoch_seconds(fold['eval_end'])
    eligible=z['valid']&z['normal']&(np.arange(len(t))>=69)
    tr=np.flatnonzero(eligible&(t+30<cut)&(np.arange(len(t))%3==0))
    va=np.flatnonzero(eligible&(t>=cut)&(t+30<tune_end))
    te=np.flatnonzero(eligible&(t>=tune_end)&(t+30<eval_end))
    control=config in ['control_tcn15','long_control_tcn15']; channels=np.arange(len(z['names'])) if control else np.array([i for i,n in enumerate(z['names']) if '温度' not in n])
    engineered=not control and config!='robust_tcn12'
    data=Data(z,channels,cut,engineered); n=len(channels)*(6 if engineered else 3)
    model=(MLP(n) if config=='rates_mlp12' else Hybrid(n) if config=='rates_hybrid12' else TCN(n)).cuda()
    delta=truth-y; scale=max(float(np.std(delta[tr])),.1) if control else 1.
    labels=torch.tensor(np.nan_to_num(delta/scale),device='cuda')
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=0 if control else .0001)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(optim,mode='min',factor=.5,patience=3,min_lr=.00002)
    def predict(ids,attack=None):
        model.eval(); parts=[]
        with torch.no_grad():
            for a in range(0,len(ids),1024):
                ii=torch.as_tensor(ids[a:a+1024],device='cuda'); x,used=data.batch(ii,attack=attack)
                parts.append(y[used.cpu().numpy()]+model(x).cpu().numpy()*scale)
        return np.concatenate(parts)
    best=np.inf; state=None; history=[]; stale=0; started=time.time()
    short_control=config=='control_tcn15'
    epochs=max_epochs_override or (12 if short_control else 60)
    for ep in range(1,epochs+1):
        model.train(); order=np.random.permutation(tr); losses=[]
        for a in range(0,len(order),512):
            ii=torch.as_tensor(order[a:a+512],device='cuda'); x,_=data.batch(ii,augment=not control)
            optim.zero_grad(); pred=model(x)
            loss=nn.functional.mse_loss(pred,labels[ii]) if control else nn.functional.smooth_l1_loss(pred,labels[ii],beta=.1)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1); optim.step(); losses.append(float(loss.detach()))
        pv=predict(va); mae=float(abs(pv-truth[va]).mean()); sched.step(mae) if not short_control else None
        history.append(dict(epoch=ep,train_loss=float(np.mean(losses)),tune_mae=mae,lr=optim.param_groups[0]['lr']))
        if mae<best-1e-5: best=mae; state=copy.deepcopy(model.state_dict()); best_ep=ep; stale=0
        else: stale+=1
        if ep%5==0: print(json.dumps(dict(config=config,fold=fold['name'],seed=seed,epoch=ep,tune_mae=mae,seconds=round(time.time()-started,1))),flush=True)
        if stale>=(3 if short_control else 8): break
    model.load_state_dict(state); pv=predict(va); pt=predict(te); baseline=y[te]
    bands=float(np.quantile(abs(pv-truth[va]),.9)); scores=metrics(truth[te],pt)
    moving=abs(truth[te]-y[te])>1
    daily=[]
    for day in np.unique(t[te]//86400):
        ix=t[te]//86400==day; daily.append(dict(date=str(np.datetime64(int(day),'D')),**metrics(truth[te][ix],pt[ix])))
    result=dict(config=config,fold=fold['name'],seed=seed,n_train=len(tr),best_epoch=best_ep,tune=metrics(truth[va],pv),evaluation=scores,
        persistence=metrics(truth[te],baseline),movement_gt1=metrics(truth[te][moving],pt[moving]) if moving.any() else None,
        daily=daily,interval90=dict(half_width=bands,coverage=float((abs(pt-truth[te])<=bands).mean())),history=history,stress=[],elapsed_seconds=time.time()-started)
    ids=te[::12]
    for attack in ['clean','missing_pressure','frozen_pressure','spike_pressure','delay5','delay10']:
        pp=predict(ids,attack); result['stress'].append(dict(attack=attack,**metrics(truth[ids],pp)))
    stem=f'{config}_{fold["name"]}_{seed}'
    torch.save(dict(state_dict={k:v.cpu() for k,v in state.items()},config=config,seed=seed,fold=fold,input_channels=n,scale=scale),out/(stem+'.pt'))
    data.save(out/(stem+'_scaler.npz'))
    np.savez_compressed(out/(stem+'_predictions.npz'),indices=te,prediction=pt,tune_indices=va,tune_prediction=pv)
    (out/(stem+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('RESULT '+json.dumps({k:result[k] for k in ['config','fold','seed','best_epoch','evaluation','stress']}),flush=True)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--config',required=True); ap.add_argument('--seed',type=int,default=42); args=ap.parse_args()
    torch.set_num_threads(2); z=np.load(B/'data.npz'); proto=json.loads((B/'round3_protocol.json').read_text())
    out=B/'round3'; out.mkdir(exist_ok=True)
    for f in proto['folds']: run(args.config,f,args.seed,z,out)
    print('DONE',flush=True)
