"""Portable CPU implementation of the fixed round3 training recipe.

Used when the remote transfer is slow. Does not modify round3 artifacts.
"""
import argparse,copy,json,time
import numpy as np
import torch
from round4_train import dataset
from round3_train import B,metrics,epoch_seconds
from train_sequence import TCN

class CPUData:
    def __init__(self,z,cut):
        self.names=z['names']; self.n=len(self.names)
        v=z['values'].copy(); fit=(z['time']<cut)&z['normal']
        self.med=np.nanmedian(v[fit],axis=0); self.mean=np.nanmean(v[fit],axis=0)
        self.std=np.maximum(np.nanstd(v[fit],axis=0),.001)
        v=np.where(np.isfinite(v),v,self.med).astype('float32')
        self.rates=np.array([np.maximum(np.std((v[lag:]-v[:-lag])[fit[lag:]&fit[:-lag]],axis=0),.001) for lag in [1,3,6]])
        self.v=torch.tensor(v); self.m=torch.tensor(z['missing'])
        self.med_t=torch.tensor(self.med); self.mean_t=torch.tensor(self.mean); self.std_t=torch.tensor(self.std); self.rates_t=torch.tensor(self.rates)
        self.offset=torch.arange(-66,1)
        self.pressures=[i for i,n in enumerate(self.names) if n in ['汽包压力','过热蒸汽集箱蒸汽压力']]
    def batch(self,ids,augment=False,attack=None):
        lag={'delay5':1,'delay10':2}.get(attack,0); ids=ids-lag
        pos=ids[:,None]+self.offset[None,:]; v=self.v[pos].clone(); m=self.m[pos].clone()
        if attack in ['missing_pressure','missing_added']:
            channels=self.pressures if attack=='missing_pressure' else list(range(12,self.n))
            v[:,:,channels]=self.med_t[channels]; m[:,:,channels]=1
        if attack=='frozen_pressure':
            for c in self.pressures: v[:,-13:,c]=v[:,-13:-12,c].clone()
        if attack=='spike_pressure':
            for c in self.pressures: v[:,-1,c]+=10*self.std_t[c]
        if augment:
            rows=torch.where(torch.rand(len(ids))<.15)[0]; chans=torch.randint(1,self.n,(len(rows),))
            v[rows,:,chans]=self.med_t[chans,None]; m[rows,:,chans]=1
        cur=v[:,6:]
        fs=[torch.clamp((cur-self.mean_t)/self.std_t,-10,10),torch.clamp((cur-v[:,-1:])/self.rates_t[2],-10,10)]
        for k,lag in enumerate([1,3,6]): fs.append(torch.clamp((cur-v[:,6-lag:67-lag])/self.rates_t[k],-10,10))
        return torch.cat(fs+[m[:,6:]],dim=-1),ids

def run(config,fold,seed,z):
    out=B/'round4'; torch.manual_seed(seed); np.random.seed(seed)
    t=z['time']; y=z['y']; truth=np.roll(y,-6); cut=epoch_seconds(fold['train_end'])
    vend=epoch_seconds(fold['tune_end']); tend=epoch_seconds(fold['eval_end'])
    eligible=z['valid']&z['normal']&(np.arange(len(t))>=69)
    tr=np.flatnonzero(eligible&(t+30<cut)&(np.arange(len(t))%3==0))
    va=np.flatnonzero(eligible&(t>=cut)&(t+30<vend)); te=np.flatnonzero(eligible&(t>=vend)&(t+30<tend))
    data=CPUData(z,cut); model=TCN(data.n*6)
    labels=torch.tensor(np.nan_to_num(truth-y))
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(optim,mode='min',factor=.5,patience=3,min_lr=.00002)
    def predict(ids,attack=None):
        model.eval(); pp=[]
        with torch.no_grad():
            for a in range(0,len(ids),1024):
                x,used=data.batch(torch.as_tensor(ids[a:a+1024]),attack=attack)
                pp.append(y[used.numpy()]+model(x).numpy())
        return np.concatenate(pp)
    started=time.time(); best=float('inf'); stale=0; history=[]
    for ep in range(1,61):
        model.train(); order=np.random.permutation(tr); losses=[]
        for a in range(0,len(order),512):
            ii=torch.as_tensor(order[a:a+512]); x,_=data.batch(ii,augment=True)
            optim.zero_grad(); loss=torch.nn.functional.smooth_l1_loss(model(x),labels[ii],beta=.1)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1); optim.step(); losses.append(float(loss.detach()))
        pv=predict(va); mae=float(abs(pv-truth[va]).mean()); sched.step(mae)
        history.append(dict(epoch=ep,train_loss=float(np.mean(losses)),tune_mae=mae,lr=optim.param_groups[0]['lr']))
        if mae<best-1e-5: best=mae; state=copy.deepcopy(model.state_dict()); best_ep=ep; stale=0
        else: stale+=1
        print(json.dumps(dict(config=config,fold=fold['name'],epoch=ep,tune_mae=mae,seconds=round(time.time()-started,1))),flush=True)
        if stale>=8: break
    model.load_state_dict(state); pv=predict(va); pt=predict(te); tr_sample=tr[::4]; train_p=predict(tr_sample)
    moving=abs(truth[te]-y[te])>1; daily=[]; block=[]
    for day in np.unique(t[te]//86400):
        ix=t[te]//86400==day; daily.append(dict(date=str(np.datetime64(int(day),'D')),**metrics(truth[te][ix],pt[ix])))
    for b in np.unique(t[te]//21600):
        ix=t[te]//21600==b; block.append(dict(block=int(b),n=int(ix.sum()),mae=float(abs(truth[te][ix]-pt[ix]).mean())))
    stress=[]
    for attack in ['clean','missing_pressure','frozen_pressure','spike_pressure','missing_added','delay5','delay10']:
        pp=predict(te[::12],attack); stress.append(dict(attack=attack,**metrics(truth[te[::12]],pp)))
    result=dict(config=config,fold=fold,seed=seed,device='cpu',torch_version=torch.__version__,n_train=len(tr),best_epoch=best_ep,
        parameters=sum(p.numel() for p in model.parameters()),train_sample=metrics(truth[tr_sample],train_p),tune=metrics(truth[va],pv),
        evaluation=metrics(truth[te],pt),movement_gt1=metrics(truth[te][moving],pt[moving]),daily=daily,blocks=block,
        history=history,stress=stress,elapsed_seconds=time.time()-started)
    stem=f'{config}_{fold["name"]}_{seed}'
    torch.save(dict(state_dict=model.state_dict(),config=config,seed=seed,fold=fold,input_channels=data.n*6,scale=1),out/(stem+'.pt'))
    np.savez(out/(stem+'_scaler.npz'),channels=np.arange(data.n),names=data.names,median=data.med,mean=data.mean,std=data.std,rates=data.rates,engineered=True)
    np.savez_compressed(out/(stem+'_predictions.npz'),indices=te,prediction=pt,tune_indices=va,tune_prediction=pv)
    (out/(stem+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('RESULT '+json.dumps(dict(config=config,fold=fold['name'],mae=result['evaluation']['mae'])),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--seed',type=int,default=42); a=p.parse_args()
    torch.set_num_threads(2); z=dataset(a.config)
    for f in json.loads((B/'round3_protocol.json').read_text())['folds']: run(a.config,f,a.seed,z)
    print('DONE',flush=True)
