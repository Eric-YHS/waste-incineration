"""Restricted process invariance and auxiliary dynamics; same small backbone."""
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from round3_train import B,Data,metrics,epoch_seconds
from train_sequence import TCN

PRESSURE_NAMES=['汽包压力','过热蒸汽集箱蒸汽压力','锅炉给水压力']
CONFIGS=['small_transformer','patch_transformer']

def core_dataset():
    s=np.load(B/'data.npz'); ch=np.array([i for i,n in enumerate(s['names']) if '温度' not in n])
    return dict(values=s['values'][:,ch],missing=s['missing'][:,ch],names=s['names'][ch],
                y=s['y'],time=s['time'],valid=s['valid'],normal=s['normal'])

class Model(nn.Module):
    def __init__(self,n,config):
        super().__init__(); self.patch=5 if config=='patch_transformer' else 1
        self.tokens=(61+self.patch-1)//self.patch
        self.proj=nn.Linear(n*self.patch,32)
        self.position=nn.Parameter(torch.zeros(1,self.tokens,32)); nn.init.normal_(self.position,std=.02)
        layer=nn.TransformerEncoderLayer(d_model=32,nhead=4,dim_feedforward=64,dropout=.1,activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,num_layers=2,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(32); self.head=nn.Linear(32,1)
        self.register_buffer('causal_mask',torch.triu(torch.ones(self.tokens,self.tokens,dtype=torch.bool),diagonal=1))
    def forward(self,x):
        if self.patch>1:
            extra=self.tokens*self.patch-x.shape[1]
            x=nn.functional.pad(x,(0,0,extra,0)).reshape(x.shape[0],self.tokens,-1)
        h=self.encoder(self.proj(x)+self.position,mask=self.causal_mask)
        return self.head(self.norm(h[:,-1])).squeeze(-1),None

def transform(x,n,config,pressures):
    if config=='generic_centered': x[:,:,:n]=0
    elif config in ['pressure_invariant','pressure_multitask']: x[:,:,pressures]=0
    return x

def run(config,fold,seed,z):
    out=B/'round9'; out.mkdir(exist_ok=True)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); np.random.seed(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    t=z['time']; y=z['y']; truth=np.roll(y,-6); truth[-6:]=np.nan
    cut=epoch_seconds(fold['train_end']); vend=epoch_seconds(fold['tune_end']); tend=epoch_seconds(fold['eval_end'])
    eligible=z['valid']&z['normal']&(np.arange(len(t))>=69)
    tr=np.flatnonzero(eligible&(t+30<cut)&(np.arange(len(t))%3==0))
    va=np.flatnonzero(eligible&(t>=cut)&(t+30<vend)); te=np.flatnonzero(eligible&(t>=vend)&(t+30<tend))
    data=Data(z,np.arange(len(z['names'])),cut,True)
    ps=[i for i,n in enumerate(z['names']) if n in PRESSURE_NAMES]
    model=Model(data.n*6,config).cuda(); labels=torch.tensor(np.nan_to_num(truth-y),device='cuda')
    aux_idx=data.pressures
    ad=np.roll(z['values'][:,aux_idx],-6,axis=0)-z['values'][:,aux_idx]
    am=(z['missing'][:,aux_idx]==0)&(np.roll(z['missing'][:,aux_idx],-6,axis=0)==0)&np.isfinite(ad)
    am[-6:]=False
    aux_scale=np.array([max(float(np.std(ad[tr,c][am[tr,c]])),.001) for c in range(2)],dtype='float32')
    aux_labels=torch.tensor(np.nan_to_num(ad/aux_scale),device='cuda'); aux_mask=torch.tensor(am,dtype=torch.float32,device='cuda')
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(optim,mode='min',factor=.5,patience=3,min_lr=.00002)
    def predict(ids,attack=None):
        model.eval(); parts=[]
        with torch.no_grad():
            for a in range(0,len(ids),1024):
                ii=torch.as_tensor(ids[a:a+1024],device='cuda'); x,used=data.batch(ii,attack=attack)
                pred,_=model(transform(x,data.n,'pressure_invariant',ps)); parts.append(y[used.cpu().numpy()]+pred.cpu().numpy())
        return np.concatenate(parts)
    best=float('inf'); stale=0; history=[]; started=time.time()
    for epoch in range(1,61):
        model.train(); order=np.random.permutation(tr); losses=[]
        for a in range(0,len(order),512):
            ii=torch.as_tensor(order[a:a+512],device='cuda'); x,_=data.batch(ii,augment=True)
            optim.zero_grad(); pred,aux=model(transform(x,data.n,'pressure_invariant',ps))
            loss=nn.functional.smooth_l1_loss(pred,labels[ii],beta=.1)
            if aux is not None:
                al=nn.functional.smooth_l1_loss(aux,aux_labels[ii],beta=1.,reduction='none')
                loss=loss+.05*(al*aux_mask[ii]).sum()/aux_mask[ii].sum().clamp(min=1)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1); optim.step(); losses.append(float(loss.detach()))
        pv=predict(va); mae=float(abs(pv-truth[va]).mean()); sched.step(mae)
        history.append(dict(epoch=epoch,loss=float(np.mean(losses)),tune_mae=mae,lr=optim.param_groups[0]['lr']))
        if mae<best-1e-5: best=mae; best_epoch=epoch; state=copy.deepcopy(model.state_dict()); stale=0
        else: stale+=1
        if epoch%5==0: print(json.dumps(dict(config=config,fold=fold['name'],seed=seed,epoch=epoch,tune_mae=mae,seconds=time.time()-started)),flush=True)
        if stale>=8: break
    model.load_state_dict(state); pv=predict(va); pt=predict(te); ptrain=predict(tr[::4]); moving=abs(truth[te]-y[te])>1
    daily=[]
    for day in np.unique(t[te]//86400):
        ix=t[te]//86400==day; daily.append(dict(date=str(np.datetime64(int(day),'D')),**metrics(truth[te][ix],pt[ix])))
    stress=[]; ids=te[::12]; clean=predict(ids)
    for attack in ['clean','bias_pressure','missing_pressure','frozen_pressure','spike_pressure','missing_all_aux','delay5','delay10']:
        p=clean if attack=='clean' else predict(ids,attack)
        stress.append(dict(attack=attack,**metrics(truth[ids],p),max_prediction_change=float(abs(p-clean).max())))
    result=dict(config=config,seed=seed,fold=fold,n_train=len(tr),parameters=sum(p.numel() for p in model.parameters()),
        best_epoch=best_epoch,train_sample=metrics(truth[tr[::4]],ptrain),tune=metrics(truth[va],pv),evaluation=metrics(truth[te],pt),
        movement_gt1=metrics(truth[te][moving],pt[moving]),daily=daily,stress=stress,history=history,elapsed_seconds=time.time()-started,
        runtime=dict(torch=torch.__version__,numpy=np.__version__,gpu=torch.cuda.get_device_name(0)))
    stem=f'{config}_{fold["name"]}_{seed}'
    torch.save(dict(state_dict={k:v.cpu() for k,v in model.state_dict().items()},config=config,input_channels=data.n*6,seed=seed,fold=fold,aux_scale=aux_scale.tolist()),out/(stem+'.pt'))
    data.save(out/(stem+'_scaler.npz'))
    np.savez_compressed(out/(stem+'_predictions.npz'),indices=te,prediction=pt,tune_indices=va,tune_prediction=pv)
    (out/(stem+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('RESULT '+json.dumps(dict(config=config,fold=fold['name'],seed=seed,evaluation=result['evaluation'],stress=stress)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',choices=CONFIGS,required=True); p.add_argument('--seed',type=int,default=42); p.add_argument('--release',action='store_true'); a=p.parse_args()
    torch.set_num_threads(2); z=core_dataset()
    folds=([dict(name='release',train_end='2026-08-21',tune_end='2026-08-26',eval_end='2026-08-31T00:00:01')] if a.release else json.loads((B/'round3_protocol.json').read_text())['folds'])
    for f in folds: run(a.config,f,a.seed,z)
    print('DONE',flush=True)
