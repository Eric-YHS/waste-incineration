"""Direct joint point forecasts, direction-first validation, unchanged old models."""
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from round3_train import Data
from train_sequence import CausalBlock
from round9_train import Model as AttentionBackbone
from multihorizon_common import B,HORIZONS,PRESSURES,load_data,split,folds,evaluate,selection_score

class MultiModel(nn.Module):
    def __init__(self,config):
        super().__init__(); self.config=config
        self.attention=config.startswith('tf_')
        def branch():
            if self.attention:
                m=AttentionBackbone(72,'small_transformer'); m.head=nn.Identity(); return m
            return nn.Sequential(nn.Linear(72,32),*[CausalBlock(32,d) for d in [1,2,4,8,16]])
        self.short=branch()
        self.long=branch() if 'multiscale' in config else None
        self.head=nn.Linear(64 if self.long is not None else 32,4)
    def forward(self,x,long=None):
        h=self.short(x)[0] if self.attention else self.short(x)[:,-1]
        if self.long is not None:
            coarse=self.long(long)[0] if self.attention else self.long(long)[:,-1]
            h=torch.cat([h,coarse],dim=-1)
        return self.head(h)

class MultiData(Data):
    def __init__(self,z,cut):
        target,available=__import__('multihorizon_common').labels_and_available(z)
        super().__init__(dict(z,normal=available),np.arange(12),cut,True)
        self.ps=[i for i,n in enumerate(z['names']) if n in PRESSURES]
        self.long_offset=torch.arange(-240,1,4,device='cuda')
    def get(self,ids,long=False,augment=False):
        x,_=self.batch(ids,augment=False)
        x[:,:,self.ps]=0
        coarse=None
        if long:
            pos=ids[:,None]+self.long_offset[None,:]
            current=self.v[pos]
            fs=[torch.clamp((current-self.mean_t)/self.std_t,-10,10),torch.clamp((current-self.v[ids,None,:])/self.rates_t[2],-10,10)]
            for k,lag in enumerate([1,3,6]): fs.append(torch.clamp((current-self.v[pos-lag])/self.rates_t[k],-10,10))
            fs.append(self.m[pos]); coarse=torch.cat(fs,dim=-1); coarse[:,:,self.ps]=0
        if augment:
            # Consistent whole-channel masking in both resolutions and all derived channels.
            rows=torch.where(torch.rand(len(ids),device='cuda')<.15)[0]
            channels=torch.randint(1,12,(len(rows),),device='cuda')
            for features in [x,coarse]:
                if features is None: continue
                for k in range(5): features[rows,:,channels+12*k]=0
                features[rows,:,channels+60]=1
        return x,coarse

def run(config,fold,seed,epochs):
    out=B/'round23'; out.mkdir(exist_ok=True); stem=f'{config}_{fold["name"]}_{seed}'
    if (out/(stem+'.json')).exists(): raise FileExistsError('Completed run exists: '+stem)
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    if config.startswith('tf_'): torch.backends.mha.set_fastpath_enabled(False)
    z=load_data(); target,tr,va,te,cut=split(z,fold)
    data=MultiData(z,cut); scales=np.maximum(target[tr].std(axis=0),.1).astype('float32')
    target_t=torch.tensor(np.nan_to_num(target).astype('float32'),device='cuda'); scale=torch.tensor(scales,device='cuda')
    model=MultiModel(config).cuda(); optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optim,mode='max',patience=3,factor=.5,min_lr=.00002)
    long='multiscale' in config
    def predict(ids):
        model.eval(); parts=[]
        with torch.no_grad():
            for a in range(0,len(ids),1024):
                idx=torch.tensor(ids[a:a+1024],device='cuda'); features=data.get(idx,long)
                parts.append((model(*features)*scale).cpu().numpy())
        return np.concatenate(parts)
    best=(-float('inf'),float('inf')); state=None; stale=0; history=[]; started=time.time()
    for ep in range(1,epochs+1):
        model.train(); order=np.random.permutation(tr); losses=[]
        for start in range(0,len(order),512):
            idx=torch.tensor(order[start:start+512],device='cuda'); features=data.get(idx,long,True)
            optim.zero_grad(); raw=model(*features); d=target_t[idx]
            loss=nn.functional.smooth_l1_loss(raw,d/scale,beta=.2)
            if not config.endswith('_regression'):
                weight=torch.clamp(abs(d)/.2,max=1)
                directional=nn.functional.binary_cross_entropy_with_logits(raw*scale/.2,(d>0).float(),reduction='none')
                loss=loss+.2*(directional*weight).sum()/weight.sum().clamp(min=1)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1); optim.step(); losses.append(float(loss.detach()))
        pv=predict(va); score=selection_score(target[va],pv,scales); scheduler.step(score[0])
        row=dict(epoch=ep,loss=float(np.mean(losses)),validation_balanced_direction=score[0],validation_normalized_mae=score[1],seconds=time.time()-started)
        history.append(row)
        if score[0]>best[0]+.0001 or (abs(score[0]-best[0])<=.0001 and score[1]<best[1]):
            best=score; state=copy.deepcopy(model.state_dict()); best_epoch=ep; stale=0
        else: stale+=1
        if ep==1 or ep%5==0: print(json.dumps(dict(config=config,fold=fold['name'],seed=seed,**row)),flush=True)
        if stale>=8: break
    model.load_state_dict(state); pv=predict(va); pt=predict(te)
    np.savez_compressed(out/(stem+'_predictions.npz'),indices=te,prediction_delta=pt,tune_indices=va,tune_prediction_delta=pv)
    data.save(out/(stem+'_scaler.npz'))
    torch.save(dict(config=config,state_dict={k:v.cpu() for k,v in state.items()},scales=scales.tolist(),horizons=HORIZONS.tolist(),fold=fold,seed=seed),out/(stem+'.pt'))
    report=dict(config=config,seed=seed,fold=fold,best_epoch=best_epoch,parameters=sum(p.numel() for p in model.parameters()),
                n_train=len(tr),n_validation=len(va),n_evaluation=len(te),validation=evaluate(z,va,pv,target),evaluation=evaluate(z,te,pt,target),history=history,seconds=time.time()-started)
    (out/(stem+'.json')).write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('RESULT '+json.dumps({k:v for k,v in report.items() if k not in ['history','validation']}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',choices=['short_regression','short_direction','multiscale_direction','tf_short_regression','tf_short_direction','tf_multiscale_direction'],required=True)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--epochs',type=int,default=50); p.add_argument('--fold',default='all'); p.add_argument('--release',action='store_true'); args=p.parse_args()
    torch.set_num_threads(2)
    selected_folds=[dict(name='release',train_end='2026-08-21',tune_end='2026-08-26',eval_end='2026-08-31T00:00:01')] if args.release else folds()
    for f in selected_folds:
        if args.fold in ['all',f['name']]: run(args.config,f,args.seed,args.epochs)
    print('DONE',flush=True)
