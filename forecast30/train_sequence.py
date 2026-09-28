"""Small GPU sequence baselines. No local source data or credentials required."""
import argparse,json,time,copy
from pathlib import Path
import numpy as np
import torch
from torch import nn

BASE=Path(__file__).resolve().parent
class GRU(nn.Module):
    def __init__(self,n):
        super().__init__(); self.rnn=nn.GRU(n,32,batch_first=True); self.head=nn.Linear(32,1)
    def forward(self,x): return self.head(self.rnn(x)[0][:,-1]).squeeze(-1)
class CausalBlock(nn.Module):
    def __init__(self,c,d):
        super().__init__(); self.d=d; self.linear=nn.Linear(c*3,c)
        self.drop=nn.Dropout(.1)
    def forward(self,x):
        # Exact causal dilated kernel-3 operator expressed as GEMM. Avoids very slow
        # dilated Conv1d kernels in this server's older CUDA/cuDNN environment.
        n=x.shape[1]; p=nn.functional.pad(x,(0,0,2*self.d,0))
        taps=torch.cat([p[:,:n],p[:,self.d:self.d+n],p[:,2*self.d:2*self.d+n]],dim=-1)
        return x+self.drop(torch.relu(self.linear(taps)))
class TCN(nn.Module):
    def __init__(self,n):
        super().__init__(); self.proj=nn.Linear(n,32); self.blocks=nn.Sequential(*[CausalBlock(32,d) for d in [1,2,4,8,16]]); self.head=nn.Linear(32,1)
    def forward(self,x): return self.head(self.blocks(self.proj(x))[:,-1]).squeeze(-1)
def metrics(y,p):
    e=y-p
    return dict(n=len(e),mae=float(abs(e).mean()),rmse=float(np.sqrt((e**2).mean())),p95=float(np.quantile(abs(e),.95)),within_05=float((abs(e)<=.5).mean()),within_1=float((abs(e)<=1).mean()))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',choices=['gru','tcn'],required=True); args=ap.parse_args()
    torch.set_num_threads(2)
    z=np.load(BASE/'data.npz'); v=z['values']; y=z['y']; t=z['time']; mask=z['valid']&z['normal']
    cut=int(np.datetime64('2026-08-21','s').astype('int64')); end=int(np.datetime64('2026-08-26','s').astype('int64'))
    train=np.flatnonzero(mask&(t+30<cut)&(np.arange(len(t))%3==0))
    val=np.flatnonzero(mask&(t>=cut)&(t+30<end))
    test=np.flatnonzero(mask&(t>=end))
    # Fit all transformations only on available historical training rows.
    fit=(t<cut)&z['normal']
    median=np.nanmedian(v[fit],axis=0); mean=np.nanmean(v[fit],axis=0); std=np.nanstd(v[fit],axis=0); std=np.maximum(std,1e-3)
    v=np.where(np.isfinite(v),v,median).astype('float32')
    delta=v[6:]-v[:-6]; ds=np.maximum(np.std(delta[fit[6:]&fit[:-6]],axis=0),1e-3)
    absolute=torch.tensor(np.clip((v-mean)/std,-10,10),device='cuda')
    raw=torch.tensor(v,device='cuda'); missing=torch.tensor(z['missing'],device='cuda'); scale=torch.tensor(ds,device='cuda')
    future=np.roll(y,-6); dy=future-y; target_scale=max(float(np.std(dy[train])),.1)
    targets=torch.tensor(np.nan_to_num(dy/target_scale),device='cuda')
    offsets=torch.arange(-60,1,device='cuda')
    def batch(idx):
        positions=idx[:,None]+offsets[None,:]
        relative=torch.clamp((raw[positions]-raw[idx,None,:])/scale,-10,10)
        return torch.cat([absolute[positions],relative,missing[positions]],dim=2)
    def predict(model,ids):
        model.eval(); allp=[]
        with torch.no_grad():
            for k in range(0,len(ids),1024):
                ii=torch.as_tensor(ids[k:k+1024],device='cuda')
                allp.append(model(batch(ii)).cpu().numpy()*target_scale)
        return y[ids]+np.concatenate(allp)
    np.savez(BASE/f'{args.model}_scaler.npz',median=median,mean=mean,std=std,delta_std=ds,target_scale=target_scale)
    results=[]
    for seed in [42,123]:
        torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
        model=(GRU if args.model=='gru' else TCN)(v.shape[1]*3).cuda()
        optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
        best=float('inf'); patience=0; history=[]; best_state=None; began=time.time()
        for epoch in range(1,13):
            model.train(); order=np.random.permutation(train); losses=[]
            for k in range(0,len(order),512):
                idx=torch.as_tensor(order[k:k+512],device='cuda')
                optimizer.zero_grad(); loss=nn.functional.mse_loss(model(batch(idx)),targets[idx]); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step(); losses.append(loss.item())
            p=predict(model,val); mae=float(abs(future[val]-p).mean())
            history.append(dict(epoch=epoch,loss=float(np.mean(losses)),validation_mae=mae))
            print(json.dumps(dict(model=args.model,seed=seed,**history[-1],seconds=round(time.time()-began,1))),flush=True)
            if mae<best:
                best=mae; best_epoch=epoch; best_state=copy.deepcopy(model.state_dict()); patience=0
            else: patience+=1
            if patience>=3: break
        model.load_state_dict(best_state)
        pv=predict(model,val); pt=predict(model,test)
        moving=abs(future[test]-y[test])>1
        result=dict(model=args.model,seed=seed,best_epoch=best_epoch,parameters=sum(a.numel() for a in model.parameters()),n_train=len(train),validation=metrics(future[val],pv),seen_holdout=metrics(future[test],pt),movement_gt1=metrics(future[test][moving],pt[moving]),history=history,elapsed_seconds=time.time()-began)
        results.append(result)
        torch.save({'state_dict':{k:v.cpu() for k,v in best_state.items()},'model':args.model,'input_channels':v.shape[1]*3,'seed':seed,'unit':'t/h','horizon_seconds':30},BASE/f'{args.model}_{seed}.pt')
        np.savez_compressed(BASE/f'{args.model}_{seed}_predictions.npz',val_indices=val,val_prediction=pv,test_indices=test,test_prediction=pt)
        (BASE/f'{args.model}_metrics.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print('DONE',flush=True)
if __name__=='__main__': main()
