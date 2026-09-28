"""Checkpoint inference parity and auxiliary-label boundary audit."""
import json,argparse,importlib
from pathlib import Path
import numpy as np
import torch
from round8_train import Model,transform,PRESSURE_NAMES
B=Path(__file__).resolve().parent; O=B/'round8'
def main(directory='round8',seed=None):
    global O,Model
    O=B/directory; Model=importlib.import_module(directory+'_train').Model
    torch.set_num_threads(2)
    with np.load(B/'data.npz') as f: z={k:f[k] for k in f.files}
    ch=[i for i,n in enumerate(z['names']) if '温度' not in n]; values=z['values'][:,ch]; missing=z['missing'][:,ch]; rows=[]; audits=[]
    paths=sorted(O.glob('*.pt' if seed is None else f'*_{seed}.pt'))
    assert len(paths)==(3 if seed==123 and directory=='round9' else 9 if directory=='round8' or seed is None else 6)
    for path in paths:
        stem=path.stem; cp=torch.load(path,map_location='cpu',weights_only=False); model=Model(72,cp['config']).eval(); model.load_state_dict(cp['state_dict'])
        s=dict(np.load(O/(stem+'_scaler.npz'))); gold=np.load(O/(stem+'_predictions.npz')); ps=[i for i,n in enumerate(s['names']) if n in PRESSURE_NAMES]
        for k in np.linspace(0,len(gold['indices'])-1,8,dtype=int):
            i=int(gold['indices'][k]); v=np.where(np.isfinite(values[i-66:i+1]),values[i-66:i+1],s['median']); cur=v[6:]
            fs=[np.clip((cur-s['mean'])/s['std'],-10,10),np.clip((cur-v[-1:])/s['rates'][2],-10,10)]
            for j,lag in enumerate([1,3,6]): fs.append(np.clip((cur-v[6-lag:67-lag])/s['rates'][j],-10,10))
            fs.append(missing[i-60:i+1]); x=torch.from_numpy(np.concatenate(fs,axis=-1)[None].astype('float32'))
            with torch.no_grad(): pred=float(z['y'][i])+model(transform(x,12,'pressure_invariant',ps))[0].item()
            diff=abs(pred-float(gold['prediction'][k])); assert diff<2e-4,(stem,i,diff); rows.append(dict(stem=stem,index=i,difference=diff))
        cut=int(np.datetime64(cp['fold']['train_end'],'s').astype('int64')); ids=np.flatnonzero(z['valid']&z['normal']&(z['time']+30<cut)&(np.arange(len(z['time']))>=69)&(np.arange(len(z['time']))%3==0))
        for lag in range(1,6):
            good=(z['missing'][ids,0]==0)&(z['missing'][ids+lag,0]==0)&np.isfinite(z['y'][ids+lag]-z['y'][ids])
            assert (z['time'][ids[good]+lag]<cut).all()
        audits.append(dict(stem=stem,auxiliary_endpoints_before_train_boundary=True,parameters=sum(p.numel() for p in model.parameters())))
    assert len(rows)==8*len(paths)
    (O/('verification.json' if seed is None else f'verification_{seed}.json')).write_text(json.dumps(dict(checks=len(rows),rows=rows,auxiliary_audits=audits),indent=2),encoding='utf-8')
    print('PASS',len(rows),'CPU/GPU parity checks and auxiliary label boundary audits')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--directory',choices=['round8','round9'],default='round8'); p.add_argument('--seed',type=int); a=p.parse_args(); main(a.directory,a.seed)
