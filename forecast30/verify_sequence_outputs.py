"""Independently reload checkpoints and compare with stored holdout predictions."""
from pathlib import Path
import json
import numpy as np
import torch
from train_sequence import GRU,TCN
B=Path(__file__).resolve().parent
torch.set_num_threads(2)
z=np.load(B/'data.npz'); y=z['y']; times=z['time']; rows=[]; preview={}; daily=[]
for arch in ['gru','tcn']:
    s=np.load(B/f'{arch}_scaler.npz'); v=z['values']; v=np.where(np.isfinite(v),v,s['median'])
    for seed in [42,123]:
        p=np.load(B/f'{arch}_{seed}_predictions.npz'); ids=p['test_indices']; expected=p['test_prediction']; truth=y[ids+6]
        cp=torch.load(B/f'{arch}_{seed}.pt',map_location='cpu'); model=(GRU if arch=='gru' else TCN)(cp['input_channels']).eval(); model.load_state_dict(cp['state_dict'])
        sample=np.linspace(0,len(ids)-1,12,dtype=int); origins=ids[sample]; pos=origins[:,None]+np.arange(-60,1)[None,:]
        a=np.clip((v[pos]-s['mean'])/s['std'],-10,10)
        r=np.clip((v[pos]-v[origins,None,:])/s['delta_std'],-10,10)
        x=np.concatenate([a,r,z['missing'][pos]],axis=2)
        with torch.no_grad(): reload=y[origins]+model(torch.from_numpy(x)).numpy()*float(s['target_scale'])
        diff=float(np.max(abs(reload-expected[sample]))); assert diff<2e-4,(arch,seed,diff)
        rows.append(dict(model=arch,seed=seed,n=len(ids),mae=float(abs(truth-expected).mean()),reload_max_abs_difference=diff))
        days=times[ids]//86400
        for day in np.unique(days):
            mask=days==day; daily.append(dict(model=arch,seed=seed,date=str(np.datetime64(int(day),'D')),mae=float(abs(truth[mask]-expected[mask]).mean())))
        target_time=times[ids]+30
        take=(target_time>=np.datetime64('2026-08-26T12:00','s').astype('int64'))&(target_time<=np.datetime64('2026-08-26T13:00','s').astype('int64'))
        preview['indices']=ids[take]; preview[f'{arch}_{seed}']=expected[take]
(B/'sequence_verification.json').write_text(json.dumps(dict(checks=rows,daily=daily),indent=2),encoding='utf-8')
np.savez_compressed(B/'sequence_preview.npz',**preview)
print(json.dumps(rows),flush=True)
