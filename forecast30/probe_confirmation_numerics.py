"""Isolate feature, device and batch-size effects without changing acceptance."""
import json
from pathlib import Path
import numpy as np
import torch
from round9_train import Model,core_dataset,transform,PRESSURE_NAMES
from round3_train import Data,epoch_seconds
B=Path(__file__).resolve().parent
def main():
    torch.set_num_threads(2); z=core_dataset(); rows=[]
    for seed,index in [(777,417184),(2026,427056)]:
        stem=f'small_transformer_post_shutdown_{seed}'; cp=torch.load(B/'round9'/(stem+'.pt'),map_location='cpu',weights_only=False)
        s=dict(np.load(B/'round9'/(stem+'_scaler.npz'))); gold=np.load(B/'round9'/(stem+'_predictions.npz')); k=int(np.flatnonzero(gold['indices']==index)[0])
        data=Data(z,np.arange(12),epoch_seconds(cp['fold']['train_end']),True)
        for key,attr in [('median','med'),('mean','mean'),('std','std'),('rates','rates')]: np.testing.assert_equal(s[key],getattr(data,attr))
        ids=gold['indices'][(k//1024)*1024:(k//1024+1)*1024]; local=k%1024
        x,_=data.batch(torch.tensor(ids,device='cuda')); ps=[i for i,n in enumerate(s['names']) if n in PRESSURE_NAMES]
        x=transform(x,12,'pressure_invariant',ps); one=x[local:local+1]; model=Model(72,'small_transformer').cuda().eval(); model.load_state_dict(cp['state_dict'])
        with torch.no_grad():
            batch=float(model(x)[0][local]); single=float(model(one)[0][0]); cpu=float(model.cpu()(one.cpu())[0][0]); double=float(model.double()(one.cpu().double())[0][0])
        torch.backends.mha.set_fastpath_enabled(False)
        with torch.no_grad():
            slow_gpu=float(model.float().cuda()(one)[0][0]); slow_cpu=float(model.cpu()(one.cpu())[0][0])
        torch.backends.mha.set_fastpath_enabled(True)
        y=float(z['y'][index]); rows.append(dict(seed=seed,index=index,saved=float(gold['prediction'][k]),gpu_batch=y+batch,gpu_single=y+single,cpu_single=y+cpu,cpu_double=y+double,gpu_fastpath_disabled=y+slow_gpu,cpu_fastpath_disabled=y+slow_cpu))
    (B/'round21'/'numerics_probe.json').write_text(json.dumps(rows,indent=2),encoding='utf-8'); print(json.dumps(rows))
if __name__=='__main__': main()
