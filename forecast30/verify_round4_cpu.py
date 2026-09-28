"""Check the portable feature engine against saved round3 scaling and golden outputs."""
import json
import numpy as np
import torch
from round4_cpu import CPUData
from round4_train import dataset
from round3_train import B,epoch_seconds
from train_sequence import TCN

torch.set_num_threads(2)
z=dataset('core12'); data=CPUData(z,epoch_seconds('2026-08-21'))
gold=json.loads((B/'round3'/'release_golden.json').read_text())
checks=[]
for group in gold:
    stem=f'rates_tcn12_release_{group["seed"]}'
    s=np.load(B/'round3'/(stem+'_scaler.npz'))
    for name,v in [('median',data.med),('mean',data.mean),('std',data.std),('rates',data.rates)]:
        np.testing.assert_allclose(s[name],v,rtol=1e-6,atol=1e-6)
    cp=torch.load(B/'round3'/(stem+'.pt'),map_location='cpu'); model=TCN(72).eval(); model.load_state_dict(cp['state_dict'])
    examples=[e for e in group['examples'] if e['bad_channel_count']==0]
    ids=torch.tensor([e['index'] for e in examples]); x,_=data.batch(ids)
    with torch.no_grad(): pred=z['y'][ids.numpy()]+model(x).numpy()
    diff=abs(pred-np.array([e['prediction'] for e in examples]))
    assert diff.max()<2e-4
    checks.append(dict(seed=group['seed'],n=len(examples),max_difference=float(diff.max())))
(B/'round4'/'cpu_engine_verification.json').write_text(json.dumps(dict(status='PASS',checks=checks),indent=2),encoding='utf-8')
print(json.dumps(checks),flush=True)
