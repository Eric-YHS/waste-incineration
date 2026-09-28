import numpy as np
import torch
from round3_train import B,Data,epoch_seconds,MLP,Hybrid
torch.set_num_threads(2)
z=np.load(B/'data.npz'); channels=np.array([i for i,n in enumerate(z['names']) if '温度' not in n])
d=Data(z,channels,epoch_seconds('2026-08-09'),True)
ids=torch.tensor([12345],device='cuda'); a,_=d.batch(ids)
assert tuple(a.shape)==(1,61,72)
want=torch.clamp((d.v[12345]-d.v[12344])/d.rates_t[0],-10,10)
assert torch.allclose(a[0,-1,24:36],want)
saved=d.v[12346:].clone(); d.v[12346:]=999999
b,_=d.batch(ids); assert torch.equal(a,b),'Future leak'
d.v[12346:]=saved
for attack in ['missing_pressure','frozen_pressure','spike_pressure','delay5','delay10']:
    x,_=d.batch(ids,attack); assert torch.isfinite(x).all()
for arch in [MLP,Hybrid]:
    model=arch(72).cuda(); x,_=d.batch(ids.repeat(8),augment=True); loss=model(x).sum(); loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
print('PASS: causal rates, future isolation, all stress inputs, augmentation and gradients.')
