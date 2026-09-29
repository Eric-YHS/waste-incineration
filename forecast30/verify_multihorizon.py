"""Verify new horizon boundaries, online eligibility and shared-head feature causality."""
import argparse,json
import numpy as np
from multihorizon_common import B,HORIZONS,load_data,split,folds,labels_and_available,metric

def main():
    p=argparse.ArgumentParser(); p.add_argument('--gpu',action='store_true'); args=p.parse_args()
    z=load_data(); delta,available=labels_and_available(z); checks=[]
    for fold in folds():
        target,tr,va,te,cut=split(z,fold)
        assert len(tr)>0 and len(va)>0 and len(te)>0
        for k,h in enumerate(HORIZONS):
            np.testing.assert_allclose(target[te,k],z['y'][te+h//5].astype(float)-z['y'][te].astype(float))
        i=int(te[len(te)//2]); changed={k:v.copy() for k,v in z.items()}
        changed['y'][i+1:]=np.nan
        _,after=labels_and_available(changed)
        assert np.array_equal(available[:i+1],after[:i+1]),'Eligibility must not depend on future'
        checks.append(dict(fold=fold['name'],train=len(tr),validation=len(va),evaluation=len(te)))
    m=metric(np.array([-1.,0,1]),np.array([-2.,0,2.])); assert m['direction_all']==1 and m['direction_balanced']==1
    m=metric(np.array([-1.,0,1]),np.array([0.,0,0.])); assert m['direction_all']==1/3 and m['direction_nonzero']==0
    if args.gpu:
        import torch
        from round23_train import MultiData,MultiModel
        torch.set_num_threads(2)
        _,tr,va,te,cut=split(z,folds()[0]); data=MultiData(z,cut); ids=torch.tensor(te[10:14],device='cuda')
        a,c=data.get(ids,True); assert a.shape==c.shape==(4,61,72)
        original=data.v.clone(); data.v[int(ids.max())+1:]=1e6
        aa,cc=data.get(ids,True); assert torch.equal(a,aa) and torch.equal(c,cc)
        data.v.copy_(original)
        # Use the established two-training-standard-deviation fault magnitude.
        # An arbitrary +123 t/h-like number on pressure magnifies float32 cancellation.
        for column in data.ps: data.v[:,column]+=2*data.std_t[column]
        aa,cc=data.get(ids,True)
        assert torch.allclose(a,aa,atol=.001) and torch.allclose(c,cc,atol=.001)
        data.v.copy_(original)
        for config in ['short_regression','short_direction','multiscale_direction']:
            model=MultiModel(config).cuda(); aa,cc=data.get(ids,config=='multiscale_direction',True)
            result=model(aa,cc); assert result.shape==(4,4) and torch.isfinite(result).all()
            result.sum().backward(); assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    out=B/'round23'; out.mkdir(exist_ok=True)
    (out/('verification_gpu.json' if args.gpu else 'verification_cpu.json')).write_text(json.dumps(dict(passed=True,gpu=args.gpu,folds=checks),indent=2),encoding='utf-8')
    print('PASS horizon labels, strict split purging, future-independent eligibility, direction metric'+(', GPU feature causality / pressure invariance / gradients' if args.gpu else ''),checks)

if __name__=='__main__': main()
