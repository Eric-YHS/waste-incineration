"""Verify future token perturbations cannot affect preceding attention states."""
import json
from pathlib import Path
import torch
from round9_train import Model
B=Path(__file__).resolve().parent
def main():
    torch.set_num_threads(2); torch.manual_seed(42); rows=[]
    for config in ['small_transformer','patch_transformer']:
        m=Model(72,config).eval(); x=torch.randn(2,m.tokens,32); changed=x.clone(); cutoff=m.tokens//2; changed[:,cutoff:]+=100
        with torch.no_grad():
            a=m.encoder(x,mask=m.causal_mask); b=m.encoder(changed,mask=m.causal_mask)
        difference=float((a[:,:cutoff]-b[:,:cutoff]).abs().max()); assert difference<1e-5
        raw=torch.randn(2,61,72); raw.requires_grad_(); out=m(raw)[0]; out.sum().backward()
        assert torch.isfinite(raw.grad).all()
        rows.append(dict(config=config,parameters=sum(p.numel() for p in m.parameters()),tokens=m.tokens,future_token_max_difference=difference,finite_input_gradients=True))
    out=B/'round9'; out.mkdir(exist_ok=True); (out/'causality_verification.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print('PASS attention masks and differentiable patch construction',rows)
if __name__=='__main__': main()
