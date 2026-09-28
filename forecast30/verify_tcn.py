"""Check explicit temporal taps against causal Conv1d and verify no future dependency."""
import torch
from torch import nn
from train_sequence import CausalBlock
torch.manual_seed(1); torch.set_num_threads(2)
for dilation in [1,2,4,8,16]:
    c=4; n=61; x=torch.randn(2,n,c)
    old=nn.Conv1d(c,c,3,padding=2*dilation,dilation=dilation)
    new=CausalBlock(c,dilation).eval()
    with torch.no_grad():
        new.linear.weight.copy_(old.weight.permute(0,2,1).reshape(c,3*c))
        new.linear.bias.copy_(old.bias)
        a=x+torch.relu(old(x.transpose(1,2))[:,:,:-2*dilation].transpose(1,2))
        b=new(x)
        assert torch.allclose(a,b,atol=1e-6),(dilation,(a-b).abs().max())
        xx=x.clone(); xx[:,31:]=999
        assert torch.allclose(new(xx)[:,:31],b[:,:31],atol=1e-6)
print('PASS: 5 dilations equivalent to causal Conv1d; future perturbations do not affect past outputs.')
