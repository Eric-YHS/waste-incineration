"""Isolated representation experiments based on the fixed causal training recipe."""
from pathlib import Path
B=Path(__file__).resolve().parent
s=(B/'round5_train.py').read_text(encoding='utf-8')
start=s.index('class Model(nn.Module):'); end=s.index('\ndef transform',start)
model='''class Model(nn.Module):
    def __init__(self,n,config):
        super().__init__(); self.config=config; self.multi='multihorizon' in config
        self.gru=nn.GRU(n,32,batch_first=True) if config.startswith('gru') else None
        self.tcn=TCN(n) if self.gru is None else None
        self.head=nn.Linear(32,1) if self.gru is not None else None
        self.aux=nn.Linear(32,5) if self.multi else None
    def forward(self,x):
        h=self.gru(x)[0][:,-1] if self.gru is not None else self.tcn.blocks(self.tcn.proj(x))[:,-1]
        p=(self.head(h) if self.gru is not None else self.tcn.head(h)).squeeze(-1)
        return p,self.aux(h) if self.aux is not None else None
'''
s=s[:start]+model+s[end:]
start=s.index('    aux_idx=data.pressures'); end=s.index('    optim=',start)
aux='''    aux_scale=np.ones(5,dtype='float32')
    ad=np.column_stack([np.roll(y,-k)-y for k in [1,2,3,4,5]])
    am=np.column_stack([(z['missing'][:,0]==0)&(np.roll(z['missing'][:,0],-k)==0)&np.isfinite(ad[:,j]) for j,k in enumerate([1,2,3,4,5])])
    am[-6:]=False
    aux_labels=torch.tensor(np.nan_to_num(ad),device='cuda'); aux_mask=torch.tensor(am,dtype=torch.float32,device='cuda')
'''
s=s[:start]+aux+s[end:]
replacements={"CONFIGS=['control12','pressure_invariant','generic_centered','pressure_multitask']":"CONFIGS=['gru12','tcn_multihorizon','gru_multihorizon']", "out=B/'round5'":"out=B/'round8'", "transform(x,data.n,config,ps)":"transform(x,data.n,'pressure_invariant',ps)","beta=1.,reduction='none'":"beta=.1,reduction='none'", "loss=loss+.05*":"loss=loss+.2*"}
for old,new in replacements.items():
    assert old in s,old
    s=s.replace(old,new)
(B/'round8_train.py').write_text(s,encoding='utf-8')
print('Prepared state-representation trainers')
