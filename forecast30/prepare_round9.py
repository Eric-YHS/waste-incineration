from pathlib import Path
B=Path(__file__).resolve().parent
s=(B/'round5_train.py').read_text(encoding='utf-8')
start=s.index('class Model(nn.Module):'); end=s.index('\ndef transform',start)
model='''class Model(nn.Module):
    def __init__(self,n,config):
        super().__init__(); self.patch=5 if config=='patch_transformer' else 1
        self.tokens=(61+self.patch-1)//self.patch
        self.proj=nn.Linear(n*self.patch,32)
        self.position=nn.Parameter(torch.zeros(1,self.tokens,32)); nn.init.normal_(self.position,std=.02)
        layer=nn.TransformerEncoderLayer(d_model=32,nhead=4,dim_feedforward=64,dropout=.1,activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,num_layers=2,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(32); self.head=nn.Linear(32,1)
        self.register_buffer('causal_mask',torch.triu(torch.ones(self.tokens,self.tokens,dtype=torch.bool),diagonal=1))
    def forward(self,x):
        if self.patch>1:
            extra=self.tokens*self.patch-x.shape[1]
            x=nn.functional.pad(x,(0,0,extra,0)).reshape(x.shape[0],self.tokens,-1)
        h=self.encoder(self.proj(x)+self.position,mask=self.causal_mask)
        return self.head(self.norm(h[:,-1])).squeeze(-1),None
'''
s=s[:start]+model+s[end:]
replacements={"CONFIGS=['control12','pressure_invariant','generic_centered','pressure_multitask']":"CONFIGS=['small_transformer','patch_transformer']", "out=B/'round5'":"out=B/'round9'", "transform(x,data.n,config,ps)":"transform(x,data.n,'pressure_invariant',ps)"}
for old,new in replacements.items():
    assert old in s,old
    s=s.replace(old,new)
(B/'round9_train.py').write_text(s,encoding='utf-8')
print('Prepared controlled Transformer comparison')
