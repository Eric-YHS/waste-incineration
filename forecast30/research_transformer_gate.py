"""Research-only guarded Transformer + causal flat gate; not release-selected."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
import joblib
from robust_predictor import RobustPredictor
from round9_train import Model,PRESSURE_NAMES

class FlowOnly(nn.Module):
    def __init__(self,model): super().__init__(); self.backbone=model
    def forward(self,x): return self.backbone(x)[0]

class TransformerPredictor(RobustPredictor):
    def __init__(self,base,fold,seed):
        base=Path(base); stem=f'small_transformer_{fold}_{seed}'; cp=torch.load(base/'round9'/(stem+'.pt'),map_location='cpu',weights_only=False)
        self.stem=stem; self.scale=1.; self.config='small_transformer'
        self.s=dict(np.load(base/'round9'/(stem+'_scaler.npz'))); self.names=list(self.s['names']); self.n=len(self.names); self.engineered=True
        self.centered_pressures=[i for i,n in enumerate(self.names) if n in PRESSURE_NAMES]
        model=Model(72,'small_transformer'); model.load_state_dict(cp['state_dict']); self.model=FlowOnly(model).eval()
        reference=f'pressure_invariant_{fold}_{seed}'
        self.ar=dict(np.load(base/'round5'/(reference+'_fallback.npz'))); self.guard=dict(np.load(base/'round5'/(reference+'_guard_parameters.npz')))
        self.ps=[i for i,n in enumerate(self.names) if n in ['汽包压力','过热蒸汽集箱蒸汽压力']]

class ResearchGatePredictor:
    def __init__(self,base,fold,seed=42):
        base=Path(base); self.tcn=RobustPredictor(base/'round5',f'pressure_invariant_{fold}_{seed}'); self.transformer=TransformerPredictor(base,fold,seed)
        rows=json.loads((base/'round10'/f'results_{seed}.json').read_text()); self.choice=next(r['selected'] for r in rows if r['fold']==fold)
        self.gate=joblib.load(base/'round10'/f'gate_{fold}_{seed}.joblib') if self.choice else None
        self.names=self.tcn.names
    def predict(self,values,quality,origin,received_at):
        tcn=self.tcn.predict(values,quality,origin,received_at)
        if self.gate is None or tcn['status']!='ok':
            return dict(tcn,flat_gate_active=False,research_only=True)
        tf=self.transformer.predict(values,quality,origin,received_at)
        if tf['status']!='ok': return dict(tcn,flat_gate_active=False,research_only=True)
        origin=pd.Timestamp(origin); grid=pd.date_range(end=origin,periods=67,freq='5s')
        v=values.loc[:,self.names].reindex(grid).apply(pd.to_numeric,errors='coerce'); q=quality.loc[:,self.names].reindex(grid)
        if not q.eq('GOOD').all().all() or not np.isfinite(v.to_numpy()).all():
            return dict(tf,flat_gate_active=False,research_only=True)
        y=v.iloc[:,0].to_numpy(dtype='float64'); p=tf['prediction']-y[-1]; c=tcn['prediction']-y[-1]
        features=[p,abs(p),c,abs(c),p-c]
        features.extend(y[-1]-y[-1-k] for k in [1,3,6,12]); features.extend([np.ptp(y[-13:]),np.std(y[-13:])])
        for name in ['汽包压力','过热蒸汽集箱蒸汽压力']:
            a=v[name].to_numpy(dtype='float64'); features.extend(a[-1]-a[-1-k] for k in [3,6])
        probability=float(self.gate.predict_proba(np.array(features)[None,:])[0,1])
        limiter=max(1-abs(p)/.5,0) if self.choice['mode']=='small_only' else 1.
        corrected=p*(1-self.choice['alpha']*probability*limiter)
        return dict(tf,model='research_transformer_flat_gate',prediction=float(y[-1]+corrected),flat_probability=probability,
                    flat_gate_active=True,unadjusted_prediction=tf['prediction'],research_only=True)
