"""Research-only round11 ensemble; faults route through a guarded member."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from robust_predictor import RobustPredictor
from research_transformer_gate import TransformerPredictor

class EnsembleGatePredictor:
    def __init__(self,base,fold):
        b=Path(base)
        self.tcns=[RobustPredictor(b/'round5',f'pressure_invariant_{fold}_{s}') for s in [42,123]]
        self.tfs=[TransformerPredictor(b,fold,s) for s in [42,123]]
        rows=json.loads((b/'round11'/'results.json').read_text()); self.choice=next(r['selected'] for r in rows if r['fold']==fold)
        self.gate=joblib.load(b/'round11'/f'gate_{fold}.joblib') if self.choice else None
        self.names=self.tcns[0].names

    @staticmethod
    def combine(parts):
        # Never average a rejected input, or conceal a warning from either member.
        for p in parts:
            if p['prediction'] is None: return dict(p,ensemble_active=False)
        for p in parts:
            if p['status']!='ok': return dict(p,ensemble_active=False)
        return dict(parts[0],prediction=float(np.mean([p['prediction'] for p in parts])),ensemble_active=True)

    def predict(self,values,quality,origin,received_at):
        cs=[m.predict(values,quality,origin,received_at) for m in self.tcns]; c=self.combine(cs)
        result=dict(c,model='research_ensemble_gate',flat_gate_active=False,research_only=True)
        if self.gate is None or c['status']!='ok': return result
        ts=[m.predict(values,quality,origin,received_at) for m in self.tfs]; p=self.combine(ts)
        if p['status']!='ok': return result
        grid=pd.date_range(end=pd.Timestamp(origin),periods=67,freq='5s')
        v=values.loc[:,self.names].reindex(grid).apply(pd.to_numeric,errors='coerce'); q=quality.loc[:,self.names].reindex(grid)
        result.update(prediction=p['prediction'])
        if not q.eq('GOOD').all().all() or not np.isfinite(v.to_numpy()).all(): return result
        y=v.iloc[:,0].to_numpy(dtype='float64'); dp=p['prediction']-y[-1]; dc=c['prediction']-y[-1]
        x=[dp,abs(dp),dc,abs(dc),dp-dc]
        x.extend(y[-1]-y[-1-k] for k in [1,3,6,12]); x.extend([np.ptp(y[-13:]),np.std(y[-13:])])
        for name in ['汽包压力','过热蒸汽集箱蒸汽压力']:
            a=v[name].to_numpy(dtype='float64'); x.extend(a[-1]-a[-1-k] for k in [3,6])
        x.extend([abs(ts[0]['prediction']-ts[1]['prediction']),abs(cs[0]['prediction']-cs[1]['prediction'])])
        prob=float(self.gate.predict_proba(np.array(x)[None])[0,1]); s=self.choice
        limiter=max(1-abs(dp)/.5,0) if s['mode']=='small_only' else 1
        result.update(prediction=float(y[-1]+dp*(1-s['alpha']*prob*limiter)),flat_gate_active=True,flat_probability=prob)
        return result
