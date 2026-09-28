"""CPU deployment prototype for the selected round-3 model with explicit status/fallback."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from round3_train import TCN,MLP,Hybrid
from round3_guard import ar_features

class RobustPredictor:
    def __init__(self,directory,stem):
        b=Path(directory); self.stem=stem
        cp=torch.load(b/(stem+'.pt'),map_location='cpu',weights_only=False)
        self.scale=cp.get('scale',1.); self.config=cp['config']
        self.s=dict(np.load(b/(stem+'_scaler.npz'))); self.names=list(self.s['names']); self.n=len(self.names)
        self.engineered=bool(self.s['engineered'])
        self.model=(MLP(cp['input_channels']) if self.config=='rates_mlp12' else Hybrid(cp['input_channels']) if self.config=='rates_hybrid12' else TCN(cp['input_channels'])).eval()
        state=cp['state_dict']
        if self.config in ['control12','pressure_invariant']:
            state={k.removeprefix('tcn.'):v for k,v in state.items()}
        self.model.load_state_dict(state)
        self.centered_pressures=[i for i,n in enumerate(self.names) if n in ['汽包压力','过热蒸汽集箱蒸汽压力','锅炉给水压力']] if self.config=='pressure_invariant' else []
        self.ar=dict(np.load(b/(stem+'_fallback.npz')))
        self.guard=dict(np.load(b/(stem+'_guard_parameters.npz')))
        self.ps=[i for i,n in enumerate(self.names) if n in ['汽包压力','过热蒸汽集箱蒸汽压力']]
    def _increment(self,x):
        # Detect faults on unmodified features first; remove references only at inference.
        if self.centered_pressures:
            x=x.copy(); x[:,self.centered_pressures]=0
        with torch.no_grad(): return self.model(torch.from_numpy(x[None,:])).item()*self.scale
    def predict(self,values,quality,origin,received_at):
        origin=pd.Timestamp(origin); received_at=pd.Timestamp(received_at)
        age=(received_at-origin).total_seconds()
        meta=dict(origin=str(origin),target_time=str(origin+pd.Timedelta(seconds=30)),input_age_seconds=age,unit='t/h',model=self.stem)
        if age>2 or age<0:
            return dict(meta,status='unavailable',reason='stale_input' if age>2 else 'clock_mismatch',prediction=None)
        if values.index.has_duplicates or quality.index.has_duplicates: raise ValueError('Duplicate timestamps')
        if not set(self.names).issubset(values.columns) or not set(self.names).issubset(quality.columns): raise ValueError('Required signal/quality column missing')
        grid=pd.date_range(end=origin,periods=69,freq='5s')
        raw=values.loc[:,self.names].reindex(grid).apply(pd.to_numeric,errors='coerce')
        raw=raw.where(quality.loc[:,self.names].reindex(grid).eq('GOOD')&np.isfinite(raw))
        for n in self.names:
            if '温度' in n: raw[n]=raw[n].mask(raw[n]<0)
        y=raw.iloc[-61:,0].to_numpy(dtype=np.float32)
        if not np.isfinite(y).all(): return dict(meta,status='unavailable',reason='invalid_flow_history',prediction=None)
        if y.min()<60: return dict(meta,status='out_of_scope',reason='normal_operation_gate',prediction=None)
        missing=raw.isna().to_numpy(dtype=np.float32)[-67:]
        v=raw.ffill(limit=2).to_numpy(dtype=np.float32)[-67:]
        v=np.where(np.isfinite(v),v,self.s['median'])
        current=v[6:]
        absolute=np.clip((current-self.s['mean'])/self.s['std'],-10,10)
        relative=np.clip((current-v[-1:])/self.s['rates'][2],-10,10)
        fs=[absolute,relative]
        if self.engineered:
            for k,lag in enumerate([1,3,6]): fs.append(np.clip((current-v[6-lag:67-lag])/self.s['rates'][k],-10,10))
        fs.append(missing[6:]); x=np.concatenate(fs,axis=-1)
        reasons=[]; bad=missing[6:].any(axis=0); bad[0]=False
        rate=(current-v[5:66])/self.s['rates'][0]
        jump=(abs(rate[:,self.ps])>self.guard['jump_threshold'][self.ps]).any(axis=0)
        if jump.any(): reasons.append('pressure_jump_warning'); bad[self.ps]|=jump
        if missing[6:,1:].any(): reasons.append('missing_predictor_history')
        if (np.ptp(absolute[-13:,self.ps],axis=0)<1e-6).all() and np.ptp(absolute[-13:,0]*self.s['std'][0])>.3:
            reasons.append('pressure_freeze_warning'); bad[self.ps]=True
        if bad.sum()>2:
            f=ar_features(y[None,:]); a=(f-self.ar['mean'])/self.ar['std']
            pred=(y[-1]+a@self.ar['coef'][:-1]+self.ar['coef'][-1]).item()
            return dict(meta,status='fallback',reason=','.join(reasons),prediction=pred)
        if bad.any():
            v[:,bad]=self.s['median'][bad]; missing[:,bad]=1; current=v[6:]
            fs=[np.clip((current-self.s['mean'])/self.s['std'],-10,10),np.clip((current-v[-1:])/self.s['rates'][2],-10,10)]
            if self.engineered:
                for k,lag in enumerate([1,3,6]): fs.append(np.clip((current-v[6-lag:67-lag])/self.s['rates'][k],-10,10))
            fs.append(missing[6:]); x=np.concatenate(fs,axis=-1)
            pred=float(y[-1]+self._increment(x))
            return dict(meta,status='degraded',reason=','.join(reasons),prediction=pred)
        pred=float(y[-1]+self._increment(x))
        return dict(meta,status='ok',reason=None,prediction=pred)
