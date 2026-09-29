"""CPU interface for round23 multi-horizon models; explicit fallback and status."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from round23_train import MultiModel
from multihorizon_common import HORIZONS,PRESSURES

class MultiHorizonPredictor:
    def __init__(self,directory,stem):
        b=Path(directory); cp=torch.load(b/(stem+'.pt'),map_location='cpu',weights_only=False)
        self.s=dict(np.load(b/(stem+'_scaler.npz'))); self.names=list(self.s['names'])
        self.guard=dict(np.load(b/(stem+'_guard.npz')))
        self.config=cp['config']; self.model=MultiModel(self.config).eval(); self.model.load_state_dict(cp['state_dict'])
        assert cp['horizons']==HORIZONS.tolist()
        self.scales=np.asarray(cp['scales'],dtype='float32'); self.long='multiscale' in self.config
        if self.config.startswith('tf_'): torch.backends.mha.set_fastpath_enabled(False)
        self.history_seconds=1240 if self.long else 340; self.stem=stem
        self.ps=[i for i,n in enumerate(self.names) if n in PRESSURES]

    def features(self,v,m,pos):
        current=v[pos]
        fs=[np.clip((current-self.s['mean'])/self.s['std'],-10,10),np.clip((current-v[-1:])/self.s['rates'][2],-10,10)]
        for k,lag in enumerate([1,3,6]): fs.append(np.clip((current-v[pos-lag])/self.s['rates'][k],-10,10))
        fs.append(m[pos]); x=np.concatenate(fs,axis=-1).astype('float32'); x[:,self.ps]=0
        return x

    def predict(self,values,quality,origin,received_at):
        origin=pd.Timestamp(origin); received=pd.Timestamp(received_at); age=(received-origin).total_seconds()
        meta=dict(origin=str(origin),input_age_seconds=age,unit='t/h',model=self.stem,research_only=True)
        def unavailable(reason,status='unavailable'): return dict(meta,status=status,reason=reason,predictions=[])
        if not np.isfinite(age) or age<0 or age>2: return unavailable('stale_input_or_clock_mismatch')
        if values.index.has_duplicates or quality.index.has_duplicates: raise ValueError('Duplicate timestamps')
        if not set(self.names).issubset(values.columns) or not set(self.names).issubset(quality.columns): raise ValueError('Missing required columns')
        grid=pd.date_range(end=origin,periods=self.history_seconds//5+1,freq='5s')
        raw=values.loc[:,self.names].reindex(grid).apply(pd.to_numeric,errors='coerce')
        raw=raw.where(quality.loc[:,self.names].reindex(grid).eq('GOOD')&np.isfinite(raw))
        y=raw.iloc[-61:,0].to_numpy(dtype='float32')
        if not np.isfinite(y).all(): return unavailable('invalid_target_history')
        if y.min()<60: return unavailable('normal_operation_gate','out_of_scope')
        m=raw.isna().to_numpy(dtype='float32'); v=raw.ffill(limit=2).to_numpy(dtype='float32')
        v=np.where(np.isfinite(v),v,self.s['median']); current=float(y[-1]); reasons=[]
        bad=m[-61:].any(axis=0); bad[0]=False
        if bad.any(): reasons.append('missing_auxiliary_history')
        recent=v[-61:]; rates=(recent-v[-62:-1])/self.s['rates'][0]
        jump=(abs(rates[:,self.ps])>self.guard['jump_threshold'][self.ps]).any(axis=0)
        if jump.any(): bad[self.ps]|=jump; reasons.append('pressure_jump_warning')
        steam_ps=[self.names.index(n) for n in ['汽包压力','过热蒸汽集箱蒸汽压力']]
        if (np.ptp(v[-13:,steam_ps],axis=0)<1e-6).all() and np.ptp(y[-13:])>.3:
            bad[steam_ps]=True; reasons.append('pressure_freeze_warning')
        if m[:-61].any(): reasons.append('incomplete_older_history')
        if bad.sum()>2:
            delta=np.zeros(4); status='fallback'; reasons.append('persistence_no_direction_claim')
        else:
            short=self.features(v,m,np.arange(len(v)-61,len(v)))
            coarse=self.features(v,m,np.arange(len(v)-241,len(v),4)) if self.long else None
            # Match training's coherent channel masking in both resolutions.
            for x in [short,coarse]:
                if x is None: continue
                for channel in np.flatnonzero(bad):
                    for k in range(5): x[:,channel+12*k]=0
                    x[:,channel+60]=1
            with torch.no_grad():
                delta=self.model(torch.from_numpy(short[None]),torch.from_numpy(coarse[None]) if coarse is not None else None).numpy()[0]*self.scales
            status='degraded' if reasons else 'ok'
        forecasts=[]
        for h,d in zip(HORIZONS,delta):
            forecasts.append(dict(horizon_seconds=int(h),target_time=str(origin+pd.Timedelta(seconds=int(h))),
                prediction=float(current+d),delta=float(d),direction='up' if d>0 else 'down' if d<0 else 'unchanged'))
        return dict(meta,status=status,reason=','.join(reasons) if reasons else None,predictions=forecasts)
