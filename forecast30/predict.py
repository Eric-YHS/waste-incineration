"""Local inference adapter. Caller supplies timestamped values and original quality flags."""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from experiment import make_features

class Predictor:
    def __init__(self,model_path):
        self.bundle=joblib.load(model_path)
    def predict(self,values,quality,origin):
        origin=pd.Timestamp(origin); names=self.bundle['names']
        if values.index.has_duplicates or quality.index.has_duplicates:
            raise ValueError('Duplicate timestamps must be resolved before inference')
        if any(n not in values or n not in quality for n in names):
            raise ValueError('Missing required signal/quality columns')
        # Ignores any later observations supplied by caller.
        grid=pd.date_range(end=origin,periods=63,freq='5s')
        raw=values.loc[:,names].reindex(grid).apply(pd.to_numeric,errors='coerce')
        good=quality.loc[:,names].reindex(grid).eq('GOOD')
        raw=raw.where(good&np.isfinite(raw))
        for n in names:
            if '温度' in n: raw[n]=raw[n].mask(raw[n]<0)
        recent=raw[names[0]].iloc[-61:]
        meta={'origin':str(origin),'target_time':str(origin+pd.Timedelta(seconds=30)),'unit':'t/h'}
        if recent.isna().any():
            return dict(meta,status='unavailable',reason='Target history incomplete or stale',prediction=None)
        if (recent<self.bundle['gate_min_flow']).any():
            return dict(meta,status='out_of_scope',reason='Provisional normal-operation gate not met',prediction=None)
        filled=raw.ffill(limit=2)
        # At most 10-second filling. Do not silently use medians during an ongoing sensor outage.
        if filled.iloc[-61:].isna().any().any():
            return dict(meta,status='fallback',reason='Predictor history incomplete',prediction=float(recent.iloc[-1]))
        X=make_features(filled.to_numpy(dtype=np.float32),raw.isna().to_numpy(dtype=np.float32),names).iloc[[-1]]
        X=X.loc[:,self.bundle['features']]
        prediction=float(recent.iloc[-1]+self.bundle['model'].predict(X)[0])
        return dict(meta,status='ok',reason=None,prediction=prediction)
