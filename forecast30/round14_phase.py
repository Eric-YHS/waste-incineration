import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import round11_seed_ensemble
import round13_residual
B=Path(__file__).resolve().parent; O=B/'round14'
NAMES=['smooth_d15','smooth_acceleration','magnitude_deceleration','reversal_fraction30','path_efficiency30','range_position30','local_deviation','aligned_acceleration']

def features(y):
    s=pd.Series(y,dtype='float64'); sm=s.rolling(3,min_periods=3).mean()
    recent=sm-sm.shift(3); previous=sm.shift(3)-sm.shift(6); acc=recent-previous
    step=s.diff(); turn=(step*step.shift(1)<0).astype(float).where(step.notna()&step.shift(1).notna())
    path=step.abs().rolling(6,min_periods=6).sum(); rng=s.rolling(7,min_periods=7)
    width=rng.max()-rng.min()
    return np.column_stack([recent,acc,previous.abs()-recent.abs(),turn.rolling(6,min_periods=6).mean(),
        (s-s.shift(6)).abs()/path.clip(lower=.01),(s-rng.min())/width.clip(lower=.01),s-sm,np.sign(previous)*acc])

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--method',choices=['gate','residual'],required=True); a=parser.parse_args()
    O.mkdir(exist_ok=True)
    z=np.load(B/'data.npz'); y=z['y'].astype('float64'); y[z['missing'][:,0].astype(bool)]=np.nan
    x=features(y); cut=10000
    np.testing.assert_allclose(features(y[:cut]),x[:cut],equal_nan=True)
    future=y.copy(); future[cut:]=1e6; np.testing.assert_allclose(features(future)[:cut],x[:cut],equal_nan=True)
    flat=features(np.ones(100)); assert np.allclose(flat[10:],[0]*8)
    linear=features(np.arange(100.)); assert np.allclose(linear[10:,1:4],0); assert np.allclose(linear[10:,4:6],1)
    (O/'feature_verification.json').write_text(json.dumps(dict(names=NAMES,prefix_invariance=True,future_perturbation=True,constant_and_linear_cases=True),indent=2),encoding='utf-8')
    method=round11_seed_ensemble if a.method=='gate' else round13_residual
    method.main(extra=x,out=O/a.method)
if __name__=='__main__': main()
