"""CPU/API parity and rejection/fallback tests for completed multi-horizon runs."""
import json,time
from collections import Counter
import numpy as np
import pandas as pd
import torch
from multihorizon_common import B,load_data
from multihorizon_predictor import MultiHorizonPredictor

def main():
    torch.set_num_threads(2); torch.backends.mha.set_fastpath_enabled(False)
    z=load_data(); dates=pd.to_datetime(z['time'],unit='s'); out=B/'round23'; rows=[]
    for path in sorted(out.glob('*.pt')):
        if not path.with_suffix('.json').exists(): continue
        m=MultiHorizonPredictor(out,path.stem)
        p=np.load(out/(path.stem+'_predictions.npz')); ids=p['indices']; errors=[]; times=[]; statuses=Counter()
        for at in np.linspace(0,len(ids)-1,120,dtype=int):
            i=int(ids[at]); length=m.history_seconds//5+1
            raw=z['values'][i-length+1:i+1].copy(); raw[z['missing'][i-length+1:i+1].astype(bool)]=np.nan
            v=pd.DataFrame(raw,index=dates[i-length+1:i+1],columns=z['names'])
            q=pd.DataFrame(np.where(np.isfinite(raw),'GOOD','BAD'),index=v.index,columns=v.columns)
            origin=dates[i]; now=origin+pd.Timedelta(milliseconds=100)
            start=time.perf_counter(); result=m.predict(v,q,origin,now); times.append((time.perf_counter()-start)*1000); statuses[result['status']]+=1
            if result['status']!='ok': continue
            delta=np.array([x['delta'] for x in result['predictions']]); error=float(np.max(abs(delta-p['prediction_delta'][at])))
            assert error<2e-4,(path.stem,i,error)
            errors.append(error)
            if len(errors)==1:
                future=v.copy(); future.loc[origin+pd.Timedelta(seconds=5)]=1e6
                assert m.predict(future,q.reindex(future.index,fill_value='GOOD'),origin,now)==result
                assert not m.predict(v,q,origin,origin+pd.Timedelta(seconds=5))['predictions']
                bad=q.copy(); bad.loc[:,m.names[1:]]='BAD'; fallback=m.predict(v,bad,origin,now)
                assert fallback['status']=='fallback' and all(x['delta']==0 for x in fallback['predictions'])
                bad=q.copy(); bad.loc[origin,m.names[0]]='BAD'
                assert not m.predict(v,bad,origin,now)['predictions']
            if len(errors)>=24: break
        assert len(errors)>=24,(path.stem,'Not enough healthy parity samples',statuses)
        rows.append(dict(stem=path.stem,checks=len(errors),max_delta_error=max(errors),sample_mean_ms=float(np.mean(times)),statuses=dict(statuses)))
    assert rows,'No completed models found'
    (out/'inference_verification.json').write_text(json.dumps(dict(passed=True,models=rows,scope='Healthy snapshot parity plus future isolation, stale rejection, target rejection, all-aux persistence fallback; not full stream or full-month fault evaluation'),indent=2),encoding='utf-8')
    print(json.dumps(rows))

if __name__=='__main__': main()
