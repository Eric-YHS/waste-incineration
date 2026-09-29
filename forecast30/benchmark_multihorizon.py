"""Batch-one CPU timing of all four point horizons together, after warmup."""
import json,platform,time
from collections import Counter
import numpy as np
import pandas as pd
import torch
from multihorizon_common import B,load_data
from multihorizon_predictor import MultiHorizonPredictor

def main():
    torch.set_num_threads(2); z=load_data(); out=B/'round23'
    config=json.loads((out/'release_selection.json').read_text())['selected']['config']; model=MultiHorizonPredictor(out,config+'_release_42')
    ids=np.flatnonzero((z['time']>=int(np.datetime64('2026-08-26','s').astype('int64')))&(z['time']<int(np.datetime64('2026-08-31','s').astype('int64'))))
    dates=pd.to_datetime(z['time'],unit='s'); prepared=[]
    for i in ids[np.linspace(0,len(ids)-1,300,dtype=int)]:
        n=model.history_seconds//5+1; raw=z['values'][i-n+1:i+1].copy(); raw[z['missing'][i-n+1:i+1].astype(bool)]=np.nan
        v=pd.DataFrame(raw,index=dates[i-n+1:i+1],columns=z['names']); q=pd.DataFrame(np.where(np.isfinite(raw),'GOOD','BAD'),index=v.index,columns=v.columns)
        prepared.append((v,q,dates[i],dates[i]+pd.Timedelta(milliseconds=100)))
    for args in prepared[:20]: model.predict(*args)
    timing=[]; statuses=Counter()
    for args in prepared:
        start=time.perf_counter_ns(); result=model.predict(*args); timing.append((time.perf_counter_ns()-start)/1e6)
        assert len(result['predictions'])==4; statuses[result['status']]+=1
    result=dict(model=config,processor=platform.processor(),platform=platform.platform(),torch=torch.__version__,threads=2,warmup=20,runs=300,
                mean_ms=float(np.mean(timing)),median_ms=float(np.median(timing)),p95_ms=float(np.quantile(timing,.95)),statuses=dict(statuses),
                scope='All four horizons in one predict call; includes internal features/guards, excludes model loading, construction of upstream history buffer, network/DCS and stream accounting',measurements_ms=timing)
    (out/'runtime_benchmark.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); result.pop('measurements_ms'); print(json.dumps(result))

if __name__=='__main__': main()
