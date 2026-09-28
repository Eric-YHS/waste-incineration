"""Local CPU end-to-end research interface latency; not an industrial SLA."""
import json,platform,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from research_transformer_gate import ResearchGatePredictor

B=Path(__file__).resolve().parent
torch.set_num_threads(2)
with np.load(B/'data.npz') as a: z={k:a[k] for k in a.files}
a=np.load(B/'round10'/'post_shutdown_42_predictions.npz')
m=ResearchGatePredictor(B,'post_shutdown',42)
for i in a['indices'][::100]:
    i=int(i); raw=z['values'][i-68:i+1].copy(); raw[z['missing'][i-68:i+1].astype(bool)]=np.nan
    dates=pd.to_datetime(z['time'][i-68:i+1],unit='s')
    v=pd.DataFrame(raw,index=dates,columns=z['names'])
    q=pd.DataFrame(np.where(np.isfinite(raw),'GOOD','BAD'),index=dates,columns=z['names'])
    origin=dates[-1]; now=origin+pd.Timedelta(milliseconds=100)
    if m.predict(v,q,origin,now)['flat_gate_active']: break
else: raise RuntimeError('No active gate sample')
rows=[]
for name,model in [('tcn',m.tcn),('transformer_gate',m)]:
    for _ in range(10): model.predict(v,q,origin,now)
    elapsed=[]
    for _ in range(100):
        start=time.perf_counter(); model.predict(v,q,origin,now); elapsed.append((time.perf_counter()-start)*1000)
    rows.append(dict(model=name,median_ms=float(np.median(elapsed)),p95_ms=float(np.quantile(elapsed,.95))))
result=dict(platform=platform.platform(),processor=platform.processor(),torch=torch.__version__,threads=2,repetitions=100,
    scope='Warm repeated input, includes quality checks, feature generation and inference; excludes loading and data collection.',results=rows)
(B/'round10'/'cpu_latency.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result))
