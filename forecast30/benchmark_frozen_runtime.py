"""CPU batch-one predict API timing on fixed, evenly spaced replay origins."""
import collections
import hashlib
import json
import platform
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from frozen_research_candidate import FrozenResearchCandidate

B=Path(__file__).resolve().parent

def main():
    torch.set_num_threads(2)
    for item in json.loads((B/'round17/frozen_manifest.json').read_text())['files']:
        assert hashlib.sha256((B/item['path']).read_bytes()).hexdigest()==item['sha256']
    with np.load(B/'data.npz') as z:
        data={k:z[k] for k in z.files}
    dates=pd.to_datetime(data['time'],unit='s')
    ids=[]
    for day in range(26,31):
        with np.load(B/'round18'/f'2026-08-{day}_predictions.npz') as p:
            ids.extend(p['indices'][p['paired']].tolist())
    model=FrozenResearchCandidate(B)
    chosen=np.asarray(ids)[np.linspace(0,len(ids)-1,300,dtype=int)]
    inputs=[]
    for i in chosen:
        raw=data['values'][i-68:i+1].copy()
        raw[data['missing'][i-68:i+1].astype(bool)]=np.nan
        v=pd.DataFrame(raw,index=dates[i-68:i+1],columns=data['names']).loc[:,model.names]
        q=pd.DataFrame(np.where(np.isfinite(v),'GOOD','BAD'),index=v.index,columns=v.columns)
        inputs.append((v,q,dates[i],dates[i]+pd.Timedelta(milliseconds=100)))
    models={'original_tcn':model.tcns[0], 'current_frozen_candidate':model}
    for m in models.values():
        for args in inputs[:20]: m.predict(*args)
    measurements={k:[] for k in models}
    statuses={k:collections.Counter() for k in models}
    gate_active=0
    for i,args in enumerate(inputs):
        order=list(models) if i%2==0 else list(reversed(models))
        for name in order:
            start=time.perf_counter_ns()
            result=models[name].predict(*args)
            milliseconds=(time.perf_counter_ns()-start)/1e6
            assert result['prediction'] is not None
            measurements[name].append(milliseconds)
            statuses[name][result['status']]+=1
            if name=='current_frozen_candidate': gate_active+=int(result['flat_gate_active'])
    out=dict(device='CPU',cpu='AMD Ryzen 7 9700X, 8 cores / 16 logical processors',
             platform=platform.platform(),python=platform.python_version(),torch=torch.__version__,
             torch_threads=torch.get_num_threads(),batch_size=1,warmup_per_model=20,runs_per_model=300,
             scope='Warm predict API on prepared 12-channel history/quality buffers; includes internal preprocessing, quality guards, neural inference and candidate gating; excludes model loading, upstream buffer construction, stream feedback accounting, network and DCS reads.',
             selection='300 evenly spaced paired origins over seen final-five-day replay; alternating measurement order',
             candidate_gate_active=gate_active,models={})
    for name,a in measurements.items():
        out['models'][name]=dict(mean_ms=float(np.mean(a)),median_ms=float(np.median(a)),
            p95_ms=float(np.quantile(a,.95)),min_ms=float(np.min(a)),max_ms=float(np.max(a)),
            statuses=dict(statuses[name]),measurements_ms=a)
    (B/'round22/runtime_benchmark.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    for item in out['models'].values(): item.pop('measurements_ms')
    print(json.dumps(out,indent=2))

if __name__=='__main__': main()
