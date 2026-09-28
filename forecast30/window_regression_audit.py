"""Fixed clock-window audit; no candidate update or window-based routing."""
import json,hashlib
from pathlib import Path
import numpy as np
from round7_flat_gate import metrics
B=Path(__file__).resolve().parent; O=B/'round19'; O.mkdir(exist_ok=True)
def main():
    for item in json.loads((B/'round17'/'frozen_manifest.json').read_text())['files']:
        assert hashlib.sha256((B/item['path']).read_bytes()).hexdigest()==item['sha256']
    with np.load(B/'data.npz') as a: y=a['y'].astype('float64'); time=a['time']
    parts=[dict(np.load(B/'round18'/f'2026-08-{d}_predictions.npz')) for d in range(26,31)]
    ids=np.concatenate([a['indices'] for a in parts]); valid=np.concatenate([a['paired'] for a in parts]); gate=np.concatenate([a['gate_active'] for a in parts])
    pred=np.concatenate([a['prediction'] for a in parts],axis=1); assert len(ids)==86400 and (np.diff(ids)==1).all()
    a,b=[dict(np.load(B/'round9'/f'small_transformer_release_{s}_predictions.npz')) for s in [42,123]]
    assert np.array_equal(a['indices'],b['indices'])
    raw=np.full(len(y),np.nan); raw[a['indices']]=(a['prediction'].astype('float64')+b['prediction'].astype('float64'))/2
    true=np.full(len(ids),np.nan); good=ids+6<len(y); true[good]=y[ids[good]+6]
    delta=true-y[ids]; errors=abs(pred-true); rows=[]; summaries=[]
    for seconds in [300,900,3600]:
        blocks=time[ids]//seconds; current=[]
        for block in np.unique(blocks):
            ix=(blocks==block)&valid
            if ix.sum()<.9*(seconds//5): continue
            means=errors[:,ix].mean(axis=1); active=ix&gate&np.isfinite(raw[ids]); count=int(active.sum())
            decomposition=None
            if count:
                base=float(errors[0,active].mean()); tf=float(abs(raw[ids[active]]-true[active]).mean()); final=float(errors[1,active].mean())
                decomposition=dict(n=count,baseline_mae=base,raw_transformer_mae=tf,gated_mae=final,
                    backbone_change=tf-base,gate_change=final-tf)
            row=dict(seconds=seconds,start=str(np.datetime64(int(block*seconds),'s')),n=int(ix.sum()),baseline_mae=float(means[0]),candidate_mae=float(means[1]),
                absolute_change=float(means[1]-means[0]),relative_change=float(means[1]/means[0]-1),flat_fraction=float(np.mean(abs(delta[ix])<.2)),
                large_fraction=float(np.mean(abs(delta[ix])>.5)),gate_fraction=float(np.mean(gate[ix])),decomposition=decomposition)
            current.append(row); rows.append(row)
        diffs=np.array([r['absolute_change'] for r in current]); ratios=np.array([r['relative_change'] for r in current])
        summary=dict(seconds=seconds,windows=len(current),improved_fraction=float(np.mean(diffs<0)),worse5_fraction=float(np.mean(ratios>.05)),
            worse_absolute002_fraction=float(np.mean(diffs>.02)),absolute_change_quantiles=np.quantile(diffs,[.05,.5,.95]).tolist(),
            baseline_window_mae_p95=float(np.quantile([r['baseline_mae'] for r in current],.95)),candidate_window_mae_p95=float(np.quantile([r['candidate_mae'] for r in current],.95)),
            worst_absolute=sorted(current,key=lambda r:r['absolute_change'],reverse=True)[:5])
        summaries.append(summary)
    active=valid&gate&np.isfinite(raw[ids]); attribution={}
    for name,p in [('tcn',pred[0]),('transformer_without_gate',raw[ids]),('candidate',pred[1])]:
        attribution[name]=metrics(delta[active],p[active]-y[ids[active]])
    (O/'results.json').write_text(json.dumps(dict(windows=rows,summary=summaries,gate_active_subset=attribution,
        caveat='Same seen month. Diagnostic clock bins overlap across scales, not independent repeated trials. No future-based routing or tuning.'),indent=2),encoding='utf-8')
    print(json.dumps(dict(summary=summaries,gate_active_subset=attribution)))
if __name__=='__main__': main()
