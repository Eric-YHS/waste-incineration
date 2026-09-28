from pathlib import Path
import json
import numpy as np
B=Path(__file__).resolve().parent; z=np.load(B/'data.npz'); out=B/'round3'; records=[]
for seed in [42,123]:
    stem=f'rates_tcn12_release_{seed}'; a=np.load(out/(stem+'_guarded_v3.npz')); ids=a['indices']; pred=a['prediction']; truth=z['y'][ids+6]
    picks=set(np.linspace(0,len(ids)-1,12,dtype=int).tolist())
    picks.update(np.argsort(abs(pred-truth))[-3:].tolist())
    bad=np.flatnonzero(a['bad_channel_count']>0)
    if len(bad): picks.update(bad[:3].tolist())
    examples=[dict(index=int(ids[i]),origin=str(np.datetime64(int(z['time'][ids[i]]),'s')),current=float(z['y'][ids[i]]),actual=float(truth[i]),prediction=float(pred[i]),bad_channel_count=int(a['bad_channel_count'][i])) for i in sorted(picks)]
    records.append(dict(seed=seed,examples=examples,mae=float(abs(pred-truth).mean()),worst_examples=sorted(examples,key=lambda e:abs(e['prediction']-e['actual']),reverse=True)[:3]))
    # Small chart sample, not the entire remote prediction matrix.
    take=(z['time'][ids]+30>=np.datetime64('2026-08-26T12:00','s').astype('int64'))&(z['time'][ids]+30<=np.datetime64('2026-08-26T13:00','s').astype('int64'))
    np.savez_compressed(out/(stem+'_preview.npz'),indices=ids[take],prediction=pred[take])
(out/'release_golden.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
print('Golden inference examples and worst cases saved.')
