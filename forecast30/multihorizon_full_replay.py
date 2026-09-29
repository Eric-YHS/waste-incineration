"""Full-day protected API replay, per-horizon labels and identical baseline origins."""
import argparse,json,time
from collections import Counter
import numpy as np
import pandas as pd
import torch
import joblib
from multihorizon_common import B,HORIZONS,load_data,metric
from multihorizon_predictor import MultiHorizonPredictor
from round23_baselines import features

def main():
    p=argparse.ArgumentParser(); p.add_argument('--day',type=int,required=True); p.add_argument('--seed',type=int,default=42); args=p.parse_args()
    torch.set_num_threads(2); z=load_data(); out=B/'round23'/'protected'; out.mkdir(exist_ok=True)
    selection=json.loads((B/'round23/release_selection.json').read_text()); stem=selection['selected']['config']+'_release_'+str(args.seed)
    model=MultiHorizonPredictor(B/'round23',stem)
    start=int(np.datetime64(f'2026-08-{args.day:02d}','s').astype('int64')); ids=np.flatnonzero((z['time']>=start)&(z['time']<start+86400))
    first=max(0,int(ids[0])-max(model.history_seconds//5,240)); last=int(ids[-1])+1
    local={k:(v[first:last] if k!='names' else v) for k,v in z.items()}
    raw=local['values'].copy(); raw[local['missing'].astype(bool)]=np.nan
    dates=pd.to_datetime(local['time'],unit='s'); values=pd.DataFrame(raw,index=dates,columns=z['names'])
    quality=pd.DataFrame(np.where(np.isfinite(raw),'GOOD','BAD'),index=dates,columns=z['names'])
    ridge=joblib.load(B/'round23/ridge_post_shutdown.joblib')
    ridge_pred=ridge.predict(features(local))[ids-first]
    predictions=np.full((len(ids),4),np.nan); statuses=[]; reasons=Counter(); timings=[]
    for k,i in enumerate(ids):
        row=int(i-first); low=row-model.history_seconds//5
        origin=dates[row]; start_ns=time.perf_counter_ns()
        result=model.predict(values.iloc[low:row+1],quality.iloc[low:row+1],origin,origin+pd.Timedelta(milliseconds=100))
        timings.append((time.perf_counter_ns()-start_ns)/1e6); statuses.append(result['status'])
        if result['reason']: reasons[result['reason']]+=1
        if result['predictions']: predictions[k]=[item['delta'] for item in result['predictions']]
        if k%3000==0: print(json.dumps(dict(day=args.day,processed=k,total=len(ids))),flush=True)
    report=dict(day=args.day,stem=stem,origins=len(ids),statuses=dict(Counter(statuses)),reasons=dict(reasons),
                measured_mean_ms=float(np.mean(timings)),timing_caveat='May run concurrently with other day replays; not isolated benchmark',horizons={})
    for j,h in enumerate(HORIZONS):
        truth=np.full(len(ids),np.nan); exists=ids+h//5<len(z['y']); truth[exists]=z['y'][ids[exists]+h//5].astype(float)-z['y'][ids[exists]].astype(float)
        issued=np.isfinite(predictions[:,j]); mask=issued&np.isfinite(truth); ii=ids[mask]; past=z['y'][ii]-z['y'][ii-12]
        report['horizons'][str(h)]=dict(issued=int(issued.sum()),scored=int(mask.sum()),unscored=int((issued&~mask).sum()),
            candidate=metric(truth[mask],predictions[mask,j],past),persistence=metric(truth[mask],np.zeros(mask.sum()),past),
            past60_trend=metric(truth[mask],past*h/60,past),ridge=metric(truth[mask],ridge_pred[mask,j],past))
    np.savez_compressed(out/f'day{args.day}_seed{args.seed}.npz',indices=ids,prediction_delta=predictions,status=np.asarray(statuses),ridge_delta=ridge_pred)
    (out/f'day{args.day}_seed{args.seed}.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('DONE '+json.dumps(report),flush=True)

if __name__=='__main__': main()
