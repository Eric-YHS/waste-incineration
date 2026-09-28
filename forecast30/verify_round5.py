"""Production path versus GPU audit, realistic corruptions and delayed feedback."""
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from robust_predictor import RobustPredictor
from stream_predict import SteamStream

B=Path(__file__).resolve().parent
def main():
    torch.set_num_threads(2)
    with np.load(B/'data.npz') as source: z={k:source[k] for k in source.files}
    dates=pd.to_datetime(z['time'],unit='s'); rows=[]
    for fold,seed in [(f,s) for f in ['early','pre_shutdown','post_shutdown'] for s in [42,123]]+[('release',42)]:
        stem=f'pressure_invariant_{fold}_{seed}'; model=RobustPredictor(B/'round5',stem)
        channels=[list(z['names']).index(n) for n in model.names]
        for path in sorted((B/'round5').glob(f'audit_pressure_invariant_{fold}_{seed}_*.npz')):
            if 'full_clean' in path.name: continue
            attack=path.stem.split(f'_{seed}_',1)[1]; a=np.load(path)
            chosen=np.linspace(0,len(a['indices'])-1,12,dtype=int)
            for k in chosen:
                i=int(a['indices'][k]); raw=z['values'][i-68:i+1,channels].copy(); miss=z['missing'][i-68:i+1,channels].astype(bool)
                if miss.any(): continue
                v=pd.DataFrame(raw,index=dates[i-68:i+1],columns=model.names); q=pd.DataFrame('GOOD',index=v.index,columns=v.columns)
                ps=model.ps
                if attack.startswith('bias_'):
                    chans=ps[:1] if attack=='bias_drum_only' else ps[1:] if attack=='bias_header_only' else ps
                    for c in chans: v.iloc[:,c]+=(-2 if attack=='bias_negative' else 2)*model.s['std'][c]
                elif attack=='step_60s':
                    for c in ps: v.iloc[-13:,c]+=2*model.s['std'][c]
                elif attack=='ramp_330s':
                    for c in ps: v.iloc[-67:,c]+=np.linspace(0,2,67,dtype=np.float32)*model.s['std'][c]
                elif attack=='missing_pressure': q.iloc[:,ps]='BAD'
                elif attack=='missing_all_aux': q.iloc[:,1:]='BAD'
                elif attack=='frozen_pressure':
                    for c in ps: v.iloc[-13:,c]=v.iloc[-13,c]
                elif attack=='spike_pressure':
                    for c in ps: v.iloc[-1,c]+=10*model.s['std'][c]
                p=model.predict(v,q,dates[i],dates[i]+pd.Timedelta(milliseconds=100)); delta=abs(p['prediction']-a['prediction'][k])
                assert delta<2e-4,(fold,seed,attack,i,delta)
                rows.append(dict(fold=fold,seed=seed,attack=attack,index=i,difference=delta,status=p['status']))
    model=RobustPredictor(B/'round5','pressure_invariant_release_42'); stream=SteamStream(model)
    start=int(np.load(B/'round5'/'pressure_invariant_release_42_predictions.npz')['indices'][0])-68
    outputs=[]; records=[]
    for i in range(start,start+100):
        values={n:float(z['values'][i,list(z['names']).index(n)]) for n in model.names}
        quality={n:'BAD' if z['missing'][i,list(z['names']).index(n)] else 'GOOD' for n in model.names}
        values={n:v if np.isfinite(v) else None for n,v in values.items()}
        record=dict(timestamp=str(dates[i]),received_at=str(dates[i]+pd.Timedelta(milliseconds=100)),values=values,quality=quality)
        records.append(record); outputs.append(stream.push(record))
    assert all(r['matured_feedback'] is None for r in outputs[:74])
    assert outputs[74]['matured_feedback'] is not None
    assert outputs[74]['monitoring']['scored']==1
    assert abs(outputs[74]['matured_feedback']['prediction']-outputs[68]['forecast']['prediction'])<1e-12
    try: stream.push(records[-1])
    except ValueError: pass
    else: raise AssertionError('duplicate not rejected')
    qmodel=model; idx=dates[start:start+69]; raw=z['values'][start:start+69].copy(); raw[z['missing'][start:start+69].astype(bool)]=np.nan
    v=pd.DataFrame(raw,index=idx,columns=z['names']); q=pd.DataFrame(np.where(np.isfinite(raw),'GOOD','BAD'),index=idx,columns=z['names']); origin=idx[-1]; now=origin+pd.Timedelta(milliseconds=100)
    p=qmodel.predict(v,q,origin,now); future=v.copy(); future.loc[origin+pd.Timedelta(seconds=5)]=999999
    assert qmodel.predict(future,q.reindex(future.index,fill_value='GOOD'),origin,now)==p
    assert qmodel.predict(v,q,origin,origin+pd.Timedelta(seconds=5))['reason']=='stale_input'
    qq=q.copy(); qq.iloc[-1,0]='BAD'; assert qmodel.predict(v,qq,origin,now)['prediction'] is None
    vv=v.copy(); vv.iloc[-1,0]=0; assert qmodel.predict(vv,q,origin,now)['status']=='out_of_scope'
    times=[]
    for _ in range(100):
        began=time.perf_counter(); qmodel.predict(v,q,origin,now); times.append((time.perf_counter()-began)*1000)
    result=dict(comparisons=len(rows),maximum_difference=max(r['difference'] for r in rows),rows=rows,
        delayed_feedback=True,duplicate_rejected=True,future_isolation=True,stale_rejected=True,bad_target_rejected=True,low_flow_rejected=True,
        median_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)),torch=torch.__version__)
    (B/'round5'/'local_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (B/'round5'/'stream_example.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in records),encoding='utf-8')
    (B/'round5'/'stream_example_expected.json').write_text(json.dumps(outputs[-1],ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASS',result['comparisons'],'GPU/CPU comparisons; causal feedback and fault checks; median_ms',result['median_ms'])

if __name__=='__main__': main()
