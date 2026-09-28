"""Fixed continuous fault episodes through the actual event-driven CPU interface."""
import json,time
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from robust_predictor import RobustPredictor
from stream_predict import SteamStream

B=Path(__file__).resolve().parent; O=B/'round5'/'continuous'; O.mkdir(exist_ok=True)
PROTOCOL=dict(starts=['2026-08-26T10:45:00','2026-08-28T10:45:00','2026-08-30T10:45:00'],
    duration_seconds=2100,onset_seconds=600,restore_seconds=1200,
    scenarios=['clean','offset_positive','offset_negative','ramp_then_hold','frozen','missing'],
    amplitude='2 training standard deviations of each of the two steam pressures',
    ramp_seconds=300,models=['retained','pressure_invariant'],
    selection='Fixed dates including known 11:00 difficult period. Descriptive engineering audit, not unseen validation. No model/threshold tuning.',
    recovery='Compare against the same model on the identical clean episode, including status. Require exact recovery once all contaminated history leaves the 340s buffer.')

def score(truth,pred):
    valid=np.isfinite(truth)&np.isfinite(pred); e=abs(truth[valid]-pred[valid])
    return dict(n=int(valid.sum()),mae=float(e.mean()) if len(e) else None,p95=float(np.quantile(e,.95)) if len(e) else None,max=float(e.max()) if len(e) else None)

def main():
    (O/'protocol.json').write_text(json.dumps(PROTOCOL,indent=2),encoding='utf-8')
    torch.set_num_threads(2)
    with np.load(B/'data.npz') as f: z={k:f[k] for k in f.files}
    times=pd.to_datetime(z['time'],unit='s'); results=[]; began=time.time()
    for label,folder,stem in [('retained','round3','rates_tcn12_release_42'),('pressure_invariant','round5','pressure_invariant_release_42')]:
        model=RobustPredictor(B/folder,stem); channels=[list(z['names']).index(n) for n in model.names]
        for date in PROTOCOL['starts']:
            start=int(np.searchsorted(z['time'],pd.Timestamp(date).value//10**9)); ids=np.arange(start,start+420)
            raw=z['values'][ids][:,channels].copy(); quality=np.where(z['missing'][ids][:,channels],'BAD','GOOD'); elapsed=np.arange(420)*5
            truth=z['y'][ids+6].copy(); truth[z['missing'][ids+6,0].astype(bool)]=np.nan
            clean=None; clean_status=None
            for attack in PROTOCOL['scenarios']:
                changed=raw.copy(); q=quality.copy(); fault=(elapsed>=600)&(elapsed<1200)
                for c in model.ps:
                    if attack in ['offset_positive','offset_negative']:
                        changed[fault,c]+=(2 if attack=='offset_positive' else -2)*model.s['std'][c]
                    elif attack=='ramp_then_hold': changed[fault,c]+=2*model.s['std'][c]*np.minimum((elapsed[fault]-600)/300,1)
                    elif attack=='frozen': changed[fault,c]=raw[119,c]
                    elif attack=='missing': q[fault,c]='BAD'
                stream=SteamStream(model); predictions=[]; statuses=[]; reasons=[]
                for k,i in enumerate(ids):
                    record=dict(timestamp=str(times[i]),received_at=str(times[i]+pd.Timedelta(milliseconds=100)),
                        values={n:float(changed[k,c]) if np.isfinite(changed[k,c]) else None for c,n in enumerate(model.names)},
                        quality=dict(zip(model.names,q[k])))
                    answer=stream.push(record); f=answer['forecast']; predictions.append(f['prediction'] if f['prediction'] is not None else np.nan)
                    statuses.append(f['status']); reasons.append(f.get('reason'))
                    m=answer['monitoring']; assert m['issued']==m['scored']+m['unscored']+m['pending_labels']
                pred=np.array(predictions); status=np.array(statuses)
                if attack=='clean': clean=pred.copy(); clean_status=status.copy()
                before=(elapsed>=340)&(elapsed<600); recovered=elapsed>=1540
                assert np.allclose(pred[before],clean[before],atol=2e-4,equal_nan=True)
                assert np.allclose(pred[recovered],clean[recovered],atol=2e-4,equal_nan=True)
                assert np.array_equal(status[recovered],clean_status[recovered])
                phases={}
                for phase,left,right in [('before',340,600),('onset',600,930),('sustained',930,1200),('recovery',1200,1540),('recovered',1540,2100)]:
                    ix=(elapsed>=left)&(elapsed<right)
                    phases[phase]=dict(**score(truth[ix],pred[ix]),origins=int(ix.sum()),statuses=dict(Counter(status[ix])),
                        prediction_coverage=float(np.isfinite(pred[ix]).mean()),mean_change_from_clean=float(np.nanmean(abs(pred[ix]-clean[ix]))))
                after=np.flatnonzero(elapsed>=1200)
                matches=np.isclose(pred,clean,atol=2e-4,equal_nan=True)&(status==clean_status)
                stable=np.logical_and.accumulate(matches[after][::-1])[::-1]
                recovery_seconds=int(elapsed[after[np.flatnonzero(stable)[0]]]-1200) if stable.any() else None
                row=dict(model=label,start=date,attack=attack,phases=phases,stable_recovery_seconds=recovery_seconds,
                    final_monitoring=answer['monitoring'],before_unchanged=True,after_340s_recovered=True)
                results.append(row)
                name=f'{label}_{date[:10]}_{attack}'
                np.savez_compressed(O/(name+'.npz'),indices=ids,elapsed_seconds=elapsed,prediction=pred,truth=truth,status=status,reasons=np.array([r or '' for r in reasons]))
                print(json.dumps(dict(model=label,start=date,attack=attack,recovery_seconds=recovery_seconds,seconds=round(time.time()-began,1))),flush=True)
    (O/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print('PASS continuous causality, accounting and recovery checks',len(results),flush=True)

if __name__=='__main__': main()
