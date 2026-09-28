"""Fixed forward episodes through actual stream and ensemble protection paths."""
import json,time
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from robust_predictor import RobustPredictor
from research_ensemble_gate import EnsembleGatePredictor
from stream_predict import SteamStream
from continuous_fault_replay import score
B=Path(__file__).resolve().parent; O=B/'round15'; O.mkdir(exist_ok=True)
PROTOCOL=dict(episodes=[['early','2026-08-11T10:45:00'],['pre_shutdown','2026-08-14T10:45:00'],['post_shutdown','2026-08-24T10:45:00']],
    duration_seconds=2100,onset_seconds=600,restore_seconds=1200,
    scenarios=['clean','offset_positive','offset_negative','ramp_then_hold','frozen','missing','missing_all_aux'],
    amplitude='Same injected values for both models: 2 seed42 TCN training standard deviations, two steam pressures',
    models=['tcn42','ensemble_gate'],selection='Fixed first forward-evaluation day and clock; no outcome-based episode selection',
    limits='Three development-month snapshots of continuous operation, not full-month operational evaluation or real field faults',
    invariants='Unaffected pre-onset, recovery after340s, accounting, rejected values never averaged; gate not promoted')

def main(episodes=None,output=None,frozen=False):
    global O
    if output is not None:
        O=Path(output); O.mkdir(parents=True,exist_ok=True)
    if episodes is not None: PROTOCOL['episodes']=episodes
    if frozen: PROTOCOL['models']=['tcn42','frozen_candidate']
    (O/'protocol.json').write_text(json.dumps(PROTOCOL,indent=2),encoding='utf-8'); torch.set_num_threads(2)
    with np.load(B/'data.npz') as a: z={k:a[k] for k in a.files}
    times=pd.to_datetime(z['time'],unit='s'); results=[]; began=time.time()
    for fold,date in PROTOCOL['episodes']:
        reference=RobustPredictor(B/'round5',f'pressure_invariant_{fold}_42')
        if frozen:
            from frozen_research_candidate import FrozenResearchCandidate
            models=[('tcn42',reference),('frozen_candidate',FrozenResearchCandidate(B))]
        else: models=[('tcn42',reference),('ensemble_gate',EnsembleGatePredictor(B,fold))]
        channels=[list(z['names']).index(n) for n in reference.names]
        start=int(np.searchsorted(z['time'],pd.Timestamp(date).value//10**9)); ids=np.arange(start,start+420); elapsed=np.arange(420)*5
        raw=z['values'][ids][:,channels].copy(); quality=np.where(z['missing'][ids][:,channels],'BAD','GOOD')
        truth=z['y'][ids+6].copy(); truth[z['missing'][ids+6,0].astype(bool)]=np.nan
        for label,model in models:
            for attack in PROTOCOL['scenarios']:
                changed=raw.copy(); q=quality.copy(); fault=(elapsed>=600)&(elapsed<1200)
                for c in reference.ps:
                    if attack in ['offset_positive','offset_negative']: changed[fault,c]+=(2 if attack=='offset_positive' else -2)*reference.s['std'][c]
                    elif attack=='ramp_then_hold': changed[fault,c]+=2*reference.s['std'][c]*np.minimum((elapsed[fault]-600)/300,1)
                    elif attack=='frozen': changed[fault,c]=raw[119,c]
                    elif attack=='missing': q[fault,c]='BAD'
                if attack=='missing_all_aux': q[fault,1:]='BAD'
                stream=SteamStream(model); predictions=[]; statuses=[]
                for k,i in enumerate(ids):
                    record=dict(timestamp=str(times[i]),received_at=str(times[i]+pd.Timedelta(milliseconds=100)),
                        values={n:float(changed[k,c]) if np.isfinite(changed[k,c]) else None for c,n in enumerate(model.names)},quality=dict(zip(model.names,q[k])))
                    answer=stream.push(record); f=answer['forecast']; predictions.append(f['prediction'] if f['prediction'] is not None else np.nan); statuses.append(f['status'])
                    m=answer['monitoring']; assert m['issued']==m['scored']+m['unscored']+m['pending_labels']
                pred=np.array(predictions); status=np.array(statuses)
                if attack=='clean': clean=pred.copy(); clean_status=status.copy()
                for mask in [(elapsed>=340)&(elapsed<600),elapsed>=1540]:
                    np.testing.assert_allclose(pred[mask],clean[mask],atol=2e-4,rtol=0,equal_nan=True)
                    assert np.array_equal(status[mask],clean_status[mask])
                phases={}
                for phase,left,right in [('before',340,600),('onset',600,930),('sustained',930,1200),('recovery',1200,1540),('recovered',1540,2100)]:
                    ix=(elapsed>=left)&(elapsed<right)
                    phases[phase]=dict(**score(truth[ix],pred[ix]),origins=int(ix.sum()),statuses=dict(Counter(status[ix])),coverage=float(np.isfinite(pred[ix]).mean()),change_from_clean=float(np.nanmean(abs(pred[ix]-clean[ix]))))
                after=np.flatnonzero(elapsed>=1200); matches=np.isclose(pred,clean,atol=2e-4,rtol=0,equal_nan=True)&(status==clean_status)
                stable=np.logical_and.accumulate(matches[after][::-1])[::-1]; recovery=int(elapsed[after[np.flatnonzero(stable)[0]]]-1200) if stable.any() else None
                episode_key=f'{fold}_{date[:10]}' if frozen else fold
                results.append(dict(fold=episode_key,model=label,attack=attack,phases=phases,recovery_seconds=recovery,accounting=answer['monitoring']))
                np.savez_compressed(O/f'{label}_{episode_key}_{attack}.npz',indices=ids,elapsed=elapsed,prediction=pred,truth=truth,status=status)
                (O/'results_partial.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
                print(json.dumps(dict(fold=fold,model=label,attack=attack,recovery=recovery,seconds=round(time.time()-began,1))),flush=True)
    (O/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print('PASS',len(results),'continuous episodes',flush=True)
if __name__=='__main__': main()
