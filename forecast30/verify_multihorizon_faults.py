"""Continuous real-history stream checks; faults are synthetic, not field evidence."""
import json
from collections import Counter
import numpy as np
import pandas as pd
import torch
from multihorizon_common import B,load_data
from multihorizon_predictor import MultiHorizonPredictor
from multihorizon_stream import MultiHorizonStream

def main():
    torch.set_num_threads(2); z=load_data(); directory=B/'round23'
    config=json.loads((directory/'release_selection.json').read_text())['selected']['config']
    model=MultiHorizonPredictor(directory,config+'_release_42'); rows=[]
    for day in [26,28]:
        start=int(np.datetime64(f'2026-08-{day}T09:00:00','s').astype('int64'))
        ids=np.flatnonzero((z['time']>=start)&(z['time']<start+2100))
        for fault in ['clean','three_aux_missing','pressure_offset','stale','target_bad']:
            stream=MultiHorizonStream(model); statuses=Counter(); recovery=None; max_feedback=0
            for j,i in enumerate(ids):
                if j==252: continue  # One missing grid observation after the injected fault.
                t=pd.Timestamp(int(z['time'][i]),unit='s'); values={n:float(v) if np.isfinite(v) else None for n,v in zip(model.names,z['values'][i])}
                quality={n:'BAD' if bad else 'GOOD' for n,bad in zip(model.names,z['missing'][i])}
                received=t+pd.Timedelta(milliseconds=100); active=144<=j<168
                if active:
                    if fault=='three_aux_missing':
                        for name in model.names[1:4]: quality[name]='BAD'; values[name]=None
                    if fault=='pressure_offset':
                        for c in model.ps: values[model.names[c]]+=2*float(model.s['std'][c])
                    if fault=='stale': received=t+pd.Timedelta(seconds=3)
                    if fault=='target_bad': quality[model.names[0]]='BAD'
                result=stream.push(dict(timestamp=str(t),received_at=str(received),values=values,quality=quality))
                max_feedback=max(max_feedback,len(result['matured_feedback']))
                if result['forecast']:
                    statuses[result['forecast']['status']]+=1
                    if j>=168 and recovery is None and result['forecast']['status']=='ok': recovery=(j-168)*5
            assert max_feedback==4 and recovery is not None and recovery<=340,(day,fault,recovery)
            if fault=='three_aux_missing': assert statuses['fallback']>0
            if fault in ['target_bad','stale']: assert statuses['unavailable']>68
            for c in result['monitoring'].values(): assert c['issued']==c['scored']+c['unscored']+c['pending']
            rows.append(dict(day=day,fault=fault,statuses=dict(statuses),recovery_seconds=recovery,monitoring=result['monitoring']))
    (directory/'continuous_fault_verification.json').write_text(json.dumps(dict(passed=True,streams=rows,
        scope='Ten 35-minute real-history streams with synthetic faults, exact-label accounting and recovery. Not all faults, not field validation; reported errors include the intentionally injected inputs.'),indent=2),encoding='utf-8')
    print('PASS',len(rows),'continuous streams; maximum observed recovery seconds:',max(r['recovery_seconds'] for r in rows))

if __name__=='__main__': main()
