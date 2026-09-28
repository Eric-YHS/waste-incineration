"""Adversarial temporal contract checks using the actual frozen CPU predictor."""
import copy,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from robust_predictor import RobustPredictor
from stream_predict import SteamStream

B=Path(__file__).resolve().parent
def replay(records,model):
    stream=SteamStream(model); out=[]
    for r in records:
        a=stream.push(r); m=a['monitoring']
        assert m['issued']==m['scored']+m['unscored']+m['pending_labels']
        assert m['expected_grid_slots']==sum(m['status_counts'].values())+m['missing_grid_slots']
        out.append(a)
    return stream,out

def main():
    torch.set_num_threads(2); model=RobustPredictor(B/'round5','pressure_invariant_release_42')
    records=[json.loads(l) for l in (B/'round5'/'stream_example.jsonl').read_text(encoding='utf-8').splitlines()]; checks=[]
    _,normal=replay(records,model); assert normal[-1]['monitoring']['issued']==32; checks.append('normal_accounting')
    # Real 1-second ingress: intermediate values cannot change 5-second point samples.
    dense=[]
    for i,r in enumerate(records):
        if i:
            for k in range(1,5):
                a=copy.deepcopy(records[i-1]); t=pd.Timestamp(a['timestamp'])+pd.Timedelta(seconds=k)
                a['timestamp']=str(t); a['received_at']=str(t+pd.Timedelta(milliseconds=100))
                a['values']={n:999999. for n in a['values']}; dense.append(a)
        dense.append(r)
    _,out=replay(dense,model); grid=[a for a in out if a['forecast'] is not None]
    assert [a['forecast'] for a in grid]==[a['forecast'] for a in normal]; checks.append('one_second_ingress_no_averaging')
    # Off-grid measurements must expose missing opportunities rather than look healthy.
    shifted=copy.deepcopy(records)
    for r in shifted:
        r['timestamp']=str(pd.Timestamp(r['timestamp'])+pd.Timedelta(milliseconds=100))
        r['received_at']=str(pd.Timestamp(r['timestamp'])+pd.Timedelta(milliseconds=100))
    _,out=replay(shifted,model); m=out[-1]['monitoring']
    assert m['missing_grid_slots']==99 and m['issued']==0 and m['prediction_coverage']==0; checks.append('misaligned_sampling_visible')
    gapped=records[:74]+records[75:]; _,out=replay(gapped,model)
    assert out[-1]['monitoring']['missing_grid_slots']==1 and out[-1]['monitoring']['unscored']>=1; checks.append('missing_target_not_scored')
    bad=copy.deepcopy(records); bad[74]['quality'][model.names[0]]='BAD'; _,out=replay(bad,model)
    assert out[74]['matured_feedback'] is None and out[74]['monitoring']['unscored']==1; checks.append('bad_target_not_scored')
    stale=copy.deepcopy(records)
    for r in stale: r['received_at']=str(pd.Timestamp(r['timestamp'])+pd.Timedelta(seconds=10))
    _,out=replay(stale,model); assert out[-1]['monitoring']['issued']==0 and out[-1]['forecast']['reason']=='stale_input'; checks.append('stale_stream_zero_coverage')
    aware=copy.deepcopy(records)
    for r in aware:
        for k in ['timestamp','received_at']: r[k]=str(pd.Timestamp(r[k]).tz_localize('Asia/Shanghai'))
    _,out=replay(aware,model)
    assert np.isclose(out[-1]['forecast']['prediction'],normal[-1]['forecast']['prediction']); checks.append('timezone_aware_equivalence')
    stream=SteamStream(model); a=copy.deepcopy(records[0]); a['received_at']=str(pd.Timestamp(a['timestamp'])+pd.Timedelta(seconds=10)); stream.push(a)
    before=(stream.last,stream.scored,stream.grid_slots,len(stream.rows))
    try: stream.push(records[1])
    except ValueError as e: assert 'Receive timestamps' in str(e)
    else: raise AssertionError('Receive time reversal accepted')
    assert before==(stream.last,stream.scored,stream.grid_slots,len(stream.rows)); checks.append('receive_reversal_rejected_without_mutation')
    try: stream.push(aware[1])
    except ValueError as e: assert 'timezone awareness' in str(e)
    else: raise AssertionError('Timezone awareness change accepted')
    checks.append('timezone_switch_rejected')
    result=dict(passed=True,checks=checks,normal_monitoring=normal[-1]['monitoring'])
    (B/'round5'/'stream_contract_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))

if __name__=='__main__': main()
