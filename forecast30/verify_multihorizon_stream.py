"""Check concurrent horizons, exact label maturity, gaps and issuance cadence."""
import json
import pandas as pd
from multihorizon_common import B,HORIZONS
from multihorizon_stream import MultiHorizonStream

class ExamplePredictor:
    names=['flow']; history_seconds=10
    def predict(self,v,q,origin,received):
        if (received-origin).total_seconds()>2 or q.loc[origin,'flow']!='GOOD':
            return dict(status='unavailable',predictions=[])
        return dict(status='ok',predictions=[dict(horizon_seconds=int(h),target_time=str(origin+pd.Timedelta(seconds=int(h))),
                     prediction=float(v.loc[origin,'flow'])+h/100) for h in HORIZONS])

def main():
    stream=MultiHorizonStream(ExamplePredictor()); start=pd.Timestamp('2026-08-01'); all_feedback=[]
    for second in range(601):
        if second in [155,156]: continue
        t=start+pd.Timedelta(seconds=second)
        result=stream.push(dict(timestamp=str(t),received_at=str(t+pd.Timedelta(seconds=3 if second==200 else 0)),
            values={'flow':80+second/100},quality={'flow':'BAD' if second in [180,450] else 'GOOD'})) if second!=201 and second!=202 else None
        # The simulation pauses observations while a delayed receive is outstanding.
        if result is None: continue
        if second%5: assert result['forecast'] is None
        for row in result['matured_feedback']:
            assert pd.Timestamp(row['target_time'])==t and abs(row['error'])<1e-8
        all_feedback.extend(result['matured_feedback'])
    assert len({r['horizon_seconds'] for r in all_feedback})==4
    assert any(len([r for r in all_feedback if r['target_time']==target])==4 for target in {r['target_time'] for r in all_feedback})
    for c in result['monitoring'].values():
        assert c['unscored']>=1 and c['issued']==c['scored']+c['unscored']+c['pending']
    try: stream.push(dict(timestamp=str(t),received_at=str(t),values={'flow':86},quality={'flow':'GOOD'}))
    except ValueError: pass
    else: raise AssertionError('Duplicate timestamp accepted')
    out=B/'round23'; out.mkdir(exist_ok=True)
    (out/'stream_contract_verification.json').write_text(json.dumps(dict(passed=True,scope='Synthetic stream accounting and cadence; not learned-model forecast performance',monitoring=result['monitoring']),indent=2),encoding='utf-8')
    print('PASS four horizons mature separately, 5-second issuance, exact labels, gaps, BAD labels, late input, monotonic timestamps')

if __name__=='__main__': main()
