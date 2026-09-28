import json
from pathlib import Path
import torch
from research_replay import replay,verify_bundle
B=Path(__file__).resolve().parent
def main():
    torch.set_num_threads(2); verify_bundle(B)
    expected=json.loads((B/'example_expected.json').read_text(encoding='utf-8'))
    with (B/'example.jsonl').open(encoding='utf-8') as source: actual=list(replay(source,B))
    assert len(actual)==len(expected)==100
    for a,b in zip(actual,expected):
        for name in ['reference','candidate']:
            x,y=a[name],b[name]; f,g=x['forecast'],y['forecast']
            assert x['sampling_status']==y['sampling_status']
            assert f['status']==g['status']
            if g['prediction'] is None: assert f['prediction'] is None
            else: assert abs(f['prediction']-g['prediction'])<2e-4
            m=x['monitoring']; n=y['monitoring']
            assert m['issued']==m['scored']+m['unscored']+m['pending_labels']
            for key in ['issued','scored','unscored','pending_labels','expected_grid_slots','missing_grid_slots','status_counts']: assert m[key]==n[key]
    print(json.dumps(dict(passed=True,records=len(actual),models=2,scope='Frozen sample replay, parity and accounting; not field validation')))
if __name__=='__main__': main()
