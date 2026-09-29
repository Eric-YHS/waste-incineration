"""Portable package integrity and real-history example stream parity."""
import hashlib,json
from pathlib import Path
import torch
from multihorizon_stream import MultiHorizonStream
from multihorizon_predictor import MultiHorizonPredictor

def main():
    b=Path(__file__).resolve().parent
    manifest=json.loads((b/'manifest.json').read_text(encoding='utf-8'))
    for name,item in manifest.items():
        assert hashlib.sha256((b/name).read_bytes()).hexdigest()==item['sha256'],name
    torch.set_num_threads(2)
    choice=json.loads((b/'round23/release_selection.json').read_text())['selected']['config']
    stream=MultiHorizonStream(MultiHorizonPredictor(b/'round23',choice+'_release_42'))
    expected=json.loads((b/'example_expected.json').read_text(encoding='utf-8'))
    records=[json.loads(line) for line in (b/'example.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(records)==len(expected)==360
    for record,reference in zip(records,expected):
        actual=stream.push(record)
        assert actual['status_counts']==reference['status_counts']
        for h,c in actual['monitoring'].items():
            assert c['issued']==c['scored']+c['unscored']+c['pending']
            for key in ['issued','scored','unscored','pending']: assert c[key]==reference['monitoring'][h][key]
        a=actual['forecast']; r=reference['forecast']; assert (a is None)==(r is None)
        if a:
            assert a['status']==r['status'] and len(a['predictions'])==len(r['predictions'])
            for x,y in zip(a['predictions'],r['predictions']):
                assert x['target_time']==y['target_time'] and abs(x['prediction']-y['prediction'])<2e-4
    assert all(c['scored']>0 for c in actual['monitoring'].values())
    print(json.dumps(dict(passed=True,records=len(records),horizons=[60,120,180,300],scope='Manifest and example runtime parity; not field acceptance')))

if __name__=='__main__': main()
