"""Run inside an extracted pilot package; no GPU, network or training needed."""
import hashlib,json
from pathlib import Path
import torch
from robust_predictor import RobustPredictor
from stream_predict import SteamStream

def main():
    b=Path(__file__).resolve().parent; manifest=json.loads((b/'manifest.json').read_text(encoding='utf-8'))
    for rel,info in manifest.items():
        assert hashlib.sha256((b/rel).read_bytes()).hexdigest()==info['sha256'],rel
    torch.set_num_threads(2)
    stream=SteamStream(RobustPredictor(b/'models','pressure_invariant_release_42'))
    records=[json.loads(line) for line in (b/'evidence'/'stream_example.jsonl').read_text(encoding='utf-8').splitlines()]
    outputs=[stream.push(r) for r in records]
    expected=json.loads((b/'evidence'/'stream_example_expected.json').read_text(encoding='utf-8'))
    actual=outputs[-1]
    assert actual['monitoring']['scored']==expected['monitoring']['scored']
    assert abs(actual['forecast']['prediction']-expected['forecast']['prediction'])<2e-4
    assert abs(actual['monitoring']['recent_mae']-expected['monitoring']['recent_mae'])<2e-4
    assert all(r['matured_feedback'] is None for r in outputs[:74])
    assert outputs[74]['matured_feedback'] is not None
    print(json.dumps(dict(passed=True,hashes=len(manifest),records=len(records),scored=actual['monitoring']['scored'],torch=torch.__version__)))

if __name__=='__main__': main()
