"""Read-only paired JSONL replay of baseline and frozen research candidate."""
import argparse,hashlib,json,sys
from pathlib import Path
import torch
from robust_predictor import RobustPredictor
from frozen_research_candidate import FrozenResearchCandidate
from stream_predict import SteamStream

def verify_bundle(base):
    manifest=json.loads((base/'manifest.json').read_text(encoding='utf-8'))
    for name,record in manifest.items():
        path=(base/name).resolve()
        if base.resolve() not in path.parents: raise ValueError('Invalid manifest path')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']: raise ValueError('Bundle file changed: '+name)

def replay(lines,base):
    streams=[SteamStream(RobustPredictor(base/'round5','pressure_invariant_release_42')),SteamStream(FrozenResearchCandidate(base))]
    for line in lines:
        if not line.strip(): continue
        record=json.loads(line)
        yield dict(reference=streams[0].push(record),candidate=streams[1].push(record),research_only=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',default='-'); a=p.parse_args(); base=Path(__file__).resolve().parent
    torch.set_num_threads(2); verify_bundle(base)
    source=sys.stdin if a.input=='-' else open(a.input,encoding='utf-8')
    try:
        for row in replay(source,base): print(json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)
    finally:
        if source is not sys.stdin: source.close()
if __name__=='__main__': main()
