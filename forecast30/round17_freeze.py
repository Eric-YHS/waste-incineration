"""Verify identical training transforms before sharing deterministic guards."""
import hashlib,json,shutil
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent; O=B/'round17'
def main():
    if (O/'frozen_manifest.json').exists(): raise RuntimeError('Candidate already frozen; do not silently re-freeze')
    source=B/'round5'/'pressure_invariant_release_42'
    a=dict(np.load(str(source)+'_scaler.npz'))
    for folder,stem in [('round5','pressure_invariant_release_123'),('round9','small_transformer_release_42'),('round9','small_transformer_release_123')]:
        other=dict(np.load(B/folder/(stem+'_scaler.npz'))); assert set(a)==set(other)
        for key in a: np.testing.assert_equal(a[key],other[key],err_msg=stem+'/'+key)
    copies=[]
    for suffix in ['_fallback.npz','_guard_parameters.npz']:
        src=Path(str(source)+suffix); target=B/'round5'/('pressure_invariant_release_123'+suffix)
        if target.exists(): assert src.read_bytes()==target.read_bytes()
        else: shutil.copyfile(src,target)
        copies.append(dict(source=str(src.relative_to(B)),target=str(target.relative_to(B))))
    paths=[]
    for folder,config in [('round5','pressure_invariant'),('round9','small_transformer')]:
        for seed in [42,123]:
            paths.extend((B/folder).glob(f'{config}_release_{seed}*'))
    for name in ['frozen_research_candidate.py','research_ensemble_gate.py','research_transformer_gate.py','robust_predictor.py','round9_train.py','round5_train.py','round3_train.py','train_sequence.py','round17_protocol.json','round17_select.py','round11_seed_ensemble.py','round7_flat_gate.py','round10_transformer_gate.py']:
        paths.append(B/name)
    paths.extend([O/'results.json']); paths.extend(O.glob('*.joblib'))
    files=[dict(path=str(p.relative_to(B)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(set(paths)) if p.is_file()]
    record=dict(status='frozen_research_candidate_not_promoted',training_transforms_identical=True,shared_training_only_guard_artifacts=copies,
        selection='Aug21-25 validation only; Aug26-30 already seen development replay; no independent month yet',files=files)
    (O/'frozen_manifest.json').write_text(json.dumps(record,indent=2),encoding='utf-8'); print('Frozen',len(files),'files')
if __name__=='__main__': main()
