"""Descriptive existing-replay audit; no fitting, threshold search or release edits."""
import hashlib
import json
from pathlib import Path
import numpy as np

B = Path(__file__).resolve().parent

def main():
    sources = [B/'data.npz', B/'round17/frozen_manifest.json']
    for item in json.loads(sources[1].read_text())['files']:
        assert hashlib.sha256((B/item['path']).read_bytes()).hexdigest() == item['sha256']
    with np.load(sources[0]) as z:
        y, valid = z['y'].astype(float), z['valid'].astype(bool)
    rows = []
    for day in range(26, 31):
        path = B/'round18'/f'2026-08-{day}_predictions.npz'
        sources.append(path)
        with np.load(path) as z:
            ids = z['indices'][z['paired']]
            predictions = z['prediction'][:, z['paired']]
        assert (ids >= 6).all() and (ids+6 < len(y)).all()
        path_ok = np.stack([valid[ids+k] & np.isfinite(y[ids+k]) for k in range(-6, 7)]).all(axis=0)
        ids, predictions = ids[path_ok], predictions[:, path_ok]
        delta = y[ids+6]-y[ids]
        pred = predictions-y[ids]
        past = y[ids]-y[ids-6]
        future_excursion = np.max(np.stack([abs(y[ids+k]-y[ids]) for k in range(1, 7)]), axis=0)
        past_excursion = np.max(np.stack([abs(y[ids-k]-y[ids]) for k in range(1, 7)]), axis=0)
        rows.append((ids, delta, pred, past, future_excursion, past_excursion))
    ids, delta, pred, past, future_excursion, past_excursion = [np.concatenate([r[k] for r in rows], axis=1 if k==2 else 0) for k in range(6)]
    flat = abs(delta)<.2
    def metrics(p, mask):
        error = p[mask]-delta[mask]
        return dict(n=int(mask.sum()), mae=float(np.mean(abs(error))), mse=float(np.mean(error**2)),
                    predicted_movement_rate=float(np.mean(abs(p[mask])>.2)))
    masks = dict(all=np.ones(len(ids), bool), endpoint_flat=flat,
                 path_flat=flat & (future_excursion<.2), endpoint_flat_but_excursion=flat & (future_excursion>=.2),
                 flat_after_past_change=flat & (abs(past)>.2), flat_after_past_flat=flat & (abs(past)<=.2),
                 past_path_flat=past_excursion<.2, large=abs(delta)>.5)
    result = dict(n=len(ids), thresholds=dict(flat=.2, large=.5), groups={})
    for name, mask in masks.items():
        result['groups'][name] = {model:metrics(p,mask) for model,p in [('tcn',pred[0]),('candidate',pred[1]),('persistence',np.zeros(len(ids)))]}
    false = flat & (abs(pred[1])>.2)
    result['diagnosis'] = dict(endpoint_flat_excursion_fraction=float(np.mean(future_excursion[flat]>=.2)),
        false_movement_after_past_change_fraction=float(np.mean(abs(past[false])>.2)),
        false_movement_same_direction_as_past_fraction=float(np.mean(pred[1,false]*past[false]>0)),
        future_large_given_past_path_flat=float(np.mean(abs(delta[past_excursion<.2])>.5)))
    # Fixed, causal diagnostic ablation, not a selected or promoted strategy.
    routed = np.where(past_excursion<.2, 0, pred[1])
    result['fixed_past_flat_persistence_rule'] = {name:metrics(routed, masks[name]) for name in ['all','endpoint_flat','large']}
    result['sources'] = [{'path':str(p.relative_to(B)), 'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sources]
    result['limitations'] = 'Seen-month descriptive audit; overlapping samples; future-path groups are retrospective only. One fixed historical rule, no tuning. No noise floor or impossibility claim.'
    out = B/'round22'; out.mkdir(exist_ok=True)
    (out/'flat_identifiability.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='sources'}, indent=2))

if __name__ == '__main__':
    main()
