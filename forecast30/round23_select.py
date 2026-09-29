"""Choose one neural architecture using validation only, before final-five-day replay."""
import json
import numpy as np
from multihorizon_common import B,folds

def main():
    out=B/'round23'; candidates=['short_regression','short_direction','multiscale_direction','tf_short_regression','tf_short_direction','tf_multiscale_direction']
    rows=[]
    for config in candidates:
        reports=[json.loads((out/f'{config}_{f["name"]}_42.json').read_text()) for f in folds()]
        values=[m['direction_balanced'] for r in reports for m in r['validation'].values()]
        rows.append(dict(config=config,mean_validation_balanced_direction=float(np.mean(values)),
                         parameters=reports[0]['parameters'],fold_scores={r['fold']['name']:float(np.mean([m['direction_balanced'] for m in r['validation'].values()])) for r in reports}))
    selected=max(rows,key=lambda r:(r['mean_validation_balanced_direction'],-r['parameters']))
    result=dict(selection_rule='Maximum mean four-horizon balanced direction over the three validation intervals; primary seed42 only; evaluation metrics not read by selection.',selected=selected,candidates=rows,
                release_fold=dict(name='release',train_end='2026-08-21',tune_end='2026-08-26',eval_end='2026-08-31T00:00:01'),
                confirmation='Report seed123 sensitivity without choosing whichever seed has better evaluation; no test-driven seed selection')
    (out/'release_selection.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result))

if __name__=='__main__': main()
