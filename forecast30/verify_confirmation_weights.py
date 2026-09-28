"""CPU parity for every newly trained seed-pair checkpoint."""
import json,importlib,argparse
from pathlib import Path
import numpy as np
import torch
from round5_train import transform,PRESSURE_NAMES
B=Path(__file__).resolve().parent
def main(canonical=False):
    torch.set_num_threads(2)
    with np.load(B/'data.npz') as a: z={k:a[k] for k in a.files}
    ch=[i for i,n in enumerate(z['names']) if '温度' not in n]; values=z['values'][:,ch]; missing=z['missing'][:,ch]; checks=[]; checkpoints=[]
    for directory,config in [('round5','pressure_invariant'),('round9','small_transformer')]:
        Model=importlib.import_module(directory+'_train').Model
        for seed in [777,2026]:
            for fold in ['early','pre_shutdown','post_shutdown']:
                stem=f'{config}_{fold}_{seed}'; cp=torch.load(B/directory/(stem+'.pt'),map_location='cpu',weights_only=False)
                model=Model(72,config).eval(); model.load_state_dict(cp['state_dict'])
                s=dict(np.load(B/directory/(stem+'_scaler.npz'))); gold=np.load((B/'round21'/'canonical' if canonical else B/directory)/(stem+'_predictions.npz')); ps=[i for i,n in enumerate(s['names']) if n in PRESSURE_NAMES]
                info=json.loads((B/directory/(stem+'.json')).read_text()); best=next(r for r in info['history'] if r['epoch']==info['best_epoch'])
                assert best['tune_mae']<=min(r['tune_mae'] for r in info['history'])+1.01e-5
                cut=int(np.datetime64(cp['fold']['tune_end'],'s').astype('int64'))
                assert (z['time'][gold['tune_indices']]+30<cut).all() and (z['time'][gold['indices']]>=cut).all()
                for k in np.linspace(0,len(gold['indices'])-1,8,dtype=int):
                    i=int(gold['indices'][k]); v=np.where(np.isfinite(values[i-66:i+1]),values[i-66:i+1],s['median']); cur=v[6:]
                    fs=[np.clip((cur-s['mean'])/s['std'],-10,10),np.clip((cur-v[-1:])/s['rates'][2],-10,10)]
                    for j,lag in enumerate([1,3,6]): fs.append(np.clip((cur-v[6-lag:67-lag])/s['rates'][j],-10,10))
                    fs.append(missing[i-60:i+1]); x=torch.from_numpy(np.concatenate(fs,axis=-1)[None].astype('float32'))
                    with torch.no_grad(): pred=float(z['y'][i])+model(transform(x,12,'pressure_invariant',ps))[0].item()
                    difference=abs(pred-float(gold['prediction'][k]))
                    checks.append(dict(stem=stem,index=i,difference=difference))
                checkpoints.append(stem)
    assert len(checkpoints)==12 and len(checks)==96
    failures=[r for r in checks if r['difference']>=2e-4]
    (B/'round21'/('verification_canonical.json' if canonical else 'verification.json')).write_text(json.dumps(dict(checkpoints=checkpoints,checks=checks,selection_and_time_boundary_checks=True,
        torch=torch.__version__,tolerance=2e-4,passed=not failures,failures=failures),indent=2),encoding='utf-8')
    assert not failures,failures
    print('PASS 12 checkpoints, 96 CPU/GPU comparisons and selection/time boundaries')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--canonical',action='store_true'); main(p.parse_args().canonical)
