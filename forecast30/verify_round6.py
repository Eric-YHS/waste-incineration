"""CPU checkpoint reload versus recorded GPU predictions for loss experiments."""
import json,argparse
from pathlib import Path
import numpy as np
import torch
from round5_train import Model,PRESSURE_NAMES,transform
B=Path(__file__).resolve().parent
def main(directory='round6'):
    torch.set_num_threads(2)
    with np.load(B/'data.npz') as f: z={k:f[k] for k in f.files}
    ch=[i for i,n in enumerate(z['names']) if '温度' not in n]; values=z['values'][:,ch]; missing=z['missing'][:,ch]; rows=[]
    for path in sorted((B/directory).glob('*.pt')):
        stem=path.stem; cp=torch.load(path,map_location='cpu',weights_only=False); s=dict(np.load(path.with_name(stem+'_scaler.npz')))
        assert list(s['names'])==list(z['names'][ch]); model=Model(72,'pressure_invariant').eval(); model.load_state_dict(cp['state_dict'])
        ps=[i for i,n in enumerate(s['names']) if n in PRESSURE_NAMES]; gold=np.load(path.with_name(stem+'_predictions.npz'))
        for k in np.linspace(0,len(gold['indices'])-1,8,dtype=int):
            i=int(gold['indices'][k]); v=np.where(np.isfinite(values[i-66:i+1]),values[i-66:i+1],s['median']); cur=v[6:]
            fs=[np.clip((cur-s['mean'])/s['std'],-10,10),np.clip((cur-v[-1:])/s['rates'][2],-10,10)]
            for j,lag in enumerate([1,3,6]): fs.append(np.clip((cur-v[6-lag:67-lag])/s['rates'][j],-10,10))
            fs.append(missing[i-60:i+1]); x=torch.from_numpy(np.concatenate(fs,axis=-1)[None].astype('float32'))
            with torch.no_grad(): delta=model(transform(x,12,'pressure_invariant',ps))[0].item()
            pred=float(z['y'][i])+delta; difference=abs(pred-float(gold['prediction'][k])); assert difference<2e-4,(stem,i,difference)
            rows.append(dict(stem=stem,index=i,difference=difference))
    (B/directory/'reload_verification.json').write_text(json.dumps(dict(comparisons=len(rows),rows=rows),indent=2),encoding='utf-8')
    print('PASS',len(rows),'CPU/GPU reload comparisons')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--directory',default='round6'); main(p.parse_args().directory)
