"""Small, predeclared compressed-feature ablations, identical round3 trainer."""
import argparse,json
import numpy as np
import torch
from round3_train import B,run

SETS={'core12':0,'air15':3,'domain18':6,'domain_slow26':14}

def dataset(config):
    base=np.load(B/'data.npz'); extra=np.load(B/'round4'/'features.npz')
    assert np.array_equal(base['time'],extra['time'])
    channels=np.array([i for i,n in enumerate(base['names']) if '温度' not in n])
    n=SETS[config]
    z={k:base[k] for k in ['time','y','valid','normal']}
    z['names']=np.concatenate([base['names'][channels],extra['names'][:n]])
    z['values']=np.concatenate([base['values'][:,channels],extra['values'][:,:n]],axis=1)
    z['missing']=np.concatenate([base['missing'][:,channels],extra['missing'][:,:n]],axis=1)
    return z

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',choices=list(SETS),required=True); p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); torch.set_num_threads(2)
    z=dataset(a.config); folds=json.loads((B/'round3_protocol.json').read_text())['folds']
    for fold in folds: run(a.config,fold,a.seed,z,B/'round4')
    print('DONE',flush=True)
