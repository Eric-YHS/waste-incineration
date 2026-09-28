"""Frozen forecasts issued using past-only eligibility, for delayed-feedback replay."""
import argparse,json
import numpy as np
import torch
from round3_train import B,Data,epoch_seconds,metrics
from round5_train import core_dataset,Model,transform,PRESSURE_NAMES
from train_sequence import TCN

def cache(config,fold,seed,z):
    old=config=='retained'; folder=B/('round3' if old else 'round5')
    stem=f'{"rates_tcn12" if old else config}_{fold["name"]}_{seed}'
    cp=torch.load(folder/(stem+'.pt'),map_location='cpu',weights_only=False)
    data=Data(z,np.arange(len(z['names'])),epoch_seconds(fold['train_end']),True)
    if old:
        model=TCN(72).cuda(); model.load_state_dict(cp['state_dict'])
    else:
        model=Model(72,config).cuda(); model.load_state_dict(cp['state_dict'])
    model.eval(); t=z['time']; y=z['y']; ps=[i for i,n in enumerate(z['names']) if n in PRESSURE_NAMES]
    # normal uses the past61 raw target points only. Do not consult future quality here.
    ids=np.flatnonzero(z['normal']&(np.arange(len(t))>=69)&(t>=epoch_seconds(fold['train_end']))&(t<epoch_seconds(fold['eval_end'])))
    pred=np.full(len(t),np.nan,dtype='float32')
    with torch.no_grad():
        for a in range(0,len(ids),1024):
            ii=torch.as_tensor(ids[a:a+1024],device='cuda'); x,_=data.batch(ii)
            p=model(x) if old else model(transform(x,12,config,ps))[0]
            pred[ii.cpu().numpy()]=y[ii.cpu().numpy()]+p.cpu().numpy()
    truth=np.roll(y,-6); truth[-6:]=np.nan
    te=np.flatnonzero(z['normal']&z['valid']&(t>=epoch_seconds(fold['tune_end']))&(t+30<epoch_seconds(fold['eval_end'])))
    actual=metrics(truth[te],pred[te]); previous=json.loads((folder/(stem+'.json')).read_text())['evaluation']
    difference=abs(actual['mae']-previous['mae'])
    assert difference<1e-4,(config,fold['name'],difference)
    out=B/'round5'; out.mkdir(exist_ok=True)
    np.savez_compressed(out/f'cache_{config}_{fold["name"]}_{seed}.npz',prediction=pred)
    (out/f'cache_{config}_{fold["name"]}_{seed}.json').write_text(json.dumps(dict(config=config,fold=fold['name'],seed=seed,
        past_valid_forecasts=len(ids),evaluation=actual,previous_mae=previous['mae'],mae_difference=difference,
        eligibility='Past-only. Future target quality is used for scoring after arrival, never to decide whether to forecast.'),indent=2),encoding='utf-8')
    print(json.dumps(dict(config=config,fold=fold['name'],seed=seed,mae=actual['mae'],difference=difference)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',default='retained'); p.add_argument('--seed',type=int,default=42); a=p.parse_args()
    torch.set_num_threads(2); z=core_dataset()
    for f in json.loads((B/'round3_protocol.json').read_text())['folds']: cache(a.config,f,a.seed,z)
    print('DONE',flush=True)
