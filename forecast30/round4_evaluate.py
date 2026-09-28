"""Post-training diagnostics. Evaluation does not select training epochs."""
import argparse,json
import numpy as np
import torch
from round3_train import B,Data,epoch_seconds,metrics
from round4_train import dataset
from train_sequence import TCN

def blocks(t,y,p):
    error=np.abs(y-p); result=[]
    for block in np.unique(t//21600):
        mask=t//21600==block
        result.append(dict(block=int(block),n=int(mask.sum()),mae=float(error[mask].mean())))
    return result

def evaluate(config,fold,seed):
    root=B/('round3' if config=='core12' else 'round4'); name='rates_tcn12' if config=='core12' else config
    stem=f'{name}_{fold["name"]}_{seed}'; z=dataset(config)
    payload=torch.load(root/(stem+'.pt'),map_location='cpu')
    data=Data(z,np.arange(len(z['names'])),epoch_seconds(fold['train_end']),True)
    saved=np.load(root/(stem+'_scaler.npz'))
    for key,actual in [('median',data.med),('mean',data.mean),('std',data.std),('rates',data.rates)]:
        np.testing.assert_allclose(saved[key],actual,rtol=1e-6,atol=1e-6)
    model=TCN(len(z['names'])*6).cuda(); model.load_state_dict(payload['state_dict']); model.eval()
    def predict(ids,attack=None):
        pp=[]
        with torch.no_grad():
            for a in range(0,len(ids),1024):
                ii=torch.as_tensor(ids[a:a+1024],device='cuda'); forced=None
                if attack=='missing_added':
                    forced=torch.zeros((len(ii),len(z['names'])),dtype=torch.bool,device='cuda'); forced[:,12:]=True
                x,_=data.batch(ii,forced_missing=forced)
                pp.append(z['y'][ii.cpu().numpy()]+model(x).cpu().numpy())
        return np.concatenate(pp)
    pred=np.load(root/(stem+'_predictions.npz')); te=pred['indices']; pt=pred['prediction']; truth=np.roll(z['y'],-6)
    chosen=te[np.linspace(0,len(te)-1,16,dtype=int)]
    replay=predict(chosen); np.testing.assert_allclose(replay,pt[np.searchsorted(te,chosen)],atol=2e-4,rtol=0)
    tr=np.flatnonzero(z['valid']&z['normal']&(np.arange(len(z['time']))>=69)&
        (z['time']+30<epoch_seconds(fold['train_end']))&(np.arange(len(z['time']))%12==0))
    train_p=predict(tr)
    result=dict(config=config,fold=fold['name'],seed=seed,parameters=sum(p.numel() for p in model.parameters()),
        train_sample=metrics(truth[tr],train_p),evaluation=metrics(truth[te],pt),
        blocks=blocks(z['time'][te],truth[te],pt),replay_max_difference=float(abs(replay-pt[np.searchsorted(te,chosen)]).max()))
    if config!='core12':
        ids=te[::12]; degraded=predict(ids,'missing_added'); clean=predict(ids)
        result['missing_added']=dict(clean=metrics(truth[ids],clean),masked=metrics(truth[ids],degraded),
            scope='Mask all additional derived channels; not an end-to-end raw-sensor fault test.')
    (B/'round4'/(stem+'_diagnostics.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(dict(config=config,fold=fold['name'],parameters=result['parameters'],train_mae=result['train_sample']['mae'],
                         eval_mae=result['evaluation']['mae'])),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,default=42); p.add_argument('--config',default='all'); a=p.parse_args()
    torch.set_num_threads(2)
    for config in (['core12','air15','domain18','domain_slow26'] if a.config=='all' else [a.config]):
        for fold in json.loads((B/'round3_protocol.json').read_text())['folds']: evaluate(config,fold,a.seed)
    print('DONE',flush=True)
