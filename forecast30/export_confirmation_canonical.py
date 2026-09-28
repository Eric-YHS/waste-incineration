"""Re-export fixed checkpoints using unfused Transformer inference, preserving originals."""
import json
from pathlib import Path
import numpy as np
import torch
from round3_train import Data,epoch_seconds
from round5_train import core_dataset,transform,PRESSURE_NAMES,Model as TCNModel
from round9_train import Model as AttentionModel
B=Path(__file__).resolve().parent; O=B/'round21'/'canonical'
def main():
    O.mkdir(exist_ok=True); torch.set_num_threads(2); torch.backends.mha.set_fastpath_enabled(False); z=core_dataset(); rows=[]
    for folder,config,Model in [('round5','pressure_invariant',TCNModel),('round9','small_transformer',AttentionModel)]:
        for seed in [777,2026]:
            for fold in ['early','pre_shutdown','post_shutdown']:
                stem=f'{config}_{fold}_{seed}'; cp=torch.load(B/folder/(stem+'.pt'),map_location='cpu',weights_only=False)
                data=Data(z,np.arange(12),epoch_seconds(cp['fold']['train_end']),True); model=Model(72,config).cuda().eval(); model.load_state_dict(cp['state_dict'])
                original=dict(np.load(B/folder/(stem+'_predictions.npz'))); new={k:v.copy() for k,v in original.items()}; ps=[i for i,n in enumerate(data.names) if n in PRESSURE_NAMES]
                with torch.no_grad():
                    for ids_key,pred_key in [('tune_indices','tune_prediction'),('indices','prediction')]:
                        ids=original[ids_key]; pred=[]
                        for k in range(0,len(ids),1024):
                            ii=torch.tensor(ids[k:k+1024],device='cuda'); x,_=data.batch(ii)
                            p=model(transform(x,12,'pressure_invariant',ps))[0]; pred.extend(z['y'][ids[k:k+1024]]+p.cpu().numpy())
                        new[pred_key]=np.asarray(pred,dtype='float32')
                np.savez_compressed(O/(stem+'_predictions.npz'),**new)
                row=dict(stem=stem,max_evaluation_difference=float(abs(new['prediction']-original['prediction']).max()),mean_evaluation_difference=float(abs(new['prediction']-original['prediction']).mean()),max_tune_difference=float(abs(new['tune_prediction']-original['tune_prediction']).max()))
                rows.append(row); print(json.dumps(row),flush=True)
    (O/'export_audit.json').write_text(json.dumps(dict(torch=torch.__version__,mha_fastpath=False,weights_unchanged=True,rows=rows),indent=2),encoding='utf-8')
    print('DONE',flush=True)
if __name__=='__main__': main()
