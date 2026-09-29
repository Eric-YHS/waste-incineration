"""Derive pressure jump guards solely from each checkpoint's training interval."""
import json
import numpy as np
from multihorizon_common import B,load_data,labels_and_available

def main():
    z=load_data(); _,available=labels_and_available(z); out=B/'round23'; count=0
    for path in sorted(out.glob('*_scaler.npz')):
        stem=path.name.removesuffix('_scaler.npz'); report=out/(stem+'.json')
        if not report.exists(): continue
        info=json.loads(report.read_text()); s=dict(np.load(path)); cut=int(np.datetime64(info['fold']['train_end'],'s').astype('int64'))
        fit=(z['time']<cut)&available; v=np.where(np.isfinite(z['values']),z['values'],s['median']).astype('float32')
        jumps=abs((v[1:]-v[:-1])/s['rates'][0]); valid=fit[1:]&fit[:-1]
        threshold=np.maximum(8.,1.1*np.quantile(jumps[valid],.9999,axis=0)).astype('float32')
        np.savez(out/(stem+'_guard.npz'),jump_threshold=threshold,training_end=cut,training_pairs=int(valid.sum()))
        count+=1
    print('Training-only guards saved:',count)

if __name__=='__main__': main()
