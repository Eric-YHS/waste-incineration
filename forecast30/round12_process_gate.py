"""Read-only source extraction and limited process-group gate ablations."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import round11_seed_ensemble as experiment
B=Path(__file__).resolve().parent; O=B/'round12'
SOURCE=B.parent/'14#炉8月历史数据'/'14#炉8月历史数据'
GROUPS={
    'water':['SCR换热器进汽流量','锅炉给水至省煤器流量','锅炉给水至空预器流量'],
    'spray':['一级减温水流量','二级减温水流量','一级减温水流量调节阀调节输出','二级减温水流量调节阀调节输出'],
    'actuator':['二次风机马达速度给定','引风机变频器控制柜转速给定','省煤器出口主给水调节阀调节输出']}

def construct(frame):
    return pd.concat([frame,frame-frame.shift(6),frame-frame.shift(12)],axis=1).to_numpy(dtype='float64')

def prepare():
    O.mkdir(exist_ok=True)
    z=np.load(B/'data.npz'); dates=pd.to_datetime(z['time'],unit='s'); audit=[]; prepared={}
    folds=json.loads((B/'round3_protocol.json').read_text())['folds']
    for group,names in GROUPS.items():
        raw={}
        for name in names:
            p=SOURCE/(name+'.csv'); d=pd.read_csv(p,skiprows=1); t=pd.to_datetime(d.iloc[:,0],errors='raise')
            assert not t.duplicated().any() and t.is_monotonic_increasing,name
            v=pd.to_numeric(d.Value,errors='coerce'); v=v.where(d.Quality.eq('GOOD')&np.isfinite(v))
            # No clipping to guessed engineering limits and no fill across BAD records.
            s=pd.Series(v.to_numpy(),index=t).reindex(dates); raw[name]=s
            stats=[]
            for f in folds:
                use=(dates<pd.Timestamp(f['train_end']))&z['normal']
                a=s[use]; stats.append(dict(fold=f['name'],observed_fraction=float(a.notna().mean()),
                    unique=int(a.nunique()),std=float(a.std()),minimum=float(a.min()),maximum=float(a.max())))
            audit.append(dict(name=name,group=group,rows=len(d),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),training_quality=stats))
        frame=pd.DataFrame(raw); features=construct(frame)
        np.testing.assert_allclose(construct(frame.iloc[:10000]),features[:10000],equal_nan=True)
        prepared[group]=features
    np.savez_compressed(O/'features.npz',time=z['time'],**prepared)
    (O/'feature_audit.json').write_text(json.dumps(dict(sources=audit,features='current,30s difference,60s difference per point',
        missing='No forward or backward fill; gate disabled if any selected feature missing',prefix_invariance=True),ensure_ascii=False,indent=2),encoding='utf-8')
    print('Prepared 10 raw signals, three predeclared groups; causal prefix checks passed',flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--prepare',action='store_true'); p.add_argument('--group',choices=list(GROUPS)); a=p.parse_args()
    if a.prepare: prepare()
    if a.group:
        with np.load(O/'features.npz') as f: features=f[a.group]
        experiment.main(extra=features,out=O/a.group)
if __name__=='__main__': main()
