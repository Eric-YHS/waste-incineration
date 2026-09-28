"""Validation-only ablations; no feature selection from the seen holdout."""
from experiment import *
from sklearn.preprocessing import FunctionTransformer

def main():
    z=np.load(BASE/'data.npz'); t=pd.to_datetime(z['time'],unit='s'); y=pd.Series(z['y']); target=y.shift(-6).to_numpy()
    X=make_features(z['values'],z['missing'],z['names']); ok=z['valid']&z['normal']
    tr=ok&((t+pd.Timedelta(seconds=30))<pd.Timestamp('2026-08-21'))&(np.arange(len(t))%3==0)
    te=ok&(t>=pd.Timestamp('2026-08-21'))&((t+pd.Timedelta(seconds=30))<pd.Timestamp('2026-08-26'))
    groups={'all':list(z['names']),
        'target_only':[z['names'][0]],
        'target_and_steam_pressures':[z['names'][0],'汽包压力','过热蒸汽集箱蒸汽压力'],
        'without_steam_pressures':[n for n in z['names'] if n not in ['汽包压力','过热蒸汽集箱蒸汽压力']],
        'without_temperatures':[n for n in z['names'] if '温度' not in n],
        'without_air_feed_grate':[n for n in z['names'] if not any(s in n for s in ['风吸入口','风吸入','给料','炉排速度'])]}
    results=[]
    for name,signals in groups.items():
        cols=[c for c in X if c.split('@')[0] in signals]
        m=make_pipeline(SimpleImputer(),StandardScaler(),FunctionTransformer(np.clip,kw_args={'a_min':-8,'a_max':8}),Ridge(alpha=100))
        m.fit(X.loc[tr,cols],target[tr]-y[tr]); p=y[te].to_numpy()+m.predict(X.loc[te,cols])
        row=dict(group=name,signals=len(signals),**scores(target[te],p)); results.append(row); print(row,flush=True)
    (BASE/'ablation_validation.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
if __name__=='__main__': main()
