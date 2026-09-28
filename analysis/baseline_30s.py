from pathlib import Path
import os,json
os.environ['OMP_NUM_THREADS']='4'
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent
root=out.parent/'14#炉8月历史数据'/'14#炉8月历史数据'
# Process-based candidates fixed before examining 30-second test results.
names=['主蒸汽流量','汽包压力','汽包水位1','过热蒸汽集箱蒸汽压力','过热蒸汽集箱蒸汽温度','锅炉给水流量','锅炉给水压力','锅炉出口氧量','一次风吸入口流量','二次风吸入口侧流量','焚烧炉（炉膛）压力','一般给料速度（页面设定）','焚烧炉排速度COMBUSTION_SPEED','第一烟道顶部水冷壁金属温度左侧','#14炉水平烟道入口温度均值']
series={}
for name in names:
    a=pd.read_csv(root/(name+'.csv'),skiprows=1)
    series[name]=pd.Series(a.Value.where(a.Quality.eq('GOOD')).values,index=pd.to_datetime(a.iloc[:,0]))
d=pd.DataFrame(series).asfreq('5s')
y=d['主蒸汽流量']; target=y.shift(-6)
features={}
for name in names:
    s=d[name]
    for lag in [0,1,2,3,6,12,24,60]: features[f'{name}@{lag}']=s.shift(lag)
    for w in [6,12,60]: features[f'{name}@mean{w}']=s.rolling(w).mean()
    for lag in [1,6,12]: features[f'{name}@diff{lag}']=s.diff(lag)
X=pd.DataFrame(features).astype('float32')
U=X[[c for c in X if c.startswith('主蒸汽流量@')]]
valid=y.notna()&target.notna()&y.rolling(61).count().eq(61)
fit=valid&(d.index+pd.Timedelta(seconds=30)<pd.Timestamp('2026-08-21'))
# Subsample training origins only, to reduce redundant highly overlapping examples.
fit=fit&(np.arange(len(d))%3==0)
test=valid&(d.index>=pd.Timestamp('2026-08-26'))
results=[]; predictions={}
for name,xx,model in [('保持当前值',U,None),('单变量Ridge',U,make_pipeline(SimpleImputer(),StandardScaler(),Ridge(alpha=100))),('多变量Ridge',X,make_pipeline(SimpleImputer(),StandardScaler(),Ridge(alpha=100))),('多变量GBDT',X,HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,l2_regularization=10,learning_rate=.05,early_stopping=False,random_state=42))]:
    if model is None: pred=y[test].to_numpy()
    else:
        model.fit(xx.loc[fit],(target-y).loc[fit])
        pred=y[test].to_numpy()+model.predict(xx.loc[test])
    predictions[name]=pred
    truth=target[test].to_numpy(); e=truth-pred
    row=dict(model=name,mae=float(mean_absolute_error(truth,pred)),rmse=float(np.sqrt(mean_squared_error(truth,pred))),r2=float(r2_score(truth,pred)),p95_abs_error=float(np.quantile(abs(e),.95)),n_train=int(fit.sum()),n_test=int(test.sum()))
    # Separate faster-changing periods, with retrospective evaluation labels only.
    movement=abs(truth-y[test].to_numpy())>1
    row['change_gt1_n']=int(movement.sum())
    row['change_gt1_mae']=float(abs(e[movement]).mean())
    results.append(row); print(json.dumps(row,ensure_ascii=False),flush=True)
(out/'baselines_30s.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
pd.DataFrame({'truth':target[test],**predictions}).to_pickle(out/'predictions_30s.pkl')
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']; plt.rcParams['axes.unicode_minus']=False
p=pd.DataFrame({'实测':target[test],**predictions})
# Shift display time to target timestamps. Fixed illustrative interval, no best-case selection.
p.index=p.index+pd.Timedelta(seconds=30)
p=p.loc['2026-08-26 12:00':'2026-08-26 13:00']
fig,ax=plt.subplots(figsize=(12,4),layout='constrained')
for c in ['实测','保持当前值','多变量Ridge']: ax.plot(p.index,p[c],label=c,linewidth=1.2)
ax.set(title='未来30秒预测：固定展示8月26日12:00—13:00',ylabel='流量（单位待确认）',xlabel='预测目标时刻')
ax.legend(ncol=3); ax.grid(alpha=.2)
fig.savefig(out/'forecast_30s.png',dpi=160)
print('DONE',flush=True)
