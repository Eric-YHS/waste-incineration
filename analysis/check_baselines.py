from pathlib import Path
import json, os
os.environ['OMP_NUM_THREADS']='4'
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent
d=pd.read_pickle(out/'minute_data.pkl')
y=d['主蒸汽流量']
train_end=pd.Timestamp('2026-08-21')
train=d.loc[d.index<train_end]
cols=train.columns[(train.nunique()>2)&(train.notna().mean()>.99)]
features={}
for c in cols:
    for lag in [0,1,5,15,30,60]: features[f'{c}@{lag}']=d[c].shift(lag)
    features[f'{c}@mean5']=d[c].rolling(5).mean()
    features[f'{c}@mean15']=d[c].rolling(15).mean()
    features[f'{c}@delta5']=d[c].diff(5)
X=pd.DataFrame(features)
univ=X[[c for c in X if c.startswith('主蒸汽流量@')]]
results=[]
for h in [5,15,30]:
    target=y.shift(-h)
    valid=target.notna()&y.notna()&(d.index>=d.index.min()+pd.Timedelta(minutes=60))
    fit=valid&(d.index+pd.Timedelta(minutes=h)<train_end)
    test=valid&(d.index>=pd.Timestamp('2026-08-26'))
    for name,xx,model in [('Persistence',univ,None),('AR-Ridge',univ,make_pipeline(SimpleImputer(),StandardScaler(),Ridge(alpha=100))),('Multivariate-Ridge',X,make_pipeline(SimpleImputer(),StandardScaler(),Ridge(alpha=100))),('Multivariate-GBDT',X,HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,l2_regularization=10,learning_rate=.05,early_stopping=False,random_state=42))]:
        if model is None: pred=y[test].to_numpy()
        else:
            model.fit(xx.loc[fit],(target-y).loc[fit])
            pred=y[test].to_numpy()+model.predict(xx.loc[test])
        row=dict(horizon=h,model=name,n_train=int(fit.sum()),n_test=int(test.sum()),mae=mean_absolute_error(target[test],pred),rmse=float(np.sqrt(mean_squared_error(target[test],pred))),r2=r2_score(target[test],pred))
        results.append(row)
        print(json.dumps(row),flush=True)
(out/'baselines.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(2,1,figsize=(12,7),layout='constrained')
ax[0].plot(y.index,y,linewidth=.5,color='#2563ab')
ax[0].set(title='14号炉主蒸汽流量：2026年8月（1分钟均值）',ylabel='原始流量单位（待确认）')
daily=y.resample('1D').mean().dropna()
ax[1].plot(daily.index,daily,marker='o',color='#2563ab')
ax[1].set(title='日均值：观察运行水平是否随时间变化',ylabel='原始流量单位（待确认）')
for a in ax: a.grid(alpha=.2)
fig.savefig(out/'steam_flow_overview.png',dpi=160)
print('features',len(cols),X.shape,flush=True)
