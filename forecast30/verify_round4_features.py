"""Independent formula and causal-boundary checks for new process features."""
import json
import numpy as np
import pandas as pd
from round4_prepare import AIR,SECOND,TEMP,spatial,slow,B
from round4_train import dataset
from round4_tabular import raw_features

idx=pd.date_range('2026-01-01',periods=900,freq='5s')
raw=pd.DataFrame(100.,index=idx,columns=AIR+SECOND+TEMP)
# Avoid invoking the freeze rule for these normal formula checks.
for k,name in enumerate(TEMP): raw[name]=800+10*k+np.arange(len(idx))*.01
sp,count=spatial(raw)
np.testing.assert_allclose(sp['air_left_right'],0)
np.testing.assert_allclose(sp['air_front_share'],.4)
np.testing.assert_allclose(sp['secondary_left_right'],0)
np.testing.assert_allclose(sp['thermal_median'],840+np.arange(len(idx))*.01)
np.testing.assert_allclose(sp['thermal_vertical'],-60)
np.testing.assert_allclose(sp['thermal_left_right'],-20)
damaged=raw.copy(); damaged.loc[idx[500],AIR[0]]=np.nan
bad,_=spatial(damaged)
assert np.isnan(bad.loc[idx[500],'air_left_right'])
assert np.isnan(bad.loc[idx[500],'air_front_share'])
np.testing.assert_allclose(bad.iloc[:500].to_numpy(),sp.iloc[:500].to_numpy())
constant=raw.copy(); constant[TEMP]=100
frozen,_=spatial(constant)
assert frozen['thermal_median'].iloc[718]==100
assert np.isnan(frozen['thermal_median'].iloc[719])
core=pd.DataFrame({'一般给料速度（页面设定）':np.arange(len(idx)),
    '焚烧炉排速度COMBUSTION_SPEED':1.,'锅炉出口氧量':2.},index=idx)
context=slow(sp,core)
assert np.isnan(context['slow_feed_10'].iloc[106])
np.testing.assert_allclose(context['slow_feed_10'].iloc[500],np.arange(381,501).mean())
np.testing.assert_allclose(context['slow_feed_30'].iloc[500],np.arange(141,501).mean())
changed=core.copy(); changed.iloc[501:]=1e8
np.testing.assert_allclose(slow(sp,changed).iloc[:501].to_numpy(),context.iloc[:501].to_numpy(),equal_nan=True)
z=dataset('domain_slow26'); ids=np.array([1000,10000,30000]); x=raw_features(z,ids)
z2=dict(z); z2['values']=z['values'].copy(); z2['values'][30001:]=1e8
np.testing.assert_allclose(x,raw_features(z2,ids),equal_nan=True)
for config,n in [('core12',12),('air15',15),('domain18',18),('domain_slow26',26)]:
    zz=dataset(config); assert zz['values'].shape[1]==n
    assert np.array_equal(zz['valid'],z['valid']) and np.array_equal(zz['normal'],z['normal'])
result=dict(status='PASS',checks=['air ratios','temperature contrasts','incomplete-group mask',
    'no retrospective freeze flag','rolling-boundary arithmetic','future isolation','same eligible origins'],
    datasets=dict(core12=12,air15=15,domain18=18,domain_slow26=26))
(B/'round4'/'feature_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result),flush=True)
