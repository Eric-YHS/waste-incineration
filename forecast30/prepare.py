"""Prepare 5-second data without future interpolation. Does not modify sources."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent
NAMES=['主蒸汽流量','汽包压力','汽包水位1','过热蒸汽集箱蒸汽压力','过热蒸汽集箱蒸汽温度','锅炉给水流量','锅炉给水压力','锅炉出口氧量','一次风吸入口流量','二次风吸入口侧流量','焚烧炉（炉膛）压力','一般给料速度（页面设定）','焚烧炉排速度COMBUSTION_SPEED','第一烟道顶部水冷壁金属温度左侧','#14炉水平烟道入口温度均值']

def main():
    source=BASE.parent/'14#炉8月历史数据'/'14#炉8月历史数据'
    series={}; audit=[]
    for name in NAMES:
        d=pd.read_csv(source/(name+'.csv'),skiprows=1)
        t=pd.to_datetime(d.iloc[:,0]); x=pd.to_numeric(d.Value,errors='coerce')
        if t.duplicated().any(): raise ValueError('Duplicate timestamps: '+name)
        bad=d.Quality.ne('GOOD')|~np.isfinite(x)
        # Enterprise says negative smoke temperatures are faulty. Do not extend to pressure.
        negative=(x<0)&('温度' in name)
        audit.append(dict(name=name,bad_quality=int(bad.sum()),negative_temperature=int((negative&~bad).sum())))
        series[name]=pd.Series(x.mask(bad|negative).values,index=t)
    raw=pd.DataFrame(series).asfreq('5s')
    # Input-only causal filling of at most 10 seconds; labels always use raw observed values.
    inputs=raw.ffill(limit=2)
    y=raw.iloc[:,0]
    valid=y.rolling(61).count().eq(61)&y.shift(-6).notna()
    # Provisional operational gate, not an enterprise-approved physical classification.
    normal=y.rolling(61).min().ge(60)
    np.savez_compressed(BASE/'data.npz',values=inputs.to_numpy(dtype=np.float32),
        missing=raw.isna().to_numpy(dtype=np.float32),y=y.to_numpy(dtype=np.float32),
        time=raw.index.to_numpy(dtype='datetime64[s]').astype('int64'),
        valid=valid.to_numpy(),normal=normal.to_numpy(),names=np.array(NAMES))
    facts=dict(cadence_seconds=5,horizon_seconds=30,unit='t/h',rows=len(raw),
        start=str(raw.index.min()),end=str(raw.index.max()),
        source_cadence_note='Enterprise historian is 1 second; supplied export is 5 seconds. No synthetic 1-second upsampling.',
        gate='Past 5 minutes target >=60 t/h; provisional, using past information only.',
        label='Observed flow at t+30 seconds, not future interval mean.',
        excluded={'#14炉膛后拱温度（左侧）':'Enterprise: likely faulty; constant 1231.25',
                  '二次风右侧调节风门':'Enterprise: likely fully open at 102.5; not faulty by default'},
        shutdown='Enterprise considers Aug 17-19 a shutdown; exact start/end pending operating log.',
        valid_origins=int(valid.sum()),normal_origins=int((valid&normal).sum()),audit=audit)
    (BASE/'data_contract.json').write_text(json.dumps(facts,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(facts,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
