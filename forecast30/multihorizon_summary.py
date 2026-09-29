"""Aggregate protected point forecasts with each horizon's actual available labels."""
import json
from collections import Counter
import numpy as np
from multihorizon_common import B,HORIZONS,load_data,metric

def main():
    z=load_data(); out=B/'round23'; parts=[dict(np.load(out/'protected'/f'day{d}_seed42.npz')) for d in range(26,31)]
    ids=np.concatenate([p['indices'] for p in parts]); pred=np.concatenate([p['prediction_delta'] for p in parts]); ridge=np.concatenate([p['ridge_delta'] for p in parts])
    statuses=np.concatenate([p['status'] for p in parts]); assert len(ids)==86400 and (np.diff(ids)==1).all()
    rows={}
    for j,h in enumerate(HORIZONS):
        truth=np.full(len(ids),np.nan); exists=ids+h//5<len(z['y'])
        truth[exists]=z['y'][ids[exists]+h//5].astype(float)-z['y'][ids[exists]].astype(float)
        issued=np.isfinite(pred[:,j]); mask=issued&np.isfinite(truth); ii=ids[mask]; past=z['y'][ii]-z['y'][ii-12]
        rows[str(h)]=dict(issued=int(issued.sum()),scored=int(mask.sum()),unscored=int((issued&~mask).sum()),
            candidate=metric(truth[mask],pred[mask,j],past),persistence=metric(truth[mask],np.zeros(mask.sum()),past),
            past60_trend=metric(truth[mask],past*h/60,past),ridge=metric(truth[mask],ridge[mask,j],past))
    result=dict(origins=len(ids),statuses=dict(Counter(statuses.tolist())),horizons=rows,
                caveats='Seen-month final-five-day protected predict API replay, not new-month test. Different horizons have different end-of-data label availability. Full API inference, not DCS integration or field acceptance. No guarantee of correct direction.')
    (out/'protected_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# 专家需求对应的多预测期模型','',
           '每5秒发行未来60、120、180、300秒四个时刻值。保留12测点、330秒有效历史（接口含10秒因果填补缓冲共340秒）。模型为17988参数的小型TCN，共享时序骨干后直接输出四个变化量，再加当前流量。四个值一次前向计算，不将30秒模型递归外推。','',
           '六种结构的三个时间验证区间对照后，按平均涨跌平衡准确率选中短历史联合回归。方向损失、20分钟长短历史和Transformer未取得稳定优势，未强行保留。选定模型的checkpoint按验证方向指标选取；MAE仍同时报告。三段对照和第二种子结果见首轮对照报告。','',
           '下表为实际保护接口在最后五天86400个起点上的回放；原始8月数据已经多轮开发使用，不能称为独立测试。方向率分母排除真实零变化，全样本方向率同时列出。', '',
           '|预测期|可评分数|模型MAE|不变MAE|Ridge MAE|全样本方向率|非零变化方向率|延续过去趋势方向率|Ridge方向率|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for h,r in rows.items():
        c=r['candidate']; lines.append(f"|{int(h)//60}分钟|{r['scored']}|{c['mae']:.4f}|{r['persistence']['mae']:.4f}|{r['ridge']['mae']:.4f}|{c['direction_all']:.2%}|{c['direction_nonzero']:.2%}|{r['past60_trend']['direction_nonzero']:.2%}|{r['ridge']['direction_nonzero']:.2%}|")
    lines+=['', 'MAE单位t/h。Ridge与神经模型只使用训练段拟合参数；两者在相同可评分起点比较。没有因为最终五天某一基线更好就回头更换checkpoint或挑选随机种子。', '',
            '方向率并非每一次都对，长预测期尤其仍有错误。转向组另见JSON，其中未来与过去60秒变化异号且幅度都大于0.2；它仅用于事后检查，不作为线上可知信息。点值预测不能等同于已经完成未来整段曲线或转折时间的精确预测。', '',
            '输入过期超过2秒、目标历史缺失或超出当前正常运行范围时拒绝预测；少量辅助输入异常时屏蔽对应通道并标记degraded；多路异常时回退到保持当前值，明确标记fallback，不伪装成有效涨跌判断。压力跳变阈值仅用各模型训练段99.99%分位加余量确定。', '',
            '四个预测期分别维护issued=scored+unscored+pending账目，缺失标签不填补。旧30秒模型、原冻结权重和原回放包均保留。新增月份仍应用于独立评估，企业方向准确率最低要求尚未明确。']
    (B.parent/'docs/多预测期模型与完整回放.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result))

if __name__=='__main__': main()
