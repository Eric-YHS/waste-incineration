"""Summarize all completed chronological runs, including failures to beat Ridge."""
import json
from pathlib import Path
from multihorizon_common import B,HORIZONS

def main():
    out=B/'round23'; baseline=json.loads((out/'baselines.json').read_text()); rows=[]
    for fold in baseline:
        for name in ['persistence','past60_trend','training_mean','past20min_mean','ridge_target_only','ridge']:
            for h,m in fold['models'][name].items(): rows.append(dict(fold=fold['fold']['name'],model=name,horizon=int(h),**m))
    for path in sorted(out.glob('*_42.json'))+sorted(out.glob('*_123.json')):
        result=json.loads(path.read_text())
        for h,m in result['evaluation'].items():
            rows.append(dict(fold=result['fold']['name'],model=result['config']+'_'+str(result['seed']),horizon=int(h),**m))
    (out/'comparison.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    text=['# 多预测期首轮对照结果','',
          '每5秒预测未来1、2、3、5分钟的原始时刻值。以下是三段同月时间前推开发回测；不同预测期不混成一个准确率。方向率主列排除真实零变化，原始JSON另含全样本、涨跌平衡、明显变化和反转组指标。',
          '', '简单趋势为把过去60秒斜率延伸到目标时刻。Ridge使用同一12测点、最长20分钟的因果历史特征；target-only只用流量历史。训练和验证按最远300秒标签严格净化边界。', '',
          '|区间|方法|预测秒数|MAE(t/h)|涨跌方向率|反转组方向率|',
          '|---|---|---:|---:|---:|---:|']
    for row in rows:
        text.append(f"|{row['fold']}|{row['model']}|{row['horizon']}|{row['mae']:.4f}|{row['direction_nonzero']:.2%}|{row['reversal_direction']:.2%}|")
    text += ['', '反转组要求未来变化与过去60秒变化异号，且两者绝对值均大于0.2 t/h，是事后分组，不是线上可知条件。方向一致不等于转折发生时间已预测准确；本轮不把符号指标冒充实际提前量验证。', '',
             '首轮包含短历史回归、短历史方向损失、多尺度方向损失（两个随机种子）。所有已完成结果均保留，不只展示最好的分段。旧30秒冻结候选没有修改。企业未给出最低方向率，不能据此宣称达到验收。']
    (B.parent/'docs/多预测期首轮对照结果.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print('Reported',len(rows),'horizon/model/fold rows')

if __name__=='__main__': main()
