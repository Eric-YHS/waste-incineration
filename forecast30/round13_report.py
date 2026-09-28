import json
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent; O=B/'round13'
rows=json.loads((O/'results.json').read_text()); y=np.load(B/'data.npz')['y'].astype('float64')
lines=['# 第十三轮：直接残差校正','',
    '固定第十一轮双种子Transformer骨干，用历史特征和模型输出直接回归真实30秒变化减预测变化。对比Ridge与小型梯度树、平稳样本权重1/2、仅收缩/双向校正、四档校正强度。共32种配置，仍由验证前半拟合、后半按原联合门槛选择，再全验证重拟合。预测阶段没有真实未来变化输入。', '',
    '|时间段|验证选择|前推MAE|平稳MSE下降|总体MSE下降|大变化MAE变化|完整通过|',
    '|---|---|---:|---:|---:|---:|---|']
phases=[]
for r in rows:
    s=r['selected']; e=r['evaluation']; b=r['baseline']
    label=f'{s["kind"]}/weight{s["weight"]}/{s["mode"]}/{s["alpha"]}' if s else '双TCN后备'
    lines.append(f'|{r["fold"]}|{label}|{e["mae"]:.6f}|{1-e["flat_mse"]/b["flat_mse"]:.2%}|{1-e["mse"]/b["mse"]:.2%}|{e["large_mae"]/b["large_mae"]-1:+.2%}|{r["passes_joint_gate"]}|')
    a=[dict(np.load(B/'round9'/f'small_transformer_{r["fold"]}_{seed}_predictions.npz')) for seed in [42,123]]
    ids=a[0]['indices']; assert np.array_equal(ids,a[1]['indices'])
    p=(a[0]['prediction'].astype('float64')+a[1]['prediction'].astype('float64'))/2-y[ids]
    d=y[ids+6]-y[ids]; past=y[ids]-y[ids-6]; flat=abs(d)<.2; false=flat&(abs(p)>.2)
    phase=dict(fold=r['fold'],false_movement_n=int(false.sum()),
        false_movement_with_past_change_fraction=float((false&(abs(past)>.2)).sum()/false.sum()),
        flat_with_past_change_fraction=float((flat&(abs(past)>.2)).sum()/flat.sum()),groups=[])
    for label,mask in [('flat_after_past_change',flat&(abs(past)>.2)),('flat_after_past_flat',flat&(abs(past)<=.2))]:
        phase['groups'].append(dict(name=label,n=int(mask.sum()),mse=float(np.mean((p[mask]-d[mask])**2)),
            false_movement_rate=float(np.mean(abs(p[mask])>.2))))
    phases.append(phase)
lines+=['', '第二段整体MAE和大变化误差改善，但平稳改善不足20%；第一段验证平稳改善最大的候选下降22.95%，同时大变化MAE增加5.64%。第三段验证候选最多平稳改善17.74%。没有全部通过的候选，不替换试运行版本。', '',
    '仅改变分类为回归不能解决全部困难。结果不支持继续仅靠损失权重和输出收缩宣称突破，也不证明剩余误差不可约。', '',
    '变化阶段诊断：下面使用双种子Transformer原始预测。按未来真实变化定义平稳，仅用于事后分析；“过去变化”只看此前30秒，阈值同为0.2 t/h。', '',
    '|时间段|平稳样本中此前发生变化的占比|虚假波动中此前发生变化的占比|',
    '|---|---:|---:|']
for r in phases: lines.append(f'|{r["fold"]}|{r["flat_with_past_change_fraction"]:.2%}|{r["false_movement_with_past_change_fraction"]:.2%}|')
lines+=['', '这些比例是定位误差来源的分组描述，不是因果证明，也不能把未来已平稳作为线上路由条件。所有实验仍为同月开发，不等于跨月泛化检验。']
(O/'phase_audit.json').write_text(json.dumps(phases,indent=2),encoding='utf-8')
(B.parent/'docs'/'第十三轮直接残差校正.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(phases))
