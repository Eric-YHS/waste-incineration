import json
from pathlib import Path
B=Path(__file__).resolve().parent; O=B/'round14'
lines=['# 第十四轮：变化阶段特征对照','',
    '在既有历史上增加8个因果特征：平滑15秒变化、加速度、变化幅度减少、30秒反转比例、净变化与累积变化比、30秒范围内位置、当前偏离短均值、沿原变化方向的加速度。没有新测点，目标仍是原始t+30秒值。只平滑输入特征，不平滑预测标签。', '',
    '分别复用第十一轮平稳分类和第十三轮残差回归的模型与选择流程。所有超参数及联合门槛不变，不搜索新窗口。', '',
    '|方法|时间段|MAE|相对同方法无新增特征MAE变化|平稳MSE|通过联合门槛|',
    '|---|---|---:|---:|---:|---|']
for method,old in [('gate','round11'),('residual','round13')]:
    reference={r['fold']:r for r in json.loads((B/old/'results.json').read_text())}
    for r in json.loads((O/method/'results.json').read_text()):
        e=r['evaluation']; delta=e['mae']-reference[r['fold']]['evaluation']['mae']
        lines.append(f'|{method}|{r["fold"]}|{e["mae"]:.6f}|{delta:+.6f}|{e["flat_mse"]:.6f}|{r["passes_joint_gate"]}|')
lines+=['', '第一段仍没有合格验证配置。新特征下各段MAE与原方法差异不足0.00002 t/h，未形成收益，因此不保留这些额外特征。误差集中于某阶段不等于简单阶段特征就有预测价值，不能把诊断现象当作已实现的创新。', '',
    '特征通过历史前缀截断一致性、未来数据扰动隔离、常数序列和线性序列检查；缺失原始目标不填补，特征缺失停用调整。', '',
    '为继续评价既有有希望的方案，另实现第十一轮的research_ensemble_gate.py接口。正常时双种子平均；任一成员拒绝输入则拒绝，任一成员异常则使用该受保护成员路径，不用平均隐藏告警。36处选定正常样本与离线结果吻合（容差0.0002 t/h），并检查未来隔离、过期拒绝、全部辅助测点缺失后备、正向固定压力偏移。', '',
    '上述接口检查仅为抽样分支验证，不等于全量运行精度或连续故障通过。组合仍为research_only，第一段联合目标未解决，v1.1未变。新月份数据尚待用户协调，现有月份已被反复用于开发。']
(B.parent/'docs'/'第十四轮变化阶段对照.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('Round14 report saved')
