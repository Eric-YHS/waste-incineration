import json
from pathlib import Path
B=Path(__file__).resolve().parent; O=B/'round11'
rows=json.loads((O/'results.json').read_text())
lines=['# 第十一轮：双种子平均与平稳识别','',
    '固定平均种子42和123，不搜索组合权重；门控仍由验证前半拟合、后半选择，再用全验证期重拟合。严格门槛不变。增加的两路输入是模型自身的种子分歧，不增加现场测点。对照同时报告双种子TCN和原种子42 TCN，避免把平均本身的收益全部归功于门控。', '',
    '|区间|最终MAE|相对双TCN平稳MSE下降|总体MSE下降|大变化MAE变化|联合门槛|',
    '|---|---:|---:|---:|---:|---|']
for r in rows:
    b=r['baseline']; e=r['evaluation']
    lines.append(f'|{r["fold"]}|{e["mae"]:.6f}|{1-e["flat_mse"]/b["flat_mse"]:.2%}|{1-e["mse"]/b["mse"]:.2%}|{e["large_mae"]/b["large_mae"]-1:+.2%}|{r["passes_joint_gate"]}|')
lines+=['', '后两段均通过门槛，第一段验证仍未选出合格门控而退回双TCN。因此没有达到全部时间段通过的目标，也不替换v1.1。', '',
    '种子平均能减少部分训练波动，但两个Transformer种子的误差相关性仍为0.92—0.94，说明大部分误差是共同的。第一段Transformer平均后的平稳MSE仍约0.03036，略高于双TCN的0.02981；平均不能消除平稳识别困难。相关性不能单独证明共同误差来自不可约噪声，也可能来自共同建模偏差或缺少信息。', '',
    '第一段验证候选未通过原因（以下只用验证期统计）：']
r=rows[0]; b=r['validation_baseline']; options=r['validation_options']
flat=[o for o in options if o['metrics']['flat_mse']<=.8*b['flat_mse']]
if flat:
    best=min(flat,key=lambda o:o['metrics']['large_mae'])
    lines.append(f'40个候选中{len(flat)}个达到平稳MSE降低20%；其中大变化MAE最好的配置为{best["family"]}/{best["mode"]}/{best["alpha"]}，大变化MAE相对双TCN变化{best["metrics"]["large_mae"]/b["large_mae"]-1:+.2%}。')
else: lines.append('40个候选中没有达到平稳MSE降低20%的配置。')
lines+=['', '该实验重用同月模型和回测区间，是开发结果；两个已有种子的平均不是新独立重复。尚无组合运行接口、全量故障测试或实测CPU时延，不将原单种子组合的验证直接移用。后续应补充能区分真实扰动与无效波动的信息，不能靠扩大种子数或放松门槛宣称解决。']
(B.parent/'docs'/'第十一轮种子平均结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('\n'.join(lines[-5:]))
