import json
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent; O=B/'round10'
def main():
    rows=[]
    for seed in [42,123]:
        path=O/f'results_{seed}.json'
        if path.exists(): rows.extend(json.loads(path.read_text()))
    lines=['# Transformer与平稳识别组合实验','', '候选在第九轮小型Transformer基础上加入平稳概率门控，TCN输出与两者分歧作为门控输入之一。门控只用预测及历史信息。每段验证前半训练、后半选择，随后全验证期重拟合，再评价更晚时间段。验证期同时用于主模型选checkpoint和门控开发，不是独立测试；后续月份尚未提供。', '',
        '|种子|区间|门控选择|平稳MSE下降|总体MSE下降|总体MAE下降|大变化MAE变化|严格门槛|','|---|---|---|---:|---:|---:|---:|---|']
    summary=[]
    for r in rows:
        b=r['evaluation_baseline']; e=r['evaluation']; selected=r['selected']; label=f'{selected["family"]}/{selected["mode"]}/{selected["alpha"]}' if selected else '保留TCN'
        gains=dict(seed=r['seed'],fold=r['fold'],flat_mse_gain=1-e['flat_mse']/b['flat_mse'],mse_gain=1-e['mse']/b['mse'],mae_gain=1-e['mae']/b['mae'],large_mae_change=e['large_mae']/b['large_mae']-1,passed=r['passes_joint_gate'],flat_false_movement_old=b['flat_false_movement'],flat_false_movement_new=e['flat_false_movement'])
        summary.append(gains)
        lines.append(f'|{r["seed"]}|{r["fold"]}|{label}|{gains["flat_mse_gain"]:.2%}|{gains["mse_gain"]:.2%}|{gains["mae_gain"]:.2%}|{gains["large_mae_change"]:+.2%}|{gains["passed"]}|')
    lines+=['', '平稳为真实变化绝对值<0.2 t/h，大变化为>0.5 t/h。严格门槛仍要求每段平稳MSE下降至少20%、整体MSE/MAE不增加、大变化MAE恶化不超过2%；没有为了接近门槛而事后改阈值。', '',
        '第一种子三个区间均由验证集选出logistic/full/alpha=0.5。前两段平稳改善约18%不足20%，第一段大变化误差约增加3%超过2%，因此不是完整解决。第二种子第一段验证未选出合格组合，保留TCN；第二段平稳MSE下降15.47%、总体MSE下降4.24%、大变化MAE下降2.01%；第三段对应下降22.17%、8.47%、2.89%。后两段的部分收益可以重复，第一段稳定性不足，两个种子均仅第三段通过完整门槛。不能据此替换试运行版本。', '',
        '平稳误报定义为实际变化<0.2时预测变化>0.2的比例。第一种子从约27.7%—29.5%降至18.9%—20.1%；这是事后分组统计，不是线上已知道真实平稳。', '',
        '研究接口research_transformer_gate.py已实现CPU组合推理。只在质量和保护状态正常时启用门控；异常时使用已有受保护路径，过期输入拒绝。两个种子共72处正常样本离线/在线核对通过，并检查未来隔离、异常质量停用门控、过期输入拒绝、正负固定压力偏移不变性、压力尖峰降级和辅助信号全缺失后备。Transformer权重共72处CPU/GPU核对通过。但门控停用与异常路径仍需全量故障回放，不能把当前未加保护的组合评估等同于部署精度。该接口明确返回research_only=True，未加入v1.1交付包。', '',
        '同一个月的重复开发、单个或两个随机种子均不能证明跨月泛化。不得把结构名称或局部改善包装为学术首创，也不能因Transformer有收益就认为TCN完全无价值。']
    latency=O/'cpu_latency.json'
    if latency.exists():
        timing=json.loads(latency.read_text())
        lines+=['', '本机Windows CPU、PyTorch 2.10、2线程、10次预热后同一正常输入重复100次：'+
            '；'.join(f'{r["model"]}中位{r["median_ms"]:.2f}毫秒、P95 {r["p95_ms"]:.2f}毫秒' for r in timing['results'])+
            '。包括质量检查、特征构造和推理，不包括加载模型、采集与网络；这是本机热启动基准，不是现场服务时延保证。']
    (B.parent/'docs'/'Transformer与平稳识别组合实验.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (O/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary))
if __name__=='__main__': main()
