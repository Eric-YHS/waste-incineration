import json
from pathlib import Path
B=Path(__file__).resolve().parent
def main():
    rows=[]
    for folder,pair in [('round20',[42,123]),('round21/canonical_evaluation',[777,2026])]:
        for r in json.loads((B/folder/'results.json').read_text()): rows.append(dict(pair=pair,**r))
    verification=json.loads((B/'round21'/'verification_canonical.json').read_text()); assert len(verification['checks'])==96
    original=json.loads((B/'round21'/'results.json').read_text()); canonical=json.loads((B/'round21'/'canonical_evaluation'/'results.json').read_text())
    max_mae_change=max(abs(a['evaluation']['mae']-b['evaluation']['mae']) for a,b in zip(original,canonical))
    for a,b in zip(original,canonical):
        assert a['passes_joint_gate']==b['passes_joint_gate']
        for key in ['family','mode','alpha']: assert a['selected'][key]==b['selected'][key]
    lines=['# 固定等权混合的随机种子复核','',
        '模型架构、输入12测点、时间划分、学习率/早停、等权混合与门控候选均保持不变。新增种子777和2026，各训练TCN和Transformer的三个前推区间，共12次训练。新旧两组一起报告，不从两组中挑选较好的测试结果作为交付结果。', '',
        '|种子对|区间|MAE|平稳MSE下降|整体MSE下降|大变化MAE变化|联合门槛|','|---|---|---:|---:|---:|---:|---|']
    summary=[]
    for r in rows:
        b=r['baseline']; e=r['evaluation']; row=dict(pair=r['pair'],fold=r['fold'],mae=e['mae'],flat_gain=1-e['flat_mse']/b['flat_mse'],mse_gain=1-e['mse']/b['mse'],large_change=e['large_mae']/b['large_mae']-1,passed=r['passes_joint_gate'],selected=r['selected'])
        summary.append(row); lines.append(f'|{r["pair"]}|{r["fold"]}|{row["mae"]:.6f}|{row["flat_gain"]:.2%}|{row["mse_gain"]:.2%}|{row["large_change"]:+.2%}|{row["passed"]}|')
    old=all(r['passed'] for r in summary if r['pair']==[42,123]); new=all(r['passed'] for r in summary if r['pair']==[777,2026])
    lines+=['', f'原种子对三个区间全部通过：{old}；新种子对全部通过：{new}。原组第一段大变化MAE增加约2.15%的失败记录保留，不因新组可能更好而取消，也不把接近阈值四舍五入为通过。', '',
        f'原GPU快速路径预测的96处核对有2处超过0.0002 t/h容差，失败记录保留。诊断同一输入发现：GPU快速路径与CPU不同，GPU关闭该路径后与CPU一致，双精度CPU也支持同一结果。没有放宽容差；权重不变，另存统一推理路径的验证/评估预测。新参考96处核对全部通过，验证标签边界和原checkpoint选择检查通过。新组表格使用统一路径，旧组保留历史结果；新组重导前后门控配置和通过判定均未变，整体MAE最大变化{max_mae_change:.8f} t/h。', '',
        '统一路径仅重新导出已有权重，没有重训或根据评估集重选checkpoint。原checkpoint仍按当时GPU验证日志选择；重导不是追溯证明它也是另一数值路径下的全局最优epoch。此处仍是未加运行保护的离线评估，不把第十七轮冻结候选的保护测试移用于本方案。', '',
        '两组种子使用同一月份、相同时间划分，评价样本并不独立。这能检验一部分训练随机性，不能证明跨月或现场稳定性。没有调整2%大变化限制、没有搜索混合权重、没有改冻结第十七轮候选或v1.1。']
    (B.parent/'docs'/'固定等权混合随机种子复核.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (B/'round21'/'summary.json').write_text(json.dumps(dict(rows=summary,all_pairs_all_folds_pass=old and new),indent=2),encoding='utf-8')
    print(json.dumps(summary))
if __name__=='__main__': main()
