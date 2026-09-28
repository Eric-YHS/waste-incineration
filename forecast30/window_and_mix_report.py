import json
from pathlib import Path
B=Path(__file__).resolve().parent
def main():
    audit=json.loads((B/'round19'/'results.json').read_text())
    lines=['# 完整五天局部退化与收缩代价','',
        '使用冻结候选的实际接口结果，按时钟固定分为5分钟、15分钟、1小时，要求各窗口至少90%时刻可共同评分。没有按结果选择边界，没有据此修改冻结候选。', '',
        '|窗口|数量|MAE改善窗口占比|MAE恶化超过5%占比|MAE增加超过0.02 t/h占比|', '|---|---:|---:|---:|---:|']
    for s in audit['summary']:
        lines.append(f'|{s["seconds"]//60}分钟|{s["windows"]}|{s["improved_fraction"]:.2%}|{s["worse5_fraction"]:.2%}|{s["worse_absolute002_fraction"]:.2%}|')
    worst=audit['summary'][0]['worst_absolute'][0]; d=worst['decomposition']
    lines+=['',f'最差5分钟窗口为{worst["start"]}，实际接口MAE从{worst["baseline_mae"]:.4f}升至{worst["candidate_mae"]:.4f}。在其中门控启用的相同{d["n"]}个时刻，TCN为{d["baseline_mae"]:.4f}，未收缩Transformer为{d["raw_transformer_mae"]:.4f}，收缩后为{d["gated_mae"]:.4f}。局部主要退化在Transformer骨干已存在，收缩进一步增加误差。', '',
        '全五天门控启用的相同样本对照：', '', '|方法|MAE|平稳MSE|大变化MAE|','|---|---:|---:|---:|']
    for name,s in audit['gate_active_subset'].items(): lines.append(f'|{name}|{s["mae"]:.6f}|{s["flat_mse"]:.6f}|{s["large_mae"]:.6f}|')
    lines+=['', '收缩用部分整体/大变化精度换取平稳改善；候选不是Transformer的纯MAE最优方案。不同尺度窗口重叠，不是独立试验。最差窗口是事后定位，不能拿其未来误差作线上选择条件。']
    (B.parent/'docs'/'完整五天局部退化诊断.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    rows=json.loads((B/'round20'/'results.json').read_text())
    lines=['# 第二十轮：TCN与Transformer固定等权混合','',
        '冻结候选不变，单独在三个开发前推区间比较：两个种子的Transformer平均与两个种子的TCN平均各占一半，再沿用原平稳识别及验证选择。只试固定等权，没有搜索混合权重。此处是未加保护的离线预测，不能直接与完整运行指标混比。', '',
        '|区间|MAE|相对双TCN平稳MSE下降|总体MSE下降|大变化MAE变化|联合门槛|','|---|---:|---:|---:|---:|---|']
    for r in rows:
        b=r['baseline']; e=r['evaluation']
        lines.append(f'|{r["fold"]}|{e["mae"]:.6f}|{1-e["flat_mse"]/b["flat_mse"]:.2%}|{1-e["mse"]/b["mse"]:.2%}|{e["large_mae"]/b["large_mae"]-1:+.2%}|{r["passes_joint_gate"]}|')
    lines+=['', '第一段终于由验证选择出可用门控，前推平稳MSE下降约23.8%，整体MAE/MSE改善；但大变化MAE增加约2.15%，仍高于原定2%。不因接近门槛而四舍五入为通过，也不据此前推结果微调混合权重。后两段通过点估计联合门槛。', '',
        '这项变化针对骨干局部误差的互补，不能包装为学术首创。尚未独立重复、未实现此混合方案的保护接口，也未做新月份测试。原第十七轮权重、代码与选择清单哈希通过核对，冻结候选及v1.1均未替换。', '',
        '新增实验引擎保存为round20_engine.py，源自冻结round11脚本并仅增加一行等权预测；输入历史、分类器、验证划分和候选搜索不变。']
    (B.parent/'docs'/'第二十轮固定骨干混合.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Saved diagnostic and fixed-mixture reports; no promotion')
if __name__=='__main__': main()
