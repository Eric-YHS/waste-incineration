import json
from pathlib import Path
B=Path(__file__).resolve().parent; O=B/'round12'
reference={r['fold']:r for r in json.loads((B/'round11'/'results.json').read_text())}
lines=['# 第十二轮：新增工艺信号的平稳识别对照','',
    '冻结第十一轮预测骨干，只给平稳识别增加工艺信息。给水与用汽支路3路、减温水与控制输出4路、风机及主给水执行信号3路，分别试验，不把10路一次性加入。每路只使用当前值、过去30秒和60秒变化。验证分段、40个门控配置及联合门槛不变。', '',
    '|信号组|时间段|MAE|相对不加新测点MAE变化|平稳MSE|通过联合门槛|',
    '|---|---|---:|---:|---:|---|']
summary=[]
for group in ['water','spray','actuator']:
    rows=json.loads((O/group/'results.json').read_text())
    for r in rows:
        old=reference[r['fold']]['evaluation']; new=r['evaluation']; change=new['mae']-old['mae']
        summary.append(dict(group=group,fold=r['fold'],mae_change=change,passed=r['passes_joint_gate']))
        lines.append(f'|{group}|{r["fold"]}|{new["mae"]:.6f}|{change:+.6f}|{new["flat_mse"]:.6f}|{r["passes_joint_gate"]}|')
lines+=['', '三组均未解决第一段验证选择失败。后两段相较不加新信号的MAE变化绝对值小于0.0002 t/h，没有形成足以支持新增现场依赖的明确收益。不选取其中微小优势宣称有效领域创新，也不修改v1.1。', '',
    '训练正常工况中10路有效观测比例均超过99.999%，最低不同取值数仍有33。因此本轮负结果不能归因于全部恒定或全部缺失。原始CSV按时间精确对齐，GOOD且有限才保留，不前填或后填，任何所选特征缺失会停用收缩。当前与历史差分的截断前缀一致性检查通过。原始来源SHA256和各训练期质量记录在feature_audit.json。', '',
    '部分控制输出/速度给定存在略低于零的读数；未套用烟温负值故障规则，也未猜测其单位和硬限幅。此处不依赖这些微小负值做异常判定，暂不单独为此追问企业。', '',
    '这只是冻结骨干后的平稳识别输入消融，不能据此证明这些测点对重新训练时序模型无用。同月反复开发和这些细小差值也不能证明跨月泛化。', '',
    '下一步要检验训练目标是否与任务一致：平稳分类学习的是实际变化是否小于0.2，而部署决策需要知道收缩预测是否有益。两者不是同一个标签。可比较直接学习收缩收益的受约束校正，仍须保留大变化和总体误差门槛，不以类别准确率替代最终预测误差。']
(B.parent/'docs'/'第十二轮工艺信号识别对照.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
(O/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print('Report saved; max absolute MAE change:',max(abs(r['mae_change']) for r in summary))
