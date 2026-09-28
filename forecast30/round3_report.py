from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

B=Path(__file__).resolve().parent; R=B/'round3'
def read(n): return json.loads((R/n).read_text())
folds=['early','pre_shutdown','post_shutdown']; labels=['8月11—13日','8月14—16日','8月24—25日']
configs={'control_tcn15':'原版TCN（同样时间切分）','long_control_tcn15':'原版TCN延长训练','robust_tcn12':'稳健训练、不加显式变化率','rates_mlp12':'变化率特征+MLP','rates_hybrid12':'变化率特征+混合网络','rates_tcn12':'变化率特征+TCN（候选）'}
guard=read('rates_tcn12_42_guard_v3.json'); release_guard=read('rates_tcn12_42_guard_v3_release.json')
g=next(a for a in release_guard if a['attack']=='clean'); release=read('rates_tcn12_release_42.json'); verify=read('local_verification.json')
rows=['# 第三轮实验：降低MAE与鲁棒性验证','',
'本轮目标与用户要求：继续降低未来30秒主蒸汽流量误差，同时验证特征工程、时间泛化与异常输入下的行为；实际疑点先本地记录，不为提问而提问。原始数据未改动。','',
'## MAE约0.2 t/h是什么水平','',
'MAE是绝对误差的平均值，不是每次误差的上限。相对常见78 t/h运行水平，0.2 t/h约为0.26%；这是尺度对照，不是MAPE，也不是99.74%准确率。相对保持当前值约0.342 t/h已有明显增益，但缺少企业误差容限和仪表精度资料，不能据此声称达到行业标准或理论误差下限。', '',
'此前报告针对临时正常运行范围，约覆盖93.37%的有效历史预测起点。停炉、启停和目标历史无效的时段不在该精度承诺内。系统必须另行报告不可用与降级状态。','',
'## 评估设计','',
'先保存round3_protocol.json，再运行预定配置。采用三段前推回测，每段有更早训练、中间调参和更晚评价：1—8日训练、9—10日调参、11—13日评价；1—11日训练、12—13日调参、14—16日评价；1—20日训练、21—23日调参、24—25日评价。训练标签和调参标签均不能越过其时间边界。缩放与填充参数只由该段训练期拟合。', '',
'所有回测都来自已被探索过的同一个月，属于开发证据；26—30日亦是已见留出回放，不能当作新的独立验收。最终候选结构在查看本轮最后5天结果前确定。追加消融及保护策略修订单独记录，未隐藏已见数据对开发决定的影响。','',
'## 特征与训练改进','',
'- 去除温度依赖，使用12个测点，包括主蒸汽历史本身。','- 每个输入窗口保留过去5分钟的绝对状态、相对当前值的历史偏差、5/15/30秒变化率及缺失标记；计算变化率额外读取更早30秒，全部为因果历史。','- 对相对变化、绝对状态和变化率分别按训练分布缩放，再限制极端输入。目标始终是30秒后原始采样值，没有平滑标签、缩短提前量或删除大误差样本。','- 用Smooth L1损失（beta=0.1 t/h）、训练期随机辅助测点缺失、学习率衰减及早停；最多60轮。对照原版MSE训练，并单独测试去掉变化率及延长原版训练。','',
'## 三段开发回测MAE（t/h）','',
'|模型|11—13日|14—16日|24—25日|三段等权平均|','|---|---:|---:|---:|---:|']
for c,title in configs.items():
    a=[read(f'{c}_{f}_42.json')['evaluation']['mae'] for f in folds]
    rows.append('|'+title+'|'+'|'.join(f'{v:.4f}' for v in a+[float(np.mean(a))])+'|')
a=[read(f'rates_tcn12_{f}_123.json')['evaluation']['mae'] for f in folds]
rows+=['|候选TCN，第二个种子|'+'|'.join(f'{v:.4f}' for v in a+[float(np.mean(a))])+'|','',
'单纯增加训练轮数并未改善跨时段平均表现；变化率在稳健训练的基础上提供约1.8%的额外MAE改善。整体配方相对同切分原版改善约9.5%。这属于本月开发回测结论，不是跨月泛化保证。','',
'## 已见最后5天回放','',
'|版本|MAE|RMSE|95%绝对误差|99%绝对误差|最大绝对误差|','|---|---:|---:|---:|---:|---:|']
for seed in [42,123]:
    r=read(f'rates_tcn12_release_{seed}.json')['evaluation']
    rows.append(f'|候选TCN / 种子{seed}|'+ '|'.join(f'{r[k]:.4f}' for k in ['mae','rmse','p95','p99','max'])+'|')
rows.append('|包含分级保护 / 预定种子42|'+'|'.join(f'{g["guarded"][k]:.4f}' for k in ['mae','rmse','p95','p99','max'])+'|')
rows+=['',f"最终原型采用预先指定的种子42，没有按最后5天挑最好的种子。实际30秒变化>1 t/h的2,660个起点上，原始候选MAE仍为{release['movement_gt1']['mae']:.3f} t/h，远高于全局平均。大变化与极少数大误差仍是下一阶段的重要问题。",'',
'## 分级保护与故障注入','',
'压力跳变警戒值改为max(8, 1.1×训练期标准化跳变绝对值的99.99%分位)，避免固定8倍标准差过度触发量化较粗的真实过程脉冲。冻结警戒为两个压力点过去60秒均不变、同时流量变化范围>0.3 t/h。这些只是警戒规则，不等于确认仪表故障。旧版固定阈值及一律AR回退结果均保留。','',
'一个或两个辅助点可疑：屏蔽其整段历史并重新计算特征，使用训练过缺失掩码的网络，明确标记degraded；超过两个辅助点可疑：改用该段训练集拟合的单变量AR，标记fallback；目标历史无效或输入整份迟到>2秒：停止给出当前预测，标记unavailable；低于正常运行门槛则out_of_scope。2秒是临时接口策略，现场需根据真实刷新和到达时序验证。', '',
'以下为已见最后5天的受控压力测试。除clean采用全量起点外，人工故障在同一组每分钟一个的7,200个预测起点注入，不改变真实标签；未保护与保护结果在每行使用完全相同样本。不能用不可用时段的剔除来宣称精度改善。','',
'|人工条件|未保护MAE|分级保护MAE|预测覆盖率|','|---|---:|---:|---:|']
attack_names={'clean':'不注入故障','missing_pressure':'两个压力测点缺失','frozen_pressure':'两个压力点冻结60秒','spike_pressure':'当前压力尖峰（10个训练标准差）','missing_all_aux':'全部辅助点缺失','bias_pressure':'两个压力点持续偏移2个训练标准差','delay5':'整份输入晚到5秒','delay10':'整份输入晚到10秒'}
for r in release_guard:
    score=f"{r['guarded']['mae']:.4f}" if 'guarded' in r else '不输出'
    rows.append(f"|{attack_names[r['attack']]}|{r['raw_model']['mae']:.4f}|{score}|{r['coverage']*100:.0f}%|")
rows+=['',f"在未人工注入故障的回放中，{g['degraded_fraction']*100:.2f}%起点触发降级，{g['fallback_fraction']*100:.2f}%触发AR回退。这里没有故障真值，不能把这些触发都视为正确报警。保护机制主要限制尖峰和失效输入的影响，并不保证每个正常样本都优于未保护模型。",'',
'持续小幅偏移比尖峰更难发现：本次2个训练标准差的共同偏移仍明显抬高误差。不能宣称已经解决所有传感器漂移。部署还需记录输入状态和预测残差，后续围绕标定漂移、不同负荷和新月份继续验证。','',
'## 不确定性与剩余误差','',
'仅用调参期绝对误差90%分位构造的固定预测区间，在三段后续回测上的覆盖率约88%—91%，说明区间也会随工况漂移。这只是经验诊断，不是严格校准的覆盖保证。', '',
'若干大误差发生在多天11点附近的短时流量脉冲。已经写入企业反馈记录的新发现区，保留样本，不按时钟时间硬编码修正，不因误差大就删除，也暂不追加企业提问。现有月内开发集不够支持对这些事件的强泛化结论。','',
'## 可复核原型与验证','',
f"保存权重、缩放参数、警戒阈值和单变量后备模型。两个种子共{len(verify['replay_comparisons'])}处逐条推理与远端回放结果一致，涵盖普通和降级样本。未来数据隔离、过期输入、目标坏值、辅助点缺失、全部辅助点失效、低流量与压力尖峰分支均通过检查。当前本地CPU逐条特征计算加推理中位耗时约{verify['median_ms']:.2f}毫秒，95%耗时约{verify['p95_ms']:.2f}毫秒，不含DCS与网络。", '',
'入口为[robust_predictor.py](../forecast30/robust_predictor.py)，模型文件在forecast30/round3。调用时必须提供原始质量标记、原始测点时间和接收时间，不得先把陈旧值伪装成新采样。原型尚未接入企业DCS，未进行现场验收。','',
'## 下一阶段优先级','',
'1. 固定本轮模型和指标，等待新月份进行不参与调参的独立测试，按日期、负荷和状态报告。','2. 继续研究大变化片段与压力标定漂移；有运行操作日志或1秒原始数据时，再验证新增信息的增益。','3. 现场旁路对比保持当前值、旧候选和本轮候选，记录实际提前量、延迟、正常输出/降级/不可用比例及延迟30秒后可计算的真实误差。','4. 企业误差容限明确后按业务门槛验收，不能以本月最优MAE代替现场效果。','',
'参考：[预测误差与MAE的解释](https://otexts.com/fpp3/accuracy.html)，[时间顺序划分](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)。']
(B.parent/'docs'/'第三轮实验与鲁棒性报告.md').write_text('\n'.join(rows),encoding='utf-8')
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']; plt.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(1,2,figsize=(13,5),layout='constrained')
for c in ['control_tcn15','long_control_tcn15','rates_tcn12']:
    ax[0].plot(labels,[read(f'{c}_{f}_42.json')['evaluation']['mae'] for f in folds],marker='o',label=configs[c])
ax[0].set(title='同样时间切分下的开发回测',ylabel='MAE（t/h）'); ax[0].legend(fontsize=9); ax[0].grid(alpha=.2)
attacks=['clean','missing_pressure','spike_pressure','bias_pressure']; positions=np.arange(len(attacks)); rs=[next(a for a in release_guard if a['attack']==x) for x in attacks]
ax[1].barh(positions-.18,[r['raw_model']['mae'] for r in rs],height=.34,label='未保护')
ax[1].barh(positions+.18,[r['guarded']['mae'] for r in rs],height=.34,label='分级保护')
ax[1].set(yticks=positions,yticklabels=['无人工故障','压力缺失','压力尖峰','压力持续偏移'],xlabel='MAE（t/h）',title='受控故障：不隐藏退化'); ax[1].legend(); ax[1].grid(axis='x',alpha=.2)
fig.savefig(R/'comparison.png',dpi=150)
files=list(R.glob('*release*.pt'))+list(R.glob('*release*_scaler.npz'))+list(R.glob('*release*_fallback.npz'))+list(R.glob('*release*_guard_parameters.npz'))+[B/'robust_predictor.py',B/'round3_train.py',B/'round3_guard.py',B/'round3_protocol.json',B/'round3_selection.json']
(R/'manifest.json').write_text(json.dumps({str(p.relative_to(B)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2),encoding='utf-8')
print('Third-round report, plot and manifest saved.')
