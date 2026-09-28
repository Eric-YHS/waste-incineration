"""Build a human-readable experiment record from saved metrics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

B=Path(__file__).resolve().parent
cpu=json.loads((B/'cpu_metrics.json').read_text())
names={'persistence':'保持当前值','trend':'短期趋势外推','ridge_y':'单变量Ridge','ridge_multi':'多变量Ridge（无范围保护）','ridge_multi_clip':'15测点Ridge（范围保护）','ridge_no_temperature':'12测点Ridge（不含温度）','gbdt_multi':'15测点GBDT'}
lines=['# 主蒸汽流量30秒预测：第二轮实验记录','',
'本轮已按企业回复采用t/h单位，并将8月17—19日视为企业判断的停炉事件。企业原话与未确认边界见[企业反馈记录](企业反馈记录.md)。', '',
'## 实验口径','',
'输入为当前及过去5分钟的过程测点，预测30秒后单个采样值。当前文件仍为5秒采样。正常运行适用门槛暂定为过去5分钟流量均>=60 t/h，尚不是企业确认的状态定义。只按历史信息选定预测起点，不用未来流量筛选正常样本。训练目标必须早于验证边界。', '',
'早期验证：8月1—10日训练，11—13日验证。停炉前验证：1—13日训练，14—16日验证。主验证：1—20日训练，21—25日验证。26—30日是前轮已经查看的留出回放区间，不能再称作最终未见测试集。前两段验证用于发现稳健性问题，21—25日用于比较特征组和神经网络轮数。跨月验收尚未完成。','',
'## CPU模型对比','',
'以下均为MAE，单位t/h。各列模型在同一批预测起点上比较。','',
'|模型|11—13日验证|14—16日验证|21—25日验证|26—30日已见留出回放|','|---|---:|---:|---:|---:|']
for n in names:
    vals=[next(r['mae'] for r in cpu['results'] if r['model']==n and r['fold']==f) for f in ['early','pre_shutdown','validation','seen_holdout']]
    lines.append('|'+names[n]+'|'+'|'.join(f'{v:.4f}' for v in vals)+'|')
r=next(r for r in cpu['results'] if r['model']=='ridge_no_temperature' and r['fold']=='seen_holdout')
p=next(r for r in cpu['results'] if r['model']=='persistence' and r['fold']=='seen_holdout')
lines+=['',f"12测点候选在26—30日的MAE为{r['mae']:.4f} t/h，RMSE为{r['rmse']:.4f} t/h；相对保持当前值MAE降低{(1-r['mae']/p['mae'])*100:.1f}%。95%绝对误差约{r['p95']:.3f} t/h，误差不超过0.5 t/h的比例为{r['within_05']*100:.2f}%。这些结果不代表跨月或启停能力。",'',
'## 输入简化与异常处理','',
'8月16日水平烟道入口温度发生显著跳变（详见企业反馈记录的新发现），无范围保护线性模型出现约15 t/h的个别误差。范围保护版将训练集标准化后的特征限制到[-8,8]，不修改原始仪表记录。进一步去掉三个温度输入，验证误差基本不变，且减少了该突变的影响。', '',
'首轮现场候选因此优先考虑12测点Ridge：主蒸汽流量、汽包压力、汽包水位1、过热蒸汽集箱蒸汽压力、锅炉给水流量、锅炉给水压力、锅炉出口氧量、一次风吸入口流量、二次风吸入口侧流量、焚烧炉（炉膛）压力、一般给料速度（页面设定）、焚烧炉排速度COMBUSTION_SPEED。它们包括历史流量自身，共12个点，不是12个额外变量。', '',
'## 深度序列模型对照','',
'GRU和TCN使用15测点、61个历史采样时刻。每个模型两个随机种子，最多12轮，仅用21—25日验证MAE选训练轮数。缩放、填充值均只由训练期拟合。种子重复用于检查稳定性，不按已见留出表现挑选最好种子。','',
'|模型/种子|验证MAE|已见留出MAE|已见留出RMSE|最佳轮数|','|---|---:|---:|---:|---:|']
deep=[]
for arch in ['gru','tcn']:
    path=B/f'{arch}_metrics.json'
    if path.exists():
        for a in json.loads(path.read_text()):
            deep.append(a)
            lines.append(f"|{arch.upper()} / {a['seed']}|{a['validation']['mae']:.4f}|{a['seen_holdout']['mae']:.4f}|{a['seen_holdout']['rmse']:.4f}|{a['best_epoch']}|")
if not deep: lines+=['','GPU实验尚未完成，本节不提供推测结果。']
else:
    lines+=['','本轮TCN在两个种子下的已见留出MAE均约0.204—0.205 t/h，比保持当前值低约40%，比12测点线性候选低约5%。GRU约0.208—0.209 t/h。当前将TCN作为精度优先的继续验证候选，12测点线性模型作为易部署的对照与后备；尚不据此宣布最终上线模型。神经网络仍使用15测点，后续需验证减少温度依赖后的效果与跨月稳定性。', '',
        'GPU训练已完成，权重、缩放参数和日志已同步到本地。每个模型/种子重载权重后，独立核对12处预测，与保存的预测一致；全留出MAE亦从预测文件重新计算核对。TCN在旧运行环境下的原始膨胀卷积执行很慢，改为显式历史窗口加线性映射的等价实现；5种膨胀率的数值等价性和未来数据隔离检查通过。训练完成后未保留运行中的GPU任务。']
lines+=['','## 数据延迟敏感性','',
'使用相同15测点的线性结构，分别用晚到0/5/10/15秒的输入重新训练，在21—25日验证。目标始终是预测起点30秒后，因此输入越迟，实际需要从更早的数据预测更远的目标。结果不是网络端到端实测。', '',
'|模拟输入延迟|MAE（t/h）|','|---|---:|']
for r in cpu['latency_validation']: lines.append(f"|{r['input_delay_seconds']}秒|{r['mae']:.4f}|")
lines+=['','企业说明百毫秒级DCS延迟，但当前5秒数据不能用于精确测量百毫秒影响。上线应记录数据到达与预测生成时间，避免把DCS测点延迟和整个应用延迟混为一谈。','',
'## 本地推理与检查','',
'已保存CPU候选模型与推理适配器。12处回放与离线预测逐一比较通过；加入未来记录不改变输出；目标质量无效时停止输出；其他输入持续缺失时明确回退为保持当前值；不满足运行门槛时返回不适用。输入只允许过去10秒内的有限前向保持，不进行未来插值。','',
'推理代码在[forecast30目录](../forecast30/README.md)。目前是本地原型，未接入企业DCS，也未完成企业现场部署。主蒸汽流量是计算值，本轮按企业意见直接作为目标；压力等变量可能参与其计算或控制回路，预测增益不能解释为因果控制关系。','',
'## 下一步','',
'1. 向企业核实8月16日烟温突变的原因，以及5秒导出相对1秒历史记录的生成方式。','2. 获取额外月份与启停日志，用新时段完成独立验证并确定正常运行范围。','3. 准备TCN与12测点CPU候选的现场旁路对照，记录实时输入、预测和实测，暂不接自动控制。','4. 根据真实运行延迟、按日误差及企业认可的误差门槛决定正式模型。深度模型是否采用，以验证和新数据表现为依据。','']
(B.parent/'docs'/'第二轮实验记录.md').write_text('\n'.join(lines),encoding='utf-8')
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']; plt.rcParams['axes.unicode_minus']=False
z=np.load(B/'data.npz'); pred=np.load(B/'cpu_predictions.npz'); idx=pred['indices']; dates=pd.to_datetime(z['time'][idx]+30,unit='s')
truth=z['y'][idx+6]
fig,axs=plt.subplots(2,1,figsize=(12,7),layout='constrained')
sel=(dates>=pd.Timestamp('2026-08-26 12:00'))&(dates<=pd.Timestamp('2026-08-26 13:00'))
for label,arr in [('实测',truth),('保持当前值',pred['persistence']),('12测点Ridge',pred['ridge_no_temperature'])]: axs[0].plot(dates[sel],arr[sel],label=label,linewidth=1)
if (B/'sequence_preview.npz').exists():
    seq=np.load(B/'sequence_preview.npz'); td=pd.to_datetime(z['time'][seq['indices']]+30,unit='s')
    axs[0].plot(td,seq['tcn_42'],label='TCN（种子42）',linewidth=1)
axs[0].set(title='未来30秒预测：固定展示8月26日12:00—13:00',ylabel='主蒸汽流量（t/h）'); axs[0].legend(ncol=3)
daily=pd.DataFrame(cpu['daily']); daily=daily[daily.fold.eq('seen_holdout')]
for n in ['persistence','ridge_y','ridge_no_temperature','gbdt_multi']:
    a=daily[daily.model.eq(n)]; axs[1].plot(a.date,a.mae,marker='o',label=names[n])
if (B/'sequence_verification.json').exists():
    dd=pd.DataFrame(json.loads((B/'sequence_verification.json').read_text())['daily'])
    a=dd[dd.model.eq('tcn')&dd.seed.eq(42)]
    axs[1].plot(a.date,a.mae,marker='o',label='TCN（种子42）')
axs[1].set(title='已见留出回放：按日起点统计误差',ylabel='MAE（t/h）'); axs[1].legend(ncol=2)
for ax in axs: ax.grid(alpha=.2)
fig.savefig(B/'round2_comparison.png',dpi=150)
print('Report and chart written')
