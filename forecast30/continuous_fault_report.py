"""Report episode phases, without merging synthetic fault prevalence into accuracy."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

B=Path(__file__).resolve().parent; O=B/'round5'/'continuous'
def main():
    rows=json.loads((O/'results.json').read_text()); summary={}
    for attack in ['clean','offset_positive','offset_negative','ramp_then_hold','frozen','missing']:
        summary[attack]={}
        for model in ['retained','pressure_invariant']:
            rr=[r for r in rows if r['attack']==attack and r['model']==model]
            phases={p:sum(r['phases'][p]['mae']*r['phases'][p]['n'] for r in rr)/sum(r['phases'][p]['n'] for r in rr) for p in ['before','onset','sustained','recovery','recovered']}
            summary[attack][model]=dict(phase_mae=phases,recovery_seconds=[r['stable_recovery_seconds'] for r in rr])
    (O/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    labels={'clean':'无注入','offset_positive':'固定正偏移','offset_negative':'固定负偏移','ramp_then_hold':'缓慢漂移后保持','frozen':'冻结','missing':'BAD缺失'}
    lines=['# 连续压力故障回放','', '日期：2026-09-28。使用v1.1实际流式接口及冻结的两套release模型，无训练、无阈值修改。', '',
        '## 回放设计','',
        '预先固定8月26、28、30日10:45开始的35分钟片段，包含已知较困难的11:00附近，未按结果挑选好看的时段。每段前10分钟无注入，第10至20分钟注入故障，第20分钟恢复真实测点。压力幅度为各模型训练标准差的2倍；缓慢漂移用5分钟升至该幅度，再保持5分钟。冻结保持故障前最后一个值。只有BAD缺失改质量标记，其余模拟GOOD标记下的隐性故障。主流量与真实标签不修改。', '',
        '共3段×2模型×6场景=36条独立流式回放，每条420条记录，总计15120条事件。它们是已见数据上的工程审计，不能当独立样本数或现场故障频率。', '',
        '## 分阶段MAE（t/h）','',
        '各单元格为“原模型 / 压力约束模型”。阶段按预先固定时间划分；“持续”阶段在固定偏移下已移除过渡窗口，但缓慢漂移仍可能留在历史中。', '',
        '|场景|发生后0—330秒|故障后330—600秒|恢复后0—340秒|恢复后340秒以后|','|---|---:|---:|---:|---:|']
    for attack in summary:
        cells=[]
        for phase in ['onset','sustained','recovery','recovered']:
            cells.append(' / '.join(f'{summary[attack][m]["phase_mae"][phase]:.4f}' for m in ['retained','pressure_invariant']))
        lines.append('|'+labels[attack]+'|'+'|'.join(cells)+'|')
    lines+=['', '## 恢复核对','',
        '所有36条回放均通过：注入之前与同模型无注入结果一致；恢复340秒后，预测及状态均回到同模型无注入结果。核对容差为0.0002 t/h，状态要求完全一致。这个结论只覆盖这些片段与场景。', '',
        '恢复不是立即完成：历史窗口仍保留故障样本，即使当前测点已恢复，模型还可能降级或受到旧历史影响。下表是恢复以后，预测与状态持续匹配无注入对照所需秒数；不能当作所有未来故障的恢复上界。', '',
        '|故障|原模型：三段秒数|压力约束：三段秒数|','|---|---|---|']
    for attack in list(summary)[1:]:
        lines.append('|'+labels[attack]+'|'+'|'.join(', '.join(map(str,summary[attack][m]['recovery_seconds'])) for m in ['retained','pressure_invariant'])+'|')
    lines+=['', '## 对交付结论的影响','',
        '固定偏移下的不敏感性质针对整段历史都处于同一偏移的情况；故障刚发生、正在漂移、刚恢复的阶段仍有变化率污染。不能把第五轮的固定偏移改善外推成全过程都无误差增加。现有保护和有限历史保证本次回放没有永久残留状态，但并未消除过渡阶段的精度损失。', '',
        '此次持续固定正偏移阶段，原模型MAE为0.3204，新候选为0.2105；新候选与自身无注入对照相同。但冻结和BAD缺失持续阶段，新候选分别为0.2564和0.2555，原模型分别为0.2439和0.2401。新候选并非所有故障都更好。无注入时故障发生阶段的MAE本身约0.35，因为片段包含11:00附近真实变化；不能把该阶段全部误差算作传感器故障导致。', '',
        '不根据这三个片段缩短保护窗口或调阈值，以免为了更快恢复而牺牲其他时段的故障抑制。当前冻结版本不修改，后续若提出恢复策略，必须有相同时间划分的精度、误触发和故障对照。', '',
        '逐点预测、状态和原因保存在`forecast30/round5/continuous/*.npz`，协议和汇总分别为`protocol.json`、`results.json`、`summary.json`。运行`continuous_fault_replay.py`及`continuous_fault_report.py`可复现。当前试运行包仍为v1.1。']
    (B.parent/'docs'/'连续故障回放结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
    for model,color in [('retained','#777777'),('pressure_invariant','#167a9b')]:
        a=np.load(O/f'{model}_2026-08-28_offset_positive.npz'); clean=np.load(O/f'{model}_2026-08-28_clean.npz'); x=a['elapsed_seconds']/60
        axes[0].plot(x,a['prediction']-a['truth'],label=model,color=color,lw=1)
        axes[1].plot(x,a['prediction']-clean['prediction'],label=model,color=color,lw=1)
    for ax in axes:
        ax.axvspan(10,20,color='orange',alpha=.12); ax.axvline(20+340/60,color='black',ls=':',lw=1); ax.axhline(0,color='black',lw=.5); ax.legend(frameon=False)
    axes[0].set_ylabel('Forecast error (t/h)'); axes[1].set_ylabel('Change from clean (t/h)'); axes[1].set_xlabel('Minutes since 2026-08-28 10:45')
    fig.suptitle('Continuous positive pressure offset: onset, sustained fault and recovery')
    fig.tight_layout(); fig.savefig(O/'continuous_offset.png',dpi=160); plt.close(fig)
    print(json.dumps(summary))

if __name__=='__main__': main()
