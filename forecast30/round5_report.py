"""Reproducible reporting with clean/fault and development/release scopes separate."""
import json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

B=Path(__file__).resolve().parent; O=B/'round5'; F=['early','pre_shutdown','post_shutdown']
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def main():
    models={}
    for config in ['control12','pressure_invariant','generic_centered','pressure_multitask']:
        models[config]={}
        for seed in ([42,123] if config in ['control12','pressure_invariant'] else [42]):
            records=[read(O/f'{config}_{f}_{seed}.json') for f in F]
            models[config][seed]=dict(mae=[r['evaluation']['mae'] for r in records],p95=[r['evaluation']['p95'] for r in records],mean_mae=float(np.mean([r['evaluation']['mae'] for r in records])))
    audits=sum([read(O/f'guard_audit_{s}.json') for s in [42,123]],[])
    attacks=list(dict.fromkeys(r['attack'] for r in audits)); faults={}
    for attack in attacks:
        faults[attack]={c:float(np.mean([r['guarded']['mae'] for r in audits if r['config']==c and r['attack']==attack])) for c in ['retained','control12','pressure_invariant']}
    cal={}
    for f in F:
        cal[f]=read(O/f'calibration_retained_{f}_42.json')
    release={r['config']:r['guarded'] for r in read(O/'guard_audit_42_release_full_clean.json')}
    clean_ok=all(models['pressure_invariant'][s]['mae'][i]<=1.02*models['control12'][s]['mae'][i] and models['pressure_invariant'][s]['p95'][i]<=1.02*models['control12'][s]['p95'][i] for s in [42,123] for i in range(3))
    benefits={a:1-faults[a]['pressure_invariant']/faults[a]['retained'] for a in ['bias_positive','bias_negative','ramp_330s']}
    result=dict(models=models,faults=faults,fault_scope='Every twelfth eligible origin; same scenarios and guards; unweighted mean across three chronological folds and two seeds. Synthetic faults, not field incidence.',
        release_full_clean=release,relative_fault_benefit_vs_retained=benefits,within_two_percent_clean_mae_and_p95=clean_ok,
        accuracy_winner=False,robustness_candidate=clean_ok and min(benefits['bias_positive'],benefits['bias_negative'])>=.2,
        choice='Pressure-invariant candidate for shadow pilot; retain round3 as accuracy reference and rollback; no calibrator or added sensors.',
        limitation='One repeatedly used development month; all folds and release segment already seen. No independent future-month or field validation.')
    (O/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    keys=['clean','bias_positive','bias_negative','ramp_330s']; labels=['Clean','Positive offset','Negative offset','Linear drift']
    fig,ax=plt.subplots(figsize=(9,4.5)); x=np.arange(4); w=.36
    for j,(c,label,color) in enumerate([('retained','Retained model + guard','#777777'),('pressure_invariant','Pressure constraint + guard','#167a9b')]):
        vals=[faults[k][c] for k in keys]; bars=ax.bar(x+(j-.5)*w,vals,w,label=label,color=color)
        ax.bar_label(bars,fmt='%.3f',padding=3)
    ax.set_xticks(x,labels); ax.set_ylabel('MAE (t/h), 30-second forecast'); ax.set_ylim(0,.5); ax.legend(frameon=False)
    ax.set_title('Same 12 signals and model size; 3 folds x 2 seeds')
    fig.text(.5,.01,'Development replay; synthetic pressure faults; paired 60-second sampling; not field validation.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.045,1,1]); fig.savefig(O/'robustness_comparison.png',dpi=180); plt.close(fig)
    lines=['# 第五轮结果与交付决定','', '日期：2026-09-28。预测未来30秒原始主蒸汽流量，所有MAE单位均为t/h。', '',
        '**结论：找到可复核的压力偏移鲁棒性收益，未找到显著降低正常MAE的新算法。** 压力约束方案作为并行试运行候选；第三轮模型保留为精度参照和回滚版本。没有增加测点、模型宽度或深度，没有采用微小收益的残差修正器。', '',
        '## 正常数据：全部5秒评估起点、未加保护的模型比较','', '|方案 / 种子|前期|停炉前|恢复后|三段平均|','|---|---:|---:|---:|---:|']
    names={'control12':'同环境原结构','pressure_invariant':'仅压力去基准','generic_centered':'全部测点去基准','pressure_multitask':'压力去基准＋辅助任务'}
    for c,entries in models.items():
        for s,r in entries.items(): lines.append('|'+names[c]+f' / {s}|'+ '|'.join(f'{v:.6f}' for v in r['mae']+[r['mean_mae']])+'|')
    lines+=['', '两个种子、三个时间段中，压力约束的MAE和95%绝对误差相对同环境对照均未恶化超过2%，但并没有精度获胜。全部测点都去基准损失更大；辅助压力任务未提供稳定额外收益，不采用。这里的2%是预设筛选容忍度，不是统计学等价证明。', '',
        '## 故障：相同起点、相同保护、双种子三段平均','', '|压力场景|第三轮＋保护|新候选＋保护|相对误差下降|','|---|---:|---:|---:|']
    labels_cn={'clean':'正常','bias_positive':'双压力正偏移','bias_negative':'双压力负偏移','bias_drum_only':'仅汽包压力偏移','bias_header_only':'仅集箱压力偏移','step_60s':'60秒前发生台阶','ramp_330s':'330秒缓慢漂移','missing_pressure':'双压力缺失','frozen_pressure':'双压力冻结','spike_pressure':'双压力尖峰','missing_all_aux':'全部辅助测点缺失'}
    for a in attacks:
        old=faults[a]['retained']; new=faults[a]['pressure_invariant']; lines.append(f'|{labels_cn[a]}|{old:.6f}|{new:.6f}|{(1-new/old)*100:.2f}%|')
    lines+=['', '故障幅度为训练期标准差的倍数，参数未在评估段调优。故障评估每12个有效起点取1个（通常每60秒），正常精度表使用每5秒全部起点，因此不要把两个表的正常MAE混用。全部辅助测点失效时使用同一个只依赖主流量历史的AR后备。', '',
        '固定偏移覆盖整个历史窗口时，新模型预测保持不变；缓慢漂移仍会污染变化率，MAE约0.30，不能称为完全抗漂移。台阶、冻结和尖峰依赖已有输入保护；此时新模型没有同等幅度的额外优势。合成故障不是现场已确认故障，也不能用其平均值估计实际综合收益。', '',
        '![故障对照](../forecast30/round5/robustness_comparison.png)', '',
        '## 已见最后5天的交付检查','', '|指标|第三轮＋保护|压力约束＋保护|','|---|---:|---:|']
    for k,label in [('mae','MAE'),('p95','95%绝对误差'),('p99','99%绝对误差'),('max','最大绝对误差')]: lines.append(f'|{label}|{release["retained"][k]:.6f}|{release["pressure_invariant"][k]:.6f}|')
    lines+=['',f'共同评估起点数：{release["retained"]["n"]}。这是已见数据上的实现检查，不能用于宣称新月份收益。新候选正常MAE约0.1963，仍未降到0.1；尖锐的真实流量变化仍会产生较大误差，原始标签没有被平滑或删除。', '',
        '## 不采用的方向与可复核文件','',
        '- 延迟反馈修正总体收益不到1%，EWMA反而变差；不进入默认交付路径。',
        '- 新增供风/温度/慢变量的第四轮方案已排除，避免一个月数据支撑过多输入。',
        '- `round5_protocol.json`、训练/审计脚本、全部权重与预处理参数、逐点预测、日志、`round5/summary.json`均留存。',
        '- `verify_round5.py`验证GPU与CPU故障回放一致性、未来隔离、延迟反馈和状态处理；结果见`round5/local_verification.json`。',
        '- `stream_predict.py`提供JSONL流式接口，保留原始观测时间，只在5秒网格预测；过期输入不重新包装成实时预测。', '',
        '创新边界和已有研究见[第五轮设计与创新边界](第五轮设计与创新边界.md)。可以向企业介绍“针对压力基准偏移的结构约束及配套故障保护”，不能宣传全球首创、跨月已验证或必然拿下合作。下一步应冻结模型开展新的时间区间影子试运行，先观察再决定现场验收标准。']
    (B.parent/'docs'/'第五轮结果与交付决定.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['within_two_percent_clean_mae_and_p95','robustness_candidate','relative_fault_benefit_vs_retained']}))

if __name__=='__main__': main()
