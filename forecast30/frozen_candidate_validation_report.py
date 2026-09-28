import json,hashlib
from pathlib import Path
import numpy as np
from round7_flat_gate import metrics,allowed
B=Path(__file__).resolve().parent; O=B/'round18'
def main():
    for item in json.loads((B/'round17'/'frozen_manifest.json').read_text())['files']:
        assert hashlib.sha256((B/item['path']).read_bytes()).hexdigest()==item['sha256']
    rows=[]; arrays=[]
    for day in range(26,31):
        key=f'2026-08-{day}'; rows.append(json.loads((O/(key+'.json')).read_text()))
        arrays.append(dict(np.load(O/(key+'_predictions.npz'))))
    ids=np.concatenate([a['indices'] for a in arrays]); assert len(ids)==86400 and (np.diff(ids)==1).all()
    pred=np.concatenate([a['prediction'] for a in arrays],axis=1); paired=np.concatenate([a['paired'] for a in arrays])
    y=np.load(B/'data.npz')['y'].astype('float64'); use=ids[paired]; delta=y[use+6]-y[use]
    scores=[metrics(delta,p[paired]-y[use]) for p in pred]
    faults=json.loads((O/'faults'/'results.json').read_text()); assert len(faults)==42
    paired_faults=[]
    for r in [a for a in faults if a['model']=='frozen_candidate']:
        reference=next(a for a in faults if a['fold']==r['fold'] and a['attack']==r['attack'] and a['model']=='tcn42')
        for phase in ['onset','sustained','recovery']:
            b=reference['phases'][phase]['mae']; e=r['phases'][phase]['mae']
            paired_faults.append(dict(episode=r['fold'],attack=r['attack'],phase=phase,reference=b,candidate=e,relative_change=e/b-1))
    worst=max(paired_faults,key=lambda r:r['relative_change']); regressions=sum(r['relative_change']>.05 for r in paired_faults)
    summary=dict(frozen_hashes_unchanged=True,origins=len(ids),paired_origins=int(paired.sum()),baseline=scores[0],candidate=scores[1],
        passes_joint_gate=allowed(*scores),daily=rows,fault_replays=42,max_recovery_seconds=max(r['recovery_seconds'] for r in faults),
        fault_phases=paired_faults,fault_phases_worse5=regressions,worst_fault_phase=worst)
    (O/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    lines=['# 冻结候选完整运行与故障验证','',
        '第十七轮权重、门控和保护参数保持冻结，所有清单哈希再次核对一致。原来的最后五天已经看过，此处为开发回放，不能视为独立验证。', '',
        f'遍历8月26—30日全部{len(ids)}个5秒时刻，两个模型共同可评分{int(paired.sum())}个。逐时刻使用69点历史调用实际保护接口，假定100毫秒接收延迟；只有预测发行之后才使用未来标签计分。', '',
        '|指标|现有受保护TCN|冻结候选|相对变化|','|---|---:|---:|---:|']
    for key in ['mae','mse','flat_mse','flat_false_movement','large_mae']:
        b=scores[0][key]; e=scores[1][key]; lines.append(f'|{key}|{b:.6f}|{e:.6f}|{e/b-1:+.2%}|')
    lines+=['',f'该五天回放点估计联合门槛通过：{allowed(*scores)}。这个结论不取消前期early区间失败，也不建立跨月保证。', '',
        '|日期|TCN MAE|候选MAE|TCN发行数|候选发行数|', '|---|---:|---:|---:|---:|']
    for r in rows:
        b,e=r['rows']; lines.append(f'|{r["day"]}|{b["paired_metrics"]["mae"]:.6f}|{e["paired_metrics"]["mae"]:.6f}|{b["issued"]}|{e["issued"]}|')
    lines+=['', '连续故障使用8月26/28/30日10:45起的固定35分钟片段，覆盖无注入、正负偏移、漂移、冻结、压力缺失和全部辅助测点缺失。两模型使用完全相同的注入值。', '',
        f'42条回放均完成注入前一致、恢复340秒后预测/状态一致和流式计数检查，实际最长恢复{summary["max_recovery_seconds"]}秒。63个配对阶段中{regressions}个候选MAE恶化超过5%；最差为{worst["episode"]}/{worst["attack"]}/{worst["phase"]}，MAE由{worst["reference"]:.4f}变为{worst["candidate"]:.4f}（{worst["relative_change"]:+.2%}）。', '',
        '故障安全分支通过不等于所有故障精度更好。同一原始片段被多种故障重复使用，固定偏移持续阶段还会复现无故障预测；63个配对阶段不是独立重复实验，不能把重复退化当成63次独立检验。原始逐点预测、状态和分阶段指标完整保留；不据此改保护阈值或重选模型。', '',
        '候选仍为研究状态，不覆盖v1.1。独立月份、真实现场质量/时延和企业容忍误差尚未验证或明确。']
    (B.parent/'docs'/'冻结候选完整运行与故障验证.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['daily','fault_phases']}))
if __name__=='__main__': main()
