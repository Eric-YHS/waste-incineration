import json
from pathlib import Path
B=Path(__file__).resolve().parent; O=B/'round15'
def main():
    rows=json.loads((O/'results.json').read_text()); assert len(rows)==42
    protocol=json.loads((O/'protocol.json').read_text()); summary=[]
    lines=['# 双种子方案连续故障回放','',
        '第十一轮双种子组合与同时间段的种子42压力约束TCN对照，使用实际SteamStream接口。预先固定三个前推区间首日10:45起的35分钟片段；每段前10分钟正常、第10至20分钟注入、之后恢复。共42条回放、17640条事件。属于已见月份工程审计，不是独立月份验证。', '',
        '两模型注入完全相同的读数，压力幅度统一使用种子42训练标准差两倍。冻结取故障前值；缺失保留原始目标，仅改辅助质量。所有真实目标均不注入故障。', '',
        '表中为三个片段按有效预测数加权的MAE，单位t/h；每格“TCN / 双种子组合”。不将合成故障出现频率混入正常精度。', '',
        '|场景|发生阶段|持续阶段|恢复阶段|恢复340秒后|','|---|---:|---:|---:|---:|']
    for attack in protocol['scenarios']:
        cells=[]
        for phase in ['onset','sustained','recovery','recovered']:
            values=[]
            for model in protocol['models']:
                rr=[r for r in rows if r['attack']==attack and r['model']==model]
                n=sum(r['phases'][phase]['n'] for r in rr)
                mae=sum(r['phases'][phase]['mae']*r['phases'][phase]['n'] for r in rr)/n
                summary.append(dict(attack=attack,phase=phase,model=model,n=n,mae=mae))
                values.append(f'{mae:.4f}')
            cells.append(' / '.join(values))
        lines.append('|'+attack+'|'+'|'.join(cells)+'|')
    max_recovery=max(r['recovery_seconds'] for r in rows)
    lines+=['',f'42条回放均通过注入前一致、恢复340秒后预测/状态一致、流式标签计数守恒检查。预测一致采用绝对容差0.0002 t/h、相对容差0；实际最长稳定恢复时间为{max_recovery}秒。此上界只覆盖本次片段，不代表任意现场故障。', '',
        '组合中early区间没有合格门控，正常情况下使用双TCN平均；后两段才启用Transformer加门控。发生告警时使用受保护成员预测。因此“组合”不是在全部区间或全部时刻都启用Transformer。', '',
        '阶段内的误差包含真实过程变化，应与同模型同阶段clean对照解释。下面列出组合相较TCN恶化超过5%的阶段（工程诊断，不作为调参输入）：']
    regressions=[]
    for attack in protocol['scenarios']:
        for phase in ['onset','sustained','recovery']:
            pair={r['model']:r['mae'] for r in summary if r['attack']==attack and r['phase']==phase}
            change=pair['ensemble_gate']/pair['tcn42']-1
            if change>.05:
                regressions.append(dict(attack=attack,phase=phase,relative_worsening=change))
                lines.append(f'{attack}，{phase}：MAE增加{change:.2%}。')
    if not regressions: lines.append('本次聚合阶段没有超过5%的相对恶化；仍需逐片段检查，不能声称所有场景更好。')
    paired=[]
    for candidate in [r for r in rows if r['model']=='ensemble_gate']:
        baseline=next(r for r in rows if r['model']=='tcn42' and r['fold']==candidate['fold'] and r['attack']==candidate['attack'])
        for phase in ['onset','sustained','recovery']:
            a=baseline['phases'][phase]['mae']; b=candidate['phases'][phase]['mae']
            paired.append(dict(fold=candidate['fold'],attack=candidate['attack'],phase=phase,baseline_mae=a,ensemble_mae=b,relative_worsening=b/a-1))
    worst=max(paired,key=lambda r:r['relative_worsening']); count=sum(r['relative_worsening']>.05 for r in paired)
    lines+=['',f'逐片段检查：{len(paired)}个配对阶段中有{count}个组合MAE恶化超过5%。最大相对恶化发生在{worst["fold"]}/{worst["attack"]}/{worst["phase"]}，从{worst["baseline_mae"]:.4f}变为{worst["ensemble_mae"]:.4f} t/h（{worst["relative_worsening"]:+.2%}）。不以汇总平均掩盖局部退化。', '',
        '这些检查补充了动态恢复证据，但并未解决第一段平稳/大变化联合目标，尚未完成全月受保护组合回测、独立月份检验或现场接入。v1.1不替换。']
    (O/'summary.json').write_text(json.dumps(dict(phases=summary,regressions=regressions,paired_phases=paired,max_recovery_seconds=max_recovery),indent=2),encoding='utf-8')
    (B.parent/'docs'/'双种子方案连续故障回放.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(episodes=len(rows),max_recovery_seconds=max_recovery,regressions=regressions,worst_pair=worst)))
if __name__=='__main__': main()
