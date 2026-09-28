import json
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent; O=B/'round16'
def main():
    folds=['early','pre_shutdown','post_shutdown']; rows=[]
    for f in folds:
        path=O/f'{f}.json'
        if not path.exists(): raise RuntimeError(f'Fold {f} incomplete; do not summarize partial results as final')
        rows.append(json.loads(path.read_text()))
    lines=['# 完整前推区间的受保护组合回放','',
        '固定第十一轮双种子组合和同时间段种子42压力约束TCN，逐个调用实际CPU预测接口，遍历三个前推区间全部5秒时刻。每次只传当前及此前69个原始样本；假定接收延迟100毫秒。预测发行阶段不读取未来标签，标签到达且质量有效、并在区间结束前才评分。', '',
        '所有区间均为已反复开发的月份，不能称为独立测试。此处验证实际保护逻辑对表现的影响，不重新训练、不调整门槛。', '',
        '|区间|全部时刻|两者共同可评分|TCN MAE|组合MAE|平稳MSE下降|大变化MAE变化|联合通过|',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        b,e=[x['paired_metrics'] for x in r['rows']]
        lines.append(f'|{r["fold"]}|{r["origins"]}|{r["paired_origins"]}|{b["mae"]:.6f}|{e["mae"]:.6f}|{1-e["flat_mse"]/b["flat_mse"]:.2%}|{e["large_mae"]/b["large_mae"]-1:+.2%}|{r["passes_joint_gate"]}|')
    lines+=['', '## 覆盖率与保护状态','', '|区间|模型|发行数|可评分数|覆盖率|状态计数|','|---|---|---:|---:|---:|---|']
    for r in rows:
        for a in r['rows']:
            lines.append(f'|{r["fold"]}|{a["model"]}|{a["issued"]}|{a["scored"]}|{a["coverage"]:.2%}|{json.dumps(a["statuses"],ensure_ascii=False)}|')
    lines+=['', '覆盖率以全部5秒时刻为分母，包括正常工况之外或目标历史缺失的时刻；可评分数还受到标签质量与区间末端30秒限制。没有把未发行或无法评分的时刻计作零误差。', '',
        '## 逐日误差','', '|区间|日期|TCN MAE|组合MAE|变化|','|---|---|---:|---:|---:|']
    daily=[]
    for r in rows:
        a,b=r['rows']
        for d,e in zip(a['daily'],b['daily']):
            assert d['day']==e['day'] and d['n']==e['n']
            change=e['mae']/d['mae']-1; daily.append(dict(fold=r['fold'],day=d['day'],change=change))
            lines.append(f'|{r["fold"]}|{d["day"]}|{d["mae"]:.6f}|{e["mae"]:.6f}|{change:+.2%}|')
    uncertainty=O/'block_uncertainty.json'
    if uncertainty.exists():
        u=json.loads(uncertainty.read_text()); lines+=['', '## 两小时数据块重采样','',
            '固定两小时块、2000次配对重采样。区间描述本月内时间块差异，不校正反复模型选择偏差，不证明跨月泛化。负数表示组合误差减少。', '',
            '|区间|MAE相对变化95%区间|平稳MSE相对变化95%区间|大变化MAE相对变化95%区间|', '|---|---:|---:|---:|']
        for r in u['results']:
            cells=[]
            for key in ['mae','flat_mse','large_mae']:
                lo,hi=r['metrics'][key]['block_interval95']; cells.append(f'{lo:+.2%} 至 {hi:+.2%}')
            lines.append('|'+r['fold']+'|'+'|'.join(cells)+'|')
        lines+=['', '第二段大变化MAE的点估计基本持平，但重采样区间包括超过2%的恶化；不能把点估计通过解释为该约束已经高置信保证。第一段平稳收益明显不足预设20%。']
    lines+=['', '逐日统计不是独立重复实验；同一月份工况相似，不能根据每日改善推断跨月。此前42条故障回放属于另一种工程证据，不能替代本次正常运行统计或现场网络测试。', '',
        '完成全部区间门槛、独立月份泛化与现场部署验证之前，不将研究组合加入v1.1。']
    (O/'summary.json').write_text(json.dumps(dict(folds=rows,daily=daily,all_folds_pass=all(r['passes_joint_gate'] for r in rows)),indent=2),encoding='utf-8')
    (B.parent/'docs'/'完整前推区间受保护组合回放.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(origins=sum(r['origins'] for r in rows),daily=daily,all_pass=all(r['passes_joint_gate'] for r in rows))))
if __name__=='__main__': main()
