"""Summarize all predeclared experiments, including non-improvements."""
import json,hashlib
import numpy as np
from pathlib import Path
from round3_train import B

OUT=B/'round4'; FOLDS=['early','pre_shutdown','post_shutdown']
LABELS={'core12':'现有12点TCN','air15':'加入3个供风分布特征','domain18':'再加入3个温度空间特征','domain_slow26':'再加入8个长历史统计量'}
def read(path): return json.loads(path.read_text(encoding='utf-8'))
def paired_interval(candidate,baseline):
    rng=np.random.default_rng(20260928); simulations=[]
    for c,b in zip(candidate,baseline):
        assert [x['block'] for x in c]==[x['block'] for x in b]
        assert [x['n'] for x in c]==[x['n'] for x in b]
        delta=np.array([x['mae']-y['mae'] for x,y in zip(c,b)])
        count=np.array([x['n'] for x in c]); sample=rng.integers(0,len(delta),(5000,len(delta)))
        simulations.append((delta[sample]*count[sample]).sum(1)/count[sample].sum(1))
    return np.quantile(np.mean(simulations,axis=0),[.025,.975]).tolist()

def main():
    base=[read(B/'round3'/f'rates_tcn12_{f}_42.json') for f in FOLDS]
    base_diag=[read(OUT/f'rates_tcn12_{f}_42_diagnostics.json') for f in FOLDS]
    base_mae=np.array([r['evaluation']['mae'] for r in base]); rows=[]
    for config in LABELS:
        results=base if config=='core12' else [read(OUT/f'{config}_{f}_42.json') for f in FOLDS]
        diagnostics=base_diag if config=='core12' else [read(OUT/f'{config}_{f}_42_diagnostics.json') for f in FOLDS]
        maes=np.array([r['evaluation']['mae'] for r in results])
        p95ratio=np.array([r['evaluation']['p95']/b['evaluation']['p95'] for r,b in zip(results,base)])
        improvement=float(1-maes.mean()/base_mae.mean())
        passes=bool(config!='core12' and improvement>=.03 and np.all(maes/base_mae<=1.02) and np.all(p95ratio<=1.02))
        row=dict(config=config,label=LABELS[config],mae=maes.tolist(),mean_mae=float(maes.mean()),improvement=improvement,
            p95=[r['evaluation']['p95'] for r in results],movement_mae=[r['movement_gt1']['mae'] for r in results],
            parameters=diagnostics[0]['parameters'],passes_accuracy_gate=passes,
            delta_mae_interval=paired_interval([d['blocks'] for d in diagnostics],[d['blocks'] for d in base_diag]),
            train_mae=[d['train_sample']['mae'] for d in diagnostics],tune_mae=[r['tune']['mae'] for r in results],
            missing_added=[d.get('missing_added') for d in diagnostics])
        rows.append(row)
    tab=[]
    for method in ['ridge','tree']:
        for config in ['core12','domain18','domain_slow26']:
            rr=[read(OUT/f'{method}_{config}_{f}_42.json') for f in FOLDS]
            tab.append(dict(method=method,config=config,mae=[r['evaluation']['mae'] for r in rr],
                mean_mae=float(np.mean([r['evaluation']['mae'] for r in rr])),
                train_mae=[r['train_sample']['mae'] for r in rr],tune_mae=[r['tune']['mae'] for r in rr]))
    confirmation=None
    if all((OUT/f'air15_{f}_123.json').exists() for f in FOLDS):
        cb=[read(B/'round3'/f'rates_tcn12_{f}_123.json') for f in FOLDS]
        cc=[read(OUT/f'air15_{f}_123.json') for f in FOLDS]
        confirmation=dict(config='air15',seed=123,
            baseline_mae=[r['evaluation']['mae'] for r in cb],candidate_mae=[r['evaluation']['mae'] for r in cc])
        confirmation['baseline_mean']=float(np.mean(confirmation['baseline_mae']))
        confirmation['candidate_mean']=float(np.mean(confirmation['candidate_mae']))
        confirmation['improvement']=1-confirmation['candidate_mean']/confirmation['baseline_mean']
    passed=[r['config'] for r in rows if r['passes_accuracy_gate']]
    summary=dict(sequence=rows,tabular=tab,confirmation=confirmation,accuracy_gate_passed=passed,
        decision='retain_round3' if not passed else 'requires_seed_and_robustness_confirmation',
        note='All data are same-month development; confidence intervals are descriptive and conditional on selected training epochs.')
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 第四轮实验：少量领域特征与过拟合检查','',
        '本轮已执行限定规模的实验，未使用183路全量输入。已有12个测点，加上21路新增原始测点，经工艺聚合形成6个空间特征；再由已有给料、炉排、氧量与聚合温度生成8个长历史统计量。最大方案读取33路原始测点，但网络输入为26个变量通道，而不是33路原样展开。','',
        '新增供风特征为左右一次风不平衡、前两区一次风占比、左右二次风不平衡；温度特征为9点有效温度中位数、上下层差和左右差；长历史是给料设定、炉排速度、氧量、聚合烟温的10/30分钟因果均值。它们是本轮待验证的工艺代理量，不代表测得的垃圾热值或含水率。','',
        '## 防过拟合措施','',
        '- 实验前保存配置，固定三种新增输入组合，不根据评价结果追加搜索。','- 保持TCN宽度32、层数、优化器和早停规则；只让输入层随变量数增加。','- 与第三轮使用完全相同的三段时间切分及预测起点，所有标签仍为原始30秒后流量；没有删除新特征缺失的评价样本。长历史不足时使用训练期填补并保留缺失标记。','- 缩放、填补和模型参数仅拟合训练期，轮数及树/线性超参数由中间调参期选定；未使用8月26—30日筛选本轮模型。','- 新增参数、训练误差、调参误差、后续评价误差、尾部误差和整组新增输入缺失均单独报告。','- 约10万重叠窗口不等于10万个独立工况。按6小时连续块重采样误差差值，而不是按5秒窗口计算独立样本置信区间。','',
        '## 同起点TCN对照（MAE，t/h）','',
        '|方案|11—13日|14—16日|24—25日|三段均值|参数量|相对12点改善|','|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append('|'+r['label']+'|'+'|'.join(f'{v:.4f}' for v in r['mae'])+f'|{r["mean_mae"]:.4f}|{r["parameters"]:,}|{r["improvement"]:.2%}|')
    if confirmation:
        lines+=['',f'第二个随机种子123复核最接近基准的air15方案：三段均值为{confirmation["candidate_mean"]:.4f}，同种子原12点为{confirmation["baseline_mean"]:.4f}，改善率{confirmation["improvement"]:.2%}。仍未出现足以替换的收益。没有按两个种子的最好成绩择优。']
    lines+=['','预定筛选门槛：三段均值至少改善3%，且每段MAE和P95不能恶化超过2%。这是研究内部的取舍标准，不是企业验收标准。','',
        '## 简单模型对照（同样信号和历史统计可用）','','|模型|输入方案|11—13日|14—16日|24—25日|三段均值|','|---|---|---:|---:|---:|---:|']
    for r in tab:
        lines.append('|'+r['method']+'|'+r['config']+'|'+'|'.join(f'{v:.4f}' for v in r['mae'])+f'|{r["mean_mae"]:.4f}|')
    lines+=['','树模型采用直方图梯度提升，12/24叶子与100/200/300轮的固定预算，叶子最少200个样本、L2正则10，按时间调参、不用随机验证早停。Ridge比较100/1000/10000三个正则强度。输入为当前值、5/15/30/60/180/300秒差分与缺失标记，扩展方案还包括上述领域与长历史变量。与TCN的信息来源相同，但树和线性模型采用历史摘要，不能声称两者拥有完全相同的序列表示或已经穷尽树模型潜力。','',
        '## 训练与后续表现','','|TCN方案|训练MAE（三段）|调参MAE（三段）|后续评价MAE（三段）|','|---|---|---|---|']
    for r in rows:
        lines.append('|'+r['config']+'|'+'|'.join(' / '.join(f'{v:.4f}' for v in r[k]) for k in ['train_mae','tune_mae','mae'])+'|')
    lines+=['','训练MAE为不加随机扰动的训练起点子样本误差；它与调参和后续评价的差距同时受工况差异及过拟合影响，不能仅凭差距就断言某一原因。停止前训练损失使用Smooth L1，与这里的MAE不混为一谈。','',
        '## 配对时间块差值与新增通道失效','','|方案|MAE差值的描述性95%区间（新−原）|新增通道全部屏蔽后的MAE（三段，每分钟起点）|','|---|---|---|']
    for r in rows[1:]:
        lo,hi=r['delta_mae_interval']; stress=' / '.join(f'{s["masked"]["mae"]:.4f}' for s in r['missing_added'])
        lines.append(f'|{r["config"]}|[{lo:.5f}, {hi:.5f}]|{stress}|')
    lines+=['','时间块区间仍只描述同一个月的开发数据，未校正多方案选择，也无法证明跨月泛化。屏蔽测试是在派生特征层一次性屏蔽全部新增通道，不等于已经完成从原始测点故障到现场接口的端到端鲁棒性验证。','',
        '## 决定与证据边界','',
        ('没有新增方案通过预定精度门槛，继续保留第三轮12点候选。该结果不证明领域信息无用，只说明本轮这些聚合特征、历史摘要和训练配方没有达到替换要求。保留所有失败和无改善结果，不为了展示创新而声称特调有效。' if not passed else '有方案通过初筛：'+', '.join(passed)+'。这还不是部署批准，仍需第二个种子、故障验证、推理一致性和延迟检查。'),'',
        '本轮尚未实现单独学习的快慢分支或质量门控网络，也没有将代理特征作为精确物理守恒约束。这是有限数据下先验证信息增益的一步。若继续研究结构创新，应在这份负向/正向证据基础上重新登记实验，不无限试到一个月的分数变好。','',
        '## 复核与产物','',
        '原始CSV未修改。verify_round4_features.py通过供风比例、温差、缺失传播、冻结检测不追溯修改过去、滚动边界及未来隔离检查。远端重载核对每个时序模型16处预测并验证缩放参数与训练期重新计算一致。完整指标见forecast30/round4/summary.json；配置见round4_protocol.json；本轮未变更第三轮现场推理原型。','']
    (B.parent/'docs'/'第四轮实验结果与过拟合检查.md').write_text('\n'.join(lines),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained'); xx=np.arange(3); width=.19
    for i,r in enumerate(rows): ax.bar(xx+(i-1.5)*width,r['mae'],width,label=r['config'])
    ax.set_xticks(xx,['Aug 11–13','Aug 14–16','Aug 24–25']); ax.set_ylabel('MAE (t/h)'); ax.set_ylim(0,max(max(r['mae']) for r in rows)*1.15)
    ax.set_title('Same-month forward evaluation: compact process features'); ax.legend(ncol=2); ax.grid(axis='y',alpha=.2)
    fig.savefig(OUT/'comparison.png',dpi=160); plt.close(fig)
    files=[B/'round4_protocol.json',B/'round4_prepare.py',B/'round4_train.py',B/'round4_tabular.py',B/'round4_evaluate.py',B/'round4_report.py',OUT/'features.npz',OUT/'summary.json']
    files+=sorted(OUT.glob('*.pt'))+sorted(OUT.glob('*_scaler.npz'))
    manifest={str(p.relative_to(B)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(dict(decision=summary['decision'],sequence=[dict(config=r['config'],mean_mae=r['mean_mae'],improvement=r['improvement']) for r in rows],confirmation=confirmation),ensure_ascii=False),flush=True)

if __name__=='__main__': main()
