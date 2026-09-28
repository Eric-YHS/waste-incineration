"""Compare fixed loss recipes against the frozen round5 reference."""
from pathlib import Path
import json
import numpy as np
B=Path(__file__).resolve().parent; O=B/'round6'; F=['early','pre_shutdown','post_shutdown']
def read(p): return json.loads(p.read_text())
def main():
    output={}; references={}
    for seed in [42,123]:
        refs=[read(B/'round5'/f'pressure_invariant_{f}_{seed}.json') for f in F]
        references[seed]=[dict(fold=f,mae=r['evaluation']['mae'],mse=r['evaluation']['rmse']**2,p95=r['evaluation']['p95']) for f,r in zip(F,refs)]
        for c in ['beta01_mse','beta1_mse','mse']:
            paths=[O/f'{c}_{f}_{seed}.json' for f in F]
            if not all(p.exists() for p in paths): continue
            rows=[]
            for f,p,ref in zip(F,paths,refs):
                r=read(p); a=np.load(O/f'{c}_{f}_{seed}_predictions.npz'); hist=r['history']
                expected=min(hist,key=lambda h:h['tune_mse'])
                # Stored checkpoint uses a 1e-6 improvement tolerance, not exact-tie sorting.
                chosen=next(h for h in hist if h['epoch']==r['best_epoch'])
                assert chosen['tune_mse']<=expected['tune_mse']+1.01e-6
                m=r['evaluation']; rows.append(dict(fold=f,best_epoch=r['best_epoch'],mae=m['mae'],mse=m['rmse']**2,p95=m['p95'],
                    large_change_mae=r['movement_gt1']['mae'],mse_gain=1-m['rmse']**2/ref['evaluation']['rmse']**2,
                    mae_worsening=m['mae']/ref['evaluation']['mae']-1,p95_worsening=m['p95']/ref['evaluation']['p95']-1))
            mean_mse=float(np.mean([r['mse'] for r in rows])); ref_mse=float(np.mean([r['evaluation']['rmse']**2 for r in refs]))
            gain=1-mean_mse/ref_mse; gate=gain>=.03 and all(r['mae_worsening']<=.02 and r['p95_worsening']<=.02 for r in rows)
            output[f'{c}_{seed}']=dict(rows=rows,mean_mse=mean_mse,mean_mae=float(np.mean([r['mae'] for r in rows])),mse_gain=gain,passes_primary_gate=gate)
    (O/'summary.json').write_text(json.dumps(dict(references=references,experiments=output),indent=2),encoding='utf-8')
    lines=['# 第六轮损失与变化量误差实验结果','', '相同12测点、压力约束TCN、三个时间外推区间；原始30秒目标不变。全部为已见月份开发实验，最后5天未参与本轮选择。', '',
        '|方案/种子|前期MSE|停炉前MSE|恢复后MSE|平均MSE|较原方案MSE下降|平均MAE|通过初筛|','|---|---:|---:|---:|---:|---:|---:|---|']
    for seed,rr in references.items():
        lines.append(f'|原beta0.1＋MAE选点/{seed}|'+ '|'.join(f'{r["mse"]:.6f}' for r in rr)+f'|{np.mean([r["mse"] for r in rr]):.6f}|—|{np.mean([r["mae"] for r in rr]):.6f}|参照|')
    for c,r in output.items():
        lines.append('|'+c+'|'+'|'.join(f'{a["mse"]:.6f}' for a in r['rows'])+f'|{r["mean_mse"]:.6f}|{r["mse_gain"]:.2%}|{r["mean_mae"]:.6f}|{r["passes_primary_gate"]}|')
    lines+=['', 'MSE单位为(t/h)²，MAE单位为t/h。初筛要求平均MSE降低至少3%，且每个时间段MAE与P95恶化不超过2%。通过初筛仍需要第二种子复核和故障检查，不等于可替换交付模型。各阶段细节和逐点预测保留在round6目录。', '',
        'beta01_mse只改变验证选点和调度目标；beta1_mse改变SmoothL1阈值；mse使用平方误差训练。三者都按验证MSE选checkpoint，不根据后续评价结果选轮数。', '',
        '输出软阈值收缩另作验证：三个时间段、两个种子均选择阈值0，不采用收缩。不能利用未来真实变化大小决定何时收缩。', '',
        '## 本轮决定','',
        '三个主实验均未通过预定初筛，不替换v1.1，不放宽3%门槛，也不根据最后5天挑选新模型。本轮完成9次训练及72处CPU/GPU重载核对，权重、预处理参数、验证历史和逐点预测均保留。由于没有候选通过初筛，未进入第二种子确认阶段，不能把单种子收益称为稳定改进。', '',
        '最接近门槛的是beta1_mse：三段平均MSE下降2.64%，但平均MAE由0.191451升到0.192157。MSE分别改善0.27%、0.47%、7.03%，主要收益集中在恢复后。真实变化>1 t/h的MAE三个时间段均下降，由0.6986/0.6407/0.5695降至0.6730/0.5987/0.5040，说明损失调整确实影响大变化拟合，但不能以此掩盖总体MAE的代价。', '',
        '这里只否定这些固定预算配方作为当前替换方案，不证明MSE训练或收缩在其他超参数、模型、月份下一定无效。后续若继续研究，应围绕可观测的工况信息是否能区分平稳与大变化展开，不得用未来真实变化分组作为在线路由条件。']
    (B.parent/'docs'/'第六轮损失实验结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({c:{k:r[k] for k in ['mean_mse','mean_mae','mse_gain','passes_primary_gate']} for c,r in output.items()}))
if __name__=='__main__': main()
