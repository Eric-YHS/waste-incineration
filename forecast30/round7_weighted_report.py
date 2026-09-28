import json
from pathlib import Path
import numpy as np
from round7_flat_gate import metrics,allowed
B=Path(__file__).resolve().parent; O=B/'round7'
def main():
    y=np.load(B/'data.npz')['y'].astype('float64'); rows=[]
    for c in ['flat_mse2','flat_huber2']:
        for f in ['early','pre_shutdown','post_shutdown']:
            path=O/f'{c}_{f}_42_predictions.npz'
            if not path.exists(): raise RuntimeError('Training incomplete: '+str(path))
            a=np.load(path); old=np.load(B/'round5'/f'pressure_invariant_{f}_42_predictions.npz')
            ids=a['indices']; assert np.array_equal(ids,old['indices']); d=y[ids+6]-y[ids]
            base=metrics(d,old['prediction']-y[ids]); new=metrics(d,a['prediction']-y[ids]); train=json.loads((O/f'{c}_{f}_42.json').read_text())
            h=train['history']; chosen=next(r for r in h if r['epoch']==train['best_epoch'])
            assert chosen['tune_weighted_mse']<=min(r['tune_weighted_mse'] for r in h)+1.01e-6
            rows.append(dict(config=c,fold=f,baseline=base,evaluation=new,passes_joint_gate=allowed(base,new),
                flat_mse_gain=1-new['flat_mse']/base['flat_mse'],overall_mse_change=new['mse']/base['mse']-1,
                overall_mae_change=new['mae']/base['mae']-1,large_mae_change=new['large_mae']/base['large_mae']-1))
    (O/'weighted_summary.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    lines=['# 平稳权重训练结果','', '同一12测点TCN，平稳标签权重固定2，按验证加权MSE选checkpoint。三个区间均为开发月份时间外推；未使用最后5天选择。所有增减均相对同区间冻结的原压力约束模型。', '',
        '|方案|区间|平稳MSE下降|总体MSE变化|总体MAE变化|大变化MAE变化|联合门槛|','|---|---|---:|---:|---:|---:|---|']
    for r in rows: lines.append(f'|{r["config"]}|{r["fold"]}|{r["flat_mse_gain"]:.2%}|{r["overall_mse_change"]:+.2%}|{r["overall_mae_change"]:+.2%}|{r["large_mae_change"]:+.2%}|{r["passes_joint_gate"]}|')
    decision={c:all(r['passes_joint_gate'] for r in rows if r['config']==c) for c in ['flat_mse2','flat_huber2']}
    lines+=['', '平稳组为真实变化绝对值<0.2，大变化组为>0.5 t/h，均只用于训练标签和事后评价；推理不使用未来变化。总体变化为正表示恶化。联合门槛为平稳MSE下降至少20%、总体MSE/MAE不恶化、大变化MAE增加不超过2%。', '', '第二种子复核资格：'+json.dumps(decision,ensure_ascii=False)+'。未通过者不替换v1.1。此处是对固定配方的评价，不证明所有训练策略均无法解决问题。']
    (B.parent/'docs'/'平稳权重训练结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps([dict(config=r['config'],fold=r['fold'],flat_gain=r['flat_mse_gain'],mse_change=r['overall_mse_change'],large_change=r['large_mae_change'],passed=r['passes_joint_gate']) for r in rows]))
if __name__=='__main__': main()
