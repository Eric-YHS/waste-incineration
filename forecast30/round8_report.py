"""Joint state-representation evaluation; no promotion by cherry-picked metrics."""
import json
from pathlib import Path
import numpy as np
from round7_flat_gate import metrics,allowed
B=Path(__file__).resolve().parent; O=B/'round8'
CONFIGS=['gru12','tcn_multihorizon','gru_multihorizon']
TITLE='第八轮状态表征实验结果'
DESCRIPTION='冻结12测点及时间划分，比较GRU与多提前量辅助训练。实际预测只输出30秒增量，不使用未来观测；额外5/10/15/20/25秒目标仅用于训练。全部仍为开发月份，最后5天不参与选择。'
def main():
    y=np.load(B/'data.npz')['y'].astype('float64'); rows=[]
    for c in CONFIGS:
        for f in ['early','pre_shutdown','post_shutdown']:
            a=np.load(O/f'{c}_{f}_42_predictions.npz'); old=np.load(B/'round5'/f'pressure_invariant_{f}_42_predictions.npz')
            ids=a['indices']; assert np.array_equal(ids,old['indices']); d=y[ids+6]-y[ids]
            base=metrics(d,old['prediction']-y[ids]); new=metrics(d,a['prediction']-y[ids]); train=json.loads((O/f'{c}_{f}_42.json').read_text())
            chosen=next(r for r in train['history'] if r['epoch']==train['best_epoch'])
            assert chosen['tune_mae']<=min(r['tune_mae'] for r in train['history'])+1.01e-5
            rows.append(dict(config=c,fold=f,parameters=train['parameters'],baseline=base,evaluation=new,passes_joint_gate=allowed(base,new),
                flat_mse_gain=1-new['flat_mse']/base['flat_mse'],overall_mse_change=new['mse']/base['mse']-1,
                overall_mae_change=new['mae']/base['mae']-1,large_mae_change=new['large_mae']/base['large_mae']-1,
                stress=train['stress']))
    (O/'summary.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    lines=['# '+TITLE,'',DESCRIPTION, '',
        '|模型|区间|参数量|平稳MSE下降|总体MSE变化|总体MAE变化|大变化MAE变化|联合门槛|','|---|---|---:|---:|---:|---:|---:|---|']
    for r in rows: lines.append(f'|{r["config"]}|{r["fold"]}|{r["parameters"]}|{r["flat_mse_gain"]:.2%}|{r["overall_mse_change"]:+.2%}|{r["overall_mae_change"]:+.2%}|{r["large_mae_change"]:+.2%}|{r["passes_joint_gate"]}|')
    qualified={c:all(r['passes_joint_gate'] for r in rows if r['config']==c) for c in CONFIGS}
    lines+=['', '平稳组为实际变化绝对值<0.2，大变化组为>0.5 t/h；只用于事后诊断，不能用于线上选择预测分支。变化为正表示总体/大变化误差增加。联合门槛仍为平稳MSE降低20%、总体MSE/MAE不增加、大变化MAE增加不超过2%。', '', '进入第二种子确认资格：'+json.dumps(qualified,ensure_ascii=False)+'。没有资格的候选不替换v1.1。此处没有把GRU较少的参数等同于必然泛化更好，也没有因结构新颖而认定有效。']
    (B.parent/'docs'/(TITLE+'.md')).write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps([dict(config=r['config'],fold=r['fold'],flat_gain=r['flat_mse_gain'],mse_change=r['overall_mse_change'],large_change=r['large_mae_change'],passed=r['passes_joint_gate']) for r in rows]))
if __name__=='__main__': main()
