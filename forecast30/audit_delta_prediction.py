"""Frozen-checkpoint change forecast diagnostics, without tuning on the replay."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

B=Path(__file__).resolve().parent; O=B/'round5'/'delta_audit'; O.mkdir(exist_ok=True)
def metrics(d,p):
    e=p-d; mse=float(np.mean(e*e)); baseline=float(np.mean(d*d)); den=float(np.sum((d-d.mean())**2))
    return dict(n=len(d),mae=float(np.mean(abs(e))),mse=mse,rmse=float(np.sqrt(mse)),
        zero_change_mse=baseline,zero_change_rmse=float(np.sqrt(baseline)),
        normalized_mse=mse/baseline,mse_skill=1-mse/baseline,r2=1-float(np.sum(e*e))/den,
        correlation=float(np.corrcoef(d,p)[0,1]),actual_mean_abs=float(np.mean(abs(d))),
        predicted_mean_abs=float(np.mean(abs(p))),bias=float(np.mean(e)),
        amplitude_slope=float(np.sum((d-d.mean())*(p-p.mean()))/den),
        actual_on_prediction_slope=float(np.sum((d-d.mean())*(p-p.mean()))/np.sum((p-p.mean())**2)))

def main():
    with np.load(B/'data.npz') as source: y=source['y'].astype('float64'); times=source['time']
    summary={}; saved={}
    for model in ['retained','pressure_invariant']:
        a=np.load(B/'round5'/f'audit_{model}_release_42_clean_full_clean.npz'); ids=a['indices']; prediction=a['prediction'].astype('float64')
        d=y[ids+6]-y[ids]; p=prediction-y[ids]; error=p-d
        assert np.allclose(error,prediction-y[ids+6],rtol=0,atol=1e-12)
        result=dict(overall=metrics(d,p),scope='Already-seen final five days, all common normal-operation eligible origins; guarded frozen model; no checkpoint selection or parameter fitting.')
        bands=[]
        for lo,hi in [(0,.2),(.2,.5),(.5,1),(1,2),(2,np.inf)]:
            ix=(abs(d)>=lo)&(abs(d)<hi)
            bands.append(dict(lower=lo,upper=hi if np.isfinite(hi) else None,**metrics(d[ix],p[ix]),
                fraction=float(ix.mean()),squared_error_share=float(np.sum(error[ix]**2)/np.sum(error**2)),
                direction_accuracy=float(np.mean(np.sign(d[ix])==np.sign(p[ix])))))
        result['bands']=bands
        direction=[]
        for threshold in [.2,.5,1.]:
            ix=abs(d)>threshold; strong=abs(p)>.1
            direction.append(dict(actual_abs_change_above=threshold,n=int(ix.sum()),
                sign_accuracy=float(np.mean(np.sign(d[ix])==np.sign(p[ix]))),
                predicted_abs_change_above_01_fraction=float(np.mean(strong[ix])),
                correct_direction_and_predicted_abs_above_01=float(np.mean((np.sign(d[ix])==np.sign(p[ix]))&strong[ix])),
                mean_abs_true=float(np.mean(abs(d[ix]))),mean_abs_prediction=float(np.mean(abs(p[ix]))),mae=float(np.mean(abs(error[ix])))))
        result['direction']=direction
        actual_class=np.where(d>.2,2,np.where(d<-.2,0,1)); pred_class=np.where(p>.2,2,np.where(p<-.2,0,1))
        matrix=np.zeros((3,3),dtype=int); np.add.at(matrix,(actual_class,pred_class),1)
        result['direction_three_class']=dict(threshold=.2,labels=['down','flat','up'],rows_actual_columns_prediction=matrix.tolist(),accuracy=float(np.trace(matrix)/matrix.sum()))
        calibration=[]
        for lo,hi in [(-np.inf,-1),(-1,-.5),(-.5,-.2),(-.2,.2),(.2,.5),(.5,1),(1,np.inf)]:
            ix=(p>=lo)&(p<hi)
            if ix.any(): calibration.append(dict(lower=lo if np.isfinite(lo) else None,upper=hi if np.isfinite(hi) else None,n=int(ix.sum()),prediction_mean=float(p[ix].mean()),actual_mean=float(d[ix].mean())))
        result['prediction_bin_calibration']=calibration
        result['daily']=[dict(day=str(np.datetime64(int(day),'D')),**metrics(d[times[ids]//86400==day],p[times[ids]//86400==day])) for day in np.unique(times[ids]//86400)]
        # Exact timestamp intersections, same cohort for every shift; no array-position shifting across gaps.
        lookup=np.full(len(y),np.nan); lookup[ids]=d; shifts=np.arange(-12,13); common=np.ones(len(ids),dtype=bool)
        for k in shifts:
            pos=ids-k; good=(pos>=0)&(pos<len(y)); good[good]&=np.isfinite(lookup[pos[good]]); common&=good
        lag=[]
        for k in shifts:
            dd=lookup[ids[common]-k]; pp=p[common]
            lag.append(dict(lag_seconds=int(k*5),n=int(common.sum()),correlation=float(np.corrcoef(dd,pp)[0,1])))
        result['lag_scan']=dict(convention='Positive lag compares prediction at t with actual 30s change starting at t-lag. Diagnostic correlation only; no future-aligned deployment or proof of causal delay.',rows=lag,best=max(lag,key=lambda r:r['correlation']))
        order=np.sort(error**2)[::-1]; result['error_concentration']={str(f):float(order[:int(np.ceil(len(order)*f))].sum()/order.sum()) for f in [.01,.05]}
        summary[model]=result; saved[model]=(ids,d,p)
    assert np.array_equal(saved['retained'][0],saved['pressure_invariant'][0])
    (O/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    r=summary['pressure_invariant']; old=summary['retained']; m=r['overall']
    lines=['# 30秒变化量预测诊断','', '日期：2026-09-28。使用冻结checkpoint的带保护预测，最后5天已见回测；本次仅诊断，没有训练、调参或筛选checkpoint。', '',
        '定义实际变化ΔQ=Q(t+30)−Q(t)，预测变化ΔQhat=预测Q(t+30)−Q(t)。二者误差与流量值预测误差完全一致，代码逐点核对通过。因此改用变化量不会改变MAE、MSE或RMSE。MSE单位为(t/h)²，不是无量纲指标；RMSE单位为t/h。', '',
        '## 总体对照','', '|指标|压力约束候选|原模型|','|---|---:|---:|']
    for key,label in [('n','起点数'),('mae','MAE'),('mse','MSE'),('rmse','RMSE'),('zero_change_mse','预测不变的MSE'),('normalized_mse','模型MSE / 预测不变MSE'),('mse_skill','相对预测不变的MSE下降比例'),('r2','变化量R²'),('correlation','变化量相关系数'),('amplitude_slope','预测对真实变化的回归斜率（诊断）'),('actual_on_prediction_slope','真实变化对预测的回归斜率（校准诊断）')]:
        lines.append(f'|{label}|{m[key]:.6f}|{old["overall"][key]:.6f}|')
    lines+=['', '归一化MSE=模型MSE/实际变化平方均值；相当于以“预测变化为0”为基准，1代表与不变预测一样，0代表完全准确。它不等于变化量平均百分比误差。R²以实际变化的均值为参照，与零变化基线不同；均值接近0时两者会接近。', '',
        '## 按真实变化幅度分组','', '|实际变化绝对值|样本数|占比|MAE|RMSE|MSE下降比例|占总平方误差|','|---|---:|---:|---:|---:|---:|---:|']
    for a in r['bands']:
        label=f'[{a["lower"]}, {a["upper"]})' if a['upper'] is not None else f'>={a["lower"]}'
        lines.append(f'|{label}|{a["n"]}|{a["fraction"]:.2%}|{a["mae"]:.4f}|{a["rmse"]:.4f}|{a["mse_skill"]:.2%}|{a["squared_error_share"]:.2%}|')
    lines+=['', '分组依据包含未来真实变化，只用于事后诊断，不是部署时可用的工况选择器。大变化组中不变预测本来就差，必须同时看绝对误差；小变化组中不变预测天然占优，不能因此直接按真实未来变化切换模型。', '',
        '## 方向与幅度','', '|真实变化阈值|样本数|预测符号正确|符号正确且预测幅度>0.1|实际平均幅度|预测平均幅度|','|---|---:|---:|---:|---:|---:|']
    for a in r['direction']:
        lines.append(f'|>{a["actual_abs_change_above"]}|{a["n"]}|{a["sign_accuracy"]:.2%}|{a["correct_direction_and_predicted_abs_above_01"]:.2%}|{a["mean_abs_true"]:.4f}|{a["mean_abs_prediction"]:.4f}|')
    best=r['lag_scan']['best']; zero=next(a for a in r['lag_scan']['rows'] if a['lag_seconds']==0)
    lines+=['',f'以±0.2 t/h作为平稳区间的三分类准确率为{r["direction_three_class"]["accuracy"]:.2%}，完整混淆矩阵在summary.json。方向正确不等于幅度准确，微小非零预测也可能方向正确，因此另外报告预测幅度至少0.1的联合比例。上述方向指标按事后真实变化筛选，不能当作现场任意时刻的方向准确率。', '',
        f'按真实大变化筛选后，平均预测幅度小于实际幅度，不意味着应该统一放大预测：真实变化对预测的全体回归斜率为{m["actual_on_prediction_slope"]:.4f}，预测对真实变化的斜率则为{m["amplitude_slope"]:.4f}。两种条件方向不同；预测不确定性本身也会造成大变化组的幅度收缩。前者接近1，未支持直接用后者的倒数去放大输出。校准分箱已保存，仅作诊断，未用于修改模型。', '',
        '## 滞后与误差集中','',f'固定共同起点、−60至60秒扫描中，最大变化相关系数在lag={best["lag_seconds"]}秒，为{best["correlation"]:.4f}；lag=0为{zero["correlation"]:.4f}。正lag表示当前预测更像较早起点的真实30秒变化。此项是事后相关诊断，不证明固定因果延迟；禁止用未来对齐后的相关系数替代真实预测指标。', '',
        f'误差最大的1%起点贡献总平方误差的{r["error_concentration"]["0.01"]:.2%}，最大的5%贡献{r["error_concentration"]["0.05"]:.2%}。5秒起点重叠，不能当作同样数量的独立事件。', '',
        '![变化量诊断](../forecast30/round5/delta_audit/change_diagnostics.png)', '',
        '本次结论仅针对已见月份、正常运行门槛内且真实标签有效的起点；不证明现场或跨月性能。完整分日指标、幅度分组、混淆矩阵与滞后扫描均保存于forecast30/round5/delta_audit/summary.json。']
    (B.parent/'docs'/'30秒变化量预测诊断.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    ids,d,p=saved['pressure_invariant']; fig,axes=plt.subplots(1,3,figsize=(14,4))
    limit=float(np.ceil(max(abs(d).max(),abs(p).max())))
    axes[0].hexbin(d,p,gridsize=55,bins='log',mincnt=1,cmap='Blues'); axes[0].plot([-limit,limit],[-limit,limit],'k--',lw=1)
    axes[0].set(xlabel='Actual 30s change (t/h)',ylabel='Predicted change (t/h)',title='Frozen model, all eligible origins',xlim=(-limit,limit),ylim=(-limit,limit))
    bars=axes[1].bar(['No change','Retained','Pressure constraint'],[m['zero_change_mse'],old['overall']['mse'],m['mse']],color=['#aaaaaa','#777777','#167a9b']); axes[1].bar_label(bars,fmt='%.4f'); axes[1].set(ylabel='MSE (t/h)^2',title='Same timestamps and observed labels')
    lag=r['lag_scan']['rows']; axes[2].plot([a['lag_seconds'] for a in lag],[a['correlation'] for a in lag]); axes[2].axvline(0,color='black',ls=':'); axes[2].set(xlabel='Earlier actual-change origin (seconds)',ylabel='Change correlation',title='Diagnostic lag scan (not a new forecast)')
    fig.tight_layout(); fig.savefig(O/'change_diagnostics.png',dpi=170); plt.close(fig)
    print(json.dumps(dict(overall=m,bands=r['bands'],direction=r['direction'],lag_best=best,error_concentration=r['error_concentration']),indent=2))

if __name__=='__main__': main()
