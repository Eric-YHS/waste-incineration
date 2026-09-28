from pathlib import Path
B=Path(__file__).resolve().parent
s=(B/'round6_train.py').read_text(encoding='utf-8')
replacements={
"CONFIGS=['beta01_mse','beta1_mse','mse']":"CONFIGS=['flat_mse2','flat_huber2']",
"out=B/'round6'":"out=B/'round7'",
"loss=(nn.functional.mse_loss(pred,labels[ii]) if config=='mse' else nn.functional.smooth_l1_loss(pred,labels[ii],beta=1. if config=='beta1_mse' else .1))":"weights=1+(labels[ii].abs()<.2).float()\n            errors=(pred-labels[ii])**2 if config=='flat_mse2' else nn.functional.smooth_l1_loss(pred,labels[ii],beta=.1,reduction='none')\n            loss=(weights*errors).sum()/weights.sum()",
"mse=float(np.mean((pv-truth[va])**2)); sched.step(mse)":"mse=float(np.average((pv-truth[va])**2,weights=1+(abs(truth[va]-y[va])<.2))); sched.step(mse)",
"tune_mse=mse":"tune_weighted_mse=mse",
}
for old,new in replacements.items():
    assert old in s,old
    s=s.replace(old,new)
(B/'round7_weighted_train.py').write_text(s,encoding='utf-8')
print('Prepared flat-sensitive training recipes')
