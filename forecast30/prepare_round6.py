"""Create an isolated loss experiment from the verified training recipe."""
from pathlib import Path
B=Path(__file__).resolve().parent
s=(B/'round5_train.py').read_text(encoding='utf-8')
replacements={
"CONFIGS=['control12','pressure_invariant','generic_centered','pressure_multitask']":"CONFIGS=['beta01_mse','beta1_mse','mse']",
"out=B/'round5'":"out=B/'round6'",
"model=Model(data.n*6,config).cuda()":"model=Model(data.n*6,'pressure_invariant').cuda()",
"transform(x,data.n,config,ps)":"transform(x,data.n,'pressure_invariant',ps)",
"loss=nn.functional.smooth_l1_loss(pred,labels[ii],beta=.1)":"loss=(nn.functional.mse_loss(pred,labels[ii]) if config=='mse' else nn.functional.smooth_l1_loss(pred,labels[ii],beta=1. if config=='beta1_mse' else .1))",
"pv=predict(va); mae=float(abs(pv-truth[va]).mean()); sched.step(mae)":"pv=predict(va); mae=float(abs(pv-truth[va]).mean()); mse=float(np.mean((pv-truth[va])**2)); sched.step(mse)",
"tune_mae=mae,lr=":"tune_mae=mae,tune_mse=mse,lr=",
"if mae<best-1e-5: best=mae;":"if mse<best-1e-6: best=mse;",
}
for old,new in replacements.items():
    assert old in s,old
    s=s.replace(old,new)
(B/'round6_train.py').write_text(s,encoding='utf-8')
print('Prepared isolated round6 trainer')
