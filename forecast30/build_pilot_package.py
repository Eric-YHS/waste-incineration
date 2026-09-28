"""Build a small allowlisted local pilot package, without credentials or bulk data."""
import hashlib,json,platform,shutil,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch

B=Path(__file__).resolve().parent; DEST=B/'delivery'/'steam30_pilot_v1_1'
COPIED=set()
def copy(src,rel):
    dest=DEST/rel; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,dest); COPIED.add(dest)
def main():
    DEST.mkdir(parents=True,exist_ok=True)
    for name in ['robust_predictor.py','stream_predict.py','round3_train.py','round3_guard.py','train_sequence.py','verify_pilot_package.py']:
        copy(B/name,name)
    for folder,stem in [('round3','rates_tcn12_release_42'),('round5','pressure_invariant_release_42')]:
        for suffix in ['.pt','_scaler.npz','_fallback.npz','_guard_parameters.npz']:
            copy(B/folder/(stem+suffix),'models/'+stem+suffix)
    for name in ['summary.json','local_verification.json','stream_contract_verification.json','robustness_comparison.png','stream_example.jsonl','stream_example_expected.json','runtime.json']:
        copy(B/'round5'/name,'evidence/'+name)
    for name in ['企业合作试运行说明.md','企业反馈记录.md','第五轮结果与交付决定.md','第五轮设计与创新边界.md','现场流式契约审计.md']:
        copy(B.parent/'docs'/name,'docs/'+name)
    copy(B/'round5_protocol.json','evidence/round5_protocol.json')
    local=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,torch=torch.__version__,platform=platform.platform())
    (DEST/'evidence'/'local_runtime.json').write_text(json.dumps(local,indent=2),encoding='utf-8')
    (DEST/'requirements.txt').write_text('numpy>=1.26,<3\npandas>=1.5,<3\ntorch>=2.6,<3\n',encoding='utf-8')
    readme='''# 主蒸汽流量30秒预测：影子试运行包 v1.1

这是已完成离线回放验证的CPU试运行原型，未连接DCS，不直接控制设备。未知月份和现场性能尚未验收。

## 本地运行

需要Python及NumPy、pandas、PyTorch；已验证环境版本见evidence/local_runtime.json和runtime.json。requirements.txt为依赖范围，不表示范围内每个组合均经过测试。无需GPU。

在本包目录执行：

```powershell
python stream_predict.py --directory models --stem pressure_invariant_release_42 --input evidence/stream_example.jsonl
python verify_pilot_package.py
```

如需原模型参照，将stem改为rates_tcn12_release_42。两者需要各自维护独立流状态。输入示例仅含100条离线历史记录，不能将其时间戳改成当前时间用于假装实时测试。

每行JSON须提供timestamp（真实观测时间）、received_at（真实收到时间）、values（12个数值或null）和quality（逐点GOOD/BAD）。时间戳严格递增，拒绝重复/倒序。时区要一致，现场建议明确使用带时区时间。模型输入按5秒网格取点；1秒源数据可逐条输入，非5秒整点不会发起预测，不做平均或未来插值。

预热需要覆盖340秒。网络有效特征来自67个5秒样本，即330秒；额外两点用于因果短缺口填补。最近5分钟主流量必须有效且不低于暂定60 t/h门槛。GOOD不是绝对可信，异常压力还会触发保护。

输出forecast含预测值、单位t/h、origin、target_time、input_age_seconds及状态。状态为ok/degraded/fallback/unavailable/out_of_scope；无预测时prediction为null。超过2秒的输入年龄暂不输出实时预测，不能改写观测时间规避。正常预测目标是origin+30秒的原始观测，不是未来均值。

matured_feedback只在目标时刻真实值已到达后记录误差。monitoring报告最近最多720个已匹配标签的MAE、计数与无法匹配数；不是固定1小时统计，也不是自动再训练。队列中尚未到达的标签不参与误差。标签BAD、时间缺口和输入拒绝应单独统计。

v1.1新增expected_grid_slots、missing_grid_slots、status_counts和prediction_coverage。覆盖率分母是首条输入至当前输入之间的5秒预测时点，包含预热和范围外时段；不是只在模型愿意预测时计算。issued=scored+unscored+pending_labels。非整点输入的sampling_status会明确标识，不擅自对时间取整。接收时间倒退或中途切换有/无时区形式会被拒绝。详见docs/现场流式契约审计.md。

当前接口由输入事件驱动；完全断流时不会自动产生心跳，监控统计也不会自行推进。现场服务必须另外监控接收超时、进程健康和最后一条预测的目标时间，不能反复展示旧预测当作新预测。

## 当前结果与边界

正常MAE约0.196 t/h；结构约束的主要收益是压力固定偏移和部分缓慢漂移下更稳健，而不是显著降低正常误差。详情见docs/第五轮结果与交付决定.md。所有数据均来自已经反复开发使用的一个月，合成故障不能当现场收益。保留原模型供对照/回滚。

只从受信任的本交付包加载权重。manifest.json记录文件SHA256；完整研究代码与逐点实验保留在项目forecast30目录，包内仅含运行必需代码与摘要。正式现场通信协议、时间戳契约和验收范围尚需在部署环境落实。
'''
    (DEST/'README.md').write_text(readme,encoding='utf-8')
    # Fix the plot link for the self-contained package copy only.
    report=DEST/'docs'/'第五轮结果与交付决定.md'
    report.write_text(report.read_text(encoding='utf-8').replace('../forecast30/round5/robustness_comparison.png','../evidence/robustness_comparison.png'),encoding='utf-8')
    files=sorted(COPIED|{DEST/'README.md',DEST/'requirements.txt',DEST/'evidence'/'local_runtime.json'})
    manifest={str(p.relative_to(DEST)).replace('\\','/'):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
    (DEST/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    archive=DEST.parent/(DEST.name+'.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as out:
        for p in files+[DEST/'manifest.json']: out.write(p,str(Path(DEST.name)/p.relative_to(DEST)))
    print(json.dumps(dict(files=len(files)+1,archive=str(archive),bytes=archive.stat().st_size),ensure_ascii=False))

if __name__=='__main__': main()
