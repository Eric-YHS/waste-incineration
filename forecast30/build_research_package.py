"""Allowlisted research bundle; no source CSVs, secrets or server helpers."""
import ast,hashlib,json,platform,shutil,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch,sklearn,joblib
from research_replay import replay
B=Path(__file__).resolve().parent; DEST=B/'delivery'/'steam30_research_frozen_r17'; copied=set()
def copy(source,relative):
    target=DEST/relative; target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(source,target); copied.add(target)
def main():
    if DEST.exists(): raise RuntimeError('Research bundle already exists; preserve built artifact')
    original=json.loads((B/'round17'/'frozen_manifest.json').read_text())
    for row in original['files']: assert hashlib.sha256((B/row['path']).read_bytes()).hexdigest()==row['sha256'],row['path']
    DEST.mkdir(parents=True); pending=['research_replay','verify_research_package']; seen=set()
    while pending:
        name=pending.pop()
        if name in seen: continue
        seen.add(name); path=B/(name+'.py'); copy(path,name+'.py')
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            names=[a.name.split('.')[0] for a in node.names] if isinstance(node,ast.Import) else [node.module.split('.')[0]] if isinstance(node,ast.ImportFrom) and node.module else []
            pending.extend(n for n in names if (B/(n+'.py')).exists() and n not in seen)
    for seed in [42,123]:
        for suffix in ['.pt','_scaler.npz','_fallback.npz','_guard_parameters.npz']:
            relative=Path('round5')/f'pressure_invariant_release_{seed}{suffix}'; copy(B/relative,relative)
        for suffix in ['.pt','_scaler.npz']:
            relative=Path('round9')/f'small_transformer_release_{seed}{suffix}'; copy(B/relative,relative)
    for name in ['results.json','gate_release.joblib']: copy(B/'round17'/name,Path('round17')/name)
    copy(B/'round17'/'frozen_manifest.json','evidence/original_freeze_manifest.json')
    copy(B/'round18'/'summary.json','evidence/operational_validation.json')
    copy(B/'round5'/'stream_example.jsonl','example.jsonl')
    copy(B.parent/'docs'/'冻结候选完整运行与故障验证.md','evidence/validation_report.md')
    torch.set_num_threads(2)
    with (DEST/'example.jsonl').open(encoding='utf-8') as source: expected=list(replay(source,DEST))
    (DEST/'example_expected.json').write_text(json.dumps(expected,ensure_ascii=False,indent=2),encoding='utf-8'); copied.add(DEST/'example_expected.json')
    runtime=dict(python=platform.python_version(),platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,torch=torch.__version__,sklearn=sklearn.__version__,joblib=joblib.__version__)
    (DEST/'runtime.json').write_text(json.dumps(runtime,indent=2),encoding='utf-8'); copied.add(DEST/'runtime.json')
    text='''# 主蒸汽流量30秒预测：冻结研究回放包

本包用于新数据的只读对照研究，不替换v1.1，不连接DCS、不控制设备。包含现有TCN参照与第十七轮冻结组合；不是后来等权混合的试验方案。

在本包目录运行 `python verify_research_package.py` 检查100条示例，再运行 `python research_replay.py --input example.jsonl` 查看两套独立流状态的输出。实际数据采用同样JSONL格式，输入路径可替换。默认输出到标准输出，需要保存时由调用方重定向。

每行提供 timestamp、received_at、values、quality；values/quality使用示例的12个中文测点名，缺失用null/BAD，保留真实观测与接收时间，不伪造时间戳。5秒整点发行预测，目标为原始t+30秒流量，单位t/h；1秒输入不平均、不插值，非整点不发行预测。先覆盖340秒历史。目标历史不完整或低于既有60 t/h范围门槛时拒绝预测，输入过期2秒也拒绝。当前接口由输入驱动，现场仍需断流心跳和逐测点时钟对齐。

reference和candidate各自返回forecast、matured_feedback、monitoring。真实标签到达才评分，检查issued=scored+unscored+pending_labels，同时保留未预测/无法评分记录。不能仅计算模型愿意预测的片段后宣称全面改善。

同月已见最后五天的实际接口MAE为0.19626/0.18895 t/h，候选平稳MSE改善约23%；五天逐日MAE均改善，仍有局部短片段退化。跨月和真实现场未验证，不能把这些数字当作新月份承诺。企业业务容忍误差尚未明确。

文件完整性会在加载权重前核对manifest.json；只运行可信来源的Python/权重文件。runtime.json记录已验证依赖版本。示例检查通过仅说明本环境能够重现这些样本，不表示其他版本、全部工况或现场效果通过。

新月份作为冻结评估集，先评估再汇报，不根据其结果回头挑checkpoint。若据此修改模型，该月份必须改标为开发数据，另外保留独立窗口。evidence中的原冻结清单用于来源追溯，不要求包内包含原项目全部训练输出；包内实际完整性以根目录manifest.json为准。
'''
    (DEST/'README.md').write_text(text,encoding='utf-8'); copied.add(DEST/'README.md')
    (DEST/'requirements.txt').write_text('\n'.join(f'{name}=={version}' for name,version in [('numpy',np.__version__),('pandas',pd.__version__),('torch',torch.__version__.split('+')[0]),('scikit-learn',sklearn.__version__),('joblib',joblib.__version__)])+'\n',encoding='utf-8'); copied.add(DEST/'requirements.txt')
    manifest={p.relative_to(DEST).as_posix():dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(copied)}
    (DEST/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    archive=DEST.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(copied|{DEST/'manifest.json'}): z.write(p,(Path(DEST.name)/p.relative_to(DEST)).as_posix())
    print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,python_modules=sorted(seen)),ensure_ascii=False))
if __name__=='__main__': main()
