"""Portable selected four-horizon research runtime, without server settings."""
import ast,hashlib,json,platform,shutil,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from multihorizon_common import B,load_data
from multihorizon_predictor import MultiHorizonPredictor
from multihorizon_stream import MultiHorizonStream

def main():
    dest=B/'delivery/steam_multihorizon_r23'
    if dest.exists(): raise FileExistsError('Refusing to overwrite existing package')
    dest.mkdir(parents=True); files=set()
    def copy(source,relative):
        target=dest/relative; target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(source,target); files.add(target)
    pending=['multihorizon_stream','verify_multihorizon_bundle']; modules=set()
    while pending:
        name=pending.pop()
        if name in modules: continue
        modules.add(name); path=B/(name+'.py'); copy(path,name+'.py')
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            imports=[a.name.split('.')[0] for a in node.names] if isinstance(node,ast.Import) else [node.module.split('.')[0]] if isinstance(node,ast.ImportFrom) and node.module else []
            pending.extend(n for n in imports if (B/(n+'.py')).is_file() and n not in modules)
    selection=json.loads((B/'round23/release_selection.json').read_text()); stem=selection['selected']['config']+'_release_42'
    for suffix in ['.pt','_scaler.npz','_guard.npz']:
        copy(B/'round23'/(stem+suffix),Path('round23')/(stem+suffix))
    copy(B/'round23/release_selection.json','round23/release_selection.json')
    copy(B/'round23/protected_summary.json','evidence/protected_summary.json')
    copy(B/'round23/continuous_fault_verification.json','evidence/continuous_fault_verification.json')
    copy(B.parent/'docs/多预测期模型与完整回放.md','evidence/report.md')
    copy(B.parent/'requirements.txt','requirements.txt')
    z=load_data(); start=int(np.datetime64('2026-08-26T09:00:00','s').astype('int64')); ids=np.flatnonzero((z['time']>=start)&(z['time']<start+1800))
    model=MultiHorizonPredictor(B/'round23',stem); stream=MultiHorizonStream(model); torch.set_num_threads(2)
    records=[]; expected=[]
    for i in ids:
        timestamp=pd.Timestamp(int(z['time'][i]),unit='s')
        record=dict(timestamp=str(timestamp),received_at=str(timestamp+pd.Timedelta(milliseconds=100)),
            values={n:float(v) if np.isfinite(v) else None for n,v in zip(model.names,z['values'][i])},
            quality={n:'BAD' if bad else 'GOOD' for n,bad in zip(model.names,z['missing'][i])})
        records.append(record); expected.append(stream.push(record))
    def write(name,text):
        path=dest/name; path.write_text(text,encoding='utf-8'); files.add(path)
    write('example.jsonl','\n'.join(json.dumps(r,ensure_ascii=False,allow_nan=False) for r in records)+'\n')
    write('example_expected.json',json.dumps(expected,ensure_ascii=False,allow_nan=False,indent=2))
    write('runtime.json',json.dumps(dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__),indent=2))
    write('README.md','''# 每5秒预测未来1、2、3、5分钟：研究运行包

12测点、330秒历史、共享TCN直接输出四个未来时刻值，单位t/h。不是递归外推30秒模型。模型依验证方向指标选择，不能保证趋势每次都对。

安装requirements.txt后，在本目录运行 `python verify_multihorizon_bundle.py` 验证文件完整性与360条实际历史示例；再运行 `python multihorizon_stream.py --input example.jsonl`。自有输入可按示例格式替换。示例received_at=timestamp+100ms是回放假设，不是真实现场到达时间。

输入字段为timestamp、received_at、values、quality；质量值GOOD/BAD，数值缺失用null。时间戳严格递增且时区一致，接收时间不得倒退。每5秒整点发行一次四个时刻预测；先积累340秒输入。缺失或延迟必须保留真实状态，不要伪造新鲜时间戳。

predictions包含horizon_seconds、target_time、prediction、delta、direction。涨跌相对该次预测的当前流量，不是相邻预测值之差。status区分ok、degraded、fallback、unavailable、out_of_scope；fallback为保持当前值，不代表模型判断平稳有把握。目标历史不完整或不在当前正常范围、输入过期超过2秒时不发行预测。

每个预测期分别统计issued、scored、unscored、pending；真实对应时刻到达后才评分。结束输入时尚未到期的标签保留pending，不能算正确或错误。接口由输入事件驱动，仍未连接DCS，也没有独立断流心跳。

完整五天开发回放与合成故障证据在evidence中。同一月份已反复用于开发，不能当作跨月独立验收。1/2分钟略优于线性基线，5分钟没有稳定优势，所有局限均保留。企业尚未给出方向率验收门槛。
''')
    manifest={p.relative_to(dest).as_posix():dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(files)}
    (dest/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    with zipfile.ZipFile(dest.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(files|{dest/'manifest.json'}): archive.write(p,(Path(dest.name)/p.relative_to(dest)).as_posix())
    print(json.dumps(dict(path=str(dest.with_suffix('.zip')),bytes=dest.with_suffix('.zip').stat().st_size,modules=len(modules),records=len(records)),ensure_ascii=False))

if __name__=='__main__': main()
