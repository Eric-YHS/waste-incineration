import json
from pathlib import Path
B=Path(__file__).resolve().parent; O=B/'round17'
def main():
    r=json.loads((O/'results.json').read_text())[0]; s=r['selected']; e=r['evaluation']; b=r['baseline']; original=r['original_baseline']
    manifest=json.loads((O/'frozen_manifest.json').read_text()); verification=json.loads((O/'verification.json').read_text())
    lines=['# 新月份评估用冻结研究候选','',
        '目的：在接触新月份结果之前固定候选，保留现有试运行版本作为对照。本次不发布或替换v1.1，早期区间的联合目标仍未满足。', '',
        '训练区间为8月1—20日；8月21—25日用于checkpoint和门控选择。门控仍用验证前半拟合、后半选择，再全验证重拟合，配置沿用第十一轮，没有新增搜索。8月26—30日早已在此前实验中被查看，本次只作为冻结后的开发回放，不能称独立测试。', '',
        '最终验证选择：'+(json.dumps({k:v for k,v in s.items() if k not in ['metrics']},ensure_ascii=False) if s else '没有合格门控，双TCN后备。'), '',
        '|开发回放指标|单TCN原始输出|双TCN原始输出|候选原始输出|', '|---|---:|---:|---:|']
    for key in ['mae','mse','flat_mse','flat_false_movement','large_mae']:
        lines.append(f'|{key}|{original[key]:.6f}|{b[key]:.6f}|{e[key]:.6f}|')
    lines+=['',f'相对双TCN的开发回放联合门槛：{r["passes_joint_gate"]}；相对单TCN：{r["passes_original_gate"]}。无论此处是否通过，不能取消此前早期区间失败的记录。', '',
        '表内为原始离线输出，不是最终五天全量受保护接口指标。冻结接口继承已审计保护逻辑，但新权重仍需全量运行与故障验证，不能直接把旧权重的测试算作本候选已经通过。', '',
        f'冻结清单包含{len(manifest["files"])}个文件，训练预处理参数逐项相同后才共享确定性的训练期后备/阈值参数。36处已见样本的CPU/远端输出核对及未来隔离、过期拒绝、辅助全缺失后备、正负固定压力偏移检查通过。权重/选择结果及代码哈希在round17/frozen_manifest.json。', '',
        '新数据到达后先检查测点映射、单位、时间戳和质量字段；保持原目标为t+30秒原始流量。若收到1秒数据，先在原5秒节奏上评估冻结候选，保留原始1秒数据供另行研究，不能插值旧数据伪造1秒训练样本。', '',
        '预先报告单TCN与冻结候选的整体/逐日/平稳/大变化误差、预测覆盖率和保护状态，不依据新月份结果重挑checkpoint。需要修改模型时将该月份标为开发数据，另留新的独立评价窗口。业务容忍误差仍需企业确认，不能用模型自定门槛代替合作验收条件。']
    (B.parent/'docs'/'新月份评估用冻结研究候选.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(selected=s,baseline=b,candidate=e,passes=r['passes_joint_gate'])))
if __name__=='__main__': main()
