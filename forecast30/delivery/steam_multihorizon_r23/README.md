# 每5秒预测未来1、2、3、5分钟：研究运行包

12测点、330秒历史、共享TCN直接输出四个未来时刻值，单位t/h。不是递归外推30秒模型。模型依验证方向指标选择，不能保证趋势每次都对。

安装requirements.txt后，在本目录运行 `python verify_multihorizon_bundle.py` 验证文件完整性与360条实际历史示例；再运行 `python multihorizon_stream.py --input example.jsonl`。自有输入可按示例格式替换。示例received_at=timestamp+100ms是回放假设，不是真实现场到达时间。

输入字段为timestamp、received_at、values、quality；质量值GOOD/BAD，数值缺失用null。时间戳严格递增且时区一致，接收时间不得倒退。每5秒整点发行一次四个时刻预测；先积累340秒输入。缺失或延迟必须保留真实状态，不要伪造新鲜时间戳。

predictions包含horizon_seconds、target_time、prediction、delta、direction。涨跌相对该次预测的当前流量，不是相邻预测值之差。status区分ok、degraded、fallback、unavailable、out_of_scope；fallback为保持当前值，不代表模型判断平稳有把握。目标历史不完整或不在当前正常范围、输入过期超过2秒时不发行预测。

每个预测期分别统计issued、scored、unscored、pending；真实对应时刻到达后才评分。结束输入时尚未到期的标签保留pending，不能算正确或错误。接口由输入事件驱动，仍未连接DCS，也没有独立断流心跳。

完整五天开发回放与合成故障证据在evidence中。同一月份已反复用于开发，不能当作跨月独立验收。1/2分钟略优于线性基线，5分钟没有稳定优势，所有局限均保留。企业尚未给出方向率验收门槛。
