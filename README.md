# 垃圾焚烧主蒸汽流量预测

## 2026-09-29：按专家要求扩展至1、2、3、5分钟

当前新增原型每5秒输出未来60、120、180、300秒的原始时刻值，优先按验证段涨跌方向指标选择模型。使用12测点、330秒历史的小型多输出TCN，一次前向计算四个结果；保留旧30秒模型作历史对照。

完整五天受保护接口的MAE分别为 **0.346、0.634、0.845、1.157 t/h**，非零变化方向率分别为 **79.4%、76.9%、75.8%、74.5%**；含零变化的全样本方向率为79.0%、76.6%、75.5%、74.3%。1/2分钟略优于多变量线性基线，5分钟没有优势；这些均是同月开发回测，不是跨月验收或100%趋势正确的承诺。

优先阅读[多预测期完整回放](docs/多预测期模型与完整回放.md)、[当前边界与方向校准复核](docs/多预测期方向校准与交付边界.md)和[首轮全部对照](docs/多预测期首轮对照结果.md)。可运行包为 [steam_multihorizon_r23.zip](forecast30/delivery/steam_multihorizon_r23.zip)，下载LFS文件后解压，在包内运行 `python verify_multihorizon_bundle.py` 自检，再运行 `python multihorizon_stream.py --input example.jsonl`。输入仍为timestamp、received_at、12测点values及quality，先积累340秒缓冲。

运行包已经在独立临时目录验证360条实际历史示例及CLI；本机CPU两线程一次输出四个预测期平均约1.72 ms（不含网络/DCS）。研究代码入口为 `forecast30/round23_train.py`，接口入口为 `forecast30/multihorizon_stream.py`；训练后使用 `python forecast30/build_multihorizon_guards.py` 仅从训练区间生成异常保护参数。需求原话见[专家需求更新](docs/专家需求更新与多预测期实验.md)。

下文保留原30秒任务的实验与数据说明，其指标不能外推到新增预测期。

本私有仓库用于代码与实验评审，包含企业数据，请仅向获授权的协作者开放。输入12个测点过去约330秒的历史，预测原始主蒸汽流量在30秒后的值（t/h）。当前为研究原型，尚未完成跨月独立检验或现场DCS接入。

## 从哪里开始

- [当前平稳问题与投入判断](docs/平稳问题复核与继续投入判断.md)：剩余问题、最新诊断，以及为何建议先取得新的连续数据。
- [冻结候选完整运行与故障验证](docs/冻结候选完整运行与故障验证.md)：实际接口五天回放、合成故障及限制。
- [局部退化诊断](docs/完整五天局部退化诊断.md)：整体改善之外的短时退化，以及输出收缩的代价。
- [随机种子复核](docs/固定等权混合随机种子复核.md)：未通过全部联合门槛的实验也保留。
- [实验历史](forecast30/README.md)：按轮次积累的记录；开头介绍的是早期15测点方案，当前方案以本页及后续轮次报告为准。

## 数据与评价口径

企业提供183个有数据的测点。现有一个月导出数据每5秒一条，共518401个时间点；历史库实际为1秒采样，本项目没有把5秒记录插值后当成真实1秒数据。当前12个输入覆盖蒸汽与汽包、给水、燃烧与供风、给料与炉排。

release训练/验证/回放按时间约20/5/5天划分，另有三段时间前推开发评价。checkpoint由验证数据选择，但同月末五天已经在多轮开发中被反复查看，必须视为**已见开发回测，不是独立测试集**。窗口高度重叠，不能将采样条数等同于独立工况数量。

预测目标为原始t+30秒观测，不做标签平滑或未来填补。当前正常运行范围要求此前约5分钟主蒸汽流量有效且不低于60 t/h；这是临时研究范围，并非企业认可的全部运行范围。

## 当前模型与结果

参照为小型因果TCN。压力鲁棒设计去掉汽包、集箱及给水压力的绝对值输入通道，保留压力变化信息。冻结研究候选使用小型Transformer双种子平均和基于历史信息的平稳概率收缩，并保留TCN及异常输入保护路径。代码见 [frozen_research_candidate.py](forecast30/frozen_research_candidate.py)、[research_ensemble_gate.py](forecast30/research_ensemble_gate.py)、[round9_train.py](forecast30/round9_train.py)、[stream_predict.py](forecast30/stream_predict.py)。后来TCN/Transformer等权混合实验未替换冻结候选。

同月末五天受保护接口共同评分86395个时刻，参照/候选MAE分别为0.196260/0.188949 t/h，MSE为0.074209/0.066990 (t/h)²。真实30秒变化小于0.2 t/h的事后平稳组，MSE从0.034097降到0.026260，但仍高于预测不变的约0.0129。大变化组（绝对变化大于0.5 t/h）MAE从0.315809降至0.305100。

这些结果不能证明平稳误报已经解决。部分短窗口退化，合成压力故障改善也不等于所有故障均改善。20%平稳改善及大变化误差恶化不超过2%是研究阶段自定筛选门槛，不是企业验收标准。具体证据见 [round18/summary.json](forecast30/round18/summary.json) 和 [round22/flat_identifiability.json](forecast30/round22/flat_identifiability.json)。

变化量误差与绝对流量误差在同一起点数值相等：`(预测流量-Q(t))-(真实流量-Q(t)) = 预测流量-真实流量`。因此两者MSE相同；应结合不变预测基线、不同变化幅度和运行覆盖率解释效果，不能只用平均流量约78 t/h归一化来说明预测能力。

## 仓库包含什么

包含研究代码、实验配置、汇总指标、完整原始数据压缩包、处理后的时序数组、逐点预测、模型权重/缩放参数、企业反馈、训练日志及冻结研究运行包。较大的二进制文件通过 Git LFS 存储。原始ZIP包含184个CSV（183个有数据的测点），压缩后285013120字节，解压后约3.08 GB。为避免重复存储，解压目录不纳入Git；[数据清单](data_inventory.json)记录原压缩包及每个CSV的SHA256，已逐文件核对本地原始数据一致。

不包含密码、密钥、服务器连接/传输脚本、进程缓存、重复的传输压缩包和旧版含机器环境信息的试运行包。当前 [冻结研究运行包](forecast30/delivery/steam30_research_frozen_r17/README.md)及其ZIP完整保留。部分旧报告引用的服务器环境文件不随仓库发布。

## 下载与复现

先安装 Git LFS，并使用具有本私有仓库访问权限的GitHub账号。不要仅下载GitHub网页的源码ZIP，以免拿到LFS指针而没有实际数据。首次下载可执行：

```powershell
git lfs install
git clone https://github.com/Eric-YHS/waste-incineration.git
cd waste-incineration
git lfs pull
python -m pip install -r requirements.txt
python restore_raw_data.py
python forecast30/delivery/steam30_research_frozen_r17/verify_research_package.py
```

`restore_raw_data.py`校验原ZIP后恢复为 `14#炉8月历史数据/14#炉8月历史数据/*.csv`；已有文件只校验，遇到内容不一致会停止而不覆盖。包内自检比较100条示例的两套模型输出与评分计数，不等同于现场或跨月验收。

已包含 `forecast30/data.npz`，可以直接运行 `python forecast30/flat_identifiability_audit.py` 复核最新平稳问题诊断。需重新生成输入时运行 `python forecast30/prepare.py`，训练入口与划分见各轮protocol和脚本。旧实验脚本可能重写同名产物，重新训练前请另建实验输出目录，保留冻结候选及其哈希清单。

无需企业数据的结构检查可在安装依赖后运行：

```powershell
python -m pip install -r requirements.txt
python forecast30/verify_tcn.py
python forecast30/verify_attention_causality.py
```

依赖版本取自本地已验证环境（Python 3.13）；不保证所有Python或CPU/GPU版本数值完全一致。GPU注意力快速路径差异及复核结果见随机种子复核报告。

## 希望评审的方向

最需要讨论的是：怎样只用历史信息减少趋势结束后的误报，同时保留对新变化的响应；现有平稳分组与评价目标是否合理；在只有一个月且多轮开发已见的条件下，怎样设计更可信的评价。

已尝试温度与供风分布扩展、阶段/减速/反转特征、直接残差回归、平稳加权损失、GRU、Transformer及输出收缩。请结合失败实验提出具体可验证的假设，而不是只比较模型复杂程度。目前没有跨月泛化、不可约误差下限或数据规模scaling law的证据。
