# 第九轮Transformer对照结果

相同12测点、相同因果历史和压力约束、相同时间划分，比较21473参数的小型Transformer与29153参数的时间片段Transformer。结构固定，不进行宽度/深度搜索；仍为开发月份实验，最后5天未用于选择。负结果只适用于这些固定训练配方，不能证明所有Transformer都不适合该任务。

|模型|区间|参数量|平稳MSE下降|总体MSE变化|总体MAE变化|大变化MAE变化|联合门槛|
|---|---|---:|---:|---:|---:|---:|---|
|small_transformer|early|21473|-5.88%|-1.29%|-0.15%|-3.40%|False|
|small_transformer|pre_shutdown|21473|-4.77%|-5.49%|-1.78%|-6.35%|False|
|small_transformer|post_shutdown|21473|0.44%|-9.48%|-3.93%|-8.76%|False|
|patch_transformer|early|29153|-10.84%|+2.05%|+1.14%|-2.73%|False|
|patch_transformer|pre_shutdown|29153|-7.88%|-0.43%|-0.13%|-3.45%|False|
|patch_transformer|post_shutdown|29153|2.80%|-3.03%|-1.50%|-2.23%|False|

平稳组为实际变化绝对值<0.2，大变化组为>0.5 t/h；只用于事后诊断，不能用于线上选择预测分支。变化为正表示总体/大变化误差增加。联合门槛仍为平稳MSE降低20%、总体MSE/MAE不增加、大变化MAE增加不超过2%。

进入第二种子确认资格：{"small_transformer": false, "patch_transformer": false}。没有资格的候选不替换v1.1。此处没有把GRU较少的参数等同于必然泛化更好，也没有因结构新颖而认定有效。
