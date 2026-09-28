import round8_report as report
report.O=report.B/'round9'
report.CONFIGS=['small_transformer','patch_transformer']
report.TITLE='第九轮Transformer对照结果'
report.DESCRIPTION='相同12测点、相同因果历史和压力约束、相同时间划分，比较21473参数的小型Transformer与29153参数的时间片段Transformer。结构固定，不进行宽度/深度搜索；仍为开发月份实验，最后5天未用于选择。负结果只适用于这些固定训练配方，不能证明所有Transformer都不适合该任务。'
if __name__=='__main__': report.main()
