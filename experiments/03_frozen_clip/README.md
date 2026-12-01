# 03 冻结CLIP与匹配ResNet对照

## 为什么做
更强预训练表示带来的收益是否大于选样策略变化？

## 本轮改动
冻结CLIP ViT-B/32，重跑匹配ResNet完整批次分类器，增加固定提示词零样本评估。

## 结果与结论
CLIP相对匹配冻结ResNet随机提高11.51/18.84/12.48个百分点。原覆盖探索终点均值在三个域均低于组合。

## 下一步依据
利用CLIP教师与监督分类器的预测分歧，重新设计探索候选及约束。

## 原始证据
- [统计汇总](clip_results/summary.json)
- [预算指标CSV](clip_results/budget_metrics.csv)
- [逐轮记录](clip_results/runs)
- [计算代码](src)
- [文件来源与哈希](provenance.json)
- [原阶段说明](archive_notes/original_README.md)
- [原阶段报告文字](archive_notes/report.md)

归档时保留所有方法和种子，包括负结果。本阶段有54条九预算轨迹；额外最终预算对照和诊断不混算为完整轨迹。

`archive_notes`是当时文档的原样快照，其中目录路径、材料页数和“尚未完成”等描述反映当时状态，不是当前仓库的操作说明。运行方式以仓库根目录的复现文档为准。

逐图预测NPZ、模型PT及大缓存仍在本地完整实验档案，不纳入Git；结果JSON足以查看指标和选样过程，但不能单独重新计算逐图预测。
