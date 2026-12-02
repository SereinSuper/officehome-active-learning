# 冻结 CLIP 骨干与主动学习

第八阶段的固定随机标注筛选达到扩展门槛。本阶段在两套历史目标域划分上比较冻结 ViT-B/32 和 ViT-B/16。目标域为 Real、Clipart、Art，源域为 Product。两套划分来自同一批图像。

每个骨干比较组合选样、BADGE 和可靠性选样。种子为 41、52、63。预算从 0 到 520，每轮加 65 张。对相同划分、目标域、种子，首批 65 张由同一个随机排列决定，后续七批由各自策略决定。组合是预测熵筛选加最远点覆盖。BADGE 使用包含偏置的分类梯度和 k-means++。可靠性选样调用第六阶段的原始规则，使用各自骨干的 CLIP 文本教师，教师和学生的温度均由源域验证集估计。

全组使用第八阶段的冻结图像编码设置、L2 归一化特征、C=10 的多类逻辑回归。零预算只训练源域，有目标标注后，源域与已查询目标样本各占一半总权重。三个策略均使用监督分类头。测试指标统一在选样轨迹全部完成后计算。

主结果是跨预算归一化准确率曲线面积（nAUC）和 520 张预算的准确率，辅以宏平均召回率。先按相同划分、目标域、种子和策略配对比较骨干，再在 B/16 内配对比较三种策略。还在 260、520 两档复用 B/32 组合选样的精确标注 ID，评估 B/16 在不改变样本时的收益。没有基于测试指标调整策略。历史测试划分在先前工作使用过，两个划分共享数据。配对数量用于描述结果。

总计 108 条轨迹、972 个预算点和 36 个固定标签对照。核验包括全部预测重算、查询 ID 的池边界和预算检查，以及代表性轨迹的完整重跑。绘图用域和预算曲线展示结果。

在仓库根目录按项目环境说明准备原图、第四阶段协议和官方 CLIP 两个权重。默认使用 `artifacts` 下的缓存和输出。本机可用 `--use-local` 从 `local_paths.json` 读资源路径。脚本支持独立执行 `prepare`、`run`、`audit`、`report`，完成的轨迹可以续用。

```powershell
python studies/09_backbone_active_learning/run.py prepare --use-local
python studies/09_backbone_active_learning/run.py run --use-local
python studies/09_backbone_active_learning/run.py audit --use-local
python studies/09_backbone_active_learning/report.py artifacts/study09
```

第八阶段缓存只覆盖部分图像。本阶段对两个骨干重新提取整个数据集的特征，包括每个骨干自己的文本特征。缓存、权重和逐图预测存于本地 artifacts。报告和紧凑数值在结果归档中提供。
