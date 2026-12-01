# 06：可靠伪标签与主动选样（预注册试验）

研究问题：有限目标域人工标签应该用在哪些图像上，哪些图像可以可靠地自动学习？

固定Office-Home、CLIP ViT-B/32、最后一个视觉模块Q/V LoRA（rank 4）、每预算3个epoch、每轮65个人工标签。保留历史训练规则及强冻结CLIP参考，不更换模型、不扩大微调范围、不做目标测试集调参。

## 唯一新增机制

教师为冻结CLIP文本分类器，学生为当前LoRA分类器。用Product验证标签建立教师按预测类别的可靠性先验，再以已查询的目标标签更新。主动查询产生的样本有选择偏差，因此这个值只是保守的排序启发式，不宣称是校准后的目标域正确率。

教师和学生预测一致、双方置信度均不低于0.8、对应教师类别可靠性不低于0.7时，样本可进入伪标签训练。软标签取两者概率均值，权重为较小置信度乘类别可靠性。每类最多保留64个，训练时按现有伪标签类别均匀抽样。伪标签损失系数固定0.25，每步32个伪标签样本，独立随机流不改变监督样本抽样。

查询得分为 `(1-quality) * (normalized_entropy + class_reliability * normalized_JS)`，其中预测不一致时quality为0。候选取前325个，再使用与组合基线相同的最远点覆盖选择65个。查询与伪标签共享可靠性信息，只有已查询真标签能进入训练或可靠性更新。

这是基于已有自训练、语义分歧和多样性思想的组合假设，不声称原创这些算法。本轮使用固定图像缓存，无图像增强一致性损失，不称为FixMatch。

## 对照和停止规则（在读取本轮目标结果前锁定）

| 组别 | 训练 | 查询 |
|---|---|---|
| A | 监督LoRA | 组合 |
| B | 监督LoRA | 可靠性查询 |
| C | 监督＋伪标签 | 组合 |
| D | 监督＋伪标签 | 可靠性查询 |

先运行原划分、三个域、种子11、预算0/65/130/195/260，共12条小试轨迹。只有同时满足以下条件才扩展：

- 独立预测复算、模型重载、标签隔离和历史A组复现检查通过；D组各域至少有一轮使用65个伪标签。
- D相对A的三域平均归一化预算曲线面积严格提高，且至少两个域提高。
- D相对C的三域平均曲线面积至少提高0.1个百分点，且D相对A的任何域终点准确率下降不超过2个百分点。

不满足则保留负结果并停止该配方，不在同一测试结果上反复修改阈值或添加模块。通过才执行完整方案：原划分与固定重划分20261217、三个域、三个种子11/22/33、预算0至520，加入半监督随机和BADGE参考，共108条轨迹。小试使用已观察的历史测试划分筛选是否继续；完整原划分不属于独立确认，重划分也只是已见数据的敏感性检查，不宣称外部泛化。

主要报告AUC、520标签准确率、宏平均召回率、配对差值、伪标签覆盖和事后正确率、运行时间。B-A与D-C检验查询机制，C-A检验伪标签，D-A是总效果；不能只用D-A宣称选样有效。伪标签事后正确率仅在分析时计算，不反馈到训练。

## 执行

沿用根README的锁定环境与前五阶段资源。所有运行输出写入被忽略的artifacts，历史五阶段不修改。

```powershell
conda run --prefix .\.conda-env --no-capture-output python scripts/run_reliable_study.py --benchmark
conda run --prefix .\.conda-env --no-capture-output python scripts/run_reliable_study.py --pilot
conda run --prefix .\.conda-env --no-capture-output python scripts/run_reliable_study.py --analyze pilot
# 仅当pilot/summary.json的expand为true：
conda run --prefix .\.conda-env --no-capture-output python scripts/run_reliable_study.py --full
conda run --prefix .\.conda-env --no-capture-output python scripts/run_reliable_study.py --analyze full
```

本机现有资源可加`--use-local`；新机器默认读取`artifacts/cache`和前阶段`artifacts/replays`。用`--artifact-root`自定义输出与默认输入根目录。测速和协议记录真实时间、依赖/代码/缓存哈希，阶段完成后才生成结论。
