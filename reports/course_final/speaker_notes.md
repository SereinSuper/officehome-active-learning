# 第五组答辩讲稿

12 页主讲合计 600 秒，另有 4 页备份及 2 分钟提问。分数差值均为百分点，必须连同域、划分和预算解释。

## 1. 开场

15 秒。介绍研究问题与第五组。汇报围绕做了什么、提升来自哪里、完成了哪些验证。

依据：[README.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/README.md)

## 2. 1 工作全景：从基线搭建到改进验证

40 秒。先让听众看到完整工作。第一，建立冻结ResNet和组合选样基线。第二，实施微调与LoRA，并比较CLIP和SigLIP表示。第三，针对少标签训练加入渐进权重和教师约束传播。第四，做逐轮主动选样、匹配对照、消融及审计。累计性能变化主要来自表示升级，当前最稳定的方法增量来自低预算传播。下面用各自匹配的证据说明，不能把不同范围的分数直接相减。

依据：[README.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/README.md)、[docs/cumulative_accuracy_summary.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/docs/cumulative_accuracy_summary.md)、[studies/13_so400m_active/results/REPORT.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/13_so400m_active/results/REPORT.md)

## 3. 2 任务与起点：少量标签识别不同风格图像

45 秒。Product商品图是源域，使用3849张有标签训练图。目标域是实拍图、剪贴画和艺术图。难点不是只有65个标签，而是同类物体在不同风格中外观不同且目标人工标签有限。初始方法使用冻结ResNet18特征、分类头，以及不确定性加覆盖的组合查询。每轮从目标训练池选65张并揭示标签，最多520张。原始累计比较只含实拍和剪贴画，后续评估扩展到三域和两套划分。

依据：[experiments/01_baseline/README.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/experiments/01_baseline/README.md)、[studies/13_so400m_active/README.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/13_so400m_active/README.md)、[studies/13_so400m_active/results/protocol.json](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/13_so400m_active/results/protocol.json)

## 4. 3 迭代过程：每轮针对上一轮的问题修改

45 秒。这不是一次更换骨干的实验。第一阶段先确认基线，随后试过ResNet微调与冻结CLIP。第四到六阶段实现语义探索、LoRA、可靠性与伪标签消融，发现策略不是在每个域都优于强基线。容量小试还出现验证收益不能延续到确认种子的情况。此后转向同标签骨干对照与低预算权重，再用更强So400m检验传播和自主选样。每一步都对应一个具体问题，失败分支也保留。

依据：[README.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/README.md)、[studies/07_training_capacity/results/report/report.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/07_training_capacity/results/report/report.md)、[studies/12_siglip_followups/README.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/12_siglip_followups/README.md)、[studies/13_so400m_active/README.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/13_so400m_active/README.md)

## 5. 4 系统累计提升：两域平均提高 31.42 个百分点

50 秒。先看完整系统从起点到SigLIP2 Base的变化。实拍图从76.33到96.36，剪贴画从50.53到93.34，两域等权平均从63.43到94.85，按未四舍五入值计算累计提升31.42个百分点。两版数据划分和标注预算一致，但训练设置和随机种子变化，所以这是跨版本的系统改进，不能全算成主动选样的创新贡献。这张图也不包含艺术图或最新So400m，不能与后面的三域数字直接相减。

依据：[docs/cumulative_accuracy_summary.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/docs/cumulative_accuracy_summary.md)

## 6. 5 提升来自哪里：用匹配对照拆分贡献

50 秒。为了避免把换模型收益当算法创新，我们单独比较固定标签条件。CLIP B16到SigLIP2在520张时三域提高9.47；Base到So400m在260张时提高2.44，这两项属于表示升级。方法改进方面，SigLIP2的65张同标签权重对照三域提高4.18，剪贴画提高6.29；So400m的130张同标签传播三域提高1.09。这些是不同预算下的独立证据，不是一条可以相加的瀑布图。

依据：[studies/10_siglip_domain_weights/results/REPORT.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/10_siglip_domain_weights/results/REPORT.md)、[studies/11_siglip_active_learning/results/REPORT.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/11_siglip_active_learning/results/REPORT.md)、[studies/12_siglip_followups/results/REPORT.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/12_siglip_followups/results/REPORT.md)、[studies/13_so400m_active/results/REPORT.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/13_so400m_active/results/REPORT.md)

## 7. 6 我们具体改了什么：训练与选样两条路线

60 秒。三项实现对应不同瓶颈。常规50比50权重在目标标签极少时放大单样本影响，因此把目标权重设为min(0.5,b/520)。人工目标标签有限时，在目标训练池建15近邻图，以文本教师为先验传播概率，锁定人工标签，筛选教师一致的高置信度伪标签，并限制每类数量和权重。查询路线则把组合规则替换为可靠性或聚类初始化，再完整运行后续轮次。传播实验使用固定查询ID，因此证明的是标签利用改进，不能冒充新选样的收益。

依据：[studies/11_siglip_active_learning/README.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/11_siglip_active_learning/README.md)、[studies/12_siglip_followups/README.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/12_siglip_followups/README.md)、[studies/13_so400m_active/README.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/13_so400m_active/README.md)

## 8. 7 最稳定的方法增量：低预算近邻传播

60 秒。这页是最直接的方法证据。130张时三域平均从92.09到93.18，18组全部提高，其中剪贴画提高1.94，艺术图提高0.94。260张时三域从94.21到94.67，15组提高、1组持平、2组下降。两个重点预算的剪贴画和艺术图都符合预设稳定标准。这里人工标注数量完全相同，新增的是模型生成并筛选的伪标签。稳定是当前条件的一致性，不是统计显著性或所有数据集上的保证。

依据：[studies/13_so400m_active/results/REPORT.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/13_so400m_active/results/REPORT.md)、[studies/13_so400m_active/results/comparisons.json](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/13_so400m_active/results/comparisons.json)

## 9. 8 消融和负结果：哪些有效，哪些没有稳定奏效

55 秒。早期不是只比较最终组合，而是分别去掉选样改动和伪标签训练，形成四组消融。CLIP LoRA阶段单改选样、单加伪标签、两者结合，对匹配基线的归一化预算曲线面积分别提高0.63、0.64、1.03，但联合方法仍比半监督BADGE低0.29。到So400m阶段，可靠性相对组合的130和260张三域差值为负。聚类提高了首批覆盖，却让130张剪贴画下降。这些证据说明训练改进比查询策略在当前实验中更稳定，不能把探索策略包装成全面最优。

依据：[experiments/06_reliable_active_learning/RESULTS.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/experiments/06_reliable_active_learning/RESULTS.md)、[studies/13_so400m_active/results/REPORT.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/13_so400m_active/results/REPORT.md)

## 10. 9 工作量：已归档 885 条逐轮实验轨迹

55 秒。这里给出可检查的工作量，而不是用运行几分钟代替工作说明。前三阶段174条轨迹，语义探索到可靠性与伪标签阶段477条，CLIP两骨干108条，SigLIP四方案72条，So400m三种自主选样54条，合计885。每条包含多轮预算，跨阶段设置不同，不能当885次独立重复。除此之外还有容量筛选训练和固定标签对照，未混入轨迹总数。当前阶段复算648个预算点并独立重跑30个条件。AI辅助和缓存让运行更快，数量也不能换算成四人的人工工时。

依据：[README.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/README.md)、[studies/09_backbone_active_learning/README.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/09_backbone_active_learning/README.md)、[studies/11_siglip_active_learning/results/REPORT.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/11_siglip_active_learning/results/REPORT.md)、[studies/13_so400m_active/results/REPORT.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/13_so400m_active/results/REPORT.md)

## 11. 10 创新体现：面向低预算的训练方案改进

65 秒。本项目不声称发明新的预训练骨干，也不把近邻传播本身说成原创。第一项方案改进是让目标权重随标注预算增长，并用同标签对照验证低预算收益。第二项是把冻结强表示、文本教师、图传播、置信度和每类限额组合为可控伪标签训练，在固定标签下检验收益。第三项是实验贡献：通过固定标签与闭环两类对照分开表示、训练和选样影响，保留消融和负结果。能明确说明什么有效、为什么这样设计、证据支持到哪里，这才是课程报告应体现的创新深度。

依据：[studies/11_siglip_active_learning/README.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/11_siglip_active_learning/README.md)、[studies/12_siglip_followups/README.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/12_siglip_followups/README.md)、[studies/13_so400m_active/README.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/13_so400m_active/README.md)、[experiments/06_reliable_active_learning/RESULTS.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/experiments/06_reliable_active_learning/RESULTS.md)

## 12. 11 总结：明确系统提升与方法贡献

60 秒。最后回到工作成果。我们从ResNet基线出发，完成表示、微调、查询和训练规则的系统比较。历史两域系统累计提升31.42个百分点，当前So400m低预算传播在相同人工标签下提供1.09个百分点稳定增量。885条轨迹及对照和审计说明研究过程充分，但不代表个人工时。建议A负责数据协议复核，B负责基线、骨干与域权重，C负责选样和传播，D负责消融、统计与复现汇报。实际贡献按成员真实参与确认，代码和材料有AI代理协助。

依据：[README.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/README.md)、[docs/contributions.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/docs/contributions.md)、[docs/cumulative_accuracy_summary.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/docs/cumulative_accuracy_summary.md)、[studies/13_so400m_active/results/REPORT.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/13_so400m_active/results/REPORT.md)

## 13. 附录 A 数据划分与稳定性判定

备份，按需讲解。说明Product保留集用于校准。稳定要求两套划分均为正且至少三分之二条件获胜。两套划分共享原图，不是独立数据集。

依据：[studies/13_so400m_active/README.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/13_so400m_active/README.md)、[studies/13_so400m_active/results/protocol.json](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/13_so400m_active/results/protocol.json)

## 14. 附录 B 近邻传播与域权重的实现参数

备份，按需讲解。可解释每个超参数如何抑制伪标签噪声。15近邻、指数边权、20步传播、教师一致性、每类16上限和20%权重都来自已登记方案，不是这次为演示添加的新实验。

依据：[studies/12_siglip_followups/README.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/12_siglip_followups/README.md)、[studies/13_so400m_active/README.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/13_so400m_active/README.md)

## 15. 附录 C 传播收益随预算增加而减小

备份，按需讲解。低预算的差距较明显，520张两条曲线几乎重合。这里只是固定标签的传播比较，不包含So400m自主可靠性选样95.76%的另一条轨迹。

依据：[studies/13_so400m_active/results/metrics.json](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/studies/13_so400m_active/results/metrics.json)

## 16. 附录 D 历史 31.42 个百分点如何拆分

备份，按需讲解。31.18是保持组合选样时跨版本表示和训练变化的效果，不能视作纯骨干贡献。后两项是SigLIP2同轮闭环实验，使用匹配种子和首批标签，但策略改变后续标签序列。低预算权重的4.11来自原始划分两域，而主讲4.18来自两套划分三域汇总，范围不同。

依据：[docs/cumulative_accuracy_summary.md](https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/docs/cumulative_accuracy_summary.md)
