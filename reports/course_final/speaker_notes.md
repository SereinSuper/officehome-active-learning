# 第五组答辩讲稿

14 页主讲用时 9 分 30 秒，预留 30 秒机动，另有 3 页备查与参考文献。提问时段为 2 分钟。

前 7 页用时 3 分 30 秒。两项方法、对照和结果安排在第 8–14 页，共 6 分钟。

## 有限标注下的跨域图像识别

15 秒。用杯子引入问题。商品库已经有标签，到了实拍图和剪贴画，视觉线索变了。我们想知道少量标注该选给哪些图，以及训练怎么充分利用它们。封面为概念示意。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/reports/course_final/course_research_report.md)、[2](https://www.hemanthdv.org/officeHomeDataset.html)

## 同样是杯子，换一种风格还能认出来吗

20 秒。请观众看杯把和杯口的线索。商品图背景相对干净，实拍图受光照与背景影响，剪贴画弱化纹理，艺术图可能改变轮廓。四图来自 Product/Mug/00001.jpg、Real_World/Mug/00004.jpg、Clipart/Mug/00001.jpg、Art/Mug/00002.jpg。

资料来源 [1](https://www.hemanthdv.org/officeHomeDataset.html)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/reports/course_final/course_research_report.md)

## 从哪里选图，又用哪些图评分

25 秒。只讲剪贴画一行。程序从 3,401 张候选图中选样，每次只揭示选中的 65 张标签。851 张测试图始终独立，只用于评分。实拍图和艺术图照此分别开展实验。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/reports/course_final/course_research_report.md)、[2](https://www.hemanthdv.org/officeHomeDataset.html)

## 模型如何决定下一批标注哪些图

45 秒。冻结表示是先缓存图像向量，每轮只拟合分类头。组合选样先找预测概率最分散的 325 个候选，再用特征距离挑出覆盖更广的 65 张。随机、仅熵和仅覆盖为基础对照。首批共享随机标签，后来各组按各自规则查询。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/experiments/01_baseline/archive_notes/report.md)、[2](https://arxiv.org/abs/1512.03385)、[3](https://arxiv.org/abs/1708.00489)

## 选样与微调结果怎样改变研究方向

30 秒。起初希望补充覆盖就能找到盲区，实际只改变了样本分布，准确率的收益依域而变。部分微调和冻结 CLIP 提供了更清楚的表示证据。再试图用文本教师补选样，并测试 LoRA。更深 LoRA 在新种子的确认提升只有 0.85 点，未达到预设 1 点门槛，后续改用强冻结表示，再考察低预算训练。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/experiments/01_baseline/archive_notes/report.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/experiments/04_semantic_exploration/archive_notes/report.md)、[3](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/07_training_capacity/results/report/report.md)、[4](https://github.com/SereinSuper/officehome-active-learning/blob/main/reports/course_final/course_research_report.md)

## 文本教师能帮我们发现哪些图值得问

35 秒。以杯子和碗解释为什么两套判断相差大时值得核实。自适应配额按符合条件的候选所占比例计算。加上置信度和邻域支持要求之后，合格候选很少。艺术图 120 个查询轮次中有 61 轮没有探索，这支持筛选过严的解释。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/experiments/04_semantic_exploration/archive_notes/report.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/experiments/06_reliable_active_learning/RESULTS.md)、[3](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/REPORT.md)、[4](https://arxiv.org/abs/1906.03671)

## 固定标签以后，表示升级仍然有效

40 秒。同一个选样方法换了编码器也可能选到不同样本。这里先锁定查询 ID，两组分别对同一组图像提取向量，再训练相同设置的逻辑回归。两划分和三域三种子中，520 张预算下三域平均从 83.95% 到 93.41%，差值由未舍入值计算。它支持完整表示配置的收益。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/10_siglip_domain_weights/results/REPORT.md)、[2](https://arxiv.org/abs/2103.00020)、[3](https://arxiv.org/abs/2502.14786)

## 渐进权重让少量目标标签逐步发挥作用

60 秒。损失衡量模型的预测错误。两域各算平均损失，再按图中的比例相加。若各给一半，平均每张目标图在损失中的权重约是每张源图的 59 倍，首批标签偶然集中在少数类别时影响可能过大。目标权重从 12.5% 起步，随标注预算逐步增大，到 260 张达到 50%。固定骨干和 65 张标签，只改权重再训练，三域平均上升 4.18 个百分点。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/10_siglip_domain_weights/results/REPORT.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/11_siglip_active_learning/results/REPORT.md)

## 近邻传播怎样把未标注图用起来

70 秒。每个节点是一张训练池图像，连接 15 个特征近邻。用文本教师初始化类别概率。每轮结合相邻图的预测和教师的原始判断更新概率，再把已标图恢复为真标签。以左图为例，两张图都被传播判成杯子，但只有教师也判成杯子的甲符合筛选条件，乙被舍弃。入选的伪标签占目标域训练权重的 20%。图中概率用于说明筛选规则，测试图片从建图开始就隔离。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/12_siglip_followups/results/REPORT.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/REPORT.md)、[3](https://proceedings.neurips.cc/paper_files/paper/2003/hash/87682805257e619d49b8e0dfdc14affa-Abstract.html)、[4](https://arxiv.org/abs/2502.14786)

## 同标签对照与自主选样回答不同问题

35 秒。固定标签路线复用历史查询 ID，只改变训练是否加入传播。自主路线共享随机首批后各自逐轮选择，比较组合和可靠性，聚类方案另外替换首批。每臂两划分、三个目标域、三种子，形成 18 个条件。传播和自主选样没有组成一个联动系统。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/REPORT.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/README.md)

## 近邻传播在预算较低时收益更大

60 秒。先看左端的曲线间距。130 张从 92.09% 到 93.18%，增加 1.09 个百分点，260 张增加 0.46，520 张只相差 0.06。可能的解释是，标签少时，相似但未标注的图片能补上一部分训练监督。已标注图片数量保持一致，因此这里验证的是传播如何帮助训练。下一页查看哪些域和条件出现了变化。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/REPORT.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/metrics.json)

## 三个目标域里，剪贴画从传播中获益最多

45 秒。十八组是两套划分乘三个域再乘三个种子。130 张时三个域各自六组全部提高。260 张时有两组退步，均在实拍域。实拍图原本更接近商品图，已有较高基线，可能限制了进一步改善空间。这里报告所测条件的一致性。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/REPORT.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/reports/course_final/course_research_report.md)

## 可靠性选样没有稳定超过组合基线

40 秒。组合和可靠性共享随机首批，再各自逐轮选择。130 张时聚类首批加可靠性最高，260 张时组合最高。逐项比较可靠性和组合，两个低预算的差分别为负 0.07、负 0.37 点。聚类首批把三个域的平均覆盖类别数从 37.9 扩大到 51.3，但单独的覆盖指标不能说明新标签训练价值。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/REPORT.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/metrics.json)

## 两种训练改进都在低预算下带来收益

50 秒。我们固定每组真标签，单独检验两种训练规则。65 张时渐进权重减少首批目标图对训练的过度影响，130 张时传播通过受筛选的伪标签补充监督。加到 1,560 张后，传播的平均差值接近零。把 1,040 张真标签加到全量候选图，三域平均只再提高 0.24 个百分点。历史 31.42 个百分点是原始两域各 520 张的跨版本系统提升。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/docs/cumulative_accuracy_summary.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/11_siglip_active_learning/results/REPORT.md)、[3](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/REPORT.md)、[4](https://github.com/SereinSuper/officehome-active-learning/blob/main/reports/course_final/source/high_budget_evidence.json)、[5](https://github.com/SereinSuper/officehome-active-learning/blob/main/reports/course_final/course_research_report.md)

## 传播参数与配对口径

备查。目标池 15 余弦近邻，边权 exp(−d/0.07) 后行归一。二十步迭代中图邻居权重 0.85，教师锚定 0.15，真标签每步锁定。过滤条件为置信度至少 0.8 并与教师同类。两划分差值均为正，且至少三分之二配对获胜，是描述性的稳定标准。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/README.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/REPORT.md)

## 自主选样的八轮学习曲线

备查。组合与可靠性共享随机首批。聚类方案在第一轮也改了选择方式。需要说明 BADGE 时，SigLIP 2 Base 在 520 张的对应数据为组合 93.48%、BADGE 93.54%、可靠性 93.55%。该阶段结果与当前 So400m 曲线使用不同骨干。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/REPORT.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/11_siglip_active_learning/results/REPORT.md)

## 用到全量候选图后，准确率只小幅上升

备查。新增标签沿用原标注顺序，每轮 65 张。共同预算按 18 个条件平均，全量模型按两套划分的六个域条件平均。全量目标域各用实拍 3,472、剪贴画 3,401、艺术图 1,844 张，测试集沿用原划分。1,560 张时近邻传播额外纳入约 632 张伪标签图，5 胜、7 平、6 负。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/reports/course_final/source/high_budget_evidence.json)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/REPORT.md)、[3](https://github.com/SereinSuper/officehome-active-learning/blob/main/reports/course_final/course_research_report.md)

## 参考文献

参考。论文用于追溯数据集、模型与基础方法。第十三阶段的配对结果、代码和完整报告由本组仓库归档。

资料来源 [1](https://www.hemanthdv.org/officeHomeDataset.html)、[2](https://arxiv.org/abs/1512.03385)、[3](https://arxiv.org/abs/2103.00020)、[4](https://arxiv.org/abs/2502.14786)、[5](https://arxiv.org/abs/2106.09685)、[6](https://arxiv.org/abs/1906.03671)、[7](https://arxiv.org/abs/1708.00489)、[8](https://proceedings.neurips.cc/paper_files/paper/2003/hash/87682805257e619d49b8e0dfdc14affa-Abstract.html)、[9](https://github.com/SereinSuper/officehome-active-learning/blob/main/reports/course_final/course_research_report.md)
