# 第五组答辩讲稿

14 页主讲用时 9 分 30 秒，留 30 秒给换人和停顿，另有 2 页备查与参考文献。提问时段为 2 分钟。

A 讲第 1–3 页，B 讲第 4–7 页，C 讲第 8–10 页，D 讲第 11–14 页。

## 有限标注下的跨域图像识别

15 秒。用杯子引入问题。商品库已经有标签，到了实拍图和剪贴画，视觉线索变了。我们想知道少量标注该选给哪些图，以及训练怎么充分利用它们。封面为概念示意。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/reports/course_final/course_research_report.md)、[2](https://www.hemanthdv.org/officeHomeDataset.html)

## 同样是杯子，换一种风格还能认出来吗

30 秒。请观众看杯把和杯口的线索。商品图背景相对干净，实拍图受光照与背景影响，剪贴画弱化纹理，艺术图可能改变轮廓。四图来自 Product/Mug/00001.jpg、Real_World/Mug/00004.jpg、Clipart/Mug/00001.jpg、Art/Mug/00002.jpg。

资料来源 [1](https://www.hemanthdv.org/officeHomeDataset.html)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/reports/course_final/course_research_report.md)

## 从哪里选图，又用哪些图评分

40 秒。商品域保留 428 张作验证或校准。三个目标域分别训练和评分。以剪贴画为例，程序能在 3,401 张候选图里挑图，851 张测试图片从选样、训练和近邻图中隔离。65 个标签并不保证每类一个。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/reports/course_final/course_research_report.md)、[2](https://www.hemanthdv.org/officeHomeDataset.html)

## 模型如何决定下一批标注哪些图

45 秒。冻结表示是先缓存图像向量，每轮只拟合分类头。组合选样先找预测概率最分散的 325 个候选，再用特征距离挑出覆盖更广的 65 张。随机、仅熵和仅覆盖为基础对照。首批共享随机标签，后来各组按各自规则查询。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/experiments/01_baseline/archive_notes/report.md)、[2](https://arxiv.org/abs/1512.03385)、[3](https://arxiv.org/abs/1708.00489)

## 选样与微调结果怎样改变研究方向

35 秒。起初希望补充覆盖就能找到盲区，实际只改变了样本分布，准确率的收益依域而变。部分微调和冻结 CLIP 提供了更清楚的表示证据。再试图用文本教师补选样，并测试 LoRA。更深 LoRA 在新种子的确认提升只有 0.85 点，未达到预设 1 点门槛，后续改用强冻结表示，再考察低预算训练。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/experiments/01_baseline/archive_notes/report.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/experiments/04_semantic_exploration/archive_notes/report.md)、[3](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/07_training_capacity/results/report/report.md)、[4](https://github.com/SereinSuper/officehome-active-learning/blob/main/reports/course_final/course_research_report.md)

## 文本教师能帮我们发现哪些图值得问

40 秒。用假想的杯子和碗举例。分类器与教师的概率分布差别大时，我们把一部分查询名额给这些样本，再筛掉重复样本。早期固定配额对部分域有收益。门控同时要求可信和邻域支持，平均每批只用约 1 个探索名额。后续按类更新教师可靠性，并用 BADGE 作强参照。强表示下继续对照时，可靠性在 130 和 260 张均未稳定胜过组合。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/experiments/04_semantic_exploration/archive_notes/report.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/experiments/06_reliable_active_learning/RESULTS.md)、[3](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/REPORT.md)、[4](https://arxiv.org/abs/1906.03671)

## 固定标签以后，表示升级仍然有效

40 秒。同一个选样方法换了编码器也可能选到不同样本。这里先锁定查询 ID，两组分别对同一组图像提取向量，再训练相同设置的逻辑回归。两划分和三域三种子中，520 张预算下三域平均从 83.95% 到 93.41%，差值由未舍入值计算。它支持完整表示配置的收益。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/10_siglip_domain_weights/results/REPORT.md)、[2](https://arxiv.org/abs/2103.00020)、[3](https://arxiv.org/abs/2502.14786)

## 目标标签很少时，先降低它的总权重

50 秒。初期把标注的 65 张目标图和 3,849 张源图各给一半总权重，则一张目标图平均权重约为一张源图的 59 倍。渐进规则用 min(0.5, b/520) 分配目标总权重，降低小样本被过度放大的风险。实际固定同一批 65 张标签重训，三域平均提高 4.18 点。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/10_siglip_domain_weights/results/REPORT.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/11_siglip_active_learning/results/REPORT.md)

## 近邻传播怎样把未标注图用起来

50 秒。候选池中的每个点是一张图，边连接 15 个余弦近邻。先用 SigLIP 2 Base 文本教师初始化类别概率，已查询的真实标签每轮锁定。高置信度、与教师同类的未查样本才进入训练，每类最多 16 张，伪标签合计占目标域权重的 20%。图是机制示意，测试集不进图。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/12_siglip_followups/results/REPORT.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/REPORT.md)、[3](https://proceedings.neurips.cc/paper_files/paper/2003/hash/87682805257e619d49b8e0dfdc14affa-Abstract.html)、[4](https://arxiv.org/abs/2502.14786)

## 同标签对照与自主选样回答不同问题

35 秒。固定标签路线复用历史查询 ID，只改变训练是否加入传播。自主路线共享随机首批后各自逐轮选择，比较组合和可靠性，聚类方案另外替换首批。每臂两划分、三个目标域、三种子，形成 18 个条件。传播和自主选样没有组成一个联动系统。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/REPORT.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/README.md)

## 近邻传播在预算较低时收益更大

55 秒。看曲线间距而不是只看终点。130 张从 92.09% 提到 93.18%，18 组均提高，其中剪贴画加 1.94 点。260 张加 0.46 点，15 胜 1 平 2 负。标签更多后，伪标签的边际收益变小，这与真实监督已覆盖更多区域的解释一致，仍需要专门消融确认。图只表示同标签训练的收益。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/REPORT.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/metrics.json)

## 三个目标域里，剪贴画从传播中获益最多

40 秒。十八组是两套划分乘三个域再乘三个种子。130 张时三个域各自六组全部提高。260 张时有两组退步，均在实拍域。实拍图原本更接近商品图，已有较高基线，可能限制了进一步改善空间。这里报告所测条件的一致性。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/REPORT.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/reports/course_final/course_research_report.md)

## 可靠性选样没有稳定超过组合基线

45 秒。组合和可靠性共享随机首批，再各自逐轮选择。130 张时聚类首批加可靠性最高，260 张时组合最高。逐项比较可靠性和组合，两个低预算的差分别为负 0.07、负 0.37 点。聚类首批把三个域的平均覆盖类别数从 37.9 扩大到 51.3，但单独的覆盖指标不能说明新标签训练价值。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/REPORT.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/metrics.json)

## 低标注预算下，先优化表示与标签利用

50 秒。历史系统口径是原划分的实拍图和剪贴画，各 520 张。63.43 到 94.85，跨版本同时涉及骨干、训练配置和种子。方法层面更直接的依据是固定标签：65 张渐进权重和 130 张传播分别改善早期表现。当前证据支持所测域和预算，后续可检查传播参与回选的完整闭环。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/docs/cumulative_accuracy_summary.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/11_siglip_active_learning/results/REPORT.md)、[3](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/REPORT.md)、[4](https://github.com/SereinSuper/officehome-active-learning/blob/main/reports/course_final/course_research_report.md)

## 传播参数与配对口径

备查。目标池 15 余弦近邻，边权 exp(−d/0.07) 后行归一。二十步迭代中图邻居权重 0.85，教师锚定 0.15，真标签每步锁定。过滤条件为置信度至少 0.8 并与教师同类。两划分差值均为正，且至少三分之二配对获胜，是描述性的稳定标准。建议 A 复核数据，B 复核模型，C 复核查询与传播，D 复核评估及报告。实际贡献由成员确认。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/README.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/REPORT.md)、[3](https://github.com/SereinSuper/officehome-active-learning/blob/main/docs/contributions.md)

## 自主选样的八轮学习曲线

备查。组合与可靠性共享随机首批。聚类方案在第一轮也改了选择方式。需要说明 BADGE 时，SigLIP 2 Base 在 520 张的对应数据为组合 93.48%、BADGE 93.54%、可靠性 93.55%。该阶段结果与当前 So400m 曲线使用不同骨干。

资料来源 [1](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/13_so400m_active/results/REPORT.md)、[2](https://github.com/SereinSuper/officehome-active-learning/blob/main/studies/11_siglip_active_learning/results/REPORT.md)

## 参考文献

参考。论文用于追溯数据集、模型与基础方法。第十三阶段的配对结果、代码和完整报告由本组仓库归档。

资料来源 [1](https://www.hemanthdv.org/officeHomeDataset.html)、[2](https://arxiv.org/abs/1512.03385)、[3](https://arxiv.org/abs/2103.00020)、[4](https://arxiv.org/abs/2502.14786)、[5](https://arxiv.org/abs/2106.09685)、[6](https://arxiv.org/abs/1906.03671)、[7](https://arxiv.org/abs/1708.00489)、[8](https://proceedings.neurips.cc/paper_files/paper/2003/hash/87682805257e619d49b8e0dfdc14affa-Abstract.html)、[9](https://github.com/SereinSuper/officehome-active-learning/blob/main/reports/course_final/course_research_report.md)
