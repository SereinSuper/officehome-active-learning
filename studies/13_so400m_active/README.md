# So400m 近邻传播和自主选样

沿用第十二阶段的 Office-Home 两套划分、Product 源域、Real、Clipart、Art 三个目标域和三个种子（41、52、63），共 18 个配对条件。每轮查询 65 张目标域图，重点报告 130 和 260 张，另报 520 张的结果。所有方案使用相同冻结 So400m 视觉特征和上一阶段的渐进源域权重。基线复用第十一阶段 Base＋可靠性选样生成的标注顺序，并用 So400m 重新拟合分类头。

## 固定标注的传播对照

在同一批目标域标注上比较常规分类头和加入近邻传播伪标签的分类头。仅在目标训练池的 So400m 特征上建 15 近邻图。沿用第十二阶段的传播规则、冻结 Base 文本教师概率、置信度阈值及伪标签权重。测试图像和测试标签均不会参与图构建、选样、训练或校准。预算是 130、260、390、520 张。

## So400m 自主选样

组合选样与可靠性选样复用同样的随机首批 65 张，再由 So400m 特征及逐轮重拟合的分类头选择各自的后续批次。可靠性选样继续用 Base 文本教师概率作语义参考。单独增加聚类首批＋可靠性选样，使用 65 簇 K-means 的中心最近图作为代表，后续规则与随机首批的可靠性方案一致。三条自主轨迹各自与固定标注基线配对，另直接对照可靠性与组合选样，以及聚类与随机初始化，区分选样策略和首批组成的影响。传播与自主选样分别测量。

三域平均为 18 个配对条件等权平均，单域为 6 个条件等权平均。每项对照输出准确率、宏平均召回率、胜/平/负和分划分的差值。将观察到的提升称为稳定，需两套划分的平均差值都为正，且至少三分之二的配对条件获胜。两套划分共享原图，这个标准用于描述预设条件内的一致性。

## 复现

先按[第十一阶段](../11_siglip_active_learning/README.md)准备 Base 图像和文本特征，再按[第十二阶段](../12_siglip_followups/README.md)生成同标签 So400m 特征。使用相同模型配置和官方预训练权重补齐目标训练池的缺失特征，已提取的向量逐行校验并保留。`--use-local` 使用本机的 `local_paths.json`，标准目录可省去该参数。阶段输出在 `artifacts/study13`。

```powershell
python studies/13_so400m_active/run.py encode --use-local --model-dir D:\weights\siglip2-so400m
python studies/13_so400m_active/run.py propagation --use-local
python studies/13_so400m_active/run.py acquisition --use-local
python studies/13_so400m_active/run.py audit --use-local
python studies/13_so400m_active/report.py artifacts/study13
```

使用 Google Big Vision 原始归档时，在 `encode` 命令末尾加 `--vision-archive D:\weights\siglip2_so400m16_256.npz`。阶段内按条件保存查询与预测，命令中断后可以续跑。审计重新计算全部预算点，并对每个方法的两套划分、三个目标域各复跑一个种子。
