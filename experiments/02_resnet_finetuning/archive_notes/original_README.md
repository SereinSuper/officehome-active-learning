# Office-Home 模型微调与主动学习增强实验

本项目在固定特征的基础实验上加入真实卷积参数微调，分别检验模型更新与主动选样的收益。完整结果以实验报告、results/summary.json及逐预算原始预测为准。

## 本次已完成的结果

正式训练实测8,152.82秒（2小时15分53秒），额外逐epoch诊断359.88秒，首次独立汇总23.45秒。完成84组主动学习运行、756个预算点、15个全网络同样本对照及18组固定样本诊断。CUDA张量峰值1,047.93 MiB；显卡总占用还包含驱动和其他程序。

520张新增目标标签时的准确率均值如下，单位为%。标准差、每种子结果、宏平均召回和完整预算曲线见报告。

| 目标域 | 匹配分类头随机 | 最后模块微调随机 | 微调组合 | 微调20%探索 |
|---|---:|---:|---:|---:|
| 实拍图 | 70.96 | 73.49 | 76.29 | 76.41 |
| 剪贴画 | 41.32 | 56.05 | 58.40 | 57.62 |
| 艺术图 | 57.07 | 62.84 | 63.28 | 63.64 |

微调对匹配分类头随机的提升为2.53、14.73、5.77个百分点。探索对微调随机的终点提升为2.92、1.57、0.79个百分点，但未稳定胜过组合方法；在剪贴画和艺术图上，探索AUC反而低于随机。第一阶段实拍域40%探索曾为77.48%，本阶段主策略最佳终点为76.68%，增强版没有全面刷新历史性能。第一阶段更充分优化的固定特征分类器也应保留为历史对照，不能只用新的短训练分类头代表全部固定特征方法。

18组诊断的第3个epoch预测与主模型完全一致；65张和520张的轨迹显示后期准确率回落、训练损失继续下降。报告保留这些过拟合迹象，主结果始终采用提前固定的3个epoch。

报告14页，汇报13页（前10页主讲、后3页备份），逐页讲稿随包提供。组号与成员姓名需要按实际信息填写；建议分工也应按实际参与修改。

## 实验结构

| 部分 | 执行范围 |
|---|---|
| 匹配分类头对照 | 与微调采用同样的增广、优化器、源域检查点规则及3个适应epoch |
| 主要微调 | 更新ResNet-18最后残差模块及分类器，共8,427,073个参数 |
| 主动选样 | 实拍与剪贴画各五种方法，艺术图三种方法，三个种子、八轮查询 |
| 探索消融 | 微调实拍域比较0%、20%、40%外观探索与20%随机探索 |
| 全参数微调 | 15个同样本对照模型，共11,209,857个可训练参数 |
| epoch诊断 | 18组固定已选样本，重放0～3个epoch并核对主模型 |

分类头对照39组、主要微调及消融45组，合计84组主动学习运行、756个预算点。全参数对照与epoch诊断分别记录。

## 公平比较与验证范围

每轮获得65张新目标图的标签，最大520张。源域训练、验证标签成本单列。所有训练方案共享商品图数据，目标图被选中后才进入有标签训练集。

训练和查询使用独立随机数流。随机选样在分类头与微调模型之间逐批使用相同图片，全参数对照再读取相同的随机标注集合。每个预算点从同一个方案对应的源域检查点重新训练。

微调学习率为0.0001，分类头为0.001，AdamW权重衰减0.0001。源域最多5个epoch，按商品图验证准确率选择源域检查点。目标适应固定3个epoch，源域与目标域平均损失各占一半。

实拍与剪贴画的测试结果已在第一阶段查看，增强阶段作为扩展研究解释。艺术图采用新划分，本阶段开始前尚未计算其识别性能。协议与诊断规则均在分析增强结果前固定。

分类头方案缓存原图和翻转图的BF16冻结特征。补充源域核对中，41、64、128张批次的特征及概率差为0；32张批次的最大特征差0.000643、最大类别概率差0.007688。不同批大小的BF16卷积内核存在小数值差异，缓存因此作为训练设置匹配的数值近似对照；完整记录见results/cache_equivalence_audit.json。微调方案每轮重新编码目标图像。卷积参数更新与检查点加载经过实际验证。

## 环境与本机路径

本机环境位于../../work/officehome_env。完整版本信息见environment.txt。主要训练需要CUDA GPU，本次为RTX3060 Laptop 6 GB。

原图在../../work/officehome_data，基础特征与预训练权重在../../work/officehome_cache，增强图像缓存与完整检查点在../../work/officehome_enhanced。完整模型轨迹保留在工作目录，提交包记录其路径与校验信息。

独立环境安装方式如下。

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## 从数据到结果

初始分类头来自第一阶段只用商品图训练得到的权重，三份权重随baseline_results目录提供。baseline_code保存第一阶段的核心训练源代码，可单独复现这些初始化权重。

```powershell
python download_data.py --data-dir ../../work/officehome_data
python prepare.py --data-root ../../work/officehome_data/images --cache ../../work/officehome_cache
python finetune.py --images ../../work/officehome_data/images --base-cache ../../work/officehome_cache --base-results baseline_results --cache ../../work/officehome_enhanced
python epoch_diagnostics.py --results results --base-cache ../../work/officehome_cache --base-results baseline_results --cache ../../work/officehome_enhanced --checkpoints ../../work/officehome_enhanced/checkpoints --declare-only
python train_enhanced.py --images ../../work/officehome_data/images --base-cache ../../work/officehome_cache --base-results baseline_results --cache ../../work/officehome_enhanced --checkpoints ../../work/officehome_enhanced/checkpoints --output results
python audit_cache.py --base-cache ../../work/officehome_cache --base-results baseline_results --cache ../../work/officehome_enhanced --results results
python epoch_diagnostics.py --results results --base-cache ../../work/officehome_cache --base-results baseline_results --cache ../../work/officehome_enhanced --checkpoints ../../work/officehome_enhanced/checkpoints
python analyze_enhanced.py --results results --base-cache ../../work/officehome_cache --cache ../../work/officehome_enhanced --images ../../work/officehome_data/images
python make_report.py --results results --output .
```

也可以激活环境后运行run_all.ps1。独立复跑应指定新的结果目录与检查点目录，避免覆盖已完成的记录。中断后使用同一命令继续，完整预算点会复用。

解压到新目录后，可将数据和缓存放在项目内部，并保留提交包中的原始results：

```powershell
./run_all.ps1 -DataDir ./data -BaseCache ./cache/base -Cache ./cache/enhanced -Results ./results_fresh -Checkpoints ./checkpoints_fresh
```

该命令需要下载原图和ImageNet预训练权重；随包提供的三份初始分类头会直接使用。不同硬件与软件版本下BF16数值和耗时可能变化，应以新目录的运行记录为准。

图片缓存使用磁盘映射uint8数据，约2.3 GB。完整训练轨迹还会产生十余GB检查点，请按实际工作目录保留。已完成入口保留原执行时间，固定协议的代码或参数变化需要新的结果目录。

## 文件作用

| 文件 | 作用 |
|---|---|
| finetune.py | 图像缓存、真实迁移模型、混合精度训练与硬件微基准 |
| train_enhanced.py | 冻结协议、源域检查点、动态表示主动学习、全参数对照与恢复 |
| strategies.py | 无真实标签输入的选样规则 |
| audit_cache.py | 仅用源域图片复核不同批大小下的BF16缓存误差 |
| epoch_diagnostics.py | 预声明固定样本诊断，记录训练轨迹并复核主模型 |
| analyze_enhanced.py | 独立指标复算、配对样本检查、统计、曲线与机制分析 |
| make_report.py | 根据实际结果生成PDF和Markdown报告 |
| make_presentation.mjs | 使用Codex附带的Artifact Tool生成可编辑图表与PPTX |
| render_slides.py | 使用本机PowerPoint导出PDF及逐页图片 |
| results/protocol.json | 数据划分、参数、实验矩阵和训练代码SHA256 |
| results/runs | 每轮预算、样本ID、训练损失、参数变化与测试概率 |
| results/full_anchors | 同样本全参数训练的预测与指标 |
| results/epoch_diagnostics | 固定样本的逐epoch轨迹和精确重放检查 |

PPT生成使用Codex附带的Node.js与Artifact Tool，PDF报告及模型实验使用Python依赖。最终PPTX可在PowerPoint中编辑。render_slides.py需要本机安装PowerPoint及pywin32。

修改组号、姓名或职责时无需重新训练。可以直接编辑PPT；也可以新建team.json，内容为`{"group":"第X组","members":["姓名1","姓名2","姓名3","姓名4"]}`，为make_report.py传入`--team team.json`。PPT生成器也接受`--team`，使用`--final-name 新的文件名.pptx`保留原文件。基础版样式参考随baseline_results/reference_deck.pptx提供。

## 数据与参考

- [Office-Home数据集与原论文](https://www.hemanthdv.org/officeHomeDataset.html)。
- [PyTorch迁移学习官方教程](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)。
- [Core-Set主动学习](https://arxiv.org/abs/1708.00489)。
- [Diverse mini-batch Active Learning](https://arxiv.org/abs/1901.05954)。

具体实现、改进假设、结果范围及失败分析见报告。代码、实验和材料初稿由AI代理协助完成，成员姓名和分工应按真实参与情况填写。
