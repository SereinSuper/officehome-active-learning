# Office-Home 跨域主动学习与冻结CLIP对照

本版保留原ResNet固定特征和微调研究，新增官方CLIP ViT-B/32冻结表示、匹配的冻结ResNet参考，以及固定提示词零样本评估。原增强版报告、PPT和说明保存在previous_materials，原始运行记录保留在results。

## 实测与新增结果

硬件为i7-12700H、24 GB内存、RTX3060 Laptop 6 GB。CLIP全量15,176张图片特征提取用时86.08秒，批量64，CUDA张量峰值506.06 MiB。54组冻结表示对照运行171.48秒，包含27组CLIP、27组匹配ResNet、486个预算点；另有三个域的零样本评估。小分类器实验阶段峰值CUDA张量106.55 MiB。显卡总占用还包含驱动及其他程序。

| 目标域 | 冻结ResNet随机520 | CLIP随机520 | CLIP组合520 | CLIP探索520 | CLIP零样本 |
|---|---:|---:|---:|---:|---:|
| 实拍图 | 75.30 | 86.80 | 88.65 | 87.92 | 87.57 |
| 剪贴画 | 51.78 | 70.62 | 71.21 | 70.74 | 65.80 |
| 艺术图 | 62.12 | 74.60 | 76.62 | 76.48 | 78.57 |

表中为百分数，监督方案对应520张新增目标标签和三个种子均值。CLIP相对匹配冻结ResNet随机的提升为11.51、18.84、12.48个百分点。CLIP探索终点均值在三个域均低于组合；但剪贴画与艺术图的探索AUC分别高0.38和0.64个百分点。艺术图零样本优于当前训练的新分类头，体现两种决策方式不同的跨风格泛化。

报告19页，PPT17页，前10页主讲、后7页备份。讲稿随包提供。组号、姓名和分工需要按真实参与填写。自适应探索优化方案尚未实施，本版沿用原20%探索。

## 比较规则

- 数据去重、类别映射、待标注池和测试集沿用原协议。所有三个测试域此前已在ResNet研究中评估，本版属于已知基准上的扩展。
- 两种冻结表示都为512维L2归一化特征，分类器均为FP32 Linear(512,65)，参数33,345。源域与目标域平均交叉熵各占0.5。
- 两种表示都只用商品图验证集搜索学习率0.01/0.03和100/200次完整批次Adam更新，权重衰减0.0001。两者均选择0.03和200次更新。每个预算从配对种子初始化分类器训练，不使用训练增广。
- 训练规则与第一阶段的完整批次分类器一致；与第二阶段的小批次AdamW、3个epoch微调协议分开解释。
- 每轮65个新标签、八轮至520张。随机选样在两种表示间的81个对应预算点使用同一批图片。
- CLIP图像编码使用官方FP16权重和配套预处理，输出特征转FP32归一化；ResNet参考沿用原FP32特征。预训练数据、目标、架构与预处理也不同，性能差值反映整套表示流程。
- 零样本仅使用固定模板`a photo of a {class_name}.`和已有类别名称，不使用Office-Home源域或目标域训练标签；其余方案使用3849张源域训练图、428张源域验证图，以及对应预算的目标标签。

## 已完成的复核

486个预算点与三个零样本域均从保存的预测独立复算。检查了预算、图片ID、不重复选样、池与测试隔离、概率有效性及标签映射。两种表示各三个最终随机分类器重新训练和检查点重载后，预测差值均为0。原特征文件与CLIP官方权重SHA256保持不变。

原微调阶段的84组运行、756个预算点、15个全网络对照、18组epoch重放也全部保留。它们的详细结果和边界在合并报告前半部分。

## 环境安装

本机实验环境为`../../work/officehome_env`，完整依赖见environment_clip_freeze.txt。训练与精确复核使用CUDA PyTorch 2.10.0+cu128。

```powershell
python -m venv .venv
./.venv/Scripts/Activate.ps1
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements_clip.txt
```

官方CLIP代码固定到提交`d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`。requirements_clip.txt使用官方仓库地址，不能用PyPI上名称相似的其他包替代。

## 用随包特征重跑冻结实验

feature_cache提供两套冻结特征和数据索引，约60 MB。激活环境后，在项目目录执行：

```powershell
./run_frozen_from_features.ps1
```

它把新结果写到clip_results_replay、分类器写到checkpoints_replay，保留原结果。该入口重跑选样、训练和评估，不重新提取图像特征；完整图像编码复现使用下一节入口。不同设备和软件版本可能产生数值差异。

## 从原图和官方权重复现

```powershell
./run_clip.ps1
```

默认复用本机work目录中的原图和缓存。独立解压目录可使用：

```powershell
./run_clip.ps1 -DataDir ./data -BaseCache ./cache/base -ClipCache ./cache/clip -ClipResults ./clip_results_fresh -Checkpoints ./checkpoints_fresh
```

下载和编码需要网络。CLIP预训练权重约数百MB，原图约1 GB，按download_provenance记录校验。原微调阶段重跑入口仍在run_all.ps1；完整模型轨迹保留于本机work/officehome_enhanced/checkpoints，包内results/checkpoint_index.json列出索引。

## 文件与材料

| 文件或目录 | 内容 |
|---|---|
| download_clip.py | 固定官方代码、下载并校验CLIP权重 |
| prepare_clip.py | 来源于源域图片的微基准、冻结特征提取和固定文本向量 |
| run_clip_comparison.py | 冻结协议、源域调参和54组配对选样实验 |
| analyze_clip.py | 独立复算、81个随机集合配对检查、六个精确重放和图表 |
| clip_results | 本轮全部预测、每轮选中ID、训练时间、统计与曲线 |
| feature_cache | 可携带的冻结特征与来源元数据 |
| final_heads | 本轮六个源域分类器及54个最终分类器 |
| make_report.py / report_clip_sections.py | 原微调章节与新增CLIP章节的合并报告生成 |
| make_clip_presentation.mjs | 使用本机Artifact Tool生成可编辑PPT，依赖Codex附带运行时 |
| previous_materials | 原增强版报告、PPT、讲稿和README |

PPT生成命令：在工作区根目录，用Codex附带Node执行`outputs/OfficeHome_CLIP/make_clip_presentation.mjs`。现有PPT文件保留时，传入`--final-name 新文件名.pptx --build 新的私有构建目录`。PDF导出可使用render_slides.py，需要本机PowerPoint和pywin32。

## 来源与说明

- Office-Home：https://www.hemanthdv.org/officeHomeDataset.html
- PyTorch迁移学习：https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html
- Core-Set：https://arxiv.org/abs/1708.00489
- Diverse mini-batch Active Learning：https://arxiv.org/abs/1901.05954
- CLIP论文：https://arxiv.org/abs/2103.00020
- CLIP官方实现：https://github.com/openai/CLIP

代码、实验执行与材料初稿由AI代理协助完成。成员需理解所负责的方法和结果。所有结论限定于本次数据划分、预算、预处理和分类器训练规则。
