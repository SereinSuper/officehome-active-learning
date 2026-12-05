# Office-Home：有限标注下的可靠性选样与伪标签训练

研究问题：已有商品图标签时，如何在有限的目标域标注预算下提高实拍图、剪贴画和艺术图识别效果？分别检查预训练表示、模型微调和主动选样的贡献。

本仓库按实验阶段整理已有代码与运行证据。**Git提交使用真实归档时间，不代表原实验执行日期。** 原始运行时间、固定协议和结果保持原样，未重写历史，也不把整理提交算作新增实验。

源域为Product；每轮查询65张目标图，8轮至520张。不同阶段的模型、训练规则和划分范围不同，比较时必须使用各自匹配基线。

## 第五组课程汇报材料

当前课程版按“工作全景—基线—迭代—累计提升—贡献拆分—消融—工作量—创新边界”组织。12 页主讲约 10 分钟，另有 4 页参数与曲线备份。

- [34 页研究报告（PDF，当前版）](reports/course_final/course_research_report.pdf) · [可编辑 Word](reports/course_final/course_research_report.docx) · [报告文字](reports/course_final/course_research_report.md)：围绕“表示瓶颈—查询价值—低预算标签利用”展开，解释每项方法的动机、假设、对照、效果与原因；包括 6 幅图、核心公式、负结果与贡献边界。13 阶段映射和参数集中在附录，主要论证可直接在报告内读懂。
- [旧 29 页阶段记录 PDF](reports/course_final/course_report_full.pdf) · [旧版 Word](reports/course_final/course_report_full.docx) · [旧版文字](reports/course_final/course_report_full.md)（保留历史版本；建议优先阅读上方研究报告）
- [原 8 页精简报告](reports/course_final/course_report.pdf) · [原报告文字](reports/course_final/course_report.md)（保留历史版本）
- [贡献主线版 PPT：12 页主讲＋4 页备份](reports/course_final/course_presentation_contributions.pptx) · [逐页提示与用时](reports/course_final/speaker_notes.md)
- [工作、提升与贡献总结](reports/course_final/work_summary.md)（含 885 条轨迹的统计口径）
- [上一版 11 页 PPT](reports/course_final/course_presentation.pptx)
- [答辩问题与回答边界](reports/course_final/defense_questions.md)
- [实验复现入口、材料生成与环境说明](reports/course_final/reproduction.md) · [材料生成器](reports/course_final/source)

组别为第五组，成员为 A、B、C、D；分工为待成员确认的建议复核范围，AI 协助已注明。本次只整理已有实验，不增加训练或重写历史结果。旧版报告和 PPT 继续保留。

## 相对初版的累计提升

在相同的 Office-Home 原始划分上，实拍图和剪贴画各使用 520 张目标域标注。两域平均测试准确率从冻结 ResNet-18＋组合选样的 **63.43%** 提高到冻结 SigLIP 2＋可靠性选样＋渐进权重的 **94.85%**，累计提升 **31.42 个百分点**。

分步比较中，保持组合选样换成 SigLIP 2 方案带来 **+31.18** 个百分点（跨版本差值，包含训练设置变化），随后改用可靠性选样带来 **+0.08**，加入渐进权重带来 **+0.16**。渐进权重主要改善低预算表现，同一批 65 张标注下的两域平均提升 **4.11 个百分点**。详见[累计提升与分项贡献](docs/cumulative_accuracy_summary.md)。

## 后续实验

**第六阶段已完成：** 固定CLIP与LoRA，研究可靠性选样与伪标签训练的作用。完成12条小试和108条完整对照轨迹；联合方法相对匹配组合基线的平均预算曲线面积提高1.03个百分点（16/18组配对提高），终点准确率提高0.58个百分点，但未超过半监督BADGE参考的总体表现。详见[结果与结论](experiments/06_reliable_active_learning/RESULTS.md)、[六页报告](experiments/06_reliable_active_learning/full_results/report/report.pdf)和[第六阶段复现命令](docs/stage06_reproduction.md)。前五阶段作为选题与方法迭代背景保留。

**后续模型容量筛选已完成：** [训练充分性与微调范围小试](studies/07_training_capacity/results/report/report.md)共进行了63次训练、216个验证配置记录。小试最佳“2层LoRA＋12epoch”提高3.10个百分点，但锁定候选在两个新随机种子上的确认提升仅0.85个百分点，未通过预设1个百分点门槛。因此没有继续测试集筛选或扩展完整主动学习，也没有替换第六阶段结果。该筛选单独存放在`studies/`，可运行`python studies/07_training_capacity/verify_archive.py`核验归档；训练复现见[预注册说明](studies/07_training_capacity/README.md)。

**冻结 CLIP 骨干对照已完成。** [B/32 与 B/16 配对结果](studies/08_clip_backbone/results/REPORT.md)覆盖 27 组相同标注条件。B/16 的平均验证准确率差值为 +3.85 个百分点。达到预设扩展门槛。B/16 值得作为下一轮主动学习的候选骨干。

**冻结骨干主动学习对照已完成。** [组合选样、BADGE 与可靠性选样对照](studies/09_backbone_active_learning/results/REPORT.md)覆盖 108 条轨迹。配对更换 B/16 后，平均归一化预算曲线面积变化 +3.48 个百分点，520 张预算的平均测试准确率变化 +3.46 个百分点。完整对照另有固定标签样本的比较。

**固定标注的 SigLIP 2 和域权重对照已完成。** [第十阶段报告](studies/10_siglip_domain_weights/results/REPORT.md)包含 126 组配对。520 张时，SigLIP 2 对比 CLIP B/16 的三域准确率变化为 +9.47 个百分点，剪贴画为 +14.79。逐步增加目标域权重后，65 张时的三域准确率变化为 +3.33 个百分点，剪贴画为 +4.52。

**SigLIP 2 闭环主动学习已完成。** [第十一阶段对照](studies/11_siglip_active_learning/results/REPORT.md)覆盖 72 条轨迹和 162 个固定样本权重对照点。520 张预算时，三域平均准确率最高 93.55%，剪贴画最高 93.07%。

[第十二阶段对照](studies/12_siglip_followups/results/REPORT.md)中，聚类首批在 65 张时改变剪贴画准确率 +2.72 个百分点，近邻传播在 130 张时改变三域平均准确率 +1.41 个百分点。 冻结 So400m 在同标签 260 张和 520 张对照中的三域平均变化分别为 +2.44 和 +2.12 个百分点。

[第十三阶段实测](studies/13_so400m_active/results/REPORT.md)补齐了 So400m 特征，分别对照固定标注的近邻传播和自主选样。130 张时，传播使三域平均变化 +1.09 个百分点（18/18 组提升），自主选样中 聚类首批＋可靠性 的三域平均为 92.41%（相对固定标注 +0.33 个百分点，10/18 组提升）。260 张时，传播使三域平均变化 +0.46 个百分点（15/18 组提升），自主选样中 组合选样 的三域平均为 94.44%（相对固定标注 +0.23 个百分点，8/18 组提升）。

## 已归档阶段

| 阶段 | 研究内容 | 完整学习轨迹数 |
|---|---|---:|
| 01 | [冻结ResNet基线与主动选样](experiments/01_baseline/README.md) | 36 |
| 02 | [ResNet微调与容量对照](experiments/02_resnet_finetuning/README.md) | 84 |
| 03 | [冻结CLIP与匹配ResNet对照](experiments/03_frozen_clip/README.md) | 54 |
| 04 | [语义分歧、多划分与消融](experiments/04_semantic_exploration/README.md) | 315 |
| 05 | [CLIP LoRA与主动选样结合](experiments/05_lora_active_learning/README.md) | 54 |
| 06 | [可靠性选样与伪标签训练](experiments/06_reliable_active_learning/RESULTS.md) | 108（另有12条小试） |

阶段目录中，`src/`保存当时的计算代码，结果目录保存协议、逐轮选样ID、标签、指标、损失与时间记录，以及汇总CSV/JSON和图表。`provenance.json`记录从原项目复制的文件来源与SHA256。

代码按阶段保留少量重复文件，目的是保持已锁定的代码哈希和历史可审计性。新增运行入口置于`scripts/`，不修改历史算法实现。

## 本地与Git的边界

仓库已发布到[GitHub](https://github.com/SereinSuper/officehome-active-learning)。代码、实验协议、逐轮选样与指标、研究图表、最终报告和PPT均随仓库提供。

原图、预训练权重、激活/特征缓存、逐图预测数组、检查点和Python环境不进入Git。准备与训练脚本会下载或生成这些资源；完整实验档案另行保留。`local_paths.json`是被Git忽略的本机资源配置，新克隆的仓库没有这个文件。

因此，克隆后可以直接阅读结果和报告；运行模型前需要准备依赖和数据。前五阶段报告/PPT成品在`reports/`，其原排版生成器未纳入这个精简仓库，详见[复现说明](docs/reproduction.md)。第六阶段六页报告及生成器随该阶段提供；原PPT保留为历史版本，未包含第六阶段结果。

代码和材料由AI代理协助完成。成员姓名与实际贡献应如实填写。提交记录表示整理动作，不表示四名成员各自完成了这些代码。

## 历史第五阶段结果

520张标签、三个配对种子均值。下表单位为百分点，目标域按实拍图、剪贴画、艺术图排列。

| 比较 | 实拍图 | 剪贴画 | 艺术图 |
|---|---:|---:|---:|
| 同随机标注，LoRA相对本轮匹配冻结训练 | +2.88 | +5.25 | +8.66 |
| LoRA内，分歧相对组合的最终准确率 | +1.00 | −0.16 | −0.22 |
| LoRA内，分歧相对组合的归一化预算曲线面积 | +0.34 | +0.55 | +0.82 |

![编码器适配与选样收益](experiments/05_lora_active_learning/coupled_results/figures/effects.png)

编码器适配有明确的匹配对照收益，探索终点仍未跨域稳定超过组合。九组配对的曲线面积均提高，是同一历史划分上的描述性结果。

历史强基线也必须保留：旧完整批次CLIP组合为88.65/71.21/76.62%，本轮LoRA组合为88.42/72.19/83.33%。两阶段训练规则不同，不能将本轮较弱冻结对照的提升宣传为全面刷新历史表现。

## 阅读与运行

- [五阶段迭代过程](docs/experiment_timeline.md)
- [复现步骤与数据准备](docs/reproduction.md)
- [全新环境实跑验证与耗时](docs/clean_environment_validation.md)
- [结果边界与失败分析](docs/limitations.md)
- [四人建议分工与AI协助说明](docs/contributions.md)
- [答辩概念与复核清单](docs/defense_notes.md)
- [历史五阶段报告（PDF，36页）](reports/final_report.pdf)
- [历史五阶段PPT（12页主讲＋24页备份）](reports/final_presentation.pptx)
- [PPT预览PDF](reports/final_presentation.pdf)
- [逐页讲稿](reports/speaker_notes.md)

## 快速开始：克隆与检查

以下命令在 **Windows PowerShell** 中运行。需要Git和可用的Conda命令；锁定环境会安装Python 3.13.5。后续命令均在仓库根目录执行。

```powershell
git clone https://github.com/SereinSuper/officehome-active-learning.git
cd officehome-active-learning
conda --version
conda run -n base --no-capture-output python scripts/verify_repository.py
```

最后一条只使用Python标准库，检查归档文件哈希、协议中的代码哈希、Python语法及选样记录，不下载数据、不训练模型。输出中`"passed": true`表示这些检查通过；它不等于全流程训练复现成功。

## 安装训练环境：锁定Windows二进制构建

历史环境为Windows、Python 3.13.5、PyTorch 2.10.0+cu128、RTX 3060 Laptop 6GB。完整五阶段训练需要可用的NVIDIA CUDA GPU。

**仅固定Python包的版本号还不够。** 例如Pillow 11.1.0的PyPI安装包使用libjpeg-turbo，而历史Conda构建使用JPEG 9；NumPy的OpenBLAS和MKL构建也不同。已实测这种差异会改变图像特征和主动选样结果。核对历史实验请使用随仓库提供的Windows x86_64构建锁：

```powershell
conda create --prefix .\.conda-env --file environment-win64.explicit.txt --yes --no-default-packages
conda env config vars set --prefix .\.conda-env PYTHONNOUSERSITE=1
conda run --prefix .\.conda-env --no-capture-output python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
conda run --prefix .\.conda-env --no-capture-output python -m pip install -r requirements.txt
conda run --prefix .\.conda-env --no-capture-output python scripts/check_environment.py --require-locked --require-cuda
conda run --prefix .\.conda-env --no-capture-output python -m pip check
```

环境检查应输出`"passed": true`。检查工具核对Conda包构建记录、JPEG解码库、NumPy的BLAS实现和CUDA；它不代替后续训练验证。`conda run`保证子进程使用该环境的DLL和Python，无需激活脚本。不要只替换Python解释器却省略Conda环境配置。

构建锁记录77个包的官方下载地址和校验值，不依赖原电脑的Anaconda安装目录或系统包；requirements固定官方CLIP代码版本。安装需要访问Anaconda软件源、PyTorch软件源、PyPI和GitHub。锁文件仅适用于Windows x86_64，不适用于macOS或Linux。

上述Windows CUDA版PyTorch安装包约2.87 GB，此外还有约294 MB的Conda包和其他依赖。pip默认可以复用软件安装包缓存；这不等于复用旧Python环境或实验结果。创建新环境通常不需要额外加`--no-cache-dir`，否则可能增加大量重复下载时间。

如果已经按旧版README在pip环境中生成过实验缓存，切换环境后请使用新的`--artifact-root`，例如给所有阶段和比较命令都加`--artifact-root artifacts/locked`。更换环境不会自动重建已经存在的特征或训练结果。

## 新电脑：从原始数据开始复现

**第一次克隆时不要加`--use-local`。** 按以下顺序逐条执行，确认前一步成功后再运行下一步：

```powershell
# 01：下载数据、提取ResNet特征、运行冻结基线及分析
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 01_baseline --prepare --execute

# 先核对第一阶段，再继续耗时更长的实验
conda run --prefix .\.conda-env --no-capture-output python scripts/compare_replay.py --stage 01_baseline --require-exact

# 02：准备图像缓存，运行ResNet微调、容量对照和诊断
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 02_resnet_finetuning --prepare --execute

# 03：下载CLIP权重、提取特征、运行匹配冻结对照
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 03_frozen_clip --prepare --execute

# 04：先测速，再运行语义分歧、多划分、BADGE与消融及分析
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 04_semantic_exploration --execute

# 05：生成冻结前缀缓存，运行LoRA与主动选样及同标签对照
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 05_lora_active_learning --prepare --execute
```

后续阶段会读取前阶段的协议、源域配置、选样记录或预测，不能在输入未准备时直接跳到第五阶段。只想查看将执行哪些命令，可以去掉`--execute`；命令预览不会下载或训练，也不会检查所有输入文件是否存在。

五阶段完成后，检查新运行记录并与历史结果比较：

```powershell
conda run --prefix .\.conda-env --no-capture-output python scripts/compare_replay.py --require-exact --output artifacts/replay_comparison.json
```

完整协议包含543条学习轨迹、4,887个预算点。`--require-exact`要求准确率、宏平均召回率、选样顺序和选中标签均与历史记录一致；不同则返回非零退出码。它检查的是本次新生成的结果，`verify_repository.py`检查的是随Git提供的历史档案。时间记录、文件路径和模型文件字节不在这里的精确比较范围内；预测复算和检查点重载由各阶段分析脚本执行。

原图下载约1.13 GB，CLIP权重约354 MB，另需下载ResNet权重。缓存和完整检查点会占用额外磁盘空间，历史ResNet完整轨迹超过10 GB，请预留数十GB空间。本次全新环境的五阶段命令合计约3小时35分钟，含阶段准备和分析；另有约57分钟的首次原图下载、校验和解压，以及环境安装时间。第四阶段计入修复前失败与续跑耗时，初始pip诊断和排查时间不计入该合计。详见[实测时间表](docs/clean_environment_validation.md)，这些不是其他机器或网络条件下的耗时保证。

## 已有资源：复用本机缓存

仅当仓库根目录已有有效的`local_paths.json`，并且它指向的原图、缓存、权重和前阶段记录仍然存在时使用。原实验机器已配置此文件；新克隆不会带上它。配置格式见[本机资源配置说明](docs/reproduction.md#本机资源配置格式)。

```powershell
# 先预览命令，不训练
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 05_lora_active_learning --use-local

# 确认输入就绪后执行，输出仍写入本仓库artifacts
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 05_lora_active_learning --use-local --execute
```

如果使用其他已经安装依赖的环境，应先核对二进制构建；Conda环境仍通过`conda run`执行。本轮LoRA只训练最后视觉模块的低秩参数，冻结前11层的激活可复用；上述耗时不代表全CLIP微调成本。

## 输出位置与参数

| 路径 | 内容 |
|---|---|
| `experiments/<阶段>/` | 随Git提供的原始代码与历史结果，复跑不覆盖这里 |
| `artifacts/data/` | 从头复现时下载和解压的原图 |
| `artifacts/cache/` | 特征、中间激活和预训练权重 |
| `artifacts/replays/<阶段>/` | 新运行的协议、逐轮记录、预测、统计和图表 |
| `artifacts/checkpoints/<阶段>/` | 使用独立检查点目录的阶段模型；第一阶段模型随其运行结果保存 |

第三、四、五阶段的结果子目录分别为`clip_results`、`adaptive_results`、`coupled_results`，前两阶段为`results`。分析脚本完成后，在其中查看`summary.json`、`budget_metrics.csv`和`figures/`。

| 参数 | 作用 |
|---|---|
| `--execute` | 真正执行；省略时只打印计划 |
| `--prepare` | 将该阶段的数据下载或缓存准备加入执行计划，随后仍会训练和分析 |
| `--use-local` | 从本机配置读取已有输入资源；不会自动创建缺失的配置 |
| `--artifact-root 路径` | 指定资源与新输出的根目录；从头运行各阶段时保持同一路径 |

如需使用其他磁盘，例如第一阶段可以这样运行；后续阶段也应附加同一个`--artifact-root`：

```powershell
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 01_baseline --prepare --execute --artifact-root "D:\officehome-artifacts"
```

同一协议的中断运行可使用相同命令和输出目录继续；修改算法或实验协议时应使用新的输出根目录。`artifacts/`默认被Git忽略，避免提交大量生成文件。

## 常见问题与验证范围

- **找不到`local_paths.json`：** 新克隆没有本机配置，请按从头复现步骤运行，或按详细文档配置已有资源。
- **找不到缓存、源域模型或上一阶段协议：** 检查前阶段是否成功完成，且使用同一个`--artifact-root`。仅预览命令不会生成这些文件。
- **CUDA不可用：** 检查是否调用了刚安装CUDA版PyTorch的解释器，以及GPU和驱动是否可用；当前完整流程不是纯CPU运行入口。
- **下载失败：** 检查数据镜像、GitHub和模型下载站点的网络访问，恢复后重试相同命令。
- **哈希不匹配：** 不要关闭校验。检查是否混用了不同版本的代码、数据或缓存；需要时在新的资源目录按顺序重建。

**2026-12-01已完成全新环境实跑验证。** 从GitHub独立克隆、新建隔离环境、下载原图与权重，五阶段共543条轨迹、4,887个预算点的准确率、宏平均召回率、选样顺序和标签均与历史一致，24组额外对照指标也一致。修复了Python包二进制构建差异，以及第四阶段入口漏生成测速文件的问题。验证使用原Windows电脑的RTX 3060 Laptop 6GB；其他硬件和操作系统未实测。完整经过、失败与续跑记录、分阶段耗时见[验证报告](docs/clean_environment_validation.md)。
