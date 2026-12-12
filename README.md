# Office-Home：有限标注下的可靠性选样与伪标签训练

研究问题：已有商品图标签时，如何在有限的目标域标注预算下提高实拍图、剪贴画和艺术图识别效果？分别检查预训练表示、模型微调和主动选样的贡献。

本仓库按实验阶段整理已有代码与运行证据。**Git提交使用真实归档时间，不代表原实验执行日期。** 原始运行时间、固定协议和结果保持原样，未重写历史，也不把整理提交算作新增实验。

源域为 Product。主实验每轮查询 65 张目标图，8 轮累计 520 张目标域标签。高预算补充实验延伸至 1,560 张，并比较各域全量候选图。不同阶段的模型、训练规则和划分范围不同，比较时必须使用各自匹配基线。

## 第五组课程汇报材料

答辩使用 Office-Home 的真实样例引入跨域识别，重点讲解渐进权重、近邻传播及同标签对照。12 页主讲约 9 分 30 秒，另留 30 秒机动。三页备查供 2 分钟提问时使用，最后一页为参考文献。

- [29 页研究报告（PDF，当前版）](reports/course_final/course_research_report.pdf) · [可编辑 Word](reports/course_final/course_research_report.docx) · [报告文字](reports/course_final/course_research_report.md)：绪论按预算、固定条件和比较对象汇总主要证据，正文保留关键迭代，详述渐进权重和近邻传播的动机、实现及证据。报告含 8 幅图，并补充各档带标签训练图数与全量候选图结果。早期完整对照、13 阶段映射和参数见附录。Word 和 PDF 正文首行缩进 2 字符，取消页眉页脚。
- [最终答辩 PPT（16 页）](reports/course_final/course_presentation_contributions.pptx) · [逐页提示与用时](reports/course_final/speaker_notes.md)
- [工作、提升与贡献总结](reports/course_final/work_summary.md)（含 885 条轨迹的统计口径）
- [答辩问题与回答边界](reports/course_final/defense_questions.md)
- [实验复现入口、材料生成与环境说明](reports/course_final/reproduction.md) · [材料生成器](reports/course_final/source) · [高预算对照记录](reports/course_final/source/high_budget_evidence.json)

第五组成员为 A、B、C、D。技术职责及 AI 协助情况见报告。旧版报告和 PPT 可从 [Git 历史归档](https://github.com/SereinSuper/officehome-active-learning/tree/8573b9a2c58552ef2039a3eeaaad5ef78a1c1a74/reports) 查阅。

## 项目结构

```text
officehome-active-learning/
├── README.md                       项目入口与复现路线
├── experiments/                    第 01–06 阶段的代码、协议和结果
├── studies/
│   ├── 07_training_capacity/       微调容量筛选
│   ├── 08_clip_backbone/           CLIP 骨干筛选
│   ├── 09_backbone_active_learning/ 骨干与逐轮选样对照
│   ├── 10_siglip_domain_weights/   SigLIP 2 与域权重
│   ├── 11_siglip_active_learning/  SigLIP 2 闭环主动学习
│   ├── 12_siglip_followups/        首批聚类、传播与 So400m 对照
│   ├── 13_so400m_active/           So400m 近邻传播与自主选样
│   └── high_budget/                高预算脚本、原始 CSV 和重跑说明
├── reports/course_final/           最终 PPT、Word、PDF 和答辩材料
├── docs/                           环境、数据准备与验证记录
├── scripts/                        实验入口、归档核验和结果比较
├── environment-win64.explicit.txt  Windows x86-64 的 Conda 构建锁
└── requirements.txt                Python 依赖
```

## 复现步骤

| 手头的资源和目标 | 入口 |
| --- | --- |
| 只有仓库，想检查已发布的材料和数据 | [只核验结果](#只核验结果) |
| 有 Windows x86-64 和 CUDA GPU，想重新下载数据、提取特征并训练 | [从头重跑](#从头重跑) |
| 已有匹配的特征和前置记录，想复跑指定实验 | [复用缓存重跑](#复用缓存重跑) |

克隆后，在仓库根目录运行检查和复现命令。重跑时可用 `git rev-parse HEAD` 记录代码版本，和实验输出一并保存。

### 只核验结果

Git 和 Python 3.11 或更新版本即可运行仓库检查。

```powershell
git clone https://github.com/SereinSuper/officehome-active-learning.git
cd officehome-active-learning
python scripts/verify_repository.py
```

- `"passed": true` 表示第 01–06 阶段的归档哈希、锁定代码和逐轮选样记录通过检查。这一步无需下载数据或训练。
- 高预算结果可以直接阅读[首轮 54 行配对指标](studies/high_budget/results/paired_results.csv)和[第二轮 60 行指标](studies/high_budget/saturation_results/saturation_metrics.csv)，并按[哈希核验步骤](studies/high_budget/README.md#核对结果)对照课程报告。

### 从头重跑

首次克隆使用默认 `artifacts/` 路径。先建立锁定环境，再准备数据、权重并运行第一阶段。历史环境使用 Windows x86-64、Python 3.13.5 和 PyTorch 2.10.0+cu128。精确比较用同一套二进制构建，JPEG 解码和 BLAS 实现的差异可能改变图像特征及选样顺序。[环境与数据准备](docs/reproduction.md)

<details>
<summary>安装并检查 Windows CUDA 环境</summary>

```powershell
conda create --prefix .\.conda-env --file environment-win64.explicit.txt --yes --no-default-packages
conda env config vars set --prefix .\.conda-env PYTHONNOUSERSITE=1
conda run --prefix .\.conda-env --no-capture-output python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
conda run --prefix .\.conda-env --no-capture-output python -m pip install -r requirements.txt
conda run --prefix .\.conda-env --no-capture-output python scripts/check_environment.py --require-locked --require-cuda
conda run --prefix .\.conda-env --no-capture-output python -m pip check
```

环境检查核对 Conda 包构建、JPEG、BLAS 与 CUDA。采用旧环境生成过缓存时，可用新的输出根目录重建资源，避免混用。环境锁适用于 Windows x86-64。安装所需的下载与首次运行耗时见[全新环境验证记录](docs/clean_environment_validation.md)。

</details>

先运行冻结 ResNet-18 基线，再对照历史的准确率、宏平均召回率、选样顺序和标签。

```powershell
# 01：下载数据、提取ResNet特征、运行冻结基线及分析
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 01_baseline --prepare --execute

# 先核对第一阶段，再继续耗时更长的实验
conda run --prefix .\.conda-env --no-capture-output python scripts/compare_replay.py --stage 01_baseline --require-exact
```

<details>
<summary>继续运行第 02–05 阶段并核对历史结果</summary>

```powershell
# 02：准备图像缓存，运行ResNet微调、容量对照和诊断
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 02_resnet_finetuning --prepare --execute

# 03：下载CLIP权重、提取特征、运行匹配冻结对照
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 03_frozen_clip --prepare --execute

# 04：先测速，再运行语义分歧、多划分、BADGE与消融及分析
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 04_semantic_exploration --execute

# 05：生成冻结前缀缓存，运行LoRA与主动选样及同标签对照
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 05_lora_active_learning --prepare --execute

# 五阶段完成后检查全部新运行结果
conda run --prefix .\.conda-env --no-capture-output python scripts/compare_replay.py --require-exact --output artifacts/replay_comparison.json
```

后续阶段读取前置协议、选样记录或预测。使用相同的资源根目录按顺序运行。完整 ResNet 检查点和图像缓存需要额外磁盘空间。

</details>

第六阶段使用[可靠性选样与伪标签复现入口](docs/stage06_reproduction.md)。第 07–13 阶段按 [studies/](studies/) 各目录的说明准备对应资源。重点复现近邻传播，见[第十三阶段](studies/13_so400m_active/README.md#复现)。继续跑每域 780 张到全量候选图，见[高预算实验](studies/high_budget/README.md#重跑前的准备)。

### 复用缓存重跑

已有同协议资源时，将它们放在默认 `artifacts/` 位置，或按[本机路径配置示例](docs/reproduction.md#本机资源配置格式)填写 `local_paths.json`。早期统一入口用 `--use-local` 读取自定义路径。高预算入口在配置文件存在时自动读取，其阶段缓存和输出位置见[前置资源清单](studies/high_budget/README.md#重跑前的准备)。

例如，已有第 10–13 阶段所需的缓存和 520 张锚点预测时，可以用 CPU 先跑一个配对条件。

```powershell
conda run --prefix .\.conda-env --no-capture-output python studies/high_budget/run.py --repo . --output artifacts/high_budget/paired --threads 4 --pilot
```

小试通过后，在同一输出目录去掉 `--pilot`，续跑首轮 18 个条件，再做第二轮两套划分与全量对照。报告脚本从本地逐图预测重算 CSV，完整命令及比较方法见[高预算执行顺序](studies/high_budget/README.md#执行顺序)。如果目标是重跑第 05 阶段，已有冻结前缀缓存和其他前置资源时可用下列命令。

```powershell
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 05_lora_active_learning --use-local --execute
```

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

[高预算补充实验](studies/high_budget/README.md)归档了从每域 520 张延续至 1,560 张的运行脚本、两份原始指标表和重跑顺序。全量候选图参照与 1,040 张相比，三域平均准确率由 96.34% 升至 96.58%。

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

因此，克隆后可以直接阅读结果和报告；运行模型前需要准备依赖和数据。当前课程成品和生成说明集中在 [reports/course_final](reports/course_final/reproduction.md)。早期版式可从 Git 历史查阅，第六阶段的六页报告及生成器随该阶段归档。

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
- [四人技术分工与 AI 协助说明](docs/contributions.md)
- [答辩概念与复核清单](docs/defense_notes.md)

## 输出位置与参数

| 路径 | 内容 |
|---|---|
| `experiments/<阶段>/` | 随Git提供的原始代码与历史结果，复跑不覆盖这里 |
| `artifacts/data/` | 从头复现时下载和解压的原图 |
| `artifacts/cache/` | 特征、中间激活和预训练权重 |
| `artifacts/replays/<阶段>/` | 新运行的协议、逐轮记录、预测、统计和图表 |
| `artifacts/checkpoints/<阶段>/` | 使用独立检查点目录的阶段模型；第一阶段模型随其运行结果保存 |
| `artifacts/high_budget/paired/`、`artifacts/high_budget/saturation/` | 高预算两轮新运行的记录与复算结果 |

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

高预算实验已用标准目录和匹配缓存独立试跑两轮的代表条件及一个全量模型，两份归档 CSV 已从本地预测全量复算并逐字节核对。[高预算实验说明](studies/high_budget/README.md)
