# Office-Home：跨域图像识别、模型微调与主动学习

研究问题：已有商品图标签时，如何在有限的目标域标注预算下提高实拍图、剪贴画和艺术图识别效果？分别检查预训练表示、模型微调和主动选样的贡献。

本仓库按实验阶段整理已有代码与运行证据。**Git提交使用真实归档时间，不代表原实验执行日期。** 原始运行时间、固定协议和结果保持原样，未重写历史，也不把整理提交算作新增实验。

源域为Product；每轮查询65张目标图，8轮至520张。不同阶段的模型、训练规则和划分范围不同，比较时必须使用各自匹配基线。

## 已归档阶段

| 阶段 | 研究内容 | 完整学习轨迹数 |
|---|---|---:|
| 01 | [冻结ResNet基线与主动选样](experiments/01_baseline/README.md) | 36 |
| 02 | [ResNet微调与容量对照](experiments/02_resnet_finetuning/README.md) | 84 |
| 03 | [冻结CLIP与匹配ResNet对照](experiments/03_frozen_clip/README.md) | 54 |
| 04 | [语义分歧、多划分与消融](experiments/04_semantic_exploration/README.md) | 315 |
| 05 | [CLIP LoRA与主动选样结合](experiments/05_lora_active_learning/README.md) | 54 |

阶段目录中，`src/`保存当时的计算代码，结果目录保存协议、逐轮选样ID、标签、指标、损失与时间记录，以及汇总CSV/JSON和图表。`provenance.json`记录从原项目复制的文件来源与SHA256。

代码按阶段保留少量重复文件，目的是保持已锁定的代码哈希和历史可审计性。新增运行入口置于`scripts/`，不修改历史算法实现。

## 本地与Git的边界

仓库已发布到[GitHub](https://github.com/SereinSuper/officehome-active-learning)。代码、实验协议、逐轮选样与指标、研究图表、最终报告和PPT均随仓库提供。

原图、预训练权重、激活/特征缓存、逐图预测数组、检查点和Python环境不进入Git。准备与训练脚本会下载或生成这些资源；完整实验档案另行保留。`local_paths.json`是被Git忽略的本机资源配置，新克隆的仓库没有这个文件。

因此，克隆后可以直接阅读结果和报告；运行模型前需要准备依赖和数据。报告/PPT成品在`reports/`，其原排版生成器未纳入这个精简仓库，详见[复现说明](docs/reproduction.md)。

代码和材料由AI代理协助完成。成员姓名与实际贡献应如实填写。提交记录表示整理动作，不表示四名成员各自完成了这些代码。

## 最新结果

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
- [结果边界与失败分析](docs/limitations.md)
- [四人建议分工与AI协助说明](docs/contributions.md)
- [答辩概念与复核清单](docs/defense_notes.md)
- [完整报告（PDF，36页）](reports/final_report.pdf)
- [汇报PPT（12页主讲＋24页备份）](reports/final_presentation.pptx)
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

## 新电脑：从原始数据开始复现

**第一次克隆时不要加`--use-local`。** 按以下顺序逐条执行，确认前一步成功后再运行下一步：

```powershell
# 01：下载数据、提取ResNet特征、运行冻结基线及分析
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 01_baseline --prepare --execute

# 02：准备图像缓存，运行ResNet微调、容量对照和诊断
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 02_resnet_finetuning --prepare --execute

# 03：下载CLIP权重、提取特征、运行匹配冻结对照
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 03_frozen_clip --prepare --execute

# 04：运行语义分歧、多划分、BADGE与消融
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 04_semantic_exploration --execute

# 05：生成冻结前缀缓存，运行LoRA与主动选样及同标签对照
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 05_lora_active_learning --prepare --execute
```

后续阶段会读取前阶段的协议、源域配置、选样记录或预测，不能在输入未准备时直接跳到第五阶段。只想查看将执行哪些命令，可以去掉`--execute`；命令预览不会下载或训练，也不会检查所有输入文件是否存在。

原图下载约1.13 GB，CLIP权重约354 MB，另需下载ResNet权重。缓存和完整检查点会占用额外磁盘空间，历史ResNet完整轨迹超过10 GB，请预留数十GB空间。历史ResNet正式实验约2小时16分；第五阶段在缓存就绪后约27分41秒。**这些是原机器的分阶段实测，不是从零安装、下载和跑完全套的总时间。**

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

已验证远程克隆后的归档哈希、计算入口、命令预览、文档链接和下载入口可访问性。**尚未在全新环境中从零安装并端到端重跑五个阶段**，不把静态检查或命令预览当作完整训练验证。详细范围见[复现文档](docs/reproduction.md)。
