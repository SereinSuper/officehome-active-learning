# 复现与资源准备

## 1. 环境

历史实验为Windows、Python 3.13、PyTorch 2.10.0+cu128、RTX3060 Laptop 6GB。阶段目录保留完整环境快照。CUDA训练与完全相同的数值重放依赖硬件和软件版本；其他设备不能保证逐元素一致。

```powershell
python -m venv .venv
./.venv/Scripts/Activate.ps1
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python scripts/verify_repository.py
```

requirements固定官方CLIP代码版本；不是PyPI上同名的其他包。网络下载发生在安装依赖、下载数据或权重时。

## 2. 本机已有数据和缓存

本次整理创建了被忽略的`local_paths.json`，指向原工作区的原图、缓存和前阶段结果，避免再复制大型文件。原目录必须继续保留。该配置不随Git分发，删除它不会删除任何原始数据。

先查看将执行的命令：

```powershell
python scripts/run_experiment.py 05_lora_active_learning --use-local
```

加`--execute`才开始运行；默认输出为`artifacts/replays/05_lora_active_learning/coupled_results`及`artifacts/checkpoints/05_lora_active_learning`，不会覆盖已提交的结果。

```powershell
python scripts/run_experiment.py 05_lora_active_learning --use-local --execute
```

其他阶段替换为01_baseline、02_resnet_finetuning、03_frozen_clip或04_semantic_exploration。可以使用`--artifact-root`将新运行输出放到其他目录。相同输出目录允许原代码中断续跑；修改算法或协议应选择新的artifact-root。

### 本机资源配置格式

新克隆的仓库默认没有`local_paths.json`。只有已经拥有完整资源时，才在仓库根目录创建它；以下为结构示例，必须替换成真实目录。已有原机器配置无需覆盖。

```json
{
  "inputs": {
    "data": "D:/officehome-artifacts/data",
    "base_cache": "D:/officehome-artifacts/cache/base",
    "enhanced_cache": "D:/officehome-artifacts/cache/enhanced",
    "clip_cache": "D:/officehome-artifacts/cache/clip",
    "coupled_cache": "D:/officehome-artifacts/cache/coupled",
    "baseline_results": "D:/officehome-artifacts/replays/01_baseline/results",
    "enhanced_results": "D:/officehome-artifacts/replays/02_resnet_finetuning/results",
    "clip_prior": "D:/officehome-artifacts/replays/03_frozen_clip",
    "adaptive_prior": "D:/officehome-artifacts/replays/04_semantic_exploration"
  }
}
```

`data`包含`images/`；`base_cache`包含`manifest.json`与基础特征；`clip_cache`包含CLIP特征、文本特征和`ViT-B-32.pt`；`coupled_cache`包含前缀激活、冻结尾部特征及元数据。`clip_prior`下面应有`clip_results/`，`adaptive_prior`下面应有`adaptive_results/`。这些是完整运行资源目录，不能仅把仓库中的精简JSON结果目录当作包含预测与检查点的完整前阶段结果。

如果资源按默认`artifacts/`布局生成，通常直接使用`--artifact-root`即可，无需额外配置`local_paths.json`。路径配置不自动下载或补齐文件，命令预览也不验证输入完整性。

## 3. 新电脑从头准备

不使用`--use-local`。默认全部资源在被Git忽略的`artifacts/`下，按阶段执行：

```powershell
python scripts/run_experiment.py 01_baseline --prepare --execute
python scripts/run_experiment.py 02_resnet_finetuning --prepare --execute
python scripts/run_experiment.py 03_frozen_clip --prepare --execute
python scripts/run_experiment.py 04_semantic_exploration --execute
python scripts/run_experiment.py 05_lora_active_learning --prepare --execute
```

这些命令会下载Office-Home图片和预训练权重、生成缓存、运行正式矩阵并分析结果。后续阶段使用前阶段生成的协议、源域配置、选样记录或预测；不能跳过其输入准备。完整ResNet检查点需要额外磁盘空间，历史完整轨迹超过十GB。

独立重新下载、不同解码库或设备产生的缓存若与上游协议SHA256不一致，程序会拒绝混用。应在同一组新artifact-root中顺序重建各阶段，不要关闭校验。

## 4. 检查范围

`verify_repository.py`只用Python标准库验证原样文件SHA256、锁定计算代码哈希、Python语法、轨迹数量、预算和不重复查询。它不从JSON重造预测，也不声称重新验证未纳入Git的NPZ/PT。原始独立重放结论位于各阶段summary.json。

完整的预测复算、检查点重载和部分重新训练，由每阶段analyze脚本完成；需要已有完整资源或重新运行产生的文件。新入口默认打印计划，避免误启动长实验。

## 5. 图表与报告

每阶段analyze脚本重新生成其统计和研究图表。reports中的PDF/PPT是已完成的最终材料原样副本，PPT含可编辑图表。原报告/PPT生成器及本机PowerPoint视觉检查脚本仍在完整实验档案；本精简仓库不保证在无Codex运行时和无PowerPoint的电脑上重新排版生成同一PPT。

本次迁移验证了归档哈希、计算入口和输出隔离，没有重新训练全套实验，也没有在全新机器联网安装依赖。检查结果见docs/repository_checks.json。
