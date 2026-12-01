# 复现与资源准备

## 1. 环境

历史实验为Windows x86_64、Python 3.13.5、PyTorch 2.10.0+cu128、RTX3060 Laptop 6GB。需要Git和可用的Conda命令，以下命令在仓库根目录的PowerShell中执行。

```powershell
conda create --prefix .\.conda-env --file environment-win64.explicit.txt --yes --no-default-packages
conda env config vars set --prefix .\.conda-env PYTHONNOUSERSITE=1
conda run --prefix .\.conda-env --no-capture-output python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
conda run --prefix .\.conda-env --no-capture-output python -m pip install -r requirements.txt
conda run --prefix .\.conda-env --no-capture-output python scripts/check_environment.py --require-locked --require-cuda
conda run --prefix .\.conda-env --no-capture-output python -m pip check
conda run --prefix .\.conda-env --no-capture-output python scripts/verify_repository.py
```

构建锁包含77个官方Conda包的下载地址与校验值，并固定JPEG、MKL等底层库。`PYTHONNOUSERSITE=1`防止混入用户级安装包；`conda run`配置本环境的Python与DLL路径。环境检查核对包构建记录、包导入位置、JPEG和BLAS实现及CUDA，但不代替训练与预测复算。requirements另行安装对应PyTorch及固定提交的官方CLIP代码，不是PyPI上同名的其他包。

**同一个版本号不一定是同一个二进制环境。** 本次在隔离venv中直接从PyPI安装Pillow 11.1.0，得到libjpeg-turbo构建；历史Conda构建使用JPEG 9。同样，PyPI NumPy使用OpenBLAS，历史构建使用MKL。两环境的原图ZIP与数据清单完全相同，但重新提取的ResNet特征不同；第一阶段324个预算点中，单点准确率相对历史最大差异为3.41个百分点。因此核对历史表格请使用上面的构建锁，不能仅依赖`pip freeze`中的版本号。

锁定环境只针对Windows x86_64。不同GPU、驱动或操作系统仍可能产生数值差异。通用pip环境的第一阶段已实测可运行，但该路径不保证复现历史数值，其完整五阶段未验证。

如果已有用其他解码库或数值库生成的缓存，切换环境后应使用新的`--artifact-root`重新生成特征、训练记录和检查点，不要混用。网络下载发生在安装依赖、下载数据或权重时；软件安装包缓存可以复用，实验缓存是否复用应单独说明。

## 2. 本机已有数据和缓存

本次整理创建了被忽略的`local_paths.json`，指向原工作区的原图、缓存和前阶段结果，避免再复制大型文件。原目录必须继续保留。该配置不随Git分发，删除它不会删除任何原始数据。

先查看将执行的命令：

```powershell
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 05_lora_active_learning --use-local
```

加`--execute`才开始运行；默认输出为`artifacts/replays/05_lora_active_learning/coupled_results`及`artifacts/checkpoints/05_lora_active_learning`，不会覆盖已提交的结果。

```powershell
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 05_lora_active_learning --use-local --execute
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
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 01_baseline --prepare --execute
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 02_resnet_finetuning --prepare --execute
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 03_frozen_clip --prepare --execute
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 04_semantic_exploration --execute
conda run --prefix .\.conda-env --no-capture-output python scripts/run_experiment.py 05_lora_active_learning --prepare --execute
```

这些命令会下载Office-Home图片和预训练权重、生成缓存、运行正式矩阵并分析结果。后续阶段使用前阶段生成的协议、源域配置、选样记录或预测；不能跳过其输入准备。完整ResNet检查点需要额外磁盘空间，历史完整轨迹超过十GB。

第四阶段入口会先执行测速，生成分析必需的`benchmark.json`，随后运行正式实验和分析；无需另加`--prepare`。旧入口曾漏掉这一步，导致新目录在分析时报文件缺失。更新仓库后重跑同一命令即可生成测速文件，并继续使用本次已完成的训练记录。

独立重新下载、不同解码库或设备产生的缓存若与上游协议SHA256不一致，程序会拒绝混用。应在同一组新artifact-root中顺序重建各阶段，不要关闭校验。

## 4. 检查范围

`verify_repository.py`只用Python标准库验证原样文件SHA256、锁定计算代码哈希、Python语法、轨迹数量、预算和不重复查询。它不从JSON重造预测，也不声称重新验证未纳入Git的NPZ/PT。原始独立重放结论位于各阶段summary.json。

完整的预测复算、检查点重载和部分重新训练，由每阶段analyze脚本完成；需要已有完整资源或重新运行产生的文件。新入口默认打印计划，避免误启动长实验。

复跑完成后，使用以下命令核对新生成的543条学习轨迹、4,887个预算点。可加`--stage 01_baseline`先检查第一阶段，再开始较长的后续训练。

```powershell
conda run --prefix .\.conda-env --no-capture-output python scripts/compare_replay.py --require-exact --output artifacts/replay_comparison.json
```

使用自定义输出目录时，也应给比较脚本传入相同的`--artifact-root`。该脚本检查运行文件是否齐全、轮次预算、重复选样和指标范围，并比较新旧准确率、宏平均召回率、选样顺序及选中标签。`--require-exact`在这些内容有差异时返回非零退出码；不带该参数仍报告差异，但只要求结构检查通过。它不声称运行时间或模型文件字节一致，也不从归档JSON重造预测。

历史计算代码中部分协议或下载来源记录含固定的原始日期，它们不代表新运行的执行时间。复跑时应另外保存真实起止时间和命令日志；不能用这些固定日期推断本次何时执行。

## 5. 图表与报告

每阶段analyze脚本重新生成其统计和研究图表。reports中的PDF/PPT是已完成的最终材料原样副本，PPT含可编辑图表。原报告/PPT生成器及本机PowerPoint视觉检查脚本仍在完整实验档案；本精简仓库不保证在无Codex运行时和无PowerPoint的电脑上重新排版生成同一PPT。

最初迁移时只做了归档与入口检查，历史检查记录保留在`docs/repository_checks.json`。2026-12-01另行从GitHub克隆并创建新隔离环境，完成全部五阶段训练与分析；543条轨迹、4,887个预算点及24组额外对照指标与历史一致。期间发现并修复二进制构建差异和第四阶段缺失测速文件的问题。完整过程、失败与续跑状态、实测耗时见[全新环境验证报告](clean_environment_validation.md)。本次验证的是原Windows电脑上的全新环境，其他机器和操作系统未实测。
