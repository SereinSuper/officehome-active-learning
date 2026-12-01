# 第六阶段复现：可靠性选样与伪标签训练

本阶段复用第五阶段的冻结前缀缓存，固定CLIP ViT-B/32、最后一个模块的Q/V LoRA和训练预算。主问题是可靠性查询与伪标签训练各自是否有效，四组核心对照为A/B/C/D，随机和BADGE为额外参考。预注册文件位于`experiments/06_reliable_active_learning/README.md`，保持原样供协议哈希核验。

## 输入与环境

先完成根README中的锁定环境和01至05阶段准备/运行。新克隆不使用`--use-local`；本机已有有效`local_paths.json`时，可以在下面所有训练与分析命令后添加该参数。

本阶段读取`artifacts/cache/base/manifest.json`、`cache/clip/`、`cache/coupled/`和`replays/04_semantic_exploration/adaptive_results/protocol.json`。代码会校验缓存和权重哈希。数据准备不包含在本阶段测速中；缺少前阶段输入时，不能直接运行本阶段。

## 逐步执行

在仓库根目录的PowerShell中，逐条执行并确认上一条成功：

```powershell
conda run --prefix .\.conda-env --no-capture-output python experiments/06_reliable_active_learning/src/check_reliable.py
conda run --prefix .\.conda-env --no-capture-output python scripts/run_reliable_study.py --benchmark
conda run --prefix .\.conda-env --no-capture-output python scripts/run_reliable_study.py --pilot
conda run --prefix .\.conda-env --no-capture-output python scripts/run_reliable_study.py --analyze pilot
```

小试固定三个目标域、种子11、四组方法和0至260标签预算，共12条轨迹、60个预算点。分析程序复算预测、重载检查点、重跑代表性训练并与历史A基线核对。只有`pilot/summary.json`中的`expand`为`true`才能继续完整对照。若失败，应保留原结果并调查原因，不修改门槛强行继续。

```powershell
conda run --prefix .\.conda-env --no-capture-output python scripts/run_reliable_study.py --full
conda run --prefix .\.conda-env --no-capture-output python scripts/run_reliable_study.py --analyze full
conda run --prefix .\.conda-env --no-capture-output python experiments/06_reliable_active_learning/src/audit_reliable.py --phase pilot
conda run --prefix .\.conda-env --no-capture-output python experiments/06_reliable_active_learning/src/audit_reliable.py --phase full
```

完整对照为两套划分、三个目标域、三个种子和六组方法，共108条轨迹、972个预算点，标签预算0至520。不要同时执行上述GPU命令。中断后以相同参数续跑，已经完成的阶段保留；修改协议或核心代码会触发哈希检查失败，应在新实验目录注册新方案。

独立选样审计从前一轮检查点重建B/C/D种子11的首轮和末轮查询/伪标签：小试18个查询批次、12个伪标签批次，完整实验36/24。另核对完整实验与小试共享的60个预算点。它不表示重新训练了全部轨迹。

## 与归档结果比较

```powershell
conda run --prefix .\.conda-env --no-capture-output python scripts/compare_reliable_replay.py --phase pilot --output artifacts/stage06_pilot_comparison.json
conda run --prefix .\.conda-env --no-capture-output python scripts/compare_reliable_replay.py --phase full --output artifacts/stage06_full_comparison.json
conda run --prefix .\.conda-env --no-capture-output python scripts/verify_repository.py
```

前两条比较新运行与Git归档的指标、选样顺序/标签和伪标签数量；最后一条核验Git档案本身。时间和模型文件字节不要求一致。若只是把同一次运行复制归档后比较，证明的是归档一致性，不能称为另一轮独立全流程复现。

可给训练、分析、审计和比较命令统一添加`--artifact-root D:\officehome-artifacts`。这会同时改变输入缓存和输出根目录；若从头准备，前五阶段也须使用同一根目录。所有新结果均写入`replays/06_reliable_active_learning/`，不会覆盖`experiments/`下的归档。

## 重建报告与PDF

Markdown和图表生成器可以读取Git随附的轻量JSON，无需GPU和原图。下面以完整归档为例；小试将`full_results`替换为`pilot_results`。

```powershell
conda run --prefix .\.conda-env --no-capture-output python experiments/06_reliable_active_learning/src/report.py --results experiments/06_reliable_active_learning/full_results --output artifacts/stage06_report
conda run --prefix .\.conda-env --no-capture-output python -m pip install -r requirements-report.txt
conda run --prefix .\.conda-env --no-capture-output python experiments/06_reliable_active_learning/src/report_pdf.py --markdown artifacts/stage06_report/report.md --output artifacts/stage06_report/report.pdf
```

PDF默认嵌入Windows的`C:/Windows/Fonts/simhei.ttf`，其他系统须用`--font`指定覆盖中文的TrueType字体。字体不随仓库分发。PDF依赖是可选的，训练和Markdown/图表不需要ReportLab。

## 解释边界

- B-A衡量选样作用；C-A衡量伪标签训练作用；D-C衡量半监督条件下的额外选样作用；D-A只是总效果。
- 两套划分共享原始图像，三个种子也共享各自测试集，不构成18个独立数据集。
- 原划分的小试用于决定是否扩展；完整原划分包含这一选择过程。新划分只检查划分敏感性。
- 类别可靠性由源域验证集和已查询目标标签估计，存在主动选择偏差，不是真实校准概率。
- 使用固定图像缓存，没有增强一致性损失，不是FixMatch的完整复现。
- 历史五阶段的全新环境验证范围仍为543条轨迹；新增阶段的验证范围单独报告。
