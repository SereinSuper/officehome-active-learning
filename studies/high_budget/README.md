# Office-Home 高预算补充实验

在第十三阶段的两套划分、三个目标域和三个随机种子（41、52、63）上，沿用 SigLIP 2 Base 可靠性选样的历史顺序，从每域 520 张继续每轮揭示 65 张标签。分类头使用冻结的 SigLIP 2 So400m 图像特征。每个模型固定使用 3,849 张带标签商品图，同一划分内的各档预算共用独立测试集。

- **第一轮扩展**比较 520、780、1,040 张真标签下的常规分类头与加入近邻传播的分类头。两臂使用同一批真标签，传播结果不参与下一轮选样。
- **第二轮扩展**从已保存的 1,040 张继续到 1,300 和 1,560 张，在 1,560 张做同标签传播对照。另对每套划分的每个目标域各拟合一次全量候选池，共六个全量模型。

从每域 1,040 张增加到全量，三域平均测试准确率由 96.34% 升至 96.58%。1,560 张的传播对照由 96.42% 变为 96.40%。报告展示的增益以未舍入指标计算。按条件汇总的证据与课程报告共用。[课程报告指标](../../reports/course_final/source/high_budget_evidence.json)

## 原始指标与协议

| 文件 | 每行代表什么 |
| --- | --- |
| [第一轮逐条件 CSV](results/paired_results.csv) | 54 行，18 个划分×域×种子条件各有 520、780、1,040 三行。同一行给出固定标签与传播两臂的准确率、宏平均召回率、差值、测试图数、伪标签数和目标已标类别数。 |
| [第二轮逐条件 CSV](saturation_results/saturation_metrics.csv) | 60 行，18 个条件各有 1,300 和 1,560 张固定标签及 1,560 张传播三行，另有 6 行全量结果。全量行的 `seed` 留空，`budget` 是该域实际候选池大小。 |
| [第一轮运行记录](results/summary.json) | 原始的逐条件指标、累计查询 ID、逐图预测的校验哈希和耗时。 |
| [第一轮汇总](results/paired_summary.json)、[第二轮汇总](saturation_results/saturation_summary.json) | 分预算、分域和分划分的历史汇总。 |
| [首轮协议](results/protocol.json)、[原始划分协议](saturation_results/original/protocol.json)、[第二划分协议](saturation_results/20261217/protocol.json) | 原始运行时的参数、输入哈希和脚本哈希。 |

CSV 保留首次导出的完整精度。准确率、宏平均召回率和差值均为比例，乘以 100 得到百分比或百分点。第二轮的 `real_labeled_train_images` 包含商品图与该域真标签，`pseudo_count` 单列。共同预算按 18 个条件等权汇总，全量按 6 个划分与域的条件等权汇总。逐图预测与特征缓存保留在实验机器或复现者自己的输出目录。

## 重跑前的准备

沿用[仓库锁定环境](../../docs/reproduction.md#1-环境)。历史版本为 NumPy 2.1.3、SciPy 1.15.3 和 scikit-learn 1.6.1，数值计算使用 4 个线程。前置特征提取所需的模型及额外依赖见[第十阶段](../10_siglip_domain_weights/README.md)和[第十二阶段](../12_siglip_followups/README.md)。

先按[第十一阶段](../11_siglip_active_learning/README.md)、[第十二阶段](../12_siglip_followups/README.md)和[第十三阶段](../13_so400m_active/README.md#复现)准备下列资源：

| 默认位置 | 用途 |
| --- | --- |
| `artifacts/cache/base/manifest.json` | Office-Home 编号与标签，必须和仓库划分协议匹配。 |
| `artifacts/study10/siglip_features.npy`、`artifacts/study11/text_features.npy` | SigLIP 2 Base 图像特征与冻结文本教师特征。 |
| `artifacts/study12/so400m_features.npy`，以及 `artifacts/study13/` 的 `features.npy`、`encoder.json`、`protocol.json` | 前置 So400m 缓存与第十三阶段补齐后的特征。重建历史缓存时，第十二和第十三阶段应使用其文档中的 Google Big Vision 检查点选项，与[历史编码记录](../13_so400m_active/results/encoder.json)一致。 |
| `artifacts/study13/runs/{fixed,propagation}/<划分>/<目标域>/<种子>/` | 每个条件的 `case.json` 和 `predictions.npy`。来自第十三阶段的 `propagation` 命令，用于逐图复核 520 张锚点。 |

已有本机资源时，仓库根目录中的 `local_paths.json` 会自动用于清单等路径覆盖。配置示例见[本机资源说明](../../docs/reproduction.md#本机资源配置格式)。默认结构可直接使用。特征已准备好时，高预算实验仅用 CPU 拟合分类头和构建近邻图。

## 执行顺序

在仓库根目录、已启用锁定环境的 PowerShell 中运行。建议先小试一个配对条件，再在同一输出目录续跑 18 个条件。

```powershell
$study = 'studies/high_budget'
$paired = 'artifacts/high_budget/paired'
$saturation = 'artifacts/high_budget/saturation'

python "$study/run.py" --repo . --output $paired --threads 4 --pilot
python "$study/run.py" --repo . --output $paired --threads 4
python "$study/report.py" --repo . --results $paired

python "$study/run_saturation.py" --repo . --previous $paired --output $saturation --split original --threads 4
python "$study/run_saturation.py" --repo . --previous $paired --output $saturation --split 20261217 --threads 4
python "$study/report_saturation.py" --repo . --previous $paired --output $saturation

python "$study/plot.py" --repo . --results $paired
```

首轮重放历史 520 张逐图预测。第二轮重放首轮的 1,040 张预测与最后一批选样。报告脚本读取新生成的本地预测重新计算指标，生成 CSV、JSON 和 Markdown 报告，并用新输出生成图表。中断后以同一代码、参数和输出目录重试，已完成的条件会先验哈希再复用。

本目录的协议记录原始运行，代码哈希对应当时的入口。发布版加入默认路径支持，并以特征和协议哈希核对第十三阶段编码结果。首次用发布版时选择新输出目录，两个运行步骤使用同一份首轮代码和相同线程数。

## 核对结果

检查首轮生成 54 行、第二轮生成 60 行。若按历史数值环境精确复现，两份重跑 CSV 的 SHA256 应分别与课程报告证据中的 `earlier_metrics_sha256`、`extension_metrics_sha256` 匹配。下列命令也可直接核验本目录的归档文件。

```powershell
$evidence = Get-Content reports/course_final/source/high_budget_evidence.json -Raw | ConvertFrom-Json
$archivedPaired = 'studies/high_budget/results/paired_results.csv'
$archivedSaturation = 'studies/high_budget/saturation_results/saturation_metrics.csv'
if ((Get-FileHash $archivedPaired).Hash -ne $evidence.protocol.earlier_metrics_sha256) { throw '首轮指标哈希不一致' }
if ((Get-FileHash $archivedSaturation).Hash -ne $evidence.protocol.extension_metrics_sha256) { throw '第二轮指标哈希不一致' }
```

核验新运行时，把上面两条归档路径分别换成 `$paired/paired_results.csv` 和 `$saturation/saturation_metrics.csv`。如果输入哈希或 520／1,040 张锚点校验失败，先检查清单、特征、前置预测及数值环境是否来自同一套协议。
