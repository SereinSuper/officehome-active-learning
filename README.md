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

原图、预训练权重、激活/特征缓存、逐图预测数组、检查点和Python环境不进入Git。已有完整实验档案继续保留；本仓库没有配置远程地址，没有上传GitHub。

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

只检查仓库证据、不训练模型：

```powershell
python scripts/verify_repository.py
```

先打印复跑命令（不会启动训练）：

```powershell
python scripts/run_experiment.py 05_lora_active_learning --use-local
```

确认输入已准备后，加`--execute`运行。`--use-local`读取被Git忽略的`local_paths.json`，只适用于本机已有实验资源；其他电脑按复现文档从数据准备开始。

最新正式实验耗时27分41秒；这是冻结前缀缓存下的最后模块LoRA适配成本，不是全CLIP微调成本，也不等于人工工作量。
