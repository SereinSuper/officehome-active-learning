# SigLIP 2 闭环主动学习与低预算域权重

沿用第九阶段 Office-Home 的两套已有划分、三个目标域（Real、Clipart、Art）、三个随机种子（41、52、63），每轮查询 65 个标签，预算 0–520。各组共享同种子首批随机样本，后续七批由本组学生模型自行选样。冻结第十阶段的 SigLIP 2 Base 图像表示。分类器是相同 C=10 逻辑回归，重新拟合时只使用 Product 训练标签和已经查询的目标标签。

四条闭环方案分别是组合选样、BADGE、可靠性选样，以及可靠性选样加渐进权重。前三组保持源域和目标域总权重各 50%。第四组在 65、130、195 张时把目标域总权重设为 12.5%、25%、37.5%，260 张起恢复 50%。样本总权重之和保持为样本数。可靠性规则复用第六阶段，教师换为同一 SigLIP 2 权重的文本塔。类别提示为 `This is a photo of {class}.`，按官方固定长度 64 编码。教师与学生温度仅用 Product 验证标签估计。所有方案使用监督分类器。

分两种方式检查渐进权重。固定标签对照在常规三种策略的 65、130、195 张预算下，用完全相同的 ID 再拟合渐进权重分类器，共 162 个配对预算点。另比较两条可靠性闭环，看权重变化带来的早期模型变化是否影响后续选样及终点。比较低预算 0–260 张归一化预算曲线面积、0–520 张曲线面积及 520 张准确率和宏平均召回率。最后在相同划分、种子、预算、策略下与第九阶段冻结 CLIP B/16 做闭环历史对照。两套划分共享原图，配对数用于描述稳定性。

共 72 条闭环轨迹、648 个预算点。对应分割的测试真标签只在所有轨迹生成后用于评分。结果核验包含池边界和预算检查、全部预测复算，以及每套划分每种方案一条代表轨迹的独立重跑。固定样本和闭环的提升单独报告。

先按第十阶段说明准备 SigLIP 2 视觉缓存及依赖。用同一模型版本取得 `tokenizer.json`、`tokenizer_config.json` 和 `special_tokens_map.json`，放入 `--model-dir`。脚本核对权重、配置和分词器哈希。运行命令如下：

```powershell
python studies/11_siglip_active_learning/run.py run --use-local --model-dir D:\weights\siglip2
python studies/11_siglip_active_learning/run.py audit --use-local
python studies/11_siglip_active_learning/report.py artifacts/study11
```

新机器从默认 `artifacts` 读取输入时可省略 `--use-local`。每条轨迹完整写入 `artifacts/study11` 后可在续跑中复用。测试数据和缓存与之前研究一致，供复现与匹配对照。
