# SigLIP 2 的三个改进对照

沿用第十一阶段的两套划分、三个目标域和三个种子，共 18 个配对条件。对照基线为 SigLIP 2 Base＋可靠性选样＋渐进权重。每种改动单独与基线比较。两套划分来自同一批 Office-Home 图像，各条件作为描述性配对。

## 聚类首批选样

对目标训练池的冻结特征做 65 簇 K-means，每簇查询一张最接近中心的图。以相同种子的随机首批为基线。两组都沿用第十一阶段渐进权重和后续可靠性选样，比较 65、130、195、260 张的准确率和 0–260 张归一化曲线面积。主门槛是 65 张时剪贴画提高至少 2 个百分点，且三域平均曲线面积提高。类别覆盖数在选样后按已揭示的标签回算。该方法借鉴了 TypiClust 的典型样本思想。[论文](https://proceedings.mlr.press/v162/hacohen22a.html)

## 近邻传播与伪标签

固定第十一阶段每条基线轨迹的标注 ID，并使用 130、260、390、520 张四档。只在每个目标训练池中建 15 近邻有向图。相似度为余弦距离，边权按 `exp(-distance / 0.07)` 后按行归一。以冻结文本教师的校准概率为先验，反复做 `0.85 × 邻域概率 + 0.15 × 教师概率` 共 20 步。已查询点始终固定为真实标签。传播后的最大概率至少 0.8 且两者类别一致时可进入伪标签训练，每类最多 16 张，按传播置信度取样。伪标签占目标域总训练权重的 20%，源域总权重沿用基线。以 390 张时对基线同预算的收益，以及与基线 520 张的差距衡量是否更省标签。[相关论文 ReCLIP](https://arxiv.org/abs/2308.03793)

## 冻结 So400m 骨干

用 Google SigLIP 2 So400m Patch16 256 的视觉塔做冻结 FP16 推理。固定版本为 `e8708ab72d125807e45b36fb7d4e0aacbb59f379`，完整权重 SHA256 为 `810ddc85ac019e6b2738b9130ae3602e41eb093a848a297a0ad296ca1f39dc67`。批量 8，先用 128 张源域图像测速，再提取同标签对照所需的图像特征。以 260、520 张的两档标签，对比旧骨干与新骨干的验证协议、选样 ID 和分类器都相同。使用各自的官方预处理，比较的是两套完整冻结表示。[官方模型](https://huggingface.co/google/siglip2-so400m-patch16-256/tree/e8708ab72d125807e45b36fb7d4e0aacbb59f379)

三个实验只按以上预设运行。测试集的标签在生成预测后只用于评估，测试图像也不参与选样或近邻传播。资料与依赖按第十和第十一阶段说明准备。So400m 模型目录需包含 `config.json`、`preprocessor_config.json` 与 `model.safetensors`。

也可以保留同一版本的两个 Hugging Face 配置文件，通过 `--vision-archive` 使用 [Google Big Vision 原始检查点](https://storage.googleapis.com/big_vision/siglip2/siglip2_so400m16_256.npz)。转换校验视觉区 36 个条目的路径、长度、ZIP CRC 清单，然后重排为 Transformers 的参数布局。该途径与原方案使用同一视觉塔和预处理。增加该读取途径时保留了两项 Base 实验的初始预注册记录。

```powershell
python studies/12_siglip_followups/run.py cpu --use-local
python studies/12_siglip_followups/run.py backbone --use-local --model-dir D:\weights\siglip2-so400m
python studies/12_siglip_followups/run.py audit --use-local
python studies/12_siglip_followups/report.py artifacts/study12
```

使用 Big Vision 归档时，在 `backbone` 命令末尾加上 `--vision-archive D:\weights\siglip2_so400m16_256.npz`。

新机器按前置阶段生成 Base 图像和文本缓存后可省略 `--use-local`。本阶段缓存与预测位于 `artifacts/study12`，按条件保存支持续跑。核验包括从预测复算全部指标，并对代表性条件重新训练和选样。
