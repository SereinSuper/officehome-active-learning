# SigLIP 2 固定标注对照与低预算域权重

对照复用第九阶段冻结 CLIP B/16 可靠性选样轨迹。两套原有 Office-Home 划分、三个目标域、三个种子共 18 个条件。每个配对共享源训练集、目标标注的 ID 与顺序、测试集及逻辑回归设置。原划分和第二划分共享图像。

第一项比较冻结 CLIP B/16 与 Google SigLIP 2 Base Patch16 224。按各自预处理提取归一化的图像表示，目标应用同样的 C=10 逻辑回归及源域、目标域 50:50 的样本总权重。在 65、130、260、520 四档上报告准确率和宏平均召回率。主结果是 520 张时剪贴画和三域等权平均准确率。候选扩展参考值为剪贴画 +3、三域平均 +2 个百分点。这个比较衡量换用整套冻结预训练表示的影响。

第二项固定 CLIP B/16，并以同样的标签比较当前 50:50 权重与一个预算相关的固定规则。目标域总权重为 `0.5 × min(预算/260, 1)`，源域权重为其余部分。两域内部对样本等权，所有样本权重之和保持为训练样本数，逻辑回归正则参数保持一致。在 65、130、195 张分别重新训练。0 张使用相同的源域分类器，260 张同为 50:50。用这五点计算 0–260 张的归一化预算曲线面积，重点报告 65 张时的表现。固定规则的参数在运行前写入协议。两项对照只训练分类头，沿用已有选样序列。新骨干或新权重对后续选样的反馈需要另做闭环实验。

模型使用官方固定版本 `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`。冻结模型仅加载视觉塔和池化头，FP16 推理，单位长度的 FP32 输出。使用默认官方预处理，不训练图像编码器。先用源域 256 张图验证并测速。当前版本代码以第九阶段的 CLIP 图像缓存作为基线，并逐条件重拟合分类头，核对其结果与归档一致。旧测试集已用于历史研究，本轮用于预先固定方案下的比较。

按仓库环境说明安装依赖，完成阶段 09 的 `prepare`。另外安装 `transformers==4.53.3`、`huggingface-hub==0.33.4`、`tokenizers==0.21.4`、`safetensors==0.5.3`。从 [Google 模型对应版本](https://huggingface.co/google/siglip2-base-patch16-224/tree/75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2) 下载 `model.safetensors`、`config.json` 和 `preprocessor_config.json` 至同一目录。程序核对固定 SHA256 和配置指纹。

```powershell
python studies/10_siglip_domain_weights/run.py backbone --model-dir D:\weights\siglip2 --use-local
python studies/10_siglip_domain_weights/run.py weights --use-local
python studies/10_siglip_domain_weights/run.py audit --use-local
```

新克隆可省略 `--use-local`，由默认 `artifacts` 读取缓存和清单。每个条件都会保存预测与预算点。大缓存和逐图预测保留在本地 `artifacts/study10`，验证后归档紧凑结果。
