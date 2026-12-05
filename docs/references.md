# 数据与方法来源

- Office-Home：Venkateswara et al., CVPR 2017. https://www.hemanthdv.org/officeHomeDataset.html
- Torchvision ResNet-18： https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html
- Core-Set Active Learning： https://arxiv.org/abs/1708.00489
- BADGE：Ash et al., ICLR 2020. https://arxiv.org/abs/1906.03671
- CLIP： https://arxiv.org/abs/2103.00020 ，官方代码 https://github.com/openai/CLIP
- LoRA： https://arxiv.org/abs/2106.09685
- SigLIP 2：Tschannen et al., 2025. https://arxiv.org/abs/2502.14786
- TypiClust / Active Learning on a Budget：Hacohen et al., ICML 2022. https://proceedings.mlr.press/v162/hacohen22a.html （本项目只借鉴低预算代表性选样思想，不声称完整复现）

CLIP代码固定到d05afc436d78f1c48dc0dbf8e5980a9d471f35f6，由依赖安装获取。本仓库未重新分发原始Office-Home图片或预训练权重；数据下载来源与校验记录保留在阶段结果中。第三方数据、软件和模型适用其各自授权，本仓库不代替这些授权。
