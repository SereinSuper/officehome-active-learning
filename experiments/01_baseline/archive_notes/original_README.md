# Office-Home 跨域主动学习课程项目

## 研究问题

已有带标签的商品图时，怎样选择少量实拍图或剪贴画标注，使同一识别模型取得更好的目标域表现？

基准模型采用ImageNet预训练ResNet-18的固定特征与自己训练的65类线性分类器。以随机补标为基线，比较熵选样、多样性、组合选样及加入20%外观探索的组合策略。

当前结果和结论以运行生成的实验报告及results/summary.json为准。

## 本机实测结果

正式比较和消融均已完成。以下为520张新增目标域标签、三个运行种子的平均测试准确率。

| 方法 | 实拍域 | 剪贴画域 |
|---|---|---|
| 随机补标 | 75.30% | 51.78% |
| 不确定性 | 76.52% | 50.61% |
| 多样性 | 74.68% | 50.06% |
| 不确定性＋多样性 | 76.33% | 50.53% |
| 组合＋20%外观探索 | 76.45% | 51.04% |

主方法20%探索相对随机补标在两个域分别变化+1.15、−0.74个百分点。实拍域中，40%外观探索为77.48%，20%随机探索为77.25%。完整预算曲线、标准差和消融在报告与CSV中保留。

事后诊断发现覆盖范围扩大、批内相似度下降，但按0.8置信度阈值，探索策略没有选中池中的少量高置信度错误，原始盲区捕获假设未得到支持。

36组运行共324个预算点全部从保存预测独立复算。另一次训练的测试概率与原始保存结果完全一致，八轮随机选样也逐批复现通过，见results/reproducibility_check.json。

## 数据与引用

- 数据描述采用[Office-Home官网](https://www.hemanthdv.org/officeHomeDataset.html)，原始论文为Venkateswara等人的CVPR 2017论文。
- 图片从[公开ZIP镜像](https://huggingface.co/datasets/Kellter/OfficeHomeDataset)获取，下载脚本保存来源和压缩包SHA256。原始图片单独存放在工作数据目录。
- 特征提取采用[Torchvision ResNet-18预训练权重](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)。
- 距离覆盖参考[Core-Set Active Learning](https://arxiv.org/abs/1708.00489)，信息量与多样性结合参考[Diverse mini-batch Active Learning](https://arxiv.org/abs/1901.05954)。

M2和M3是本项目按相关思想编写的实现，M4增加固定比例的全池覆盖探索。准确实现见strategies.py，实验报告说明适用范围与局限。

## 环境与安装

在项目目录中创建独立Python环境。原始运行环境与完整版本记录保存于results/frozen_config.json和environment.txt。

本机已配置的环境位于../../work/officehome_env。例如，可用../../work/officehome_env/Scripts/python.exe替换下方命令中的python，直接使用本次实验环境。

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

原始机器使用RTX 3060 Laptop 6 GB。程序自动选择CUDA或CPU，结果的数值与耗时可能随硬件、库版本而变化。

## 从数据到报告

激活环境后，在本目录按顺序执行。默认将原图和特征存到项目外的工作目录，results保存可审计的实验记录。

```powershell
python download_data.py --data-dir ../../work/officehome_data
python prepare.py --data-root ../../work/officehome_data/images --cache ../../work/officehome_cache
python experiment.py --cache ../../work/officehome_cache --output results
python analyze.py --cache ../../work/officehome_cache --results results --images ../../work/officehome_data/images
python diagnose.py --cache ../../work/officehome_cache --results results
python make_deliverables.py --results results --output .
```

也可以运行run_all.ps1。数据和特征路径可用其DataDir、CacheDir参数指定。首次执行需要下载约1.1 GB原图和约45 MB预训练权重。

若要在已有结果之外独立复跑，可给experiment.py指定一个新的输出目录，例如results_reproduction，再让分析和材料生成读取同一目录。固定配置和已经完成的预算点可复用，部分完成的运行从保存状态继续。

make_deliverables.py支持可选的--team team.json，内容为group与四个members。四位真实姓名和真实分工应在提交前据实际参与情况填写。

## 文件作用

| 文件 | 作用 |
|---|---|
| download_data.py | 断点下载、压缩包完整性检查、来源记录与安全解压 |
| prepare.py | SHA256去重、固定分层划分、预训练特征缓存 |
| strategies.py | 只能访问特征与当前预测的选样算法 |
| experiment.py | 源域验证调参、冻结协议、逐轮标注与训练、中断恢复 |
| analyze.py | 独立指标复核、统计汇总、曲线与案例生成 |
| diagnose.py | 预设实验完成后重放池预测，核对类别覆盖和盲区假设 |
| make_deliverables.py | 从真实结果生成PDF报告、PPTX与讲稿 |
| render_slides.py | 通过本机PowerPoint导出汇报PDF与逐页预览 |
| results/runs | 每轮选样ID、揭示标签、模型参数和测试概率 |
| results/budget_metrics.csv | 逐预算均值、标准差和宏平均召回率 |
| results/summary.json | 汇总、配对差异、消融和独立复核结果 |

## 关键实验设置

商品图按90%训练、10%验证划分；目标域各80%作待标注池、20%作测试，划分种子固定为20261129。正式比较使用11、22、33三个配对运行种子。

每轮新增65张标签，共八轮，最大新增目标标注预算520张。源域训练和验证标签的成本单独报告。每轮重训时，源域平均交叉熵与累计已标注目标域平均交叉熵各占一半。

训练参数只由商品图验证集确定。五种方法共享特征、参数、划分和预算。测试预测按冻结协议保存，统一分析在预设实验全部完成后进行。

主比较覆盖Product→Real、Product→Clipart。探索比例40%和20%随机探索在Real方向补充，0%和20%覆盖探索复用主比较。

render_slides.py是可选的Windows导出步骤，需要本机安装PowerPoint及pywin32。项目已附上导出的汇报PDF，常规run_all流程生成可编辑PPTX。

## AI协助与小组分工

代码、运行和报告初稿由AI代理协助完成。报告中的成员A～D是建议认领与复核职责，真实提交时按实际工作记录填写。成员需要理解自己负责的算法、训练流程和评价结果。
