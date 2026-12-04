# 第五组课程材料与复现入口

本目录汇总课程汇报材料，实验基准为提交 `03cba60`。本次归档不新增训练结果，也不改变历史实验协议。

## 文件

- `course_report.pdf`：8 页课程报告，覆盖问题、数据、基线、改进、结果、困难、局限、分工和参考文献。
- `course_presentation_contributions.pptx`：当前版，12 页主讲约 10 分钟，另有 4 页备份。按基线、迭代、提升、消融、工作量和创新边界展开，保留蓝白参考风格及可编辑图表。
- `course_presentation.pptx`：上一版 11 页 PPT，保留用于对照。
- `work_summary.md`：工作、提升、贡献及 885 条轨迹的统计口径。
- `course_report.md`：便于检索和修改的报告文字。
- `speaker_notes.md`：逐页提示及建议用时，合计 600 秒。
- `defense_questions.md`：答辩前需要掌握的问题与回答边界。
- `source/`：材料生成器及文字输入。修改文字后应重新检查分页和幻灯片布局。

第五组成员为 A、B、C、D。材料内分工是建议认领范围，实际个人贡献仍需成员确认；AI 协助情况已注明。

## 复现实验

从仓库根目录执行命令。首次克隆先依照[总复现说明](../../docs/reproduction.md)及根目录 [README](../../README.md)准备锁定环境、图像和预训练权重。原图、模型权重、特征缓存和逐图预测不随 Git 分发，只有报告阅读不需要这些资源。

按[第十一阶段](../../studies/11_siglip_active_learning/README.md)准备 Base 视觉和文本缓存，以及固定标注轨迹；按[第十二阶段](../../studies/12_siglip_followups/README.md)准备 So400m 配置及同标签特征。第十三阶段执行：

```powershell
python studies/13_so400m_active/run.py encode --model-dir D:\weights\siglip2-so400m
python studies/13_so400m_active/run.py propagation
python studies/13_so400m_active/run.py acquisition
python studies/13_so400m_active/run.py audit
python studies/13_so400m_active/report.py artifacts/study13
```

将示例权重路径换成实际路径；采用官方 Big Vision 归档时，给 `encode` 增加 `--vision-archive D:\weights\siglip2_so400m16_256.npz`。标准目录不需要 `--use-local`；使用旧机器资源配置时才添加该参数。完整说明及中断续跑方式见[第十三阶段说明](../../studies/13_so400m_active/README.md)。

审计需要本地生成的逐图预测。仓库中的历史审计记录是已有实验的证据，不能代替新机器上的重跑。本次材料整理未重新执行训练。PDF 已逐页渲染检查；PPT 已检查逐页渲染、包结构、表格和图表数据一致性，并通过 Artifact Tool 重新导入，未声称经过桌面 PowerPoint 打开验证。

## 重新生成材料

PDF 生成只读取已归档的指标和图，不需要 GPU。Windows 下使用 Microsoft YaHei 字体：

```powershell
python -m pip install reportlab openpyxl
cd reports/course_final/source
python build_report.py ../../..
python build_evidence.py ../../..
```

生成到 `source/output/`，包括报告 PDF、Markdown、旧报告数据 `deck_data.json`，以及当前 PPT 使用的 `presentation_evidence.json`。`build_evidence.py` 核对各阶段轨迹数量和 So400m 完整预算记录。PPT 生成器依赖 Codex 的 Artifact Tool 运行时和 presentations 技能辅助程序；普通 Python 环境无法单独运行它。先从 Codex 的 `load_workspace_dependencies` 获得已安装的实际目录，再设置：

```powershell
$env:COURSE_RUNTIME = '<运行时 dependencies 绝对目录>'
$env:COURSE_SKILL = '<presentations 技能绝对目录>'
$env:RUNTIME_NODE_MODULES = Join-Path $env:COURSE_RUNTIME 'node/node_modules'
$env:RUNTIME_NODE = Join-Path $env:COURSE_RUNTIME 'node/bin/node.exe'
& $env:RUNTIME_NODE build_deck.mjs
```

PPT 生成器调用运行时 Python 的 openpyxl，并使用技能中的结构、布局和原生图表验证器。输出成品到 `source/output/`，私有预览与检查中间文件到 `source/draft/`。验证器拒绝覆盖已有的最终 PPT；再次生成前，请将 `source/output/course_presentation_contributions.pptx` 移到备份位置。复查后再替换本目录的成品，避免误上传中间文件。阅读成品、运行机器学习实验均不依赖此排版运行时。
