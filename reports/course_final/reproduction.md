# 第五组课程材料与复现入口

最终研究报告提供 [PDF](course_research_report.pdf)、[可编辑 Word](course_research_report.docx) 和 [Markdown](course_research_report.md)。旧版报告和 PPT 可从 [Git 历史归档](https://github.com/SereinSuper/officehome-active-learning/tree/8573b9a2c58552ef2039a3eeaaad5ef78a1c1a74/reports) 查阅。

本目录汇总课程汇报材料，实验基准为提交 `03cba60`。本版加入已完成的高预算补充对照，沿用历史独立测试划分。

## 文件

- `course_research_report.pdf` / `.docx` / `.md`：当前 29 页研究报告，含证据总览、关键迭代、两项低预算改进、高预算对照和四人技术分工。
- `research_report_manifest.json` / `research_report_checks.json`：研究版页数、文件哈希、正文一致性、目录与视觉检查。
- `course_presentation_contributions.pptx`：提交版共 16 页。12 页主讲约 9 分 30 秒，预留 30 秒机动。三页备查供提问时使用，最后一页列参考文献。方法示意图、数据表和结果曲线可编辑。
- `work_summary.md`：工作、提升、贡献及 885 条轨迹的统计口径。
- `speaker_notes.md`：逐页提示和时间安排，正式讲述合计 570 秒。
- `defense_questions.md`：答辩前需要掌握的问题与回答边界。
- `source/`：材料生成器及文字输入。修改文字后应重新检查分页和幻灯片布局。

第五组成员为 A、B、C、D。四项技术职责和 AI 协助情况见报告。

## 复现实验

从仓库根目录执行命令。首次克隆先依照[总复现说明](../../docs/reproduction.md)及根目录 [README](../../README.md)准备锁定环境、图像和预训练权重。完整图像数据集、模型权重、特征缓存和逐图预测需另行准备。PPT 使用 Office-Home 图像样例解释域差异和伪标签筛选。样例路径见讲者备注。

按[第十一阶段](../../studies/11_siglip_active_learning/README.md)准备 Base 视觉和文本缓存，以及固定标注轨迹；按[第十二阶段](../../studies/12_siglip_followups/README.md)准备 So400m 配置及同标签特征。第十三阶段执行：

```powershell
python studies/13_so400m_active/run.py encode --model-dir D:\weights\siglip2-so400m
python studies/13_so400m_active/run.py propagation
python studies/13_so400m_active/run.py acquisition
python studies/13_so400m_active/run.py audit
python studies/13_so400m_active/report.py artifacts/study13
```

将示例权重路径换成实际路径；采用官方 Big Vision 归档时，给 `encode` 增加 `--vision-archive D:\weights\siglip2_so400m16_256.npz`。标准目录不需要 `--use-local`；使用旧机器资源配置时才添加该参数。完整说明及中断续跑方式见[第十三阶段说明](../../studies/13_so400m_active/README.md)。

如需重跑 780、1,040、1,300、1,560 张及全量候选图对照，见[高预算补充实验](../../studies/high_budget/README.md)，其中提供原始指标 CSV、两轮运行入口和本地复算步骤。

审计需要本地生成的逐图预测。仓库中的历史审计记录是已有实验的证据，不能代替新机器上的重跑。本次材料整理未重新执行训练。PDF 已逐页渲染检查；PPT 已在桌面 PowerPoint 中打开并逐页导出检查，也通过包结构、图表数据和 Artifact Tool 重新导入检查。

## 当前研究报告：阅读与重新生成

当前成品为 `course_research_report.pdf` 与 `course_research_report.docx`，本机 Word 导出均为 29 页。报告按研究问题组织，使用连贯论证解释动机、设计、结果与局限；`course_research_report.md` 是同源正文。Word 和 PDF 取消页眉、页脚和页面页码，正文使用首行缩进 2 字符的段落样式。

研究版源稿为 `source/research_content.md`。准备程序读取第十三阶段 648 个指标点及各阶段轨迹归档，生成配对表格并核对 885 条正式轨迹；七幅图由脚本绘制，另复用归档学习曲线。高预算表和分域曲线读取[补充实验记录](source/high_budget_evidence.json)，其中包含各划分、域、种子和标签预算的指标、全量设置及原始记录哈希。

从仓库根目录运行。排版使用 Windows Microsoft YaHei；最终 PDF 由桌面 Microsoft Word 导出，从而与 Word 保持相同内容和分页。此材料生成过程不需要 GPU，也不依赖 Codex：

```powershell
python -m pip install matplotlib python-docx lxml pypdf pdfplumber
python reports/course_final/source/prepare_research_report.py . --out reports/course_final/source/output/research --date 2026-12-11
python reports/course_final/source/build_research_docx.py . --source reports/course_final/source/output/research/course_research_report.md --out reports/course_final/source/output/research
$researchDoc = (Resolve-Path reports/course_final/source/output/research/course_research_report.docx).Path
$researchPdf = Join-Path (Resolve-Path reports/course_final/source/output/research).Path 'course_research_report.pdf'
& reports/course_final/source/render_full_report_word.ps1 -DocumentPath $researchDoc -PdfPath $researchPdf
python reports/course_final/source/verify_research_report.py reports/course_final/source/output/research
```

`prepare_research_report.py` 可传 `--date YYYY-MM-DD` 修改材料修订日期。Python 可生成正文和 DOCX；上面的自动字段更新与 PDF 导出需要 Windows 桌面 Word。也可在 Word 中手工更新整个目录、保存并导出 PDF，再运行检查程序。重复导出前关闭占用输出 PDF 的阅读器；不同字体或 Word 版本可能改变分页。

验证程序核对 640 个正文和表格文本块，并检查证据链接、关键数字、目录页码、版式和 PDF 页边界。证据总览、数据划分、近邻传播主结果和高预算对照各自完整呈现在同一页内。修改源稿后，应按实际结构更新检查预期，并将最终 PDF 全部渲染、逐页检查。当前版的 29 页已完成该检查，记录见 `research_report_checks.json`；PDF 直接导出自正式 DOCX。正文、公式和表格可编辑，图以高分辨率图片嵌入。

## 重新生成答辩 PPT

先根据归档指标生成图表数据，并在本地准备 Office-Home 图像。此步骤不需要 GPU。

```powershell
python -m pip install openpyxl
cd reports/course_final/source
python build_evidence.py ../../..
```

图表数据生成在 `source/output/presentation_evidence.json`。`build_evidence.py` 核对各阶段轨迹数量和 So400m 完整预算记录。PPT 生成器依赖 Codex 的 Artifact Tool 运行时和 presentations 技能辅助程序；普通 Python 环境无法单独运行它。先从 Codex 的 `load_workspace_dependencies` 获得已安装的实际目录，再设置：

```powershell
$env:COURSE_RUNTIME = '<运行时 dependencies 绝对目录>'
$env:COURSE_SKILL = '<presentations 技能绝对目录>'
$env:COURSE_IMAGES = '<Office-Home 解压后包含 Product、Real_World、Clipart 和 Art 的目录>'
$env:RUNTIME_NODE_MODULES = Join-Path $env:COURSE_RUNTIME 'node/node_modules'
$env:RUNTIME_NODE = Join-Path $env:COURSE_RUNTIME 'node/bin/node.exe'
& $env:RUNTIME_NODE build_deck.mjs
```

PPT 生成器调用运行时 Python 的 openpyxl，并使用技能中的结构、布局和原生图表验证器。输出成品到 `source/output/`，私有预览与检查中间文件到 `source/draft/`。验证器拒绝覆盖已有的最终 PPT；再次生成前，请将 `source/output/course_presentation_contributions.pptx` 移到备份位置。复查后再替换本目录的成品，避免误上传中间文件。阅读成品、运行机器学习实验均不依赖此排版运行时。
