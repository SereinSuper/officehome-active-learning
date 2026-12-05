# 第五组课程材料与复现入口

当前阅读入口：优先使用 [34 页研究报告 PDF](course_research_report.pdf) 或 [Word 版](course_research_report.docx)。以下旧材料继续保留，研究版的生成步骤见本文件对应章节。


本目录汇总课程汇报材料，实验基准为提交 `03cba60`。本次归档不新增训练结果，也不改变历史实验协议。

## 文件

- `course_research_report.pdf` / `.docx` / `.md`：当前 34 页研究报告，围绕方法动机、受控证据与解释组织。
- `research_report_manifest.json` / `research_report_checks.json`：研究版页数、文件哈希、正文一致性、目录与视觉检查。

- `course_report_full.pdf`：旧 29 页阶段记录，覆盖 13 阶段的动机、方案、参数、对照、结果、失败分析与下一步依据，另有贡献归因、工作量、环境复现、局限和证据索引。
- `course_report_full.md`：与旧阶段记录 PDF 同源生成的文字版。
- `course_report_full.docx`：旧阶段记录可编辑 Word 版；本机 Word 渲染为 29 页，含 27 个一级章节、28 个原生表格和 1 张内嵌曲线图。
- `word_report_checks.json`：Word 内容一致性、结构、目录与渲染检查记录。
- `full_report_manifest.json` / `full_report_checks.json`：实际页码、指标来源与文件结构检查记录。
- `course_report.pdf`：原 8 页精简报告，保留用于历史对照。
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

## 当前研究报告：阅读与重新生成

当前成品为 `course_research_report.pdf` 与 `course_research_report.docx`，本机 Word 导出均为 34 页。报告按研究问题组织，使用连贯论证解释动机、设计、结果与局限；`course_research_report.md` 是同源正文。旧 `course_report_full.*` 为 29 页阶段记录，保留作历史对照；其下方生成命令仅针对旧版。

研究版源稿为 `source/research_content.md`。准备程序读取第十三阶段 648 个指标点及各阶段轨迹归档，生成配对表格并核对 885 条正式轨迹；五幅新图由脚本绘制，另复用归档学习曲线。当前报告没有新增训练，也没有修改历史实验分数。

从仓库根目录运行。排版使用 Windows Microsoft YaHei；最终 PDF 由桌面 Microsoft Word 导出，从而与 Word 保持相同内容和分页。此材料生成过程不需要 GPU，也不依赖 Codex：

```powershell
python -m pip install matplotlib python-docx lxml pypdf pdfplumber
python reports/course_final/source/prepare_research_report.py . --out reports/course_final/source/research_output
python reports/course_final/source/build_research_docx.py . --source reports/course_final/source/research_output/course_research_report.md --out reports/course_final/source/research_output
$researchDoc = (Resolve-Path reports/course_final/source/research_output/course_research_report.docx).Path
$researchPdf = Join-Path (Resolve-Path reports/course_final/source/research_output).Path 'course_research_report.pdf'
& reports/course_final/source/render_full_report_word.ps1 -DocumentPath $researchDoc -PdfPath $researchPdf
python reports/course_final/source/verify_research_report.py reports/course_final/source/research_output
```

`prepare_research_report.py` 可传 `--date YYYY-MM-DD` 修改材料修订日期。Python 可生成正文和 DOCX；上面的自动字段更新与 PDF 导出需要 Windows 桌面 Word。也可在 Word 中手工更新整个目录、保存并导出 PDF，再运行检查程序。重复导出前关闭占用输出 PDF 的阅读器；不同字体或 Word 版本可能改变分页。

验证程序核对 634 个当前正文／表格文本块、原生表格和图数、证据链接、关键数字、目录实际页码及 PDF 页边界。修改源稿后，应按实际结构更新检查预期，并将最终 PDF 全部渲染、逐页检查。当前发布的 34 页已完成该检查，记录见 `research_report_checks.json`；PDF 直接导出自正式 DOCX。正文、公式和表格可编辑，图以高分辨率图片嵌入。历史 PPT 本轮未改动。

## 重新生成旧 29 页阶段记录

在普通 Python 环境中即可生成，不依赖 Codex 或 GPU。默认使用 Windows 的 Microsoft YaHei；其他系统可通过 `--font` 指定包含中文字形的 TrueType 字体或字体集合。文字源为 `source/full_report_content.md`，So400m 表格与轨迹数量从归档 JSON 读取并核对。

```powershell
python -m pip install reportlab pypdf pdfplumber
cd reports/course_final/source
python build_full_report.py ../../.. --out output
python verify_full_report.py output
```

输出为 `source/output/course_report_full.pdf`、同名 Markdown、manifest 和 checks。修改文字后可传 `--date YYYY-MM-DD` 设置材料修订日期，它不代表实验运行日期。检查脚本核对 13 阶段、关键数字、书签页码、链接和文本边界；仍需用 Poppler 的 `pdftoppm` 将全部页面渲染后逐页检查，再替换本目录正式成品。本次发布已完成全部 29 页的渲染检查。

本次扩写未新增训练，885 条正式轨迹沿用既有归档。历史 8 页报告、PPT 和实验结果继续保留。

## 重新生成旧阶段记录 Word 版

Word 生成器读取已归档的 `course_report_full.md`，正文与表格内容不另写一份。先从仓库根目录执行：

```powershell
python -m pip install python-docx
cd reports/course_final/source
python build_full_report_docx.py ../../.. --out output
```

输出为 `source/output/course_report_full.docx`。生成后的自动目录需要由 Word 更新；打开后更新整个目录和页码再保存。安装桌面 Microsoft Word 的 Windows 机器还可用以下脚本在后台更新字段并导出排版检查 PDF：

```powershell
$wordReport = (Resolve-Path output/course_report_full.docx).Path
$previewPdf = Join-Path (Resolve-Path output).Path 'word_preview.pdf'
.\render_full_report_word.ps1 -DocumentPath $wordReport -PdfPath $previewPdf
```

脚本只处理传入文档，更新目录及页码后保存，并将预览 PDF 写到指定位置。本次成品已用本机 Word 实际打开、更新字段、导出预览并逐页检查。不同字体或 Word 版本可能改变分页，修改内容后应重新更新目录。曲线图以图片嵌入，正文和表格为原生可编辑对象；预览中间文件不随仓库发布。

## 重新生成原精简报告与 PPT 材料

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
