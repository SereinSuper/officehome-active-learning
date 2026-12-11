import fs from 'node:fs/promises';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';

const runtime = process.env.COURSE_RUNTIME;
const skill = process.env.COURSE_SKILL;
const { Presentation, PresentationFile, FileBlob } = await import(pathToFileURL(path.join(runtime, 'node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const { defineLayoutSlot, fillLayoutSlot } = await import(pathToFileURL(path.join(skill, 'container_tools/native_layout_slots.mjs')).href);
const { applyPresentationChartFont, finalizePresentation, makeSpeakerNotesParagraphs } = await import(pathToFileURL(path.join(skill, 'container_tools/artifact_tool_utils.mjs')).href);
const sourceDir = path.dirname(fileURLToPath(import.meta.url));
const out = path.resolve('output');
const draft = path.resolve('draft');
await Promise.all([fs.mkdir(out, { recursive: true }), fs.mkdir(draft, { recursive: true })]);
const evidence = JSON.parse(await fs.readFile(path.join(out, 'presentation_evidence.json'), 'utf8'));
const highBudget = JSON.parse(await fs.readFile(path.join(sourceDir, 'high_budget_evidence.json'), 'utf8'));

const font = 'Microsoft YaHei';
const ink = '#142C44', muted = '#496277', blue = '#165A8A', teal = '#08786D';
const warm = '#A45424', paper = '#F8FAFC', pale = '#E4EEF5', mint = '#DDF1EB';
const white = '#FFFFFF', line = '#B7CADA';
const deck = Presentation.create({ slideSize: { width: 1280, height: 720 } });
deck.theme.defaultFont = font;
const master = deck.masters.add('Academic');
const layout = deck.layouts.add('Research');
layout.setParentLayoutId(master.id);
const titleSlot = defineLayoutSlot(layout, {
  name: 'Title', type: 'title', index: 0,
  position: { left: 62, top: 50, width: 1156, height: 65 },
  style: { typeface: font, fontSize: '32pt', bold: true, color: ink },
});
const notes = [];
const project = 'https://github.com/SereinSuper/officehome-active-learning/blob/main/';
const links = {
  dataset: 'https://www.hemanthdv.org/officeHomeDataset.html',
  resnet: 'https://arxiv.org/abs/1512.03385', clip: 'https://arxiv.org/abs/2103.00020',
  siglip: 'https://arxiv.org/abs/2502.14786', lora: 'https://arxiv.org/abs/2106.09685',
  badge: 'https://arxiv.org/abs/1906.03671', coreset: 'https://arxiv.org/abs/1708.00489',
  graph: 'https://proceedings.neurips.cc/paper_files/paper/2003/hash/87682805257e619d49b8e0dfdc14affa-Abstract.html',
};
const p = x => project + x;
const report = p('reports/course_final/course_research_report.md');
const stage = n => p(`studies/${n}/results/REPORT.md`);
const latest = stage('13_so400m_active');
const baseline = p('experiments/01_baseline/archive_notes/report.md');
const history = p('docs/cumulative_accuracy_summary.md');
const highBudgetSource = p('reports/course_final/source/high_budget_evidence.json');
const sampleRoot = process.env.COURSE_IMAGES;

function shape(slide, geometry, x, y, w, h, fill, stroke = 'none', sw = 0, name = 'Diagram shape') {
  return slide.shapes.add({ name, geometry, position: { left: x, top: y, width: w, height: h },
    fill, line: { style: 'solid', fill: stroke, width: sw } });
}
function text(slide, value, x, y, w, h, size, opt = {}) {
  const s = shape(slide, 'textbox', x, y, w, h, 'none', 'none', 0, opt.name ?? 'Text');
  s.text = value;
  s.text.style = { typeface: font, fontSize: `${size}pt`, color: opt.color ?? ink,
    bold: opt.bold ?? false, italic: opt.italic ?? false, alignment: opt.align ?? 'left',
    verticalAlignment: 'middle', insets: { left: 0, right: 0, top: 0, bottom: 0 } };
  return s;
}
function rect(slide, x, y, w, h, fill, stroke, sw) {
  return shape(slide, 'rect', x, y, w, h, fill, stroke, sw);
}
function dot(slide, x, y, d, fill, stroke, sw) {
  return shape(slide, 'ellipse', x - d / 2, y - d / 2, d, d, fill, stroke, sw);
}
function arrow(slide, x, y, w = 36, color = blue, geometry = 'rightArrow') {
  return shape(slide, geometry, x, y, w, 17, color, 'none', 0, 'Process arrow');
}
function heading(slide, value, x, y, w, color = ink, size = 21) {
  text(slide, value, x, y, w, 38, size, { color, bold: true, name: 'Panel heading' });
}
function takeaway(slide, value, y = 597, color = teal) {
  rect(slide, 63, y + 3, 4, 39, color);
  text(slide, value, 83, y, 1123, 46, 18, { color, bold: true });
}
function source(slide, value) {
  text(slide, value, 63, 665, 1145, 30, 11, { color: muted, italic: true });
}
function resultTable(slide, values, widths, x, y, rowHeight) {
  const columns = widths.length;
  const table = slide.tables.add({
    rows: values.length, columns, left: x, top: y,
    width: widths.reduce((sum, w) => sum + w, 0), height: rowHeight * values.length,
    columnWidths: widths, values,
  });
  table.styleOptions = { headerRow: false, bandedRows: false, firstColumn: false };
  table.borders.assign({ style: 'solid', width: 1, fill: '#D9E4EC' });
  for (let r = 0; r < values.length; r++) {
    table.rows[r].height = rowHeight;
    for (let c = 0; c < columns; c++) {
      const cell = table.getCell(r, c);
      cell.fill = r === 0 ? ink : r % 2 ? white : pale;
      cell.text.style = { typeface: font, fontSize: '17pt', verticalAlignment: 'middle',
        alignment: c === 0 ? 'left' : 'center', color: r === 0 ? white : ink, bold: r === 0 };
    }
  }
}
async function sample(slide, domain, file, x, y, width, height) {
  const bytes = await fs.readFile(path.join(sampleRoot, domain, 'Mug', file));
  slide.images.add({ blob: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
    contentType: 'image/jpeg', alt: `Office-Home ${domain} Mug ${file}`, fit: 'contain',
    position: { left: x, top: y, width, height } });
}
function record(slide, title, duration, cue, sources, kind = '主讲') {
  const time = duration ? `建议用时 ${duration} 秒。` : '';
  slide.speakerNotes.text = makeSpeakerNotesParagraphs({ cues: [time + cue], sources });
  notes.push({ title, duration, cue, sources, kind });
}
function slide(title, subtitle, duration, cue, sources, kind) {
  const s = deck.slides.add({ layoutId: layout.id });
  s.background.fill = paper;
  fillLayoutSlot(s, titleSlot, title);
  if (subtitle) text(s, subtitle, 63, 116, 1154, 44, 17, { color: muted, name: 'Subtitle' });
  record(s, title, duration, cue, sources, kind);
  return s;
}
function cup(slide, x, y, scale, variant) {
  const [body, border, handle, trim] = variant;
  shape(slide, 'ellipse', x + 105 * scale, y + 24 * scale, 52 * scale, 64 * scale, 'none', handle, 7 * scale, 'Cup handle');
  shape(slide, 'roundRect', x, y, 118 * scale, 110 * scale, body, border, 2 * scale, 'Cup body');
  if (trim) rect(slide, x + 21 * scale, y + 52 * scale, 74 * scale, 9 * scale, trim);
}

// Cover: one editable cross-domain illustration.
let s = deck.slides.add();
s.background.fill = ink;
rect(s, 746, 0, 534, 720, '#EAF3F7');
text(s, '第五组  机器学习课程项目', 64, 65, 670, 42, 17, { color: '#B9D4E8' });
text(s, '有限标注下的\n跨域图像识别', 62, 179, 664, 184, 48, { bold: true, color: white, name: 'Title' });
text(s, '已有商品图标签，怎样识别新风格图像？', 66, 408, 660, 61, 20, { color: '#D1E8F0', name: 'Subtitle' });
text(s, '成员 A、B、C、D', 66, 610, 660, 40, 16, { color: '#B9D4E8' });
rect(s, 883, 130, 262, 282, '#CBDCE8');
rect(s, 849, 164, 262, 282, '#F3C89C');
rect(s, 815, 198, 262, 282, white);
cup(s, 860, 250, 1.18, ['#126A93', '#126A93', '#126A93', '#83C1D2']);
text(s, '同一类别，不同风格', 784, 533, 458, 48, 21, { color: ink, bold: true, align: 'center' });
record(s, '有限标注下的跨域图像识别', 15,
  '用杯子引入问题。商品库已经有标签，到了实拍图和剪贴画，视觉线索变了。我们想知道少量标注该选给哪些图，以及训练怎么充分利用它们。封面为概念示意。', [report, links.dataset]);

s = slide('同样是杯子，换一种风格还能认出来吗', '四张 Office-Home 实例都属于 Mug 类，来源和风格各不相同', 20,
  '请观众看杯把和杯口的线索。商品图背景相对干净，实拍图受光照与背景影响，剪贴画弱化纹理，艺术图可能改变轮廓。四图来自 Product/Mug/00001.jpg、Real_World/Mug/00004.jpg、Clipart/Mug/00001.jpg、Art/Mug/00002.jpg。', [links.dataset, report]);
const domains = [
  ['商品图', '已知源域标签', 'Product', '00001.jpg'],
  ['实拍图', '背景与光照变化', 'Real_World', '00004.jpg'],
  ['剪贴画', '纹理简化', 'Clipart', '00001.jpg'],
  ['艺术图', '形状与比例变化', 'Art', '00002.jpg'],
];
for (const [i, [name, desc, domain, file]] of domains.entries()) {
  const x = 63 + i * 290;
  rect(s, x, 210, 265, 211, white, line, 1);
  await sample(s, domain, file, x + 10, 222, 245, 187);
  heading(s, name, x, 438, 260, i === 0 ? blue : ink);
  text(s, desc, x, 487, 260, 41, 17, { color: muted });
}
takeaway(s, '研究问题是在少量新标签下，让商品图模型适应这些风格');
source(s, '图片来源为 Office-Home 数据集 Mug 类。域名与原文件见讲者备注。');

s = slide('从哪里选图，又用哪些图评分', 'Office-Home 包含 65 类物体，去除完全重复文件后共 15,176 张', 25,
  '只讲剪贴画一行。程序从 3,401 张候选图中选样，每次只揭示选中的 65 张标签。851 张测试图始终独立，只用于评分。实拍图和艺术图照此分别开展实验。', [report, links.dataset]);
resultTable(s, [
  ['图像域', '训练或候选池', '保留或测试'],
  ['商品图', '3,849', '428'],
  ['实拍图', '3,472', '869'],
  ['剪贴画', '3,401', '851'],
  ['艺术图', '1,844', '462'],
], [220, 215, 181], 63, 206, 61);
heading(s, '以剪贴画为例', 735, 215, 455, blue, 22);
text(s, '每轮揭示 65 张候选图的类别\n8 轮累计 520 张真实标签', 735, 280, 472, 107, 19);
text(s, '候选池用于选样和训练。\n测试集只用于评分。', 735, 411, 475, 98, 19, { color: muted });
source(s, '项目去重版。表中为原始划分，后期增加第二套划分作可靠性检验。');

s = slide('模型如何决定下一批标注哪些图', '冻结 ResNet-18 负责提取特征，分类器根据已有标签学习', 45,
  '冻结表示是先缓存图像向量，每轮只拟合分类头。组合选样先找预测概率最分散的 325 个候选，再用特征距离挑出覆盖更广的 65 张。随机、仅熵和仅覆盖为基础对照。首批共享随机标签，后来各组按各自规则查询。', [baseline, links.resnet, links.coreset]);
const steps = [['预测候选池','给每张图输出\n类别概率'],['组合选样','先取 325 张高熵图\n按特征距离挑 65 张'],['揭示 65 张标签','用已有数据集答案\n模拟人工标注'],['重训分类头','用源域与累积标签\n更新下一轮预测']];
steps.forEach(([name, desc], i) => {
  const x = 63 + i * 291;
  rect(s, x, 224, 251, 177, i === 2 ? mint : pale);
  heading(s, name, x + 16, 247, 219, i === 2 ? teal : blue, 19);
  text(s, desc, x + 16, 306, 221, 65, 16, { color: muted });
  if (i < 3) arrow(s, x + 258, 303, 24);
});
rect(s, 188, 454, 895, 2, blue);
rect(s, 1082, 402, 2, 53, blue);
rect(s, 188, 414, 2, 40, blue);
shape(s, 'upArrow', 180, 403, 17, 23, blue, 'none', 0, 'Feedback arrow');
text(s, '首批共享随机样本，之后按更新后的预测选样', 245, 479, 790, 35, 17, { color: blue, align: 'center' });
takeaway(s, '初版用满 520 张时，剪贴画 50.53%，实拍图 76.33%');
source(s, '冻结 ResNet-18＋组合选样。原始划分，各目标域结果分别计算。');

s = slide('选样与微调结果怎样改变研究方向', '从 ResNet 基线出发，先检查表示与查询，再处理低预算训练', 30,
  '起初希望补充覆盖就能找到盲区，实际只改变了样本分布，准确率的收益依域而变。部分微调和冻结 CLIP 提供了更清楚的表示证据。再试图用文本教师补选样，并测试 LoRA。更深 LoRA 在新种子的确认提升只有 0.85 点，未达到预设 1 点门槛，后续改用强冻结表示，再考察低预算训练。', [baseline, p('experiments/04_semantic_exploration/archive_notes/report.md'), p('studies/07_training_capacity/results/report/report.md'), report]);
const decisions = [
  ['首批在实拍域从覆盖 38 类增至 42 类', '探索提高了覆盖，准确率收益仍随域和预算变化'],
  ['更深 LoRA 的验证收益由 +3.10 点回落至 +0.85 点', '更换种子后低于预设的 1 点门槛，于是转向更强的预训练特征'],
  ['更强表示缩小了选样差异', '固定已选标签，检验早期权重和未标注邻居能否改善训练'],
];
rect(s, 76, 207, 3, 333, line);
decisions.forEach(([observation, action], i) => {
  const y = 204 + 116 * i;
  dot(s, 78, y + 19, 13, i === 2 ? teal : blue);
  heading(s, observation, 105, y, 1072, i === 2 ? teal : ink, 20);
  text(s, action, 105, y + 42, 1085, 43, 18, { color: muted });
});
takeaway(s, '13 个迭代阶段，885 条正式主动学习轨迹');
source(s, '轨迹含方法对照、不同划分和随机种子。固定标签消融另计。');

s = slide('固定标签以后，表示升级仍然有效', 'CLIP B/16 与 SigLIP 2 Base 使用同一批图像标签和同样的分类器设置', 40,
  '同一个选样方法换了编码器也可能选到不同样本。这里先锁定查询 ID，两组分别对同一组图像提取向量，再训练相同设置的逻辑回归。两划分和三域三种子中，520 张预算下三域平均从 83.95% 到 93.41%，差值由未舍入值计算。它支持完整表示配置的收益。', [stage('10_siglip_domain_weights'), links.clip, links.siglip]);
heading(s, '同一批 520 张目标标签', 63, 238, 374, blue, 22);
text(s, '候选图像和标签 ID 固定\n两组共用训练及测试划分', 63, 299, 350, 84, 17, { color: muted });
arrow(s, 402, 316, 39);
rect(s, 476, 206, 1, 253, line);
heading(s, '冻结 CLIP B/16', 510, 215, 590, ink);
heading(s, '冻结 SigLIP 2 Base', 510, 344, 590, teal);
text(s, '83.95%', 914, 200, 280, 65, 35, { bold: true, align: 'right', color: ink });
text(s, '93.41%', 914, 328, 280, 65, 35, { bold: true, align: 'right', color: teal });
rect(s, 510, 298, 684, 1, line);
text(s, '目标三域平均测试准确率', 737, 422, 457, 37, 16, { color: muted, align: 'right' });
takeaway(s, '更换表示后提高 9.47 个百分点');
source(s, 'Office-Home 两划分、三目标域、三种子，同标签配对。差值按舍入前数据计算。');

s = slide('文本教师能帮我们发现哪些图值得问', '教师比较图像和各类别名称的相似度，分类器从已标注图像学习', 35,
  '以杯子和碗解释为什么两套判断相差大时值得核实。自适应配额按符合条件的候选所占比例计算。加上置信度和邻域支持要求之后，合格候选很少。艺术图 120 个查询轮次中有 61 轮没有探索，这支持筛选过严的解释。', [p('experiments/04_semantic_exploration/archive_notes/report.md'), p('experiments/06_reliable_active_learning/RESULTS.md'), latest, links.badge]);
rect(s, 63, 206, 300, 303, pale);
cup(s, 128, 260, 1.10, ['#FCF2E4', '#A45424', '#A45424', '#E0A575']);
text(s, '一幅难判的剪贴画', 81, 435, 267, 39, 17, { align: 'center', color: blue });
arrow(s, 387, 341, 30);
heading(s, '图像分类器', 447, 211, 333, ink);
text(s, '更像“碗”', 447, 260, 333, 42, 20, { color: muted });
heading(s, '文本教师', 447, 358, 333, ink);
text(s, '更像“杯子”', 447, 406, 333, 42, 20, { color: muted });
rect(s, 785, 213, 1, 270, line);
heading(s, '给分歧留出查询机会', 823, 244, 382, teal, 20);
text(s, '如果双方判断差别大，\n且教师有足够可信度，\n就优先考虑揭示真值。', 823, 312, 384, 128, 18, { color: muted });
takeaway(s, '自适应门控在艺术域的 120 个查询轮次中有 61 轮未探索');
source(s, '决策示意。门控结果来自第四阶段，可靠性对照见第六和第十三阶段。');

s = slide('渐进权重让少量目标标签逐步发挥作用', '起初只有 65 张目标图带标签，源域已有 3,849 张训练图', 60,
  '损失衡量模型的预测错误。两域各算平均损失，再按图中的比例相加。若各给一半，平均每张目标图在损失中的权重约是每张源图的 59 倍，首批标签偶然集中在少数类别时影响可能过大。目标权重从 12.5% 起步，随标注预算逐步增大，到 260 张达到 50%。固定骨干和 65 张标签，只改权重再训练，三域平均上升 4.18 个百分点。', [stage('10_siglip_domain_weights'), stage('11_siglip_active_learning')]);
const barX = 310, barWidth = 651;
const weightRows = [['恒定权重，65 张', .5], ['渐进权重，65 张', .125], ['渐进权重，130 张', .25], ['渐进权重，260 张', .5]];
rect(s, 311, 208, 15, 15, '#A5BECE');
text(s, '源域总权重', 336, 200, 187, 33, 15, { color: muted });
rect(s, 513, 208, 15, 15, teal);
text(s, '目标域总权重', 538, 200, 211, 33, 15, { color: muted });
weightRows.forEach(([caption, q], i) => {
  const y = 243 + 52 * i;
  const sourceWidth = barWidth * (1 - q);
  text(s, caption, 63, y, 245, 50, 16, { bold: i === 1 });
  rect(s, barX, y + 7, sourceWidth, 36, '#A5BECE');
  rect(s, barX + sourceWidth, y + 7, barWidth * q, 36, teal);
  text(s, `${100 * q}%`, 981, y, 196, 51, 21, { color: teal, bold: i === 1 });
});
text(s, '总损失 ≈ (1 − q) × 源域平均损失 + q × 目标域平均损失', 63, 465, 1154, 44, 18, { color: ink, bold: true });
text(s, 'q 是目标域权重。两域各占一半时，单张目标图的平均训练权重约是单张源图的 59 倍。', 63, 518, 1154, 42, 16, { color: muted });
takeaway(s, '固定同一批 65 张标签，三域平均提高 4.18 个百分点');
source(s, '第十一阶段固定标签消融。右侧百分比为目标域训练权重。');

s = slide('近邻传播怎样把未标注图用起来', '在 So400m 特征中连接相近图像，再用真实标签和文本教师约束传播', 70,
  '每个节点是一张训练池图像，连接 15 个特征近邻。用文本教师初始化类别概率。每轮结合相邻图的预测和教师的原始判断更新概率，再把已标图恢复为真标签。以左图为例，两张图都被传播判成杯子，但只有教师也判成杯子的甲符合筛选条件，乙被舍弃。入选的伪标签占目标域训练权重的 20%。图中概率用于说明筛选规则，测试图片从建图开始就隔离。', [stage('12_siglip_followups'), latest, links.graph, links.siglip]);
rect(s, 155, 345, 100, 3, line);
rect(s, 250, 263, 3, 173, line);
rect(s, 251, 263, 112, 3, line);
rect(s, 251, 434, 112, 3, line);
dot(s, 155, 347, 70, teal);
text(s, '杯', 122, 321, 66, 52, 22, { color: white, bold: true, align: 'center' });
text(s, '真标签锁定', 82, 396, 147, 40, 15, { color: teal, align: 'center' });
dot(s, 362, 264, 47, mint, teal, 2);
dot(s, 362, 435, 47, '#F8E5D5', warm, 2);
text(s, '甲', 340, 241, 44, 46, 18, { color: teal, align: 'center', bold: true });
text(s, '乙', 340, 413, 44, 44, 18, { color: warm, align: 'center', bold: true });
heading(s, '杯 0.86，教师也判杯', 402, 228, 230, teal, 16);
text(s, '保留为伪标签', 402, 269, 215, 41, 15, { color: teal });
heading(s, '杯 0.91，教师判碗', 402, 396, 230, warm, 16);
text(s, '舍弃', 402, 437, 215, 40, 15, { color: warm });
rect(s, 645, 205, 1, 341, line);
const phases = [['用相似图片更新概率', '汇总近邻的预测，保留教师的部分判断'],['锁定已经揭晓的类别', '每轮把已标图的预测恢复成真实标签'],['筛选伪标签再加入训练', '置信度够高且与教师同类才接收']];
phases.forEach(([a,b],i)=>{heading(s,a,680,209+i*103,520, i===1?teal:ink,19);text(s,b,680,251+i*103,535,43,16,{color:muted});});
takeaway(s, '筛选后的伪标签合计占目标域训练权重的 20%');
source(s, '图中概率为机制示例。实际训练仅使用各目标域的候选池。');

s = slide('同标签对照与自主选样回答不同问题', '两条实验路线共用 So400m 特征、数据划分和标注预算', 35,
  '固定标签路线复用历史查询 ID，只改变训练是否加入传播。自主路线共享随机首批后各自逐轮选择，比较组合和可靠性，聚类方案另外替换首批。每臂两划分、三个目标域、三种子，形成 18 个条件。传播和自主选样没有组成一个联动系统。', [latest, p('studies/13_so400m_active/README.md')]);
heading(s, '同标签对照', 64, 217, 552, blue, 23);
heading(s, '自主选样', 670, 217, 513, teal, 23);
rect(s, 632, 213, 1, 339, line);
text(s, '锁定每轮已查询的图像 ID', 64, 277, 550, 55, 22, { bold: true });
text(s, '共享首批，此后各自逐轮选择', 670, 277, 540, 55, 21, { bold: true });
text(s, '一组用真实标签，另一组在同一批\n真实标签上加近邻伪标签。', 64, 363, 556, 82, 17, { color: muted });
text(s, '比较组合与可靠性两种规则。\n另用聚类代表点替换首批，单独看初始化。', 670, 363, 547, 82, 17, { color: muted });
text(s, '同一批标签能否用得更好？', 64, 490, 548, 42, 18, { color: blue, bold: true });
text(s, '哪种规则能选出更有用的标签？', 670, 490, 547, 42, 18, { color: teal, bold: true });
source(s, '后期配对设计：两套划分、三个目标域、三个随机种子，共 18 个条件。');

s = slide('近邻传播在预算较低时收益更大', '固定 So400m 和真实标签，比较三目标域平均测试准确率', 60,
  '先看左端的曲线间距。130 张从 92.09% 到 93.18%，增加 1.09 个百分点，260 张增加 0.46，520 张只相差 0.06。可能的解释是，标签少时，相似但未标注的图片能补上一部分训练监督。已标注图片数量保持一致，因此这里验证的是传播如何帮助训练。下一页查看哪些域和条件出现了变化。', [latest, p('studies/13_so400m_active/results/metrics.json')]);
const budgets = [130, 260, 390, 520];
function accuracy(arm, budget, domain = null) {
  const selected = evidence.rows.filter(r => r.arm === arm && r.budget === budget && (domain === null || r.domain === domain));
  if (selected.length !== (domain === null ? 18 : 6)) throw new Error(`Unexpected number of pairs for ${arm} at ${budget}`);
  return Number((100 * selected.reduce((sum, r) => sum + r.accuracy, 0) / selected.length).toFixed(4));
}
const chart = s.charts.add('line', {
  position: { left: 61, top: 191, width: 765, height: 358 },
  categories: budgets.map(b => `${b} 张`),
  series: [
    { name: '固定标签', values: budgets.map(b => accuracy('fixed', b)), fill: '#748AA4', line: { fill: '#748AA4', width: 3, style: 'solid' } },
    { name: '加入传播', values: budgets.map(b => accuracy('propagation', b)), fill: teal, line: { fill: teal, width: 4, style: 'solid' } },
  ],
  lineOptions: { smooth: false }, hasLegend: true, legend: { position: 'top' },
  xAxis: { textStyle: { fontSize: '15pt' } },
  yAxis: { min: 91, max: 97, majorUnit: 2, numberFormatCode: '0"%"', textStyle: { fontSize: '15pt' }, majorGridlines: { style: 'solid', fill: '#DBE4EA', width: 1 } },
});
applyPresentationChartFont(chart, { fontFamily: font });
chart.legend.textStyle.fontSize = 20;
rect(s, 856, 215, 1, 319, line);
heading(s, '130 张标签', 889, 211, 301, teal, 19);
text(s, '92.09% 到 93.18%', 889, 259, 322, 61, 25, { color: teal, bold: true });
text(s, '+1.09 个百分点', 889, 324, 325, 43, 15, { color: muted });
heading(s, '260 张标签', 889, 406, 304, ink, 19);
text(s, '+0.46 个百分点', 889, 457, 323, 54, 23, { bold: true });
takeaway(s, '到 520 张时，加入传播的平均收益缩小到 0.06 个百分点');
source(s, '第十三阶段逐条件指标。三域等权平均，两套划分共享图像来源。');

s = slide('三个目标域里，剪贴画从传播中获益最多', 'So400m 同标签对照，表中为加入传播后测试准确率的变化', 45,
  '十八组是两套划分乘三个域再乘三个种子。130 张时三个域各自六组全部提高。260 张时有两组退步，均在实拍域。实拍图原本更接近商品图，已有较高基线，可能限制了进一步改善空间。这里报告所测条件的一致性。', [latest, report]);
const signed = n => `${n < 0 ? '−' : '+'}${Math.abs(n).toFixed(2)}`;
const byDomain = [['剪贴画', 'Clipart'], ['艺术图', 'Art'], ['实拍图', 'Real']].map(
  ([label, d]) => [label, ...[130, 260].map(b => signed(accuracy('propagation', b, d) - accuracy('fixed', b, d)))]);
resultTable(s, [['目标域', '130 张（百分点）', '260 张（百分点）'], ...byDomain], [230, 235, 235], 63, 202, 65);
text(s, '18 / 18', 823, 211, 330, 75, 38, { color: teal, bold: true });
text(s, '130 张时提高的配对数', 823, 291, 376, 45, 17, { color: muted });
text(s, '15 / 18', 823, 374, 330, 75, 38, { color: blue, bold: true });
text(s, '260 张时提高的配对数', 823, 452, 382, 45, 17, { color: muted });
takeaway(s, '260 张时，下降的两组都在实拍域');
source(s, '两套数据划分、三目标域、三种子。260 张时另有 1 组持平、2 组下降。');

s = slide('可靠性选样没有稳定超过组合基线', 'So400m 自主选样，表中为三域平均测试准确率', 40,
  '组合和可靠性共享随机首批，再各自逐轮选择。130 张时聚类首批加可靠性最高，260 张时组合最高。逐项比较可靠性和组合，两个低预算的差分别为负 0.07、负 0.37 点。聚类首批把三个域的平均覆盖类别数从 37.9 扩大到 51.3，但单独的覆盖指标不能说明新标签训练价值。', [latest, p('studies/13_so400m_active/results/metrics.json')]);
const autoArms = [['组合选样', 'combined'], ['可靠性选样', 'reliable'], ['聚类首批＋可靠性', 'cluster']];
const formatPct = n => `${n.toFixed(2)}%`;
resultTable(s, [
  ['自主选样方法', '130 张', '260 张', '520 张'],
  ...autoArms.map(([label, arm]) => [label, ...[130, 260, 520].map(b => formatPct(accuracy(arm, b)))]),
], [334, 167, 167, 167], 63, 215, 69);
heading(s, '可靠性相对组合', 943, 230, 272, ink, 19);
text(s, '−0.07 点', 943, 294, 271, 55, 27, { color: warm, bold: true });
text(s, '−0.37 点', 943, 365, 271, 55, 27, { color: warm, bold: true });
text(s, '分别对应 130 与 260 张', 943, 443, 272, 57, 14, { color: muted });
takeaway(s, '哪种选样表现最好，随预算变化');
source(s, '聚类方案另外替换首批标签。差值基于舍入前结果。');

s = slide('两种训练改进都在低预算下带来收益', '每项对照分别固定骨干和真实标签', 50,
  '我们固定每组真标签，单独检验两种训练规则。65 张时渐进权重减少首批目标图对训练的过度影响，130 张时传播通过受筛选的伪标签补充监督。加到 1,560 张后，传播的平均差值接近零。把 1,040 张真标签加到全量候选图，三域平均只再提高 0.24 个百分点。历史 31.42 个百分点是原始两域各 520 张的跨版本系统提升。', [history, stage('11_siglip_active_learning'), latest, highBudgetSource, report]);
heading(s, '渐进权重', 67, 212, 510, blue, 23);
heading(s, '近邻传播', 653, 212, 520, teal, 23);
text(s, '+4.18 个百分点', 64, 264, 530, 82, 38, { bold: true, color: blue });
text(s, '+1.09 个百分点', 650, 264, 530, 82, 38, { bold: true, color: teal });
text(s, '65 张标签，SigLIP 2 Base 三域平均', 67, 355, 532, 52, 17, { color: muted });
text(s, '130 张标签，So400m 三域平均，18/18 组提高', 653, 355, 553, 52, 16, { color: muted });
rect(s, 617, 212, 1, 205, line);
rect(s, 65, 450, 1147, 1, line);
heading(s, '历史系统提升 31.42 个百分点', 66, 465, 1115, blue, 19);
text(s, '63.43% 到 94.85%。原始划分，实拍与剪贴画各 520 张，跨版本涉及多个改动。', 66, 509, 1135, 49, 16, { color: muted });
text(s, '高预算补充实验：1,040 张到全量标签，三域平均从 96.34% 到 96.58%。', 66, 584, 1135, 42, 16, { color: muted });
source(s, '项目累计提升总结与低预算同标签消融。代码、实验与材料整理有 AI 代理协助。');

s = slide('传播参数与配对口径', '答辩备查', 0,
  '目标池 15 余弦近邻，边权 exp(−d/0.07) 后行归一。二十步迭代中图邻居权重 0.85，教师锚定 0.15，真标签每步锁定。过滤条件为置信度至少 0.8 并与教师同类。两划分差值均为正，且至少三分之二配对获胜，是描述性的稳定标准。', [p('studies/13_so400m_active/README.md'), latest], '备查');
const backup = [['近邻图', '15 个余弦近邻，指数边权后归一化'],['传播', '20 步，邻居权重 0.85，教师权重 0.15，每步恢复真标签'],['伪标签', '置信度至少 0.8，与教师同类，每类最多 16 张'],['配对判定', '两套划分差值均为正，且至少三分之二配对获胜']];
backup.forEach(([a,b],i)=>{
  const y=204+i*83;rect(s,64,y+66,1145,1,line);text(s,a,65,y,213,61,19,{bold:true,color:blue});text(s,b,299,y,905,61,17,{color:ink});
});

s = slide('自主选样的八轮学习曲线', '答辩备查。So400m 三域平均测试准确率', 0,
  '组合与可靠性共享随机首批。聚类方案在第一轮也改了选择方式。需要说明 BADGE 时，SigLIP 2 Base 在 520 张的对应数据为组合 93.48%、BADGE 93.54%、可靠性 93.55%。该阶段结果与当前 So400m 曲线使用不同骨干。', [latest, stage('11_siglip_active_learning')], '备查');
const allBudgets = Array.from({ length: 8 }, (_, i) => (i + 1) * 65);
const autoChart = s.charts.add('line', {
  position: { left: 65, top: 175, width: 1144, height: 438 },
  categories: allBudgets.map(b => `${b} 张`),
  series: autoArms.map(([name, arm], i) => ({
    name, values: allBudgets.map(b => accuracy(arm, b)),
    line: { fill: [blue, warm, teal][i], width: 3.5, style: 'solid' },
  })),
  lineOptions: { smooth: false }, hasLegend: true, legend: { position: 'top' },
  xAxis: { textStyle: { fontSize: '15pt' } },
  yAxis: { min: 87, max: 97, majorUnit: 2, numberFormatCode: '0"%"', textStyle: { fontSize: '15pt' },
    majorGridlines: { style: 'solid', fill: '#DBE4EA', width: 1 } },
});
applyPresentationChartFont(autoChart, { fontFamily: font });
autoChart.legend.textStyle.fontSize = 20;
source(s, '第十三阶段完整自主选样轨迹。三种策略在每个预算均有 18 个条件。');

s = slide('用到全量候选图后，准确率只小幅上升', '答辩备查。冻结 So400m，训练图数计入 3,849 张源域商品图', 0,
  '新增标签沿用原标注顺序，每轮 65 张。共同预算按 18 个条件平均，全量模型按两套划分的六个域条件平均。全量目标域各用实拍 3,472、剪贴画 3,401、艺术图 1,844 张，测试集沿用原划分。1,560 张时近邻传播额外纳入约 632 张伪标签图，5 胜、7 平、6 负。', [highBudgetSource, latest, report], '备查');
const fullCounts = Object.values(highBudget.domains).map(domain => domain.full.budget);
const sourceCount = highBudget.protocol.source_train;
const formatCount = n => n.toLocaleString('en-US');
const budgetTable = Object.entries(highBudget.overall).map(([budget, row]) => {
  if (budget === 'full') {
    const from = formatCount(sourceCount + Math.min(...fullCounts));
    const to = formatCount(sourceCount + Math.max(...fullCounts));
    return ['各域全部候选图', `${from} 至 ${to}`, formatPct(100 * row.accuracy)];
  }
  return [formatCount(Number(budget)) + ' 张', formatCount(sourceCount + Number(budget)), formatPct(100 * row.accuracy)];
});
resultTable(s, [['目标域标签数', '带标签训练图数', '三域准确率'], ...budgetTable], [216, 240, 182], 63, 192, 55);
heading(s, '1,040 张到全量标签', 749, 213, 456, blue, 20);
const extraGain = 100 * (highBudget.overall.full.accuracy - highBudget.overall['1040'].accuracy);
text(s, `${signed(extraGain)} 个百分点`, 749, 265, 455, 66, 29, { color: teal, bold: true });
text(s, '各域全量标签数为 1,844 至 3,472 张。\n独立测试集保持原划分。', 749, 340, 455, 81, 16, { color: muted });
rect(s, 749, 440, 455, 1, line);
heading(s, '1,560 张时加入近邻传播', 749, 463, 455, ink, 18);
const highPropagation = highBudget.propagation['1560'];
text(s, `${formatPct(100 * highPropagation.fixed)} 到 ${formatPct(100 * highPropagation.propagation)}`, 749, 512, 455, 49, 20, { color: muted });
source(s, '高预算补充对照。共同预算平均 18 个条件，全量平均六个域与划分条件。');

s = slide('参考文献', '数据集、预训练表示及查询与传播方法', 0,
  '论文用于追溯数据集、模型与基础方法。第十三阶段的配对结果、代码和完整报告由本组仓库归档。', [...Object.values(links), report], '参考');
const refs = [
  ['Venkateswara et al.  ·  CVPR 2017', 'Deep Hashing Network for\nUnsupervised Domain Adaptation', 'Office-Home 官网', links.dataset],
  ['He et al.  ·  CVPR 2016', 'Deep Residual Learning for Image Recognition', 'arXiv:1512.03385', links.resnet],
  ['Radford et al.  ·  ICML 2021', 'Learning Transferable Visual Models\nFrom Natural Language Supervision', 'arXiv:2103.00020', links.clip],
  ['Tschannen et al.  ·  2025', 'SigLIP 2: Multilingual Vision-Language Encoders\nwith Improved Semantic Understanding,\nLocalization, and Dense Features', 'arXiv:2502.14786', links.siglip],
  ['Hu et al.  ·  ICLR 2022', 'LoRA: Low-Rank Adaptation\nof Large Language Models', 'arXiv:2106.09685', links.lora],
  ['Ash et al.  ·  ICLR 2020', 'Deep Batch Active Learning by Diverse,\nUncertain Gradient Lower Bounds', 'arXiv:1906.03671', links.badge],
  ['Sener & Savarese  ·  ICLR 2018', 'Active Learning for Convolutional Neural\nNetworks: A Core-Set Approach', 'arXiv:1708.00489', links.coreset],
  ['Zhou et al.  ·  NeurIPS 2003', 'Learning with Local and Global Consistency', 'NeurIPS 论文页', links.graph],
];
refs.forEach(([author, title, id, url], i) => {
  const x = i < 4 ? 64 : 657;
  const y = 177 + (i % 4) * 111;
  text(s, author.replace('  ·  ', '   '), x, y, 551, 26, 14, { bold: true, color: blue });
  const longTitle = i === 3;
  text(s, title, x, y + 27, 552, longTitle ? 63 : 49, longTitle ? 12.5 : 14, { color: ink });
  const citation = text(s, id, x, y + (longTitle ? 91 : 77), 551, 25, 11, { color: teal });
  citation.text.get(id).link = { uri: url, isExternal: true };
});
const repoLink = text(s, '完整实验与配对证据见第五组研究报告', 64, 647, 1130, 30, 13, { color: teal });
repoLink.text.get('第五组研究报告').link = { uri: report, isExternal: true };

const duration = notes.reduce((total, entry) => total + entry.duration, 0);
if (duration !== 570 || deck.slides.items.length !== 18) throw new Error(`Unexpected talk length or slide count: ${duration}`);
const sequence = [...deck.slides.items];
[sequence[5], sequence[6]] = [sequence[6], sequence[5]];
[notes[5], notes[6]] = [notes[6], notes[5]];
deck.slides.reorder(sequence.map(slide => slide.id));
const notesMd = ['# 第五组答辩讲稿', '', '14 页主讲用时 9 分 30 秒，预留 30 秒机动，另有 3 页备查与参考文献。提问时段为 2 分钟。', '', '前 7 页用时 3 分 30 秒。两项方法、对照和结果安排在第 8–14 页，共 6 分钟。', ''];
for (const n of notes) {
  notesMd.push(`## ${n.title}`, '', `${n.duration ? `${n.duration} 秒。` : `${n.kind}。`}${n.cue}`, '',
    `资料来源 ${n.sources.map((url, i) => `[${i + 1}](${url})`).join('、')}`, '');
}
await fs.writeFile(path.join(out, 'speaker_notes.md'), notesMd.join('\n'), 'utf8');

const candidate = path.join(draft, 'candidate.pptx');
await (await PresentationFile.exportPptx(deck)).save(candidate);
execFileSync(path.join(runtime, 'python/python.exe'), [path.join(sourceDir, 'chart_source.py')]);
const final = path.join(out, 'course_presentation_contributions.pptx');
await finalizePresentation({
  workspaceDir: path.resolve('.'), candidatePath: candidate, finalPath: final,
  pythonExecutable: path.join(runtime, 'python/python.exe'),
  integrityValidatorPath: path.join(skill, 'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath: path.join(skill, 'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs: ['--expected-slide-size-emu', '12192000,6858000',
    ...[3, 12, 13, 17].flatMap(n => ['--require-native-table-slide', String(n)])],
  explicitTotalSlideCount: 18, requiredNativeChartOwnerSlides: [11, 16], requiredNativeTableOwnerSlides: [3, 12, 13, 17],
  fontPolicy: { basis: 'design', families: [font] }, verifyArtifactToolImport: true,
  receiptPath: path.join(draft, `validation-${Date.now()}.json`),
});
if (process.env.COURSE_RENDER === '1') {
  const savedDeck = await PresentationFile.importPptx(await FileBlob.load(final));
  for (const [index, savedSlide] of savedDeck.slides.items.entries()) {
    const png = await savedDeck.export({ slide: savedSlide, format: 'png', scale: 1 });
    await fs.writeFile(path.join(draft, `slide-${String(index + 1).padStart(2, '0')}.png`), new Uint8Array(await png.arrayBuffer()));
  }
}
console.log(`Wrote ${final}`);
