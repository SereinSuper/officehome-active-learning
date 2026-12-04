import fs from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
const runtime=process.env.COURSE_RUNTIME;
const {Presentation,PresentationFile}=await import(pathToFileURL(path.join(runtime,'node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs')).href).catch(()=>import('@oai/artifact-tool'));
const skill=process.env.COURSE_SKILL;
const {defineLayoutSlot,fillLayoutSlot,addSlideNumber}=await import(pathToFileURL(path.join(skill,'container_tools/native_layout_slots.mjs')).href);
const {makeSpeakerNotesParagraphs,finalizePresentation,applyPresentationChartFont}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const out=path.resolve('output');const draft=path.resolve('draft');await fs.mkdir(draft,{recursive:true});
const data=JSON.parse(await fs.readFile(path.join(out,'deck_data.json'),'utf8'));
const p=Presentation.create({slideSize:{width:1280,height:720}});const font='Microsoft YaHei';p.theme.defaultFont=font;

// Palette and hierarchy adapted from the user-supplied engineering proposal deck.
const blue='#0C43A3', navy='#1F3864', light='#E9F1F8', bg='#F5F9FC';
const master=p.masters.add('Blue academic body');const layout=p.layouts.add('Section title and evidence');layout.setParentLayoutId(master.id);
const title=defineLayoutSlot(layout,{name:'Title',type:'title',index:0,position:{left:53,top:24,width:1174,height:58},style:{typeface:font,fontSize:'30pt',bold:true,color:blue}});
const sub=defineLayoutSlot(layout,{name:'Subtitle',type:'subtitle',index:1,position:{left:53,top:103,width:1174,height:33},style:{typeface:font,fontSize:'15pt',color:'#3975AF'}});
rect(master,53,89,1174,2,blue);rect(master,0,704,1280,16,blue);
addSlideNumber(master,{position:{left:1170,top:675,width:50,height:25},style:{typeface:font,fontSize:'10pt',color:'#3975AF'}});
box(master,'第五组  /  机器学习课程项目',53,675,700,24,10,'#3975AF');
const source='https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96';
const notes=[];
const sectionTitles=['1.1 数据集与标注预算','1.2 基准模型与骨干对照','2.1 渐进源域与目标域权重','2.2 主动选样策略','2.3 教师约束的近邻传播','3.1 低预算传播结果','3.2 标注预算与传播收益','3.3 自主选样的收益与局限','4.1 实验核验与复现','4.2 总结与小组分工'];
function rect(s,x,y,w,h,fill,border='none'){return s.shapes.add({name:'Layout panel',geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{style:'solid',fill:border,width:border==='none'?0:1}});}
function box(s,text,x,y,w,h,size=22,color='#333333',bold=false,align='left'){let b=s.shapes.add({name:bold?'Panel heading':'Body',geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});b.text=text;b.text.style={typeface:font,fontSize:`${size}pt`,color,bold,alignment:align};return b;}
function panel(s,t,body,x,y,w,h,accent=blue){rect(s,x,y,w,h,light,'#91B3D5');box(s,t,x+16,y+12,w-32,43,21,accent,true);box(s,body,x+16,y+64,w-32,h-73,19);}
function callout(s,text,y=580){rect(s,53,y,1174,66,'#FFF3DE','#E8B86D');box(s,text,69,y+10,1142,49,18,'#966007');}
function slide(t,subtitle,cue,seconds){const s=p.slides.add({layoutId:layout.id});s.background.fill=bg;const heading=sectionTitles[p.slides.items.length-2];fillLayoutSlot(s,title,heading);fillLayoutSlot(s,sub,subtitle);s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:[`建议用时 ${seconds} 秒。${cue}`],sources:[source+'/studies/13_so400m_active/results/REPORT.md',source+'/studies/12_siglip_followups/results/REPORT.md']});notes.push({title:heading,seconds,cue});return s;}
function textRows(s,items){items.forEach((t,i)=>box(s,t,75,180+i*100,1120,85,22));}
function table(s,values,y=177){const t=s.tables.add({rows:values.length,columns:values[0].length,left:53,top:y,width:1174,height:Math.min(350,values.length*64),values});t.borders.assign({style:'solid',fill:'#FFFFFF',width:1});for(let i=0;i<values.length;i++)for(let j=0;j<values[0].length;j++){const c=t.getCell(i,j);c.fill=i===0?blue:i%2?light:'#FFFFFF';c.text.style={typeface:font,fontSize:'18pt',color:i===0?'#FFFFFF':'#333333',bold:i===0,alignment:j>0&&i>0&&/^[+−\d]/.test(String(values[i][j]))?'right':'left'};}return t;}
let s=p.slides.add();s.background.fill=bg;
box(s,'机器学习课程项目',100,68,1080,60,27,blue,true,'center');
box(s,'2026 FALL',100,126,1080,42,16,'#3975AF',false,'center');
rect(s,0,208,1280,260,blue);
box(s,'有限标注下的\n跨域图像识别',100,246,1080,184,43,'#FFFFFF',true,'center');
box(s,'Office-Home 上的预训练表示、主动选样与近邻传播',95,501,1090,50,22,blue,true,'center');
box(s,'第五组   成员 A、B、C、D',100,568,1080,45,20,blue,false,'center');
box(s,'2026 年 12 月',100,627,1080,35,15,'#3975AF',false,'center');
s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:['建议用时 20 秒。我们研究商品图标签已经存在时，如何用少量目标标签识别真实照片、剪贴画和艺术图。本次重点说明固定标签的传播收益和自主选样的适用边界。'],sources:[source]});notes.push({title:'开场',seconds:20,cue:'用一句话提出研究问题，介绍第五组与成员。'});
s=slide('每个目标域最多查询 520 张','Product 提供源域标签，三个目标域分别评估','解释域偏移来自外观和背景变化。65 是每轮预算，130 和 260 分别对应第二、第四轮。两套划分各跑三个种子，三域共18组。源域保留集只用于校准。',50);table(s,data.tables.split);callout(s,'每轮查询 65 张，最多 520 张，两套划分 × 三个目标域 × 三个种子 = 18 组配对');
s=slide('同标签对照定位骨干收益','冻结视觉塔，逐轮训练多分类逻辑回归','早期探索包括ResNet、CLIP和LoRA。主表固定查询ID及分类器，对比Base和So400m。历史31.42个百分点包含跨版本设置变化，不能归为主动选样单项收益。',50);table(s,data.tables.backbone);panel(s,'同标签、同分类器','固定查询 ID，比对冻结 SigLIP 2 Base 与 So400m 表示',53,400,563,155);panel(s,'迭代背景','ResNet-18、CLIP、微调与 LoRA 结果均保留归档',640,400,587,155);callout(s,'So400m 260 张达到 94.21%，高于 Base 520 张的 93.53%');
s=slide('渐进权重缓和少标签训练的波动','目标域总权重随已查询标签数增加','分类头为C=10的逻辑回归。65张目标标签若占一半训练权重，单个样本影响较大。渐进权重从12.5%提高到50%，随后保持。传播时进一步分配人工和伪标签权重。',55);table(s,[['目标标签数','65','130','195','260 及以上'],['目标总权重','12.5%','25%','37.5%','50%']]);panel(s,'目标域总权重','q = min(0.5, b / 520)',53,380,563,150);panel(s,'源域总权重','1−q，各集合内部均匀分配',640,380,587,150);callout(s,'少标签阶段减小单个目标样本的影响，260 张起恢复源域与目标域各 50%');
s=slide('选样同时考虑不确定性与覆盖','组合、可靠性、聚类首批分别运行完整闭环','组合先按熵取325张候选，再选65张覆盖特征空间。可靠性利用学生教师分歧以及源域和已查询标签估计的可靠性。聚类仅改变首批，后续规则相同。教师继续使用Base。',65);table(s,data.tables.acquisition);callout(s,'每轮训练分类头、评分未查询图像，再揭示所选 65 张标签并进入下一轮');
s=slide('近邻传播把已查询标签用于更多图像','固定人工标注，目标训练池内建图','用15个余弦近邻，边权按距离指数衰减。每步85%来自邻域、15%来自教师，迭代20步。已查询点每步钉回真值。置信度至少0.8且教师一致，每类最多16张，伪标签占目标权重20%。',75);
panel(s,'01  构造目标池近邻图','15 个余弦近邻\n边权按距离衰减',53,175,350,180);
panel(s,'02  传播标签概率','教师提供先验\n已查询点固定真值',465,175,350,180);
panel(s,'03  筛选伪标签','置信度 ≥ 0.8，教师一致\n每类最多 16 张',877,175,350,180);
for(const x of [417,829])s.shapes.add({name:'Flow arrow',geometry:'rightArrow',position:{left:x,top:247,width:33,height:25},fill:'#3975AF',line:{style:'solid',fill:'none',width:0}});
panel(s,'迭代 20 步','P ← 0.85 W P + 0.15 T',53,397,563,135);
panel(s,'重拟合分类头','目标权重内：人工 80%，伪标签 20%',640,397,587,135);
callout(s,'固定人工标注 ID，仅在目标训练池建图，测试图像不参与传播');

s=slide('130 张时，近邻传播 18 组全胜','同标签、同 So400m 骨干，差值单位为百分点','逐项读出三域、剪贴画、艺术图。130张平均加入约534个伪标签。稳定标准同时要求两套划分为正和至少三分之二配对获胜。两套划分共享原图。',65);table(s,[['预算 / 域','固定标签','加传播','差值','获胜'],['130 / 三域','92.09%','93.18%','+1.09','18/18'],['130 / 剪贴画','90.46%','92.40%','+1.94','6/6'],['130 / 艺术图','90.66%','91.59%','+0.94','6/6'],['260 / 三域','94.21%','94.67%','+0.46','15/18']]);callout(s,'130 张时三域平均 18/18 组提升，260 张时 15 组提升、1 组持平、2 组下降');
s=slide('传播收益集中在低预算','三域平均准确率（%）随每域人工标签预算变化','260张仍有稳定收益。520张只增加0.06个百分点，这与人工标签增多后伪标签边际价值减少的解释一致。曲线比较使用各预算相同标签。',55);
const budgets=[130,260,390,520];const avg=(arm,b)=>100*data.rows.filter(r=>r.arm===arm&&r.budget===b).reduce((x,r)=>x+r.accuracy,0)/18;
const ch=s.charts.add('line',{position:{left:53,top:160,width:1174,height:405},categories:budgets.map(String),series:[{name:'固定原标注',values:budgets.map(b=>Number(avg('fixed',b).toFixed(4))),fill:'#81A9CE'},{name:'近邻传播',values:budgets.map(b=>Number(avg('propagation',b).toFixed(4))),fill:'#0C43A3'}],hasLegend:true,xAxis:{textStyle:{fontSize:'17pt'}},yAxis:{minimumScale:90,maximumScale:97,textStyle:{fontSize:'17pt'},majorGridlines:{style:'solid',fill:'#DDE5ED',width:1}}});applyPresentationChartFont(ch,{fontFamily:font});ch.legend.textStyle.fontSize=24;callout(s,'130 张提升 1.09 个百分点，520 张仅提升 0.06，传播收益集中于低预算');
s=slide('自主选样的收益随划分变化','三域平均相对固定原标注的变化，单位为百分点','组合260张均值提高但两套划分方向不同。聚类130张艺术图提升1.41、剪贴画下降0.47。类别覆盖增加不足以保证后续稳定收益，可能与类内变化和教师误差有关，原因仍待独立消融确认。',65);table(s,[['方法','130 张','260 张'],['组合选样','−0.12','+0.23'],['可靠性选样','−0.20','−0.14'],['聚类首批＋可靠性','+0.33','−0.10']]);callout(s,'聚类首批在 130 张时：艺术图 +1.41，剪贴画 −0.47 个百分点');
s=slide('逐图预测与独立复跑支持结论','参数、查询顺序、缓存和指标都可追溯','补齐特征约139秒，已有向量一致。648预算点从逐图预测复算，30个条件重跑。权重下载问题通过官方Big Vision视觉检查点解决，并保留转换核验。重复利用测试划分是局限，未来需要独立确认。',60);
panel(s,'特征缓存一致性','补齐 5,036 张图像\n保留原有 10,140 个向量',53,177,563,164);
panel(s,'预测与指标复核','复算 648 个预算点\n独立重跑 30 个代表条件',640,177,587,164);
panel(s,'稳定性的定义','两套划分均提升\n至少三分之二配对条件获胜',53,370,563,164);
panel(s,'结论适用范围','两套划分共享原图\n当前稳定标准不是显著性检验',640,370,587,164);
callout(s,'方法迭代多次使用了测试划分，后续仍需独立数据确认推广性');

s=slide('低预算传播形成了稳定的方法增量','结论限定于当前 Office-Home 协议','结束时回到研究问题。表示升级收益大，低预算传播提供稳定增量，自主选样需要匹配预算与域。A负责数据协议、B负责模型、C负责方法、D负责核验材料为建议分工，实际贡献由成员确认。代码、实验及材料有AI协助。资料和复现入口在仓库。',40);
panel(s,'主要结论','130 张：三域 +1.09，剪贴画 +1.94 个百分点\n260 张：三域 +0.46，15/18 组提升',53,177,1174,160);
rect(s,53,370,1174,159,'#FFF3DE','#E8B86D');
box(s,'小组分工与复核',69,382,1142,42,21,'#966007',true);
box(s,'A 数据协议   B 模型   C 方法   D 核验与汇报',69,437,1142,43,21);
box(s,'分工范围待成员确认，代码、实验与材料由 AI 代理协助',69,483,1142,37,16,'#666666');
box(s,'恳请批评指正   谢谢大家',53,580,1174,55,24,blue,true,'center');

await fs.writeFile(path.join(out,'speaker_notes.md'),'# 第五组答辩讲稿\n\n建议总时长 '+notes.reduce((n,x)=>n+x.seconds,0)+' 秒，另留 2 分钟提问。\n\n'+notes.map((n,i)=>`## ${i+1}. ${n.title}\n\n${n.seconds} 秒。${n.cue}\n`).join('\n'));
await (await PresentationFile.exportPptx(p)).save(path.join(draft,'candidate.pptx'));
execFileSync(path.join(runtime,'python/python.exe'),['chart_source.py']);
for(let i=0;i<p.slides.items.length;i++){const b=await p.export({slide:p.slides.items[i],format:'png',scale:1});await fs.writeFile(path.join(draft,`slide-${i+1}.png`),new Uint8Array(await b.arrayBuffer()));}
await finalizePresentation({workspaceDir:path.resolve('.'),candidatePath:path.join(draft,'candidate.pptx'),finalPath:path.join(out,'course_presentation.pptx'),pythonExecutable:path.join(runtime,'python/python.exe'),integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry',...[2,3,4,5,7,9].flatMap(n=>['--require-native-table-slide',String(n)])],explicitTotalSlideCount:11,requiredNativeTableOwnerSlides:[2,3,4,5,7,9],requiredNativeChartOwnerSlides:[8],materializeLiteralChartWorkbooks:true,fontPolicy:{basis:'design',families:[font]},verifyArtifactToolImport:true,receiptPath:path.join(draft,'validation-'+Date.now()+'.json')});
console.log('Presentation exported.');
