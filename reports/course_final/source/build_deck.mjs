import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';
const runtime=process.env.COURSE_RUNTIME,skill=process.env.COURSE_SKILL;
const {Presentation,PresentationFile}=await import(pathToFileURL(path.join(runtime,'node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const {defineLayoutSlot,fillLayoutSlot,addSlideNumber}=await import(pathToFileURL(path.join(skill,'container_tools/native_layout_slots.mjs')).href);
const {makeSpeakerNotesParagraphs,finalizePresentation,applyPresentationChartFont}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const out=path.resolve('output'),draft=path.resolve('draft');await fs.mkdir(draft,{recursive:true});
const evidence=JSON.parse(await fs.readFile(path.join(out,'presentation_evidence.json'),'utf8'));
const font='Microsoft YaHei',blue='#0C43A3',navy='#1F3864',light='#E9F1F8',bg='#F5F9FC';
const p=Presentation.create({slideSize:{width:1280,height:720}});p.theme.defaultFont=font;
const source='https://github.com/SereinSuper/officehome-active-learning/tree/03cba604483501af4aa7d816fc795af0f69cbd96/';
const notes=[],tables=[],charts=[];
function rect(s,x,y,w,h,fill,border='none'){return s.shapes.add({name:'Panel background',geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{style:'solid',fill:border,width:border==='none'?0:1}});}
function box(s,text,x,y,w,h,size=20,color='#333333',bold=false,align='left',name){const b=s.shapes.add({name:name||(bold?'Panel heading':'Body'),geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});b.text=text;b.text.style={typeface:font,fontSize:`${size}pt`,color,bold,alignment:align};return b;}
function panel(s,title,body,x,y,w,h,size=19){rect(s,x,y,w,h,light,'#91B3D5');box(s,title,x+16,y+12,w-32,45,21,blue,true);box(s,body,x+16,y+65,w-32,h-75,size);}
function callout(s,text,y=584,size=18){rect(s,53,y,1174,64,'#FFF3DE','#E8B86D');box(s,text,69,y+9,1142,49,size,'#966007');}
function arrow(s,x,y,w=35){s.shapes.add({name:'Process arrow',geometry:'rightArrow',position:{left:x,top:y,width:w,height:25},fill:'#3975AF',line:{style:'solid',fill:'none',width:0}});}
const master=p.masters.add('Blue academic body'),layout=p.layouts.add('Section and evidence');layout.setParentLayoutId(master.id);
const titleSlot=defineLayoutSlot(layout,{name:'Title',type:'title',index:0,position:{left:53,top:24,width:1174,height:58},style:{typeface:font,fontSize:'30pt',bold:true,color:blue}});
const subtitleSlot=defineLayoutSlot(layout,{name:'Subtitle',type:'subtitle',index:1,position:{left:53,top:103,width:1174,height:34},style:{typeface:font,fontSize:'15pt',color:'#3975AF'}});
rect(master,53,89,1174,2,blue);rect(master,0,704,1280,16,blue);
box(master,'第五组  /  机器学习课程项目',53,675,700,24,10,'#3975AF');
addSlideNumber(master,{position:{left:1170,top:675,width:50,height:25},style:{typeface:font,fontSize:'10pt',color:'#3975AF'}});
function slide(title,subtitle,seconds,cue,sources=[]){const s=p.slides.add({layoutId:layout.id});s.background.fill=bg;fillLayoutSlot(s,titleSlot,title);fillLayoutSlot(s,subtitleSlot,subtitle);s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:[seconds?`建议用时 ${seconds} 秒。${cue}`:`备份页，按需讲解。${cue}`],sources:sources.map(x=>source+x)});notes.push({title,seconds,cue,sources});return s;}
function table(s,values,{x=53,y=178,w=1174,h=340,size=18,widths}={}){tables.push(p.slides.items.length);const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,values,...(widths?{columnWidths:widths}:{})});t.borders.assign({style:'solid',fill:'#FFFFFF',width:1});for(let i=0;i<values.length;i++)for(let j=0;j<values[0].length;j++){let c=t.getCell(i,j);c.fill=i===0?blue:i%2?light:'#FFFFFF';c.text.style={typeface:font,fontSize:`${size}pt`,color:i===0?'#FFFFFF':'#333333',bold:i===0};}return t;}
function styleChart(c){applyPresentationChartFont(c,{fontFamily:font});c.legend.textStyle.fontSize=24;charts.push(p.slides.items.length);return c;}
const avg=(arm,b,domain)=>100*evidence.rows.filter(r=>r.arm===arm&&r.budget===b&&(!domain||r.domain===domain)).reduce((a,r)=>a+r.accuracy,0)/(domain?6:18);

// 12 main slides, 600 seconds. Four technical backup slides follow.
let s=p.slides.add();s.background.fill=bg;
box(s,'机器学习课程项目',100,63,1080,60,27,blue,true,'center');box(s,'2026 FALL',100,124,1080,42,16,'#3975AF',false,'center');rect(s,0,208,1280,260,blue);
box(s,'有限标注下的\n跨域图像识别',100,246,1080,184,43,'#FFFFFF',true,'center','Title');
box(s,'从 ResNet 基线到低预算改进：方法、实验与贡献',90,505,1100,50,23,blue,true,'center');box(s,'第五组   成员 A、B、C、D',100,574,1080,45,20,blue,false,'center');box(s,'2026 年 12 月',100,630,1080,35,15,'#3975AF',false,'center');
s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:['建议用时 15 秒。我们研究已有商品图标签时，怎样用有限的目标域标签识别照片、剪贴画和艺术图。这次汇报按基线、改进、提升和工作证据展开。'],sources:[source+'README.md']});notes.push({title:'开场',seconds:15,cue:'介绍研究问题与第五组。汇报围绕做了什么、提升来自哪里、完成了哪些验证。',sources:['README.md']});

s=slide('1 工作全景：从基线搭建到改进验证','围绕“少标注下提高跨域识别准确率”完成四类工作',40,'先让听众看到完整工作。第一，建立冻结ResNet和组合选样基线。第二，实施微调与LoRA，并比较CLIP和SigLIP表示。第三，针对少标签训练加入渐进权重和教师约束传播。第四，做逐轮主动选样、匹配对照、消融及审计。累计性能变化主要来自表示升级，当前最稳定的方法增量来自低预算传播。下面用各自匹配的证据说明，不能把不同范围的分数直接相减。',['README.md','docs/cumulative_accuracy_summary.md','studies/13_so400m_active/results/REPORT.md']);
panel(s,'01  建立可复现基线','ResNet-18 特征＋分类头\n组合选样逐轮查询标签',53,173,563,155);
panel(s,'02  比较表示与微调','ResNet 微调、CLIP、LoRA\nSigLIP 2 Base 与 So400m',640,173,587,155);
panel(s,'03  改进低预算训练','渐进源域 / 目标域权重\n教师约束近邻传播与伪标签',53,358,563,155);
panel(s,'04  验证收益与边界','同标签对照、选样闭环与消融\n多划分、多种子和独立复跑',640,358,587,155);
callout(s,'系统累计提升与方法增量分别验证，结果保留成功条件和失败条件');

s=slide('2 任务与起点：少量标签识别不同风格图像','Office-Home：65 类，本项目锁定 15,176 张图像，4 个视觉域',45,'Product商品图是源域，使用3849张有标签训练图。目标域是实拍图、剪贴画和艺术图。难点不是只有65个标签，而是同类物体在不同风格中外观不同且目标人工标签有限。初始方法使用冻结ResNet18特征、分类头，以及不确定性加覆盖的组合查询。每轮从目标训练池选65张并揭示标签，最多520张。原始累计比较只含实拍和剪贴画，后续评估扩展到三域和两套划分。',['experiments/01_baseline/README.md','studies/13_so400m_active/README.md','studies/13_so400m_active/results/protocol.json']);
panel(s,'已有数据','Product 商品图\n3,849 张源域训练标签',53,174,330,155);
panel(s,'待适应目标域','Real 实拍图\nClipart 剪贴画、Art 艺术图',443,174,380,155);
panel(s,'标注约束','每轮 65 张\n每域最多 520 张',883,174,344,155);
arrow(s,394,240);arrow(s,838,240);
rect(s,53,370,1174,164,light,'#91B3D5');box(s,'初始基线与查询闭环',69,380,1142,42,21,blue,true);
const baseline=['冻结 ResNet-18','训练分类头','不确定性＋覆盖','查询 65 张并更新'];baseline.forEach((t,i)=>{box(s,t,74+i*288,454,258,50,20,navy,true,'center');if(i<3)arrow(s,327+i*288,463,25);});
callout(s,'只揭示已查询目标标签，目标测试图像与标签不进入选样或训练');

s=slide('3 迭代过程：每轮针对上一轮的问题修改','13 个阶段保留代码、协议、选样记录与负结果',45,'这不是一次更换骨干的实验。第一阶段先确认基线，随后试过ResNet微调与冻结CLIP。第四到六阶段实现语义探索、LoRA、可靠性与伪标签消融，发现策略不是在每个域都优于强基线。容量小试还出现验证收益不能延续到确认种子的情况。此后转向同标签骨干对照与低预算权重，再用更强So400m检验传播和自主选样。每一步都对应一个具体问题，失败分支也保留。',['README.md','studies/07_training_capacity/results/report/report.md','studies/12_siglip_followups/README.md','studies/13_so400m_active/README.md']);
table(s,[['阶段','针对的问题','实际实施的工作'],['01–03','基础表示是否足够','冻结 ResNet、ResNet 微调、冻结 CLIP 对照'],['04–06','什么样本值得标注','语义分歧、LoRA、可靠性选样、伪标签与消融'],['07–09','增大容量是否有效','LoRA 训练充分性筛选，CLIP B/32 与 B/16 闭环'],['10–11','低预算训练是否失衡','SigLIP 2 同标签对照、渐进权重、四组主动学习'],['12–13','强表示下还能改进什么','So400m、聚类首批、近邻传播及自主选样']],{h:360,size:17,widths:[145,310,719]});
callout(s,'容量筛选的确认提升仅 +0.85 个百分点，未达门槛，因此停止扩展该分支');

s=slide('4 系统累计提升：两域平均提高 31.42 个百分点','同一原始划分、每域 520 张标签，准确率单位为 %',50,'先看完整系统从起点到SigLIP2 Base的变化。实拍图从76.33到96.36，剪贴画从50.53到93.34，两域等权平均从63.43到94.85，按未四舍五入值计算累计提升31.42个百分点。两版数据划分和标注预算一致，但训练设置和随机种子变化，所以这是跨版本的系统改进，不能全算成主动选样的创新贡献。这张图也不包含艺术图或最新So400m，不能与后面的三域数字直接相减。',['docs/cumulative_accuracy_summary.md']);
styleChart(s.charts.add('bar',{position:{left:53,top:165,width:1174,height:385},categories:evidence.historical.categories,series:[{name:'初版 ResNet-18',values:evidence.historical.baseline,fill:'#81A9CE'},{name:'SigLIP 2 Base 改进方案',values:evidence.historical.siglip,fill:blue}],barOptions:{direction:'column',grouping:'clustered'},hasLegend:true,legend:{position:'bottom'},dataLabels:{showValue:true,position:'outEnd',textStyle:{fontSize:'16pt'}},xAxis:{textStyle:{fontSize:'17pt'}},yAxis:{min:0,max:110,textStyle:{fontSize:'15pt'},majorGridlines:{style:'solid',fill:'#DDE5ED',width:1}}}));
callout(s,'63.43% 提高至 94.85%，跨版本包含表示、训练设置与种子变化，不能全归因于选样',584,17);

s=slide('5 提升来自哪里：用匹配对照拆分贡献','各行的骨干、预算与比较对象不同，不将差值累加',50,'为了避免把换模型收益当算法创新，我们单独比较固定标签条件。CLIP B16到SigLIP2在520张时三域提高9.47；Base到So400m在260张时提高2.44，这两项属于表示升级。方法改进方面，SigLIP2的65张同标签权重对照三域提高4.18，剪贴画提高6.29；So400m的130张同标签传播三域提高1.09。这些是不同预算下的独立证据，不是一条可以相加的瀑布图。',['studies/10_siglip_domain_weights/results/REPORT.md','studies/11_siglip_active_learning/results/REPORT.md','studies/12_siglip_followups/results/REPORT.md','studies/13_so400m_active/results/REPORT.md']);
table(s,[['改动','匹配条件','三域准确率变化'],['CLIP B/16 换为 SigLIP 2 Base','同标签、同分类器，520 张','+9.47 个百分点'],['SigLIP 2 Base 换为 So400m','同标签、同分类器，260 张','+2.44 个百分点'],['固定 SigLIP 2，加入渐进权重','同标签、同骨干，65 张','+4.18 个百分点'],['固定 So400m，加入近邻传播','同标签、同骨干，130 张','+1.09 个百分点']],{h:340,size:18,widths:[455,425,294]});
callout(s,'大幅提升主要来自预训练表示，方法贡献集中在少标签训练和标签利用效率');

s=slide('6 我们具体改了什么：训练与选样两条路线','每项改动都有匹配基线，传播与自主选样分开评估',60,'三项实现对应不同瓶颈。常规50比50权重在目标标签极少时放大单样本影响，因此把目标权重设为min(0.5,b/520)。人工目标标签有限时，在目标训练池建15近邻图，以文本教师为先验传播概率，锁定人工标签，筛选教师一致的高置信度伪标签，并限制每类数量和权重。查询路线则把组合规则替换为可靠性或聚类初始化，再完整运行后续轮次。传播实验使用固定查询ID，因此证明的是标签利用改进，不能冒充新选样的收益。',['studies/11_siglip_active_learning/README.md','studies/12_siglip_followups/README.md','studies/13_so400m_active/README.md']);
table(s,[['瓶颈','实现改动','如何验证'],['少量目标样本影响过大','目标总权重随预算由 12.5% 增至 50%','同一批标签重新训练'],['人工标签少，未查询图像未充分利用','近邻图传播＋教师一致性筛选\n每类限额、伪标签占目标权重 20%','固定骨干、固定查询 ID'],['不确定样本冗余、查询可靠性不足','可靠性选样，或聚类代表作为首批\n之后由各自模型逐轮查询','相同首批或单独控制首批']],{h:350,size:18,widths:[320,540,314]});
callout(s,'最终重点：在强骨干不变、人工标签不增加的条件下，提高低预算识别准确率');

s=slide('7 最稳定的方法增量：低预算近邻传播','So400m 同标签对照，2 套划分 × 3 个域 × 3 个种子',60,'这页是最直接的方法证据。130张时三域平均从92.09到93.18，18组全部提高，其中剪贴画提高1.94，艺术图提高0.94。260张时三域从94.21到94.67，15组提高、1组持平、2组下降。两个重点预算的剪贴画和艺术图都符合预设稳定标准。这里人工标注数量完全相同，新增的是模型生成并筛选的伪标签。稳定是当前条件的一致性，不是统计显著性或所有数据集上的保证。',['studies/13_so400m_active/results/REPORT.md','studies/13_so400m_active/results/comparisons.json']);
table(s,[['预算 / 域','固定标签','加入传播','提升（百分点）','获胜'],['130 / 三域','92.09%','93.18%','+1.09','18/18'],['130 / 剪贴画','90.46%','92.40%','+1.94','6/6'],['130 / 艺术图','90.66%','91.59%','+0.94','6/6'],['260 / 三域','94.21%','94.67%','+0.46','15/18'],['260 / 剪贴画','92.73%','93.71%','+0.98','6/6'],['260 / 艺术图','93.40%','93.72%','+0.32','5/6']],{h:370,size:17,widths:[250,230,230,274,190]});
callout(s,'520 张时传播达到三域 95.72%，但额外提升仅 +0.06，收益主要集中于低预算');

s=slide('8 消融和负结果：哪些有效，哪些没有稳定奏效','左侧为 CLIP LoRA 阶段，右侧为 So400m 阶段，使用各自匹配基线',55,'早期不是只比较最终组合，而是分别去掉选样改动和伪标签训练，形成四组消融。CLIP LoRA阶段单改选样、单加伪标签、两者结合，对匹配基线的归一化预算曲线面积分别提高0.63、0.64、1.03，但联合方法仍比半监督BADGE低0.29。到So400m阶段，可靠性相对组合的130和260张三域差值为负。聚类提高了首批覆盖，却让130张剪贴画下降。这些证据说明训练改进比查询策略在当前实验中更稳定，不能把探索策略包装成全面最优。',['experiments/06_reliable_active_learning/RESULTS.md','studies/13_so400m_active/results/REPORT.md']);
box(s,'四组消融拆分作用',53,166,560,43,21,blue,true);box(s,'更强骨干下继续检查失败条件',663,166,564,43,21,blue,true);
table(s,[['相对监督组合基线','平均预算曲线面积差'],['仅改可靠性选样','+0.63 个百分点'],['仅加伪标签训练','+0.64 个百分点'],['两者结合','+1.03 个百分点']],{x:53,y:224,w:560,h:252,size:17,widths:[320,240]});
panel(s,'可靠性未稳定超过组合','三域平均差值：130 张 −0.07\n260 张 −0.37 个百分点',663,224,564,142,18);
panel(s,'聚类首批存在域间取舍','130 张相对固定标签：艺术图 +1.41\n剪贴画 −0.47 个百分点',663,394,564,142,18);
box(s,'曲线面积衡量整个预算过程的标注效率',53,494,560,55,16,'#3975AF');
callout(s,'早期联合方法也未超过半监督 BADGE：平均预算曲线面积低 0.29 个百分点');

s=slide('9 工作量：已归档 885 条逐轮实验轨迹','轨迹指同一配置下逐轮选样和训练，数量由归档记录核对',55,'这里给出可检查的工作量，而不是用运行几分钟代替工作说明。前三阶段174条轨迹，语义探索到可靠性与伪标签阶段477条，CLIP两骨干108条，SigLIP四方案72条，So400m三种自主选样54条，合计885。每条包含多轮预算，跨阶段设置不同，不能当885次独立重复。除此之外还有容量筛选训练和固定标签对照，未混入轨迹总数。当前阶段复算648个预算点并独立重跑30个条件。AI辅助和缓存让运行更快，数量也不能换算成四人的人工工时。',['README.md','studies/09_backbone_active_learning/README.md','studies/11_siglip_active_learning/results/REPORT.md','studies/13_so400m_active/results/REPORT.md']);
table(s,[['阶段','工作内容','轨迹数'],...evidence.workload.map(r=>[r[0],r[1],String(r[2])])],{h:300,size:17,widths:[150,854,170]});
box(s,'另外完成 63 次容量筛选训练、162 个固定标签权重对照点',53,498,1174,42,19,blue,true);
box(s,'第十三阶段：复算 648 个预算点，独立重跑 30 个代表条件',53,543,1174,38,17,'#3975AF');
callout(s,'885 是跨阶段运行数量，包含基线、对照与重复种子，不是独立实验数或人工工时',593,17);

s=slide('10 创新体现：面向低预算的训练方案改进','课程贡献：已有方法上的改进与验证，准确率差值为百分点',65,'本项目不声称发明新的预训练骨干，也不把近邻传播本身说成原创。第一项方案改进是让目标权重随标注预算增长，并用同标签对照验证低预算收益。第二项是把冻结强表示、文本教师、图传播、置信度和每类限额组合为可控伪标签训练，在固定标签下检验收益。第三项是实验贡献：通过固定标签与闭环两类对照分开表示、训练和选样影响，保留消融和负结果。能明确说明什么有效、为什么这样设计、证据支持到哪里，这才是课程报告应体现的创新深度。',['studies/11_siglip_active_learning/README.md','studies/12_siglip_followups/README.md','studies/13_so400m_active/README.md','experiments/06_reliable_active_learning/RESULTS.md']);
table(s,[['贡献层次','具体工作','对应证据'],['训练方案改进','用标注预算控制源域与目标域权重','65 张同标签三域 +4.18'],['标签利用方案改进','教师约束传播＋类别限额＋保守伪标签权重','130 张同标签三域 +1.09'],['实验与工程贡献','同标签归因、闭环选样、消融、缓存与重跑','885 条轨迹及逐阶段审计']],{h:300,size:18,widths:[255,595,324]});
box(s,'已有基础：预训练骨干、主动学习、图传播与伪标签思想',53,510,1174,44,19,navy,true);
callout(s,'贡献不等同于原创基础算法或 SOTA，测试划分多次复用，仍需独立数据确认');

s=slide('11 总结：明确系统提升与方法贡献','主讲结束，附录提供参数、完整曲线与贡献拆分',60,'最后回到工作成果。我们从ResNet基线出发，完成表示、微调、查询和训练规则的系统比较。历史两域系统累计提升31.42个百分点，当前So400m低预算传播在相同人工标签下提供1.09个百分点稳定增量。885条轨迹及对照和审计说明研究过程充分，但不代表个人工时。建议A负责数据协议复核，B负责基线、骨干与域权重，C负责选样和传播，D负责消融、统计与复现汇报。实际贡献按成员真实参与确认，代码和材料有AI代理协助。',['README.md','docs/contributions.md','docs/cumulative_accuracy_summary.md','studies/13_so400m_active/results/REPORT.md']);
panel(s,'系统层面的进步','历史两域、520 张\n63.43% 提高至 94.85%',53,171,563,142,20);
panel(s,'同标签的方法增量','So400m 三域、130 张\n92.09% 提高至 93.18%',640,171,587,142,20);
table(s,[['成员','建议承担并独立解释的工作'],['A','数据、划分、标签隔离与缓存'],['B','基线、微调、骨干比较与渐进权重'],['C','主动选样、教师约束传播及方法实现'],['D','消融、指标复算、复现与汇报整合']],{y:349,h:240,size:16,widths:[135,1039]});
box(s,'实际贡献待成员确认，代码、实验与材料由 AI 代理协助',53,615,1174,38,16,'#666666');

s=slide('附录 A 数据划分与稳定性判定','每套划分的图像数量相同，图像归属不同',0,'说明Product保留集用于校准。稳定要求两套划分均为正且至少三分之二条件获胜。两套划分共享原图，不是独立数据集。',['studies/13_so400m_active/README.md','studies/13_so400m_active/results/protocol.json']);
table(s,[['域','训练池 / 源域训练','测试 / 源域保留'],['Product','3,849','428'],['Real','3,472','869'],['Clipart','3,401','851'],['Art','1,844','462']],{h:320});callout(s,'两套划分 × 三个目标域 × 三个种子 = 18 个条件，胜负计数不等于显著性检验');

s=slide('附录 B 近邻传播与域权重的实现参数','固定查询 ID，目标池内建图，人工标签逐步钉回真值',0,'可解释每个超参数如何抑制伪标签噪声。15近邻、指数边权、20步传播、教师一致性、每类16上限和20%权重都来自已登记方案，不是这次为演示添加的新实验。',['studies/12_siglip_followups/README.md','studies/13_so400m_active/README.md']);
table(s,[['模块','实际配置'],['分类头','逻辑回归 C=10，L-BFGS，最多 2,000 次迭代'],['图与边权','15 个余弦近邻，exp(−distance / 0.07) 后行归一'],['传播','P ← 0.85 W P + 0.15 T，共 20 步'],['伪标签筛选','置信度 ≥ 0.8 且教师一致，每类最多 16 张'],['训练权重','q=min(0.5,b/520)，目标内人工 80%、伪标签 20%']],{h:365,size:17,widths:[245,929]});callout(s,'q 在 65、130、195 张时为 12.5%、25%、37.5%，260 张起为 50%');

s=slide('附录 C 传播收益随预算增加而减小','三域平均准确率（%），18 个条件等权平均',0,'低预算的差距较明显，520张两条曲线几乎重合。这里只是固定标签的传播比较，不包含So400m自主可靠性选样95.76%的另一条轨迹。',['studies/13_so400m_active/results/metrics.json']);
const budgets=[130,260,390,520];styleChart(s.charts.add('line',{position:{left:53,top:160,width:1174,height:405},categories:budgets.map(String),series:[{name:'固定原标注',values:budgets.map(b=>Number(avg('fixed',b).toFixed(4))),fill:'#81A9CE'},{name:'近邻传播',values:budgets.map(b=>Number(avg('propagation',b).toFixed(4))),fill:blue}],lineOptions:{smooth:false},hasLegend:true,xAxis:{textStyle:{fontSize:'17pt'}},yAxis:{min:90,max:98,textStyle:{fontSize:'17pt'},majorGridlines:{style:'solid',fill:'#DDE5ED',width:1}}}));callout(s,'130 张 +1.09、260 张 +0.46，520 张 +0.06 个百分点');

s=slide('附录 D 历史 31.42 个百分点如何拆分','同原始划分、实拍与剪贴画两域、520 张预算',0,'31.18是保持组合选样时跨版本表示和训练变化的效果，不能视作纯骨干贡献。后两项是SigLIP2同轮闭环实验，使用匹配种子和首批标签，但策略改变后续标签序列。低预算权重的4.11来自原始划分两域，而主讲4.18来自两套划分三域汇总，范围不同。',['docs/cumulative_accuracy_summary.md']);
table(s,[['逐步改动','两域平均变化','归因边界'],['ResNet 方案换为 SigLIP 2 方案','+31.18 个百分点','跨版本，含表示、训练设置与种子变化'],['SigLIP 2 内替换为可靠性选样','+0.08 个百分点','匹配条件的选样闭环变化'],['可靠性选样加入渐进权重','+0.16 个百分点','权重变化会影响后续选样'],['累计变化','+31.42 个百分点','63.43% 提高至 94.85%']],{h:330,size:17,widths:[465,250,459]});callout(s,'同一原始划分两域，65 张同标签权重收益为 +4.11，不能混作三域 +4.18');

if(notes.slice(0,12).reduce((n,r)=>n+r.seconds,0)!==600)throw new Error('Main talk must total 600 seconds');
await fs.writeFile(path.join(out,'speaker_notes.md'),'# 第五组答辩讲稿\n\n12 页主讲合计 600 秒，另有 4 页备份及 2 分钟提问。分数差值均为百分点，必须连同域、划分和预算解释。\n\n'+notes.map((n,i)=>`## ${i+1}. ${n.title}\n\n${n.seconds?`${n.seconds} 秒。`:'备份，按需讲解。'}${n.cue}\n\n依据：${n.sources.map(x=>`[${x}](${source+x})`).join('、')}\n`).join('\n'));
await (await PresentationFile.exportPptx(p)).save(path.join(draft,'candidate.pptx'));
execFileSync(path.join(runtime,'python/python.exe'),['chart_source.py']);
for(let i=0;i<p.slides.items.length;i++){const png=await p.export({slide:p.slides.items[i],format:'png',scale:1});await fs.writeFile(path.join(draft,`slide-${i+1}.png`),new Uint8Array(await png.arrayBuffer()));}
const owners=[...new Set(tables)];
await finalizePresentation({workspaceDir:path.resolve('.'),candidatePath:path.join(draft,'candidate.pptx'),finalPath:path.join(out,'course_presentation_contributions.pptx'),pythonExecutable:path.join(runtime,'python/python.exe'),integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry',...owners.flatMap(n=>['--require-native-table-slide',String(n)])],explicitTotalSlideCount:16,requiredNativeTableOwnerSlides:owners,requiredNativeChartOwnerSlides:charts,materializeLiteralChartWorkbooks:true,fontPolicy:{basis:'design',families:[font]},verifyArtifactToolImport:true,receiptPath:path.join(draft,`validation-${Date.now()}.json`)});
console.log('Exported 12 main slides and 4 backups, with 600 seconds of main speaker notes.');
