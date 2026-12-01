"""Regenerate concise Markdown and scientific figures from archived or live stage06 JSON."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ARMS = ['A_supervised_combined','B_supervised_reliable','C_ssl_combined','D_ssl_reliable','E_ssl_random','F_ssl_badge']
NAMES = ['A: supervised + combined','B: supervised + reliable','C: SSL + combined','D: SSL + reliable','E: SSL + random','F: SSL + BADGE']
COLORS = ['#64748b','#2563eb','#d97706','#059669','#a855f7','#d94660']
DOMAINS = ['Real','Clipart','Art']
ROOT = Path(__file__).resolve().parents[3]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def mean_std(values):
    return f'{np.mean(values)*100:.2f} ± {np.std(values,ddof=1)*100:.2f}' if len(values)>1 else f'{values[0]*100:.2f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    summary = read(args.results/'summary.json')
    protocol = read(args.results/'protocol.json')
    args.output.mkdir(parents=True,exist_ok=True)
    phase = summary['phase']
    splits = list(protocol['splits'])
    contrasts = dict(summary['comparisons'])
    if phase=='full':
        for right in ['E_ssl_random','F_ssl_badge']:
            pairs=[]
            for first in summary['rows']:
                if first['arm']!='D_ssl_reliable':
                    continue
                second=next(row for row in summary['rows'] if row['arm']==right and all(row[key]==first[key] for key in ['split','domain','seed']))
                pairs.append(dict(split=first['split'],domain=first['domain'],seed=first['seed'],
                                  auc_pp=(first['auc']-second['auc'])*100,accuracy_pp=(first['accuracy']-second['accuracy'])*100))
            contrasts['D-'+right[0]]=dict(pairs=pairs)
    figure_links = []
    plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False})
    for split in splits:
        fig,axes = plt.subplots(1,3,figsize=(13.8,4.1),layout='constrained')
        for axis,domain in zip(axes,DOMAINS):
            for arm,label,color in zip(ARMS[:4],NAMES[:4],COLORS[:4]):
                runs = [read(args.results/f'runs/{split}/{domain}/{arm}/{seed}/metrics.json') for seed in protocol['seeds']]
                budgets = [row['budget'] for row in runs[0]]
                values = np.array([[row['accuracy']*100 for row in rows] for rows in runs])
                mean = values.mean(0)
                axis.plot(budgets,mean,'o-',color=color,label=label,lw=1.8,ms=3)
                if len(values)>1:
                    std = values.std(0,ddof=1)
                    axis.fill_between(budgets,mean-std,mean+std,color=color,alpha=.1)
            axis.set(title=domain,xlabel='Purchased target labels',ylabel='Accuracy (%)')
            axis.set_xticks(budgets if len(budgets)<=5 else budgets[::2])
            axis.grid(alpha=.2)
        axes[0].legend(fontsize=11,loc='lower right')
        fig.suptitle(f'{split} | '+('Pilot: one seed; budget 0-260' if phase=='pilot' else 'Three seeds; bands show seed SD, not confidence intervals'))
        filename=f'curves_{split}.png'
        fig.savefig(args.output/filename,dpi=180)
        plt.close(fig)
        figure_links.append(f'![{split}预算曲线]({filename})')
    lines = [f'# 可靠伪标签与主动选样：{"小规模试验" if phase=="pilot" else "完整对照"}报告','',
             '问题：在有限标注预算下，哪些目标图像应人工查询，哪些可以可靠地自动学习？','',
             f'本阶段固定Office-Home、CLIP ViT-B/32与最后一个视觉模块的LoRA，只有可靠性查询和伪标签损失两个可消融组成部分。完成{summary["execution"]["runs"]}条轨迹、{summary["execution"]["budget_points"]}个预算点。',
             '', '源域为商品图Product，目标域为实拍图Real、剪贴画Clipart与艺术图Art，共65类。每个目标域分别运行离线主动学习模拟：先隐藏训练池已有的真标签，每轮在选样后揭示65个标签，计为人工标注预算；没有实际组织人工标注。测试集不参与选样或训练。',
             '', '固定基线使用CLIP ViT-B/32图像表示，在最后视觉模块的Q/V投影加入rank=4的LoRA。源域分类头初始化训练200步；每个非零预算点重置同一初始模型、训练3个epoch。组合选样先取预测熵最高的325张，再用最远点覆盖选出65张；A组精确对齐此前的LoRA组合基线。',
             '', '## 方法与对照','',
             '| 组别 | 训练方式 | 查询方式 |','|---|---|---|','| A | 监督LoRA | 组合 |','| B | 监督LoRA | 可靠性 |',
             '| C | 监督＋伪标签 | 组合 |','| D | 监督＋伪标签 | 可靠性 |']
    if phase=='full':
        lines += ['| E | 监督＋伪标签 | 随机参考 |','| F | 监督＋伪标签 | BADGE参考 |']
    lines += ['', '教师是冻结CLIP图像与类别文本相似度分类器；学生是当前LoRA图像分类器。教师与学生一致且双方置信度至少0.8、教师对应类别可靠性至少0.7时，生成两者概率平均的加权软标签；每类最多64个，损失系数固定0.25。人工查询优先处理不能可靠自动学习、仍有不确定性或语义分歧的图像，并使用与基线相同的覆盖选择避免重复。教师可靠性仅由源域验证标签和已查询目标标签更新，温度由源域验证集校准。',
              '', '本方法使用固定图像缓存，没有图像增强一致性损失。它是对现有自训练、语义分歧和多样性思想的组合研究，不声称发明这些算法或达到SOTA。',
              '', '## 核心比较','', 'B-A检验纯选样改进，C-A检验伪标签，D-C检验半监督条件下选样的额外贡献，D-A是总效果。不同划分和域的配对差值完整列出；均值不代表每个域、种子都提升。', '',
              '| 划分 | 比较 | 实拍图AUC差值 | 剪贴画AUC差值 | 艺术图AUC差值 |','|---|---|---:|---:|---:|']
    for split in splits:
        for contrast in contrasts:
            pairs=contrasts[contrast]['pairs']
            values=[np.mean([p['auc_pp'] for p in pairs if p['split']==split and p['domain']==domain]) for domain in DOMAINS]
            lines.append('| '+split+' | '+contrast+' | '+' | '.join(f'{v:+.2f}' for v in values)+' |')
    lines += ['', '各域、划分、种子等权汇总如下；这是本次实验的描述性平均，不是总体效应估计。','']
    for contrast in ['B-A','C-A','D-A','D-C']:
        entry=summary['comparisons'][contrast]
        wins=sum(pair['auc_pp']>1e-10 for pair in entry['pairs'])
        lines.append(f'- {contrast}：平均AUC差值{entry["mean_auc_pp"]:+.2f}个百分点，平均终点准确率差值{entry["mean_accuracy_pp"]:+.2f}个百分点；AUC在{wins}/{len(entry["pairs"])}组配对中提高。')
    lines += ['', '单位：百分点；AUC为预算区间内的归一化准确率曲线面积。', '',
              '| 比较 | AUC胜/平/负 | 终点准确率胜/平/负 |','|---|---:|---:|']
    for contrast,entry in contrasts.items():
        counts=[]
        for field in ['auc_pp','accuracy_pp']:
            values=np.array([pair[field] for pair in entry['pairs']])
            counts.append(f'{int((values>1e-10).sum())}/{int((np.abs(values)<=1e-10).sum())}/{int((values< -1e-10).sum())}')
        lines.append(f'| {contrast} | {counts[0]} | {counts[1]} |')
    lines += ['', '配对单位是相同域、划分和种子的两条轨迹，不是独立测试数据集；这里仅描述稳定性，不提供显著性结论。', '', '## 终点准确率','',
              f'预算为{protocol["rounds"]*65}张人工标签；'+('小试只有一个种子，不提供误差条。' if phase=='pilot' else '结果为三个种子的均值±样本标准差，不是置信区间。'),'',
              '| 划分 | 组别 | 实拍图 | 剪贴画 | 艺术图 |','|---|---|---:|---:|---:|']
    for split in splits:
        for arm in protocol['arms']:
            values=[mean_std([r['accuracy'] for r in summary['rows'] if r['split']==split and r['domain']==domain and r['arm']==arm]) for domain in DOMAINS]
            lines.append('| '+split+' | '+arm[0]+' | '+' | '.join(values)+' |')
    lines += ['', '### 宏平均召回率','',
              '对65个类别等权平均，单位为百分比；'+('小试只报告单种子结果。' if phase=='pilot' else '表中同样报告种子均值与样本标准差。'),'',
              '| 划分 | 组别 | 实拍图 | 剪贴画 | 艺术图 |','|---|---|---:|---:|---:|']
    for split in splits:
        for arm in protocol['arms']:
            values=[mean_std([r['macro_recall'] for r in summary['rows'] if r['split']==split and r['domain']==domain and r['arm']==arm]) for domain in DOMAINS]
            lines.append('| '+split+' | '+arm[0]+' | '+' | '.join(values)+' |')
    lines += ['',*figure_links,'', '## 与上一轮探索策略的辅助比较','',
              '原划分上，B组与第五阶段LoRA＋固定分歧探索使用相同训练规则，以下比较查询规则的变化；不把旧监督方法与新半监督方法的差异全部归因于选样。该辅助比较未参与小试扩展门槛。','',
              '| 域 | B相对旧分歧的AUC差值 | B相对旧分歧的终点准确率差值 |','|---|---:|---:|']
    for domain in DOMAINS:
        differences=[]
        for seed in protocol['seeds']:
            old=read(ROOT/f'experiments/05_lora_active_learning/coupled_results/runs/{domain}/lora/disagreement20/{seed}/metrics.json')[:protocol['rounds']+1]
            old_auc=float(np.trapezoid([r['accuracy'] for r in old],dx=1)/(len(old)-1))
            new=next(r for r in summary['rows'] if r['split']=='original' and r['domain']==domain and r['seed']==seed and r['arm']=='B_supervised_reliable')
            differences.append([(new['auc']-old_auc)*100,(new['accuracy']-old[-1]['accuracy'])*100])
        delta=np.mean(differences,axis=0)
        lines.append(f'| {domain} | {delta[0]:+.2f} | {delta[1]:+.2f} |')
    lines += ['', '## 伪标签诊断','',
              '以下正确率在训练完成后用隐藏真标签计算，仅用于解释结果；没有用于阈值调整、查询或训练。由于同一图像可能在多轮出现，统计单位是伪标签使用记录，不是独立图像。', '',
              '| 划分 | 域 | 组别 | 每轨迹平均最大伪标签数 | 伪标签事后正确率 |','|---|---|---|---:|---:|']
    for split in splits:
        for domain in DOMAINS:
            for arm in ['C_ssl_combined','D_ssl_reliable']:
                rows=[r for r in summary['rows'] if r['split']==split and r['domain']==domain and r['arm']==arm]
                total=sum(r['pseudo_occurrences'] for r in rows)
                correct=sum((r['pseudo_accuracy_posthoc'] or 0)*r['pseudo_occurrences'] for r in rows)
                lines.append(f'| {split} | {domain} | {arm[0]} | {np.mean([r["pseudo_max"] for r in rows]):.0f} | {correct/total*100:.2f}% |' if total else f'| {split} | {domain} | {arm[0]} | 0 | 无伪标签 |')
    verification=summary['verification']
    lines += ['', '## 核验与边界','',
              f'- {verification["budget_points"]}个预算点由保存的预测独立复算，{verification["final_checkpoint_reloads"]}个最终模型重载通过。',
              f'- 原划分A组有{verification["historical_baseline_exact_points"]}个预算点与历史LoRA组合基线完全一致，三个域的代表性伪标签训练均重新运行并逐张量一致。',
              '- 查询、伪标签和训练排除测试图像；训练函数只收到源域和已查询目标标签。',
              '- 小试使用一份已观察的历史划分选择是否扩展；原划分的完整实验不是独立确认。新划分仍来自已见图像，只能检验划分敏感性。',
              '- 三个epoch和最后一层LoRA是统一的计算预算，不宣称充分优化了所有模型。保留历史完整批次冻结CLIP作为额外参考，不能将相对匹配基线的提升等同于全面超过历史最优。',
              '- 主动查询的标签有选择偏差，类别可靠性只是启发式；高伪标签正确率也不必然带来更好的最终识别。']
    lines += ['- 四组消融检验查询评分整体与伪标签训练的贡献，未进一步分离温度校准、类别权重、JS分歧等评分内部成分的作用。']
    if phase=='pilot':
        lines += ['', '## 预注册扩展决定','',f'扩展条件：{"全部通过，可以继续完整对照" if summary["expand"] else "未全部通过，停止当前配方"}。', '',
                  *[f'- {key}: {"通过" if value else "未通过"}' for key,value in summary['gate'].items()],
                  '', '这个决定只用于分配后续实验资源，不把一个种子的小试当作稳定提升的证明。']
    timing_path=args.results/'execution_segments.json'
    prior_seconds=read(timing_path)['prior_recorded_loop_seconds'] if timing_path.exists() else 0
    total_seconds=summary['execution']['wall_seconds']+prior_seconds
    timing_note='本次曾按用户要求暂停；合计暂停前最后保存的计时与恢复段，未计入未保存轮次的中断损耗，也不包含暂停期间，因此为记录到的耗时下界。' if prior_seconds else ''
    lines += ['', '## 运行成本','',
              f'本阶段训练、选样和保存结果的主循环记录耗时{total_seconds/60:.1f}分钟。{timing_note}最终执行段进程记录的峰值CUDA已分配显存为{summary["execution"]["peak_cuda_mib"]:.1f} MiB。这里不包括依赖安装、旧缓存准备、启动检查、源域初始化和后续独立核验；也不等于整台电脑的总显存占用。',
              '', '| 组别 | 每条轨迹累计训练时间（秒） |','|---|---:|']
    for arm in protocol['arms']:
        seconds=[r['training_seconds'] for r in summary['rows'] if r['arm']==arm]
        lines.append(f'| {arm[0]} | {np.mean(seconds):.1f} |')
    lines += ['', '上表对本阶段各域、划分、种子取平均，累计所有非零预算点的训练时间；不包含选样、特征刷新和保存。伪标签组具有额外前向与反向计算，不能视为免费提升。',
              '', '## 相关方法','',
              '- [FixMatch](https://arxiv.org/abs/2001.07685)：伪标签与一致性训练的相关工作，本阶段没有复现其完整算法。',
              '- [Active Learning for Vision Language Models, WACV 2025](https://openaccess.thecvf.com/content/WACV2025/html/Safaei_Active_Learning_for_Vision_Language_Models_WACV_2025_paper.html)：校准不确定性、邻域信息与多样性选样的相关研究。',
              '', f'生成时间（UTC）：{datetime.now(timezone.utc).isoformat()}。数值由本阶段summary.json及逐轮记录生成。','']
    (args.output/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(dict(report=str(args.output/'report.md'),figures=len(figure_links),phase=phase)),flush=True)


if __name__=='__main__':
    main()
