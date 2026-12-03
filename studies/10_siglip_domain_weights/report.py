"""Build a short report and comparison chart from the audited experiment."""
import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DOMAINS = ('Real', 'Clipart', 'Art', 'All')
NAMES = {'Real':'实拍图','Clipart':'剪贴画','Art':'艺术图','All':'三域平均'}
COLORS = ('#2563a8','#cb6728','#138066','#242c3d')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def lookup(data, budget, domain):
    return next(row for row in data['results']['tallies'] if row['budget']==budget and row['domain']==domain)


def table(data, budgets):
    rows = ['| 标注量 | 域 | B/16 原方案 | 对照方案 | 差值（百分点） | 胜/平/负 |',
            '|---:|---|---:|---:|---:|---:|']
    for budget in budgets:
        for domain in DOMAINS:
            row = lookup(data,budget,domain)
            rows.append(f'| {budget} | {NAMES[domain]} | {row["base_pct"]:.2f}% | {row["candidate_pct"]:.2f}% | '
                        f'{row["delta_pp"]:+.2f} | {row["wins"]}/{row["ties"]}/{row["losses"]} |')
    return rows


def macro_table(backbone, weights):
    rows=['| 条件 | 域 | 原方案宏平均召回率 | 对照宏平均召回率 | 差值（百分点） |',
          '|---|---|---:|---:|---:|']
    for label,data,budget in [('SigLIP 2，520 张',backbone,520),('调整权重，65 张',weights,65)]:
        for domain in ('Clipart','All'):
            group=[row for row in data['results']['rows'] if row['budget']==budget and
                   (domain=='All' or row['domain']==domain)]
            base,candidate=[100*mean(row[arm]['macro_recall'] for row in group) for arm in ('clip','candidate')]
            rows.append(f'| {label} | {NAMES[domain]} | {base:.2f}% | {candidate:.2f}% | {candidate-base:+.2f} |')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    runtime = args.results
    out = runtime/'report';out.mkdir(exist_ok=True)
    backbone,weights = (read(runtime/f'{phase}.json') for phase in ('backbone','weights'))
    audit,encoder = read(runtime/'audit.json'),read(runtime/'encoder.json')
    assert audit['passed'] and audit['refit_exact']==18 and audit['recomputed_pairs']==126
    end_all,end_clip = [lookup(backbone,520,domain)['delta_pp'] for domain in ('All','Clipart')]
    early = [lookup(weights,65,domain)['delta_pp'] for domain in ('All','Clipart')]
    auc = [lookup(weights,'auc_0_260',domain)['delta_pp'] for domain in ('All','Clipart')]
    gate = '达到' if end_all>=2 and end_clip>=3 else '未同时达到'
    lines = [
        '# SigLIP 2 同标签对照与低预算域权重', '',
        f'使用同一批标签，SigLIP 2 在 520 张标注下相对 CLIP B/16 的三域平均准确率变化为 **{end_all:+.2f} 个百分点**，剪贴画变化为 **{end_clip:+.2f} 个百分点**。{gate}三域 +2 和剪贴画 +3 个百分点的扩展参考值。', '',
        f'在固定 B/16 时，逐步增加目标域训练权重，使 65 张预算下的三域平均准确率变化 **{early[0]:+.2f} 个百分点**，剪贴画变化 **{early[1]:+.2f} 个百分点**。0–260 张预算曲线面积分别变化 **{auc[0]:+.2f}** 和 **{auc[1]:+.2f} 个百分点**。', '',
        '18 组条件覆盖两个历史划分、三个域和三个种子。每组都复用第九阶段 B/16 可靠性选样的标注 ID 与顺序，仅重新训练分类头。两套划分共享同一批原图。', '',
        '## 两种冻结骨干', '', *table(backbone,[65,130,260,520]), '',
        '## 固定 B/16 时的权重变化', '',
        '原方案对源域、目标域各给一半总权重。新方案让目标域在 65、130、195 张时依次占 12.5%、25%、37.5%，260 张起恢复 50%。因此 260 张与 520 张的权重完全相同。', '',
        *table(weights,[65,130,195]), '',
        '| 域 | 0–260 张曲线面积变化（百分点） | 胜/平/负 |','|---|---:|---:|',
    ]
    for domain in DOMAINS:
        row=lookup(weights,'auc_0_260',domain)
        lines.append(f'| {NAMES[domain]} | {row["delta_pp"]:+.2f} | {row["wins"]}/{row["ties"]}/{row["losses"]} |')
    lines += ['', '## 各类别等权表现', '', *macro_table(backbone,weights), '',
              '![标注预算下的准确率差值](effects.png)', '',
              '## 运行与核验', '',
              f'SigLIP 2 全量冻结提取 {encoder["images"]:,} 张图用时 {encoder["extraction_seconds"]:.1f} 秒，峰值 CUDA 已分配显存 {encoder["peak_cuda_allocated_mib"]:.0f} MiB。批量为 16。两项计算分别耗时 {backbone["seconds"]/60:.1f} 分钟（含特征提取）和 {weights["seconds"]/60:.1f} 分钟。', '',
              '90 个原 CLIP 条件的准确率与宏平均召回率复现一致，126 组对照的指标由保存的预测重新计算，另有 18 个分类器独立重拟合，预测逐图一致。新的权重和骨干都以固定标签序列评估，随模型变化重新查询标签的收益需通过主动学习实验测量。', '',
              '[实验协议与复现命令](../README.md) · [骨干结果](backbone.json) · [权重结果](weights.json) · [核验记录](audit.json)', '']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.2),layout='constrained')
    for axis,data,budgets,title in zip(axes,(backbone,weights),([65,130,260,520],[0,65,130,195,260]),
                                      ('SigLIP 2 versus CLIP B/16','Scheduled versus equal domain weights')):
        for name,color in zip(DOMAINS,COLORS):
            deltas=[0 if data is weights and budget in (0,260) else lookup(data,budget,name)['delta_pp'] for budget in budgets]
            axis.plot(budgets,deltas,label=name,color=color,marker='o',lw=2 if name=='All' else 1.4)
        axis.axhline(0,color='#9ca3af',linewidth=.8)
        axis.set(title=title,xlabel='Queried target labels',ylabel='Test accuracy difference (pp)',xticks=budgets)
        axis.grid(alpha=.2)
    axes[0].legend(loc='lower right',frameon=False)
    fig.savefig(out/'effects.png',dpi=180)
    plt.close(fig)
    print(out/'REPORT.md',flush=True)


if __name__=='__main__':
    main()
