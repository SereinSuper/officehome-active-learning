"""Summarize audited SigLIP learning curves and low-budget weight comparisons."""
import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
ARMS=('combined','badge','reliable','reliable_scheduled')
DOMAINS=('Real','Clipart','Art')
NAMES=dict(combined='组合选样',badge='BADGE',reliable='可靠性选样',reliable_scheduled='可靠性选样＋渐进权重')
LABELS=dict(combined='Combined',badge='BADGE',reliable='Reliability',reliable_scheduled='Reliability + scheduled weights')
COLORS=dict(combined='#2b63ab',badge='#cb6c25',reliable='#278363',reliable_scheduled='#7b50a2')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def frame(rows,arm,domain=None):
    return [row for row in rows if row['arm']==arm and (domain is None or row['domain']==domain)]


def avg(rows,key):
    return 100*mean(row[key] for row in rows)


def pairs(a,b,key):
    index=lambda row:(row['split'],row['domain'],row['seed'])
    ref={index(row):row[key] for row in b}
    assert len(a)==len(b)
    return [100*(row[key]-ref[index(row)]) for row in a]


def tally(values):
    return f'{sum(v>1e-10 for v in values)}/{sum(abs(v)<=1e-10 for v in values)}/{sum(v < -1e-10 for v in values)}'


def figure(rows,path):
    splits=list(dict.fromkeys(row['split'] for row in rows))
    fig,axes=plt.subplots(2,3,figsize=(12.4,6.8),layout='constrained',sharex=True)
    for i,split in enumerate(splits):
        for j,domain in enumerate(DOMAINS):
            axis=axes[i,j]
            for arm in ARMS:
                group=[row for row in frame(rows,arm,domain) if row['split']==split]
                y=[100*mean(row['rows'][step]['accuracy'] for row in group) for step in range(9)]
                axis.plot(range(0,521,65),y,marker='o',markersize=3,color=COLORS[arm],label=LABELS[arm])
            axis.set(title=f'{domain} · {"original split" if split=="original" else "second split"}',xticks=[0,130,260,390,520])
            axis.grid(alpha=.22)
            if j==0:axis.set_ylabel('Test accuracy (%)')
            if i==1:axis.set_xlabel('Queried target labels')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncols=2,frameon=False)
    fig.suptitle('Closed-loop active learning with frozen SigLIP 2')
    fig.savefig(path,dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    args=parser.parse_args();runtime=args.results;out=runtime/'report';out.mkdir(exist_ok=True)
    summary=read(runtime/'summary.json');rows=summary['results'];audit=read(runtime/'audit.json')
    assert audit['passed'] and len(rows)==72 and audit['points']==648 and audit['fixed_points']==162
    winner=max(ARMS,key=lambda arm:avg(frame(rows,arm),'accuracy'))
    clipwinner=max(ARMS,key=lambda arm:avg(frame(rows,arm,'Clipart'),'accuracy'))
    clipbest=avg(frame(rows,clipwinner,'Clipart'),'accuracy')
    clipwinners='、'.join(NAMES[arm] for arm in ARMS if abs(avg(frame(rows,arm,'Clipart'),'accuracy')-clipbest)<1e-10)
    aucwinner=max(ARMS,key=lambda arm:avg(frame(rows,arm),'nauc'))
    lines=['# SigLIP 2 闭环主动学习与域权重结果','',
           f'520 张预算下，三域平均最高为 **{avg(frame(rows,winner),"accuracy"):.2f}%**（{NAMES[winner]}），剪贴画最高为 **{clipbest:.2f}%**（{clipwinners}）。0–520 张预算曲线面积最高的方案为{NAMES[aucwinner]}。', '',
           '每个条件共享首批 65 张随机标签。之后七轮由各自 SigLIP 2 分类器和选样规则决定。两套历史划分共享 Office-Home 原图。本报告按域、划分、种子等权汇总。', '',
           '## 选样策略与终点准确率','',
           '| 方法 | 实拍图 520 | 剪贴画 520 | 艺术图 520 | 三域平均 520 | 0–520 曲线面积 | 520 宏平均召回率 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        group=frame(rows,arm)
        values=[avg(frame(rows,arm,domain),'accuracy') for domain in DOMAINS]
        values += [avg(group,key) for key in ('accuracy','nauc','macro_recall')]
        lines.append(f'| {NAMES[arm]} | '+' | '.join(f'{value:.2f}%' for value in values)+' |')
    lines+=['','| 配对差值（百分点） | 0–260 曲线面积 | 0–520 曲线面积 | 520 准确率 | 520 胜/平/负 |',
            '|---|---:|---:|---:|---:|']
    for candidate,base in [('badge','combined'),('reliable','combined'),('reliable','badge'),('reliable_scheduled','reliable')]:
        effects=[pairs(frame(rows,candidate),frame(rows,base),key) for key in ('low_nauc','nauc','accuracy')]
        lines.append(f'| {NAMES[candidate]} − {NAMES[base]} | '+' | '.join(f'{mean(v):+.2f}' for v in effects)+f' | {tally(effects[-1])} |')
    lines+=['','## 固定标注的低预算权重对照','',
            '直接复用三个常规方案每轮已查询的图像。目标域权重在 65、130、195 张时依次为 12.5%、25%、37.5%，260 张恢复 50%。下表汇总三个策略的配对差值。', '',
            '| 预算 | 三域准确率差值（百分点） | 剪贴画差值（百分点） | 三域胜/平/负 |', '|---|---:|---:|---:|']
    base_rows=[row for row in rows if row['arm']!='reliable_scheduled']
    for budget in (65,130,195,'0–260 曲线面积'):
        if isinstance(budget,int):
            values=[100*(next(point['accuracy'] for point in row['fixed'] if point['budget']==budget)-
                         row['rows'][budget//65]['accuracy']) for row in base_rows]
        else:
            values=[100*(row['fixed_low_nauc']-row['low_nauc']) for row in base_rows]
        clip=[v for row,v in zip(base_rows,values) if row['domain']=='Clipart']
        lines.append(f'| {budget} | {mean(values):+.2f} | {mean(clip):+.2f} | {tally(values)} |')
    lines.extend(['','65 张时同一条件的三个策略共用首批标签，配对计数包含重复初始条件。','',
                  '## CLIP B/16 历史对照','',
                  '| 选样策略 | B/16 三域 520 | SigLIP 2 三域 520 | 三域差值（百分点） | 剪贴画差值（百分点） |',
                  '|---|---:|---:|---:|---:|'])
    reference=read(ROOT/'studies/09_backbone_active_learning/results/summary.json')['results']['trajectories']
    for arm in ARMS[:3]:
        baseline=[row for row in reference if row['backbone']=='B16' and row['method']==arm]
        a=frame(rows,arm)
        difference=pairs(a,baseline,'accuracy')
        clip=pairs(frame(rows,arm,'Clipart'),[r for r in baseline if r['domain']=='Clipart'],'accuracy')
        lines.append(f'| {NAMES[arm]} | {avg(baseline,"accuracy"):.2f}% | {avg(a,"accuracy"):.2f}% | {mean(difference):+.2f} | {mean(clip):+.2f} |')
    fixed=read(ROOT/'studies/10_siglip_domain_weights/results/backbone.json')['results']['rows']
    fixed_ref=[dict(row,accuracy=row['candidate']['accuracy']) for row in fixed if row['budget']==520]
    self_label=frame(rows,'reliable')
    delta=mean(pairs(self_label,fixed_ref,'accuracy'))
    clip_delta=mean(pairs(frame(rows,'reliable','Clipart'),[r for r in fixed_ref if r['domain']=='Clipart'],'accuracy'))
    lines += ['', f'与沿用 B/16 所选标签的 SigLIP 2 固定样本对照相比，SigLIP 2 自主运行可靠性选样时，终点准确率三域变化 **{delta:+.2f} 个百分点**，剪贴画变化 **{clip_delta:+.2f} 个百分点**。', '',
              '![两套划分上的预算曲线](curves.png)','','## 核验与运行成本','',
              f'72 条轨迹、648 个预算点和 162 个固定样本点均通过指标复算。8 条代表轨迹独立重跑的查询顺序与预测逐项一致。执行耗时 {summary["seconds"]/60:.1f} 分钟，核验重跑耗时 {audit["seconds"]/60:.1f} 分钟。图像特征复用第十阶段缓存。', '',
              '[实验协议与复现命令](../README.md) · [逐轮结果](summary.json) · [核验记录](audit.json)', '']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    figure(rows,out/'curves.png')
    print(out/'REPORT.md',flush=True)


if __name__=='__main__':
    main()
