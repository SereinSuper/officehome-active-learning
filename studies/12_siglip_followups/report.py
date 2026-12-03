"""Render the three independent paired comparisons."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES={'Real':'实拍图','Clipart':'剪贴画','Art':'艺术图','All':'三域平均'}
COLORS=('#2764aa','#c96421','#178266','#222b3b')
PHASES={
    'cluster':('聚类首批选样','Clustered initial batch',(65,130,195,260,'auc')),
    'propagation':('近邻传播','Neighbor propagation',(130,260,390,520)),
    'backbone':('冻结 So400m','Frozen So400m',(260,520)),
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def group(rows,budget,domain='All'):
    selection=[r for r in rows if r['budget']==budget and (domain=='All' or r['domain']==domain)]
    assert len(selection)==(18 if domain=='All' else 6)
    return selection


def stats(rows,budget,domain='All'):
    items=group(rows,budget,domain)
    acc=[100*mean(r[key]['accuracy'] for r in items) for key in ('baseline','new')]
    diffs=[100*(r['new']['accuracy']-r['baseline']['accuracy']) for r in items]
    return (*acc,mean(diffs),f'{sum(d>1e-10 for d in diffs)}/{sum(abs(d)<=1e-10 for d in diffs)}/{sum(d < -1e-10 for d in diffs)}')


def table(rows,budgets):
    lines=['| 预算 | 域 | 基线 | 新方案 | 差值（百分点） | 胜/平/负 |',
           '|---|---|---:|---:|---:|---:|']
    for budget in budgets:
        for domain in NAMES:
            base,new,delta,tally=stats(rows,budget,domain)
            caption='0–260 曲线面积' if budget=='auc' else str(budget)
            lines.append(f'| {caption} | {NAMES[domain]} | {base:.2f}% | {new:.2f}% | {delta:+.2f} | {tally} |')
    return lines


def plot(data,path):
    fig,grid=plt.subplots(1,len(data),figsize=(4.2*len(data),4.1),layout='constrained',squeeze=False,sharey=True)
    axes=grid[0]
    for axis,phase in zip(axes,data):
        _,title,budgets=PHASES[phase]
        labels=[b for b in budgets if isinstance(b,int)]
        for domain,color in zip(NAMES,COLORS):
            y=[stats(data[phase],b,domain)[2] for b in labels]
            axis.plot(labels,y,marker='o',color=color,label=domain,lw=2 if domain=='All' else 1.4)
        axis.axhline(0,color='#9ba2ac',lw=.8)
        axis.set(title=title,xlabel='Queried target labels',xticks=labels)
        axis.grid(alpha=.18)
    axes[0].set_ylabel('Test accuracy change (percentage points)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=4,frameon=False)
    fig.savefig(path,dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('--cpu-only',action='store_true',help='Render the verified Base experiments while So400m is pending')
    args=parser.parse_args();root=args.results;out=root/'report';out.mkdir(exist_ok=True)
    audit_name='audit_cpu.json' if args.cpu_only else 'audit.json'
    audit=read(root/audit_name)
    assert audit['passed'] and audit['accuracy_points']==(144 if args.cpu_only else 180)
    phases=('cluster','propagation') if args.cpu_only else tuple(PHASES)
    results={phase:read(root/f'{phase}.json') for phase in phases}
    data={phase:entry['rows'] for phase,entry in results.items()}
    cluster65=stats(data['cluster'],65,'Clipart')
    cluster_auc=stats(data['cluster'],'auc')
    meets=cluster65[2]>=2 and cluster_auc[2]>0
    first=group(data['cluster'],65,'Clipart')
    covered=[mean(row[key] for row in first) for key in ('base_coverage','coverage')]
    prop390=stats(data['propagation'],390)
    prop_rows=group(data['propagation'],390)
    baseline520=100*mean(row['baseline_520'] for row in prop_rows)
    if args.cpu_only:
        backbone_summary='So400m 的同标签对照等待官方预训练权重，表中汇总已核验的两项 Base 实验。'
    else:
        bone260=stats(data['backbone'],260)
        bone520=stats(data['backbone'],520)
        clip520=stats(data['backbone'],520,'Clipart')
        art520=stats(data['backbone'],520,'Art')
        encoder=read(root/'so400m_encoder.json')
        backbone_summary=(f'冻结 So400m 在 260 张时的三域平均为 **{bone260[1]:.2f}%**，'
                          f'同预算变化 **{bone260[2]:+.2f} 个百分点**，相对 Base 520 张的变化为 '
                          f'**{bone260[1]-bone520[0]:+.2f} 个百分点**。520 张时三域平均从 **{bone520[0]:.2f}%** 变为 **{bone520[1]:.2f}%**'
                          f'（{bone520[2]:+.2f} 个百分点）。剪贴画差值为 **{clip520[2]:+.2f}**，'
                          f'艺术图为 **{art520[2]:+.2f}** 个百分点。')
    lines=[
        '# SigLIP 2 改进实测','',
        '基线为 SigLIP 2 Base＋可靠性选样＋渐进权重。每项对照使用相同的两套 Office-Home 划分、三个目标域和三个种子，共 18 组条件。两套划分共享原图。', '',
        f'聚类使首批 65 张时的剪贴画准确率从 **{cluster65[0]:.2f}%** 变为 **{cluster65[1]:.2f}%**（{cluster65[2]:+.2f} 个百分点），0–260 张三域曲线面积变化 **{cluster_auc[2]:+.2f} 个百分点**。{ "达到" if meets else "未达到" }预设的双指标门槛。', '',
        f'近邻传播在 390 张时达到 **{prop390[1]:.2f}%**，同预算差值 **{prop390[2]:+.2f} 个百分点**，相对基线 520 张的 {baseline520:.2f}% 差 **{prop390[1]-baseline520:+.2f} 个百分点**。', '',
        backbone_summary,'',
        '## 聚类首批选样', '',
        f'剪贴画首批实际标签覆盖的类别数从平均 **{covered[0]:.1f}/65** 变为 **{covered[1]:.1f}/65**。类别数在查询标签后统计。', '',
        *table(data['cluster'],PHASES['cluster'][2]), '',
        '## 近邻传播与伪标签', '',
        '每个预算均复用相同的人工标注 ID。以下是目标训练池内传播后再拟合分类头的结果。表中是真实测试指标。', '',
        *table(data['propagation'],PHASES['propagation'][2]), '',
        '| 标注预算 | 平均采用的伪标签数 |','|---:|---:|',
    ]
    for budget in PHASES['propagation'][2]:
        lines.append(f'| {budget} | {mean(row["pseudo_count"] for row in group(data["propagation"],budget)):.1f} |')
    backbone_link=''
    if not args.cpu_only:
        conversion_link=''
        if encoder.get('weight_source',{}).get('format')=='official_google_big_vision_npz':
            conversion=read(root/'so400m_conversion_audit.json')
            assert conversion['expected_visual_tensor_shapes']==448 and len(conversion['samples'])==8
            conversion_line=(f'使用 Google Big Vision 原始检查点，经视觉塔转换后核对了 {conversion["expected_visual_tensor_shapes"]} 个参数形状，'
                             f'抽查的 {len(conversion["samples"])} 段、共 {conversion["compared_bytes"]:,} 字节均与官方 Hugging Face 张量一致。')
            conversion_link=' · [权重转换核验](so400m_conversion_audit.json)'
        else:
            conversion_line='使用完整 SHA256 校验通过的 Google Hugging Face 权重。'
        lines+=['','## 冻结 So400m 同标签对照','',*table(data['backbone'],PHASES['backbone'][2]),'',
                f'{encoder["device"]} 上批量为 {encoder["batch"]}，128 张源域测速用时 {encoder["benchmark_seconds"]:.2f} 秒，'
                f'峰值 CUDA 已分配显存 {encoder["peak_cuda_allocated_mib"]:.0f} MiB。实际提取 {encoder["images"]:,} 张图用时 {encoder["extraction_seconds"]:.1f} 秒。','',
                conversion_line]
        backbone_link=' · [骨干结果](backbone.json)'+conversion_link
    lines+=['','![各预算下的准确率差值](effects.png)', '',
            f'从保存的逐图预测重新计算了 {audit["accuracy_points"]} 个预算点和 {audit["curve_areas"]} 个预算曲线面积。独立重跑 {audit["representative_conditions"]} 个代表条件，查询 ID、伪标签和预测一致。', '',
            f'[实验协议与复现命令](../README.md) · [聚类结果](cluster.json) · [传播结果](propagation.json){backbone_link} · [核验记录]({audit_name})', '']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    plot(data,out/'effects.png')
    print(out/'REPORT.md',flush=True)


if __name__=='__main__':
    main()
