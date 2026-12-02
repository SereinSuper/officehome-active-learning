"""Summarize audited trajectories and render per-domain learning curves."""
import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DOMAINS = ['Real', 'Clipart', 'Art']
METHODS = ['combined', 'badge', 'reliable']
NAMES = dict(combined='组合选样', badge='BADGE', reliable='可靠性选样')
COLORS = dict(combined='#275da9', badge='#d47b22', reliable='#1c855d')
METRICS = ['nauc', 'accuracy', 'macro_recall']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def select(rows, **criteria):
    return [row for row in rows if all(row[k] == v for k,v in criteria.items())]


def effects(first, second):
    rhs = {(row['split'],row['domain'],row['seed']):row for row in second}
    pairs = [(row,rhs[(row['split'],row['domain'],row['seed'])]) for row in first]
    assert len(pairs)==len(rhs)
    return {field: [100*(left[field]-right[field]) for left,right in pairs] for field in METRICS}


def win_count(deltas):
    return '/'.join(str(sum(test(x) for x in deltas)) for test in
                    [lambda x:x>1e-9,lambda x:abs(x)<=1e-9,lambda x:x< -1e-9])


def figure(rows, path):
    splits = list(dict.fromkeys(row['split'] for row in rows))
    fig,axes = plt.subplots(len(splits),3,figsize=(12.6,7),layout='constrained',sharex=True)
    for line,split in enumerate(splits):
        for col,domain in enumerate(DOMAINS):
            ax=axes[line,col]
            for key,style in [('B32','--'),('B16','-')]:
                for method in METHODS:
                    group = select(rows,backbone=key,method=method,domain=domain,split=split)
                    curve = [100*mean(row['accuracy'] for row in budget) for budget in zip(*(r['rows'] for r in group))]
                    ax.plot(range(0,521,65),curve,style,color=COLORS[method],marker='o',markersize=3,
                            label=f'{key} {method.upper() if method=="badge" else method}')
            ax.set_title(f'{domain} · {"original split" if split=="original" else "second split"}')
            ax.set_xticks([0,130,260,390,520]);ax.grid(alpha=.22)
            if col==0:ax.set_ylabel('Test accuracy (%)')
            if line==len(splits)-1:ax.set_xlabel('Queried target labels')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncols=3,frameon=False)
    fig.suptitle('Office-Home active learning with frozen CLIP features')
    fig.savefig(path,dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    out=args.output or args.results/'report';out.mkdir(parents=True,exist_ok=True)
    summary=read(args.results/'summary.json')
    audit=read(args.results/'audit.json')
    assert audit['passed'] and audit['points_verified']==972 and audit['exact_trajectory_replays']==12
    results=summary['results'];rows=results['trajectories']
    def contrast(a,b):
        d=effects(a,b)
        return f'{mean(d["nauc"]):+.2f} | {mean(d["accuracy"]):+.2f} | {win_count(d["nauc"])} | {win_count(d["accuracy"])}'
    backbone_deltas = [effects(select(rows,backbone='B16',method=m),select(rows,backbone='B32',method=m)) for m in METHODS]
    average={metric:mean(v for d in backbone_deltas for v in d[metric]) for metric in METRICS}
    b16=select(rows,backbone='B16')
    winner=max(METHODS,key=lambda m:mean(r['nauc'] for r in select(b16,method=m)))
    end_winner=max(METHODS,key=lambda m:mean(r['accuracy'] for r in select(b16,method=m)))
    lines = [
        '# 冻结 CLIP 骨干与主动学习对照', '',
        f'匹配同一选样策略时，B/16 相对 B/32 的平均归一化曲线面积变化为 **{average["nauc"]:+.2f} 个百分点**，520 张标注时的测试准确率变化为 **{average["accuracy"]:+.2f} 个百分点**。B/16 内，{NAMES[winner]}的平均曲线面积最高，{NAMES[end_winner]}的平均终点准确率最高。', '',
        '实验覆盖两套已有 Office-Home 划分、三个目标域、三个随机种子。首批随机 65 张在组内相同，其余七轮各策略自行选样。两种骨干均冻结，分类头和训练规则相同。nAUC 为 0 至 520 张预算上准确率曲线的归一化面积。表中差值的单位为百分点。', '',
        '## 同骨干选样方法对照', '',
        '| 骨干 | 策略 | nAUC | 520 张准确率 | 520 张宏平均召回率 |', '|---|---|---:|---:|---:|',
    ]
    for key in ['B32','B16']:
        for method in METHODS:
            group=select(rows,backbone=key,method=method)
            lines.append(f'| {key} | {NAMES[method]} | '+' | '.join(f'{100*mean(row[x] for row in group):.2f}%' for x in METRICS)+' |')
    lines+=['','| B/16 配对比较 | nAUC 差值 | 520 张准确率差值 | nAUC 胜/平/负 | 终点胜/平/负 |','|---|---:|---:|---:|---:|']
    for method,ref in [('reliable','combined'),('reliable','badge'),('badge','combined')]:
        lines.append(f'| {NAMES[method]} − {NAMES[ref]} | {contrast(select(b16,method=method),select(b16,method=ref))} |')
    lines+=['','## 更换骨干与固定样本对照','','| 策略 | B/16 − B/32 nAUC 差值 | 520 张准确率差值 | nAUC 胜/平/负 | 终点胜/平/负 |','|---|---:|---:|---:|---:|']
    for method in METHODS:
        lines.append(f'| {NAMES[method]} | {contrast(select(rows,backbone="B16",method=method),select(rows,backbone="B32",method=method))} |')
    lines+=['','以下只看组合策略，分别比较 B/16 自主选样与直接复用 B/32 的标注 ID。差值均以 B/32 同条件表现为基准。','',
            '| 域 | B/16 自主选样 520 张差值 | 固定样本 260 张差值 | 固定样本 520 张差值 |','|---|---:|---:|---:|']
    for domain in DOMAINS+['全部']:
        domain_filter={} if domain=='全部' else {'domain':domain}
        autonomous=effects(select(rows,backbone='B16',method='combined',**domain_filter),select(rows,backbone='B32',method='combined',**domain_filter))['accuracy']
        fixed = [mean(100*(r['B16']-r['B32']) for r in select(results['fixed'],budget=b,**domain_filter)) for b in [260,520]]
        lines.append(f'| {domain} | {mean(autonomous):+.2f} | {fixed[0]:+.2f} | {fixed[1]:+.2f} |')
    lines+=['','![两套划分上的主动学习曲线](curves.png)','','## 核验与成本','',
            f'完成 108 条轨迹、972 个预算点和 36 个固定标签对照。全部预测重算通过，12 条代表性轨迹重跑的选样 ID、顺序和预测完全一致。运行阶段耗时 {summary["execution_seconds"]/60:.1f} 分钟，重跑核验耗时 {audit["seconds"]/60:.1f} 分钟。', '',
            '| 图像骨干 | 提取图像和文本特征时间 | 峰值 CUDA 已分配显存 |','|---|---:|---:|']
    for key,item in results['cache'].items():
        lines.append(f'| {key} | {item["seconds"]:.1f} 秒 | {item["peak_cuda_allocated_mib"]:.0f} MiB |')
    lines += ['', '两套划分共享原图，配对计数用于描述收益。这里的可靠性选样与其他策略使用相同监督分类头，第六阶段用了 LoRA 和伪标签，数值应在各自协议下解读。', '',
              '[实验协议与运行方法](../README.md) · [逐轮汇总](summary.json) · [核验记录](audit.json)', '']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    figure(rows,out/'curves.png')
    print(out/'REPORT.md')


if __name__=='__main__':
    main()
