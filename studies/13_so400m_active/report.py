"""Summarize the matched So400m comparisons and render their learning curves."""
import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DOMAINS = {'All': '三域平均', 'Clipart': '剪贴画', 'Art': '艺术图', 'Real': '实拍图'}
ARMS = {'fixed': '固定原标注', 'propagation': '近邻传播', 'combined': '组合选样',
        'reliable': '可靠性选样', 'cluster': '聚类首批＋可靠性'}
COLORS = {'fixed': '#252b38', 'propagation': '#05816e', 'combined': '#ae4e09',
          'reliable': '#265da4', 'cluster': '#7b4b9b'}
ENGLISH = {'fixed': 'Fixed labels', 'propagation': 'Label propagation', 'combined': 'Combined',
           'reliable': 'Reliability', 'cluster': 'Cluster + reliability'}
FOCUS = (130, 260)
COMPARISONS = (('fixed', 'propagation'), ('fixed', 'combined'), ('fixed', 'reliable'),
               ('fixed', 'cluster'), ('combined', 'reliable'), ('reliable', 'cluster'))


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def paired(rows, baseline, candidate, budget, domain, metric='accuracy'):
    def by_key(arm):
        return {(row['split'], row['domain'], row['seed']): row[metric] for row in rows
                if row['arm'] == arm and row['budget'] == budget and (domain == 'All' or row['domain'] == domain)}

    left, right = by_key(baseline), by_key(candidate)
    assert left.keys() == right.keys() and len(left) == (18 if domain == 'All' else 6)
    diffs = {key: 100 * (right[key] - left[key]) for key in left}
    wins = sum(value > 1e-10 for value in diffs.values())
    losses = sum(value < -1e-10 for value in diffs.values())
    split_means = {split: mean(v for key, v in diffs.items() if key[0] == split)
                   for split in sorted({key[0] for key in diffs})}
    return dict(base=100 * mean(left.values()), new=100 * mean(right.values()), delta=mean(diffs.values()),
                wins=wins, ties=len(diffs) - wins - losses, losses=losses, splits=split_means,
                stable=(3 * wins >= 2 * len(diffs) and min(split_means.values()) > 1e-10))


def plot(rows, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout='constrained')
    for ax, domain in zip(axes, ('All', 'Clipart', 'Art')):
        for arm in ARMS:
            budgets = sorted({row['budget'] for row in rows if row['arm'] == arm})
            accuracy = [paired(rows, 'fixed', arm, budget, domain)['new'] for budget in budgets]
            ax.plot(budgets, accuracy, color=COLORS[arm], label=ENGLISH[arm], marker='o', markersize=3.5)
        ax.set(title='All domains' if domain == 'All' else domain, xlabel='Queried target labels',
               xticks=[65, 130, 260, 390, 520])
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Test accuracy (%)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=5, frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def summarize(root):
    fixed = read(root / 'propagation.json')
    acquisition = read(root / 'acquisition.json')
    rows = fixed['rows'] + acquisition['rows']
    encoder = read(root / 'encoder.json')
    audit = read(root / 'audit.json')
    assert audit['passed'] and audit['accuracy_points'] == len(rows) == 648
    tables = []
    for baseline, candidate in COMPARISONS:
        for budget in FOCUS:
            for domain in DOMAINS:
                tables.append(dict(baseline=baseline, candidate=candidate, budget=budget, domain=domain,
                                   **paired(rows, baseline, candidate, budget, domain)))
    return rows, encoder, audit, tables


def signed(value):
    return f'{0.0 if abs(value) < .005 else value:+.2f}'


def describe(item, flag=False):
    stable = ' ✓' if flag and item['stable'] else ''
    return (f'{item["new"]:.2f}%（{signed(item["delta"])}，'
            f'{item["wins"]}/{item["ties"]}/{item["losses"]}）{stable}')


def make_report(root):
    rows, encoder, audit, tables = summarize(root)
    out = root / 'report'
    out.mkdir(exist_ok=True)
    lines = ['# So400m 近邻传播与自主选样实测', '',
             '沿用两套 Office-Home 划分、三个目标域和三个种子。固定标注基线用 So400m 重拟合分类头，目标域标签 ID 来自第十一阶段。每项实验共 18 组配对。', '',
             '## 固定原标注的近邻传播', '',
             '| 标注数 | 目标域 | 固定原标注 | 加传播（变化百分点，胜/平/负） | 原始 / 分层划分差值 | 稳定提升 |',
             '|---:|---|---:|---:|---:|---|']
    for item in tables:
        if item['candidate'] != 'propagation':
            continue
        ordered_splits = sorted(item['splits'], key=lambda key: key != 'original')
        splits = ' / '.join(signed(item['splits'][key]) for key in ordered_splits)
        stable = '是' if item['stable'] else '否'
        lines.append(f'| {item["budget"]} | {DOMAINS[item["domain"]]} | {item["base"]:.2f}% | {describe(item)} | {splits} | {stable} |')
    pseudo_counts = {budget: mean(row['pseudo_count'] for row in rows
                                  if row['arm'] == 'propagation' and row['budget'] == budget)
                     for budget in FOCUS}
    lines += ['', f'130 和 260 张预算下，平均分别纳入 {pseudo_counts[130]:.1f} 和 {pseudo_counts[260]:.1f} 张目标训练池伪标签。', '',
              '## So400m 自主选样', '',
              '组合和可靠性选样使用相同的随机首批。聚类方案单独更换首批，后续使用可靠性选样。表中变化量以固定标签基线为参照，✓ 表示达到预设稳定标准。', '',
              '| 标注数 | 目标域 | 固定原标注 | 组合选样 | 可靠性选样 | 聚类首批＋可靠性 |',
              '|---:|---|---:|---:|---:|---:|']
    for budget in FOCUS:
        for domain in DOMAINS:
            items = [item for item in tables if item['baseline'] == 'fixed' and item['candidate'] != 'propagation'
                     and item['budget'] == budget and item['domain'] == domain]
            lines.append(f'| {budget} | {DOMAINS[domain]} | {items[0]["base"]:.2f}% | '
                         + ' | '.join(describe(item, flag=True) for item in items) + ' |')
    coverage = []
    for domain in DOMAINS:
        before, after = [mean(row['label_coverage'] for row in rows if row['arm'] == arm and row['budget'] == 65
                              and (domain == 'All' or row['domain'] == domain)) for arm in ('reliable', 'cluster')]
        coverage.append(f'{DOMAINS[domain]} {before:.1f} → {after:.1f}')
    lines += ['', '首批 65 张查询后，聚类选样的实际类别覆盖变化为' + '、'.join(coverage) + '。', '',
              '## 自主选样的直接对照', '',
              '| 标注数 | 目标域 | 可靠性相对组合（百分点，胜/平/负） | 聚类首批相对随机首批（百分点，胜/平/负） |',
              '|---:|---|---:|---:|']
    for budget in FOCUS:
        for domain in DOMAINS:
            items = [item for item in tables if item['baseline'] in ('combined', 'reliable')
                     and item['budget'] == budget and item['domain'] == domain]
            annotation = [f'{signed(x["delta"])}，{x["wins"]}/{x["ties"]}/{x["losses"]}' + (' ✓' if x['stable'] else '')
                          for x in items]
            lines.append(f'| {budget} | {DOMAINS[domain]} | ' + ' | '.join(annotation) + ' |')
    lines += ['', '## 520 张的三域平均', '',
              '| 方案 | 准确率 | 相对同预算固定标注（百分点） | 宏平均召回率 |',
              '|---|---:|---:|---:|']
    for arm in ARMS:
        point = paired(rows, 'fixed', arm, 520, 'All')
        recall = paired(rows, 'fixed', arm, 520, 'All', 'macro_recall')
        lines.append(f'| {ARMS[arm]} | {point["new"]:.2f}% | {signed(point["delta"])} | {recall["new"]:.2f}% |')
    lines += ['', '![各方法在三个指标上的学习曲线](learning_curves.png)', '',
              '稳定提升要求两套划分均为正，且至少三分之二的配对条件获胜。差值与胜负按四舍五入前的准确率计算。', '',
              f'补齐 **{encoder["new_rows"]:,}** 张，耗时 **{encoder["extraction_seconds"]:.1f} 秒**，'
              f'原有 {encoder["previous_rows"]:,} 个向量逐行一致。复算 {audit["accuracy_points"]} 个预算点，'
              f'独立复跑 {audit["representative_conditions"]} 个代表条件，固定标注方案的 {audit["prior_matched_points"]} 个历史预算点一致。', '',
              '[实验协议与复现](../README.md) · [逐条件指标](metrics.json) · [配对表](comparisons.json) · [核验记录](audit.json)', '']
    (out / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    for filename, value in [('metrics.json', rows), ('comparisons.json', tables)]:
        (out / filename).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    plot(rows, out / 'learning_curves.png')
    print(out / 'REPORT.md', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    make_report(parser.parse_args().results)
