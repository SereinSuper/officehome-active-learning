"""Prepare a self-contained research report and evidence figures; no model training."""
import argparse, json, re
from pathlib import Path
from statistics import mean
from collections import Counter
from research_figures import build_figures

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('repo',type=Path)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--date',default='2026-12-11')
    args=ap.parse_args();repo=args.repo.resolve();out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    def read(rel):return json.loads((repo/rel).read_text(encoding='utf-8'))
    rows = read('studies/13_so400m_active/results/metrics.json')
    assert len(rows) == 648
    ids = [(r['arm'], r['split'], r['domain'], r['seed'], r['budget']) for r in rows]
    assert len(ids) == len(set(ids)), 'Duplicate metric conditions'
    def get(arm, budget, domain=None, field='accuracy'):
        selected = [r for r in rows if r['arm'] == arm and r['budget'] == budget
                    and (domain is None or r['domain'] == domain)]
        assert len(selected) == (18 if domain is None else 6)
        return mean(r[field] for r in selected) * 100
    def wins(budget, domain=None):
        points = {}
        for r in rows:
            if r['budget'] == budget and (domain is None or r['domain'] == domain):
                points.setdefault((r['split'], r['domain'], r['seed']), {})[r['arm']] = r['accuracy']
        diffs = [x['propagation'] - x['fixed'] for x in points.values()]
        return '/'.join(str(sum(test(d) for d in diffs)) for test in
                        (lambda d: d > 1e-12, lambda d: abs(d) <= 1e-12, lambda d: d < -1e-12))
    tables = {}
    tables['propagation_table'] = [['预算／域', '固定标签', '加传播', '差值／点', '胜／平／负']]
    for b in (130, 260):
        for d, name in ((None, '三域'), ('Clipart', '剪贴画'), ('Art', '艺术图'), ('Real', '实拍图')):
            a, v = get('fixed', b, d), get('propagation', b, d)
            tables['propagation_table'].append([f'{b}／{name}', f'{a:.2f}%', f'{v:.2f}%', f'{v-a:+.2f}', wins(b, d)])
    tables['acquisition_table'] = [['预算／三域均值', '固定历史标签', '组合自主', '可靠性自主', '聚类＋可靠性']]
    for b in (130, 260):
        tables['acquisition_table'].append([str(b)] + [f'{get(a,b):.2f}%' for a in ('fixed', 'combined', 'reliable', 'cluster')])
    tables['endpoint_table'] = [['520 张方案', '三域准确率', '相对固定／点', '宏平均召回']]
    for a, n in [('fixed', '固定历史标签'), ('propagation', '近邻传播'), ('combined', '组合自主'), ('reliable', '可靠性自主'), ('cluster', '聚类首批＋可靠性')]:
        tables['endpoint_table'].append([n, f'{get(a,520):.2f}%', f'{get(a,520)-get("fixed",520):+.2f}', f'{get(a,520,field="macro_recall"):.2f}%'])
    counts = []
    for stage in sorted((repo / 'experiments').iterdir()):
        if (stage / 'provenance.json').exists():
            counts.append((stage.name[:2], read(str(stage.relative_to(repo) / 'provenance.json'))['expected_runs']))
    assert [c for _, c in counts] == [36,84,54,315,54,108]
    count09 = len(read('studies/09_backbone_active_learning/results/summary.json')['results']['trajectories'])
    count11 = len(read('studies/11_siglip_active_learning/results/summary.json')['results'])
    groups = Counter((r['arm'], r['split'], r['domain'], r['seed']) for r in rows if r['arm'] in ('combined','reliable','cluster'))
    assert len(groups) == 54 and set(groups.values()) == {8}
    counts += [('09', count09), ('11', count11), ('13', len(groups))]
    assert sum(c for _, c in counts) == 885
    names = ['ResNet 基线', 'ResNet 微调', '冻结 CLIP', '语义分歧与消融', 'CLIP LoRA', '可靠性与伪标签', 'CLIP 骨干闭环', 'SigLIP 2 闭环', 'So400m 自主查询']
    tables['workload_table'] = [['阶段', '正式闭环工作', '完整轨迹数']] + [[s,n,str(c)] for (s,c),n in zip(counts,names)] + [['合计','上述归档轨迹','885']]
    high_budget_path = Path(__file__).with_name('high_budget_evidence.json')
    high_budget = json.loads(high_budget_path.read_text(encoding='utf-8'))
    source_train = high_budget['protocol']['source_train']
    full_budgets = [domain['full']['budget'] for domain in high_budget['domains'].values()]
    tables['high_budget_table'] = [['每域真标签预算','单模型带标签训练图数（含源域）','三域平均准确率','宏平均召回率']]
    for b, metric in high_budget['overall'].items():
        if b == 'full':
            label = '各域全部候选图'
            image_count = f'{source_train + min(full_budgets):,} 至 {source_train + max(full_budgets):,}'
        else:
            label, image_count = f'{int(b):,} 张', f'{source_train + int(b):,}'
        tables['high_budget_table'].append([label, image_count, f"{metric['accuracy']:.2%}", f"{metric['macro_recall']:.2%}"])
    evidence = [
        ('E01','阶段 01','experiments/01_baseline/archive_notes/report.md'),
        ('E02','阶段 02','experiments/02_resnet_finetuning/archive_notes/report.md'),
        ('E03','阶段 03','experiments/03_frozen_clip/archive_notes/report.md'),
        ('E04','阶段 04','experiments/04_semantic_exploration/archive_notes/report.md'),
        ('E05','阶段 05','experiments/05_lora_active_learning/archive_notes/report.md'),
        ('E06','阶段 06','experiments/06_reliable_active_learning/RESULTS.md'),
        ('E07','阶段 07','studies/07_training_capacity/results/report/report.md'),
        ('E08','阶段 08','studies/08_clip_backbone/results/REPORT.md'),
        ('E09','阶段 09','studies/09_backbone_active_learning/results/REPORT.md'),
        ('E10','阶段 10','studies/10_siglip_domain_weights/results/REPORT.md'),
        ('E11','阶段 11','studies/11_siglip_active_learning/results/REPORT.md'),
        ('E12','阶段 12','studies/12_siglip_followups/results/REPORT.md'),
        ('E13','阶段 13','studies/13_so400m_active/results/REPORT.md'),
        ('E14','累计贡献','docs/cumulative_accuracy_summary.md'),
        ('E15','独立环境复现','docs/clean_environment_validation.md'),
        ('E16','高预算与全量训练','reports/course_final/source/high_budget_evidence.json'),
    ]
    root_url = 'https://github.com/SereinSuper/officehome-active-learning/blob/main/'
    tables['evidence_table'] = [['编号／内容','仓库内证据路径（点击访问）']]
    for key, name, rel in evidence:
        assert (high_budget_path if key == 'E16' else repo / rel).is_file(), rel
        tables['evidence_table'].append([f'{key}／{name}', f'[{rel}]({root_url}{rel})'])
    content = Path(__file__).with_name('research_content.md').read_text(encoding='utf-8')
    for k, values in tables.items():
        md = '\n'.join(['| ' + ' | '.join(row) + ' |' for row in values[:1]] +
                       ['| ' + ' | '.join(['---'] * len(values[0])) + ' |'] +
                       ['| ' + ' | '.join(row) + ' |' for row in values[1:]])
        content = content.replace('{{'+k+'}}', md)
    assert '{{' not in content
    for token in ('31.42', '885', '13 个阶段', '92.09', '93.18', '94.67'):
        assert token in content, token
    title = '有限标注下的跨域图像识别'
    subtitle = '表示能力、主动查询与标签利用的系统研究'
    md_content = re.sub(r'(!\[[^\]]*\]\()([^)]*)(\))', lambda m: m[1]+(m[2].replace('reports/course_final/','') if m[2].startswith('reports/course_final/') else '../../'+m[2])+m[3], content)
    (out / 'course_research_report.md').write_text(f'# {title}\n\n{subtitle}\n\n第五组，成员 A、B、C、D；材料更新 {args.date}\n\n'+md_content, encoding='utf-8')

    build_figures(out/'figures', rows, high_budget)
    print('Prepared the report and seven figures, and verified 648 legacy metric points and 885 legacy trajectories.')

if __name__=='__main__':main()
