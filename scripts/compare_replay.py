"""Validate regenerated learning curves and compare them with archived records (stdlib only)."""
import argparse
import json
import math
from pathlib import Path

from run_experiment import ROOT, STAGES


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(stage, artifact_root):
    archived = ROOT / 'experiments' / stage
    provenance = read(archived / 'provenance.json')
    old = archived / provenance['results_directory']
    new = artifact_root / 'replays' / stage / provenance['results_directory']
    execution = read(new / 'execution_complete.json')
    verification = read(new / 'summary.json')['verification']
    require(bool(verification), f'{stage}: analysis verification is missing')
    require(not any(value is False for value in verification.values()),
            f'{stage}: an analysis verification flag is false')
    paths = sorted(path.relative_to(old) for path in (old / 'runs').rglob('metrics.json'))
    actual = sorted(path.relative_to(new) for path in (new / 'runs').rglob('metrics.json'))
    require(len(paths) == provenance['expected_runs'], f'{stage}: archived run count is unexpected')
    require(paths == actual, f'{stage}: regenerated run files are missing or unexpected')
    points = same_accuracy = same_recall = same_order = same_labels = 0
    max_accuracy = max_recall = 0.0
    for path in paths:
        before, after = read(old / path), read(new / path)
        require(len(before) == len(after) == 9, f'{stage}/{path}: expected nine budget points')
        used = set()
        for index, (reference, row) in enumerate(zip(before, after)):
            context = f'{stage}/{path}, round {index}'
            require(row['round'] == index and row['budget'] == 65 * index, context + ': invalid budget')
            for key in ['domain', 'method', 'seed', 'mode', 'backbone', 'split']:
                require(row.get(key) == reference.get(key), context + ': mismatched ' + key)
            chosen = row['selected_ids']
            require(len(chosen) == (65 if index else 0), context + ': invalid query size')
            require(len(set(chosen)) == len(chosen) and not used.intersection(chosen),
                    context + ': duplicate selection')
            require(len(row['selected_labels']) == len(chosen), context + ': missing selected labels')
            used.update(chosen)
            for key in ['accuracy', 'macro_recall']:
                require(math.isfinite(row[key]) and 0 <= row[key] <= 1, context + ': invalid ' + key)
            accuracy = abs(row['accuracy'] - reference['accuracy']) * 100
            recall = abs(row['macro_recall'] - reference['macro_recall']) * 100
            points += 1
            same_accuracy += accuracy == 0
            same_recall += recall == 0
            same_order += chosen == reference['selected_ids']
            same_labels += row['selected_labels'] == reference['selected_labels']
            max_accuracy = max(max_accuracy, accuracy)
            max_recall = max(max_recall, recall)
    return {
        'stage': stage, 'runs': len(paths), 'budget_points': points,
        'exact': same_accuracy == same_recall == same_order == same_labels == points,
        'identical_accuracy_points': same_accuracy, 'identical_macro_recall_points': same_recall,
        'identical_selection_order_points': same_order, 'identical_selected_label_points': same_labels,
        'max_accuracy_difference_pp': max_accuracy, 'max_macro_recall_difference_pp': max_recall,
        'execution': execution, 'analysis_verification': verification,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact-root', type=Path, default=ROOT / 'artifacts')
    parser.add_argument('--stage', choices=STAGES, help='Check one completed stage; default checks all five')
    parser.add_argument('--require-exact', action='store_true', help='Exit nonzero if historical metrics or selections differ')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    stages = [compare(stage, args.artifact_root.resolve()) for stage in ([args.stage] if args.stage else STAGES)]
    exact = all(stage['exact'] for stage in stages)
    report = {
        'passed': exact or not args.require_exact, 'all_compared_points_exact': exact,
        'total_runs': sum(stage['runs'] for stage in stages),
        'total_budget_points': sum(stage['budget_points'] for stage in stages), 'stages': stages,
        'scope': 'Checks regenerated records and completed analysis summaries. Exact means accuracy, macro recall, '
                 'selection order and selected labels match; it does not mean timing or checkpoint bytes match. '
                 'Prediction recomputation and checkpoint reload checks are performed by each stage analysis.',
    }
    text = json.dumps(report, ensure_ascii=True, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n', encoding='utf-8')
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
