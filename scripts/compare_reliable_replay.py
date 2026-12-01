"""Strictly compare a completed stage06 replay against its archived real records."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['pilot','full'],required=True)
    parser.add_argument('--artifact-root',type=Path,default=ROOT/'artifacts')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    archived = ROOT/'experiments/06_reliable_active_learning'/(args.phase+'_results')
    replay = args.artifact_root.resolve()/'replays/06_reliable_active_learning'/args.phase
    reference_summary = read(archived/'summary.json')
    actual_summary = read(replay/'summary.json')
    assert actual_summary['verification']['metrics_recomputed']
    assert actual_summary['verification']['source_test_and_pseudo_isolation']
    paths = sorted(path.relative_to(archived) for path in (archived/'runs').rglob('metrics.json'))
    actual_paths = sorted(path.relative_to(replay) for path in (replay/'runs').rglob('metrics.json'))
    assert paths==actual_paths and len(paths)==reference_summary['execution']['runs']
    count = 0
    differences = []
    expected_protocol = read(archived/'protocol.json')
    actual_protocol = read(replay/'protocol.json')
    for key in ['phase','splits','arms','seeds','domains','rounds','query_size',
                'config','rule','code_sha256','cache_sha256']:
        if expected_protocol[key] != actual_protocol[key]:
            differences.append(dict(run='protocol.json',field=key))
    for path in paths:
        before,after = read(archived/path),read(replay/path)
        assert len(before)==len(after)==(5 if args.phase=='pilot' else 9)
        for old,new in zip(before,after):
            count += 1
            for key in ['split','domain','seed','arm','round','budget','accuracy','macro_recall','selected_ids','selected_labels','pseudo_count','pseudo_classes']:
                if old[key]!=new[key]:
                    differences.append(dict(run=path.as_posix(),round=old['round'],field=key))
    assert count==reference_summary['execution']['budget_points']
    report = dict(passed=not differences,phase=args.phase,runs=len(paths),budget_points=count,
                  mismatched_fields=len(differences),differences=differences,
                  scope='Exact frozen protocol, metrics, selected IDs/labels and pseudo counts; excludes environment metadata, timings and checkpoint bytes. Independent predictive and checkpoint checks are required from the new analysis summary.')
    text=json.dumps(report,indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(text+'\n',encoding='utf-8')
    if differences:
        raise SystemExit(1)


if __name__=='__main__':
    main()
