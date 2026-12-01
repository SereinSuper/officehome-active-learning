"""Check archived bytes, protocol hashes and per-round acquisition records (stdlib only)."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    checked = 0
    stages = []
    for stage in sorted((ROOT/'experiments').iterdir()):
        if not stage.is_dir():
            continue
        provenance = json.loads((stage/'provenance.json').read_text(encoding='utf-8'))
        rounds = provenance.get('rounds', 8)
        assert isinstance(rounds, int) and rounds >= 1, stage.name
        for row in provenance['files']:
            p = stage/row['destination']
            assert sha(p) == row['sha256'], str(p)
            checked += 1
        for p in (stage/'src').glob('*.py'):
            ast.parse(p.read_text(encoding='utf-8-sig'), filename=str(p))
        result = stage/provenance['results_directory']
        protocol = result/'protocol.json'
        if protocol.exists():
            config = json.loads(protocol.read_text(encoding='utf-8'))
            for name, expected in config.get('code_sha256', {}).items():
                code_path = (stage/provenance.get('code_paths', {}).get(name, 'src/'+name)).resolve()
                assert code_path.is_relative_to(ROOT.resolve()), (stage.name, name)
                assert sha(code_path) == expected, (stage.name, name)
        runs = list((result/'runs').rglob('metrics.json'))
        points = 0
        for p in runs:
            rows = json.loads(p.read_text(encoding='utf-8'))
            assert len(rows) == rounds + 1, str(p)
            used = set()
            for i, row in enumerate(rows):
                assert row['round'] == i and row['budget'] == 65*i
                chosen = row['selected_ids']
                assert len(chosen) == (65 if i else 0) and len(chosen) == len(set(chosen))
                assert not used.intersection(chosen)
                used.update(chosen)
                assert 0 <= row['accuracy'] <= 1 and 0 <= row['macro_recall'] <= 1
                points += 1
        assert len(runs) == provenance['expected_runs'], (stage.name, len(runs))
        stages.append({'stage':stage.name, 'runs':len(runs), 'budget_points':points})
    report = {'passed':True, 'source_files_hash_verified':checked, 'stages':stages,
              'scope':'Archive fidelity, Python syntax, locked code hashes and acquisition-record invariants; does not rerun training or recompute predictions omitted from Git.'}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

if __name__ == '__main__':
    main()
