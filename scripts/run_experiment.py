"""Print or execute an experiment without overwriting the archived evidence."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = ['01_baseline', '02_resnet_finetuning', '03_frozen_clip', '04_semantic_exploration', '05_lora_active_learning']


def commands(stage, paths, out, checkpoints, prepare=False):
    src = ROOT / 'experiments' / stage / 'src'
    p = {k: str(v) for k, v in paths.items()}
    cmds = []
    def add(name, **flags):
        cmd = [sys.executable, str(src / name)]
        for key, value in flags.items():
            cmd.append('--' + key.replace('_', '-'))
            if value is not True:
                cmd.append(str(value))
        cmds.append(cmd)
    base = dict(base_cache=p['base_cache'], clip_cache=p['clip_cache'])
    if stage == STAGES[0]:
        if prepare:
            add('download_data.py', data_dir=p['data'])
            add('prepare.py', data_root=Path(p['data'])/'images', cache=p['base_cache'])
        add('experiment.py', cache=p['base_cache'], output=out)
        add('analyze.py', cache=p['base_cache'], results=out, images=Path(p['data'])/'images')
        add('diagnose.py', cache=p['base_cache'], results=out)
    elif stage == STAGES[1]:
        args = dict(base_cache=p['base_cache'], base_results=p['baseline_results'], cache=p['enhanced_cache'])
        if prepare:
            add('finetune.py', images=Path(p['data'])/'images', **args)
        diag = dict(results=out, checkpoints=checkpoints, **args)
        add('epoch_diagnostics.py', **diag, declare_only=True)
        add('train_enhanced.py', images=Path(p['data'])/'images', **args, checkpoints=checkpoints, output=out)
        add('audit_cache.py', **args, results=out)
        add('epoch_diagnostics.py', **diag)
        add('analyze_enhanced.py', results=out, base_cache=p['base_cache'], cache=p['enhanced_cache'], images=Path(p['data'])/'images')
    elif stage == STAGES[2]:
        if prepare:
            add('download_clip.py', cache=p['clip_cache'])
            add('prepare_clip.py', images=Path(p['data'])/'images', base_cache=p['base_cache'], cache=p['clip_cache'])
        add('run_clip_comparison.py', **base, base_results=p['enhanced_results'], output=out, checkpoints=checkpoints)
        add('analyze_clip.py', **base, results=out, checkpoints=checkpoints)
    elif stage == STAGES[3]:
        # Analysis also reads benchmark.json; a fresh checkout must generate it.
        add('run_adaptive.py', **base, prior=p['clip_prior'], output=out, checkpoints=checkpoints, benchmark=True)
        add('run_adaptive.py', **base, prior=p['clip_prior'], output=out, checkpoints=checkpoints)
        add('analyze_adaptive.py', **base, prior=p['clip_prior'], results=out, checkpoints=checkpoints)
    else:
        args = dict(cache=p['coupled_cache'], **base, weights=Path(p['clip_cache'])/'ViT-B-32.pt')
        if prepare:
            add('prepare_coupled.py', cache=p['coupled_cache'], base_cache=p['base_cache'], weights=args['weights'], images=Path(p['data'])/'images')
        add('run_coupled.py', **args, prior=p['adaptive_prior'], output=out, checkpoints=checkpoints)
        add('analyze_coupled.py', **args, results=out, checkpoints=checkpoints)
    return cmds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('--artifact-root', type=Path, default=ROOT/'artifacts')
    parser.add_argument('--use-local', action='store_true', help='Read ignored local_paths.json for existing caches and prior runs')
    parser.add_argument('--prepare', action='store_true', help='Include download/cache preparation where applicable')
    parser.add_argument('--execute', action='store_true', help='Actually execute; default only prints commands')
    args = parser.parse_args()
    a = args.artifact_root.resolve()
    paths = dict(data=a/'data', base_cache=a/'cache/base', enhanced_cache=a/'cache/enhanced', clip_cache=a/'cache/clip', coupled_cache=a/'cache/coupled',
                 baseline_results=a/'replays/01_baseline/results', enhanced_results=a/'replays/02_resnet_finetuning/results',
                 clip_prior=a/'replays/03_frozen_clip', adaptive_prior=a/'replays/04_semantic_exploration')
    if args.use_local:
        paths.update(json.loads((ROOT/'local_paths.json').read_text(encoding='utf-8'))['inputs'])
    result_name = {'03_frozen_clip':'clip_results', '04_semantic_exploration':'adaptive_results', '05_lora_active_learning':'coupled_results'}.get(args.stage, 'results')
    out = a/'replays'/args.stage/result_name
    checkpoints = a/'checkpoints'/args.stage
    # Guard archived evidence and existing input records, even with a custom artifact root.
    for dest in [out, checkpoints]:
        if dest.is_relative_to(ROOT/'experiments') or dest.is_relative_to(ROOT/'reports'):
            raise ValueError('Output must not be inside archived evidence directories')
    input_keys = {
        STAGES[0]: ['data', 'base_cache'],
        STAGES[1]: ['data', 'base_cache', 'baseline_results', 'enhanced_cache'],
        STAGES[2]: ['data', 'base_cache', 'clip_cache', 'enhanced_results'],
        STAGES[3]: ['base_cache', 'clip_cache', 'clip_prior'],
        STAGES[4]: ['data', 'base_cache', 'clip_cache', 'coupled_cache', 'adaptive_prior'],
    }
    for key in input_keys[args.stage]:
        value = paths[key]
        inp = Path(value).resolve()
        if out == inp or checkpoints == inp or inp.is_relative_to(out) or inp.is_relative_to(checkpoints):
            raise ValueError('Replay output overlaps an input directory')
    cmds = commands(args.stage, paths, out, checkpoints, args.prepare)
    for cmd in cmds:
        print(subprocess.list2cmdline(cmd), flush=True)
        if args.execute:
            out.mkdir(parents=True, exist_ok=True)
            checkpoints.mkdir(parents=True, exist_ok=True)
            subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
