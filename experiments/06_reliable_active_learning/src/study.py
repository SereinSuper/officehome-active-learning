"""Predeclared pilot, stop gate, and factorial confirmation for reliable active learning."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time
import numpy as np
import torch
import reliable
from reliable import ROOT, RULE, reliability, pseudo_set, query, fit
import clip
from filelock import FileLock
from threadpoolctl import threadpool_limits
from sklearn.model_selection import train_test_split
from coupled_model import CONFIG, setup, Tail, source_head, logits
from run_coupled import refresh, save_checkpoint, restore
from adaptive_strategies import softmax, calibrate, badge
from strategies import select_batch
from run_clip_comparison import atomic_json, sha, score

ARMS = {'A_supervised_combined': ('combined', False), 'B_supervised_reliable': ('reliable', False),
        'C_ssl_combined': ('combined', True), 'D_ssl_reliable': ('reliable', True),
        'E_ssl_random': ('random', True), 'F_ssl_badge': ('badge', True)}
DOMAINS = ['Real', 'Clipart', 'Art']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def inputs(args):
    root = args.artifact_root.resolve()
    paths = dict(base_cache=root/'cache/base', clip_cache=root/'cache/clip', coupled_cache=root/'cache/coupled',
                 adaptive_prior=root/'replays/04_semantic_exploration')
    if args.use_local:
        paths.update({key: Path(value) for key, value in read(ROOT/'local_paths.json')['inputs'].items()})
    return paths


def load(args):
    setup()
    paths = inputs(args)
    manifest = read(paths['base_cache']/'manifest.json')
    prior = read(paths['adaptive_prior']/'adaptive_results/protocol.json')
    cache = read(paths['coupled_cache']/'cache_complete.json')
    assert cache['config'] == CONFIG
    assert cache['manifest_sha256'] == sha(paths['base_cache']/'manifest.json')
    for name, field in [('prefix_tokens.npy','prefix_sha256'),('frozen_features.npy','features_sha256')]:
        assert cache[field] == sha(paths['coupled_cache']/name)
    assert sha(paths['clip_cache']/'clip_features.npy') == prior['feature_sha256']
    assert sha(paths['clip_cache']/'clip_text_features.npy') == prior['text_sha256']
    assert sha(paths['clip_cache']/'ViT-B-32.pt') == cache['weights_sha256']
    tokens = np.load(paths['coupled_cache']/'prefix_tokens.npy', mmap_mode='r')
    frozen = np.load(paths['coupled_cache']/'frozen_features.npy')
    features = np.load(paths['clip_cache']/'clip_features.npy')
    text = np.load(paths['clip_cache']/'clip_text_features.npy')
    scale = read(paths['clip_cache']/'features_complete.json')['zero_shot_logit_scale']
    teacher = softmax(features @ text.T * scale / prior['teacher_temperature'])
    oracle = np.array([row['label'] for row in manifest['records']])
    source = np.array(prior['splits']['original']['Product']['train'])
    val = np.array(prior['splits']['original']['Product']['test'])
    model, _ = clip.load(str((paths['clip_cache']/'ViT-B-32.pt').resolve()), device='cuda', jit=False)
    model.eval().requires_grad_(False)
    tail = Tail(model.visual).cuda()
    del model
    torch.cuda.empty_cache()
    return dict(paths=paths, tokens=tokens, frozen=frozen, teacher=teacher, oracle=oracle,
                source=source, val=val, tail=tail, prior=prior, cache=cache)


def initialization(data, seed):
    initial = source_head(data['frozen'], data['oracle'], data['source'], seed)
    torch.manual_seed(seed)
    tail = data['tail']
    with torch.no_grad():
        torch.nn.init.kaiming_uniform_(tail.q_A, a=5**.5)
        tail.q_B.zero_()
        torch.nn.init.kaiming_uniform_(tail.v_A, a=5**.5)
        tail.v_B.zero_()
    return initial, tail.adapter_state()


def base_protocol(data, phase):
    splits = {'original': data['prior']['splits']['original']}
    if phase == 'full':
        mapping = {'Product': splits['original']['Product']}
        for domain in DOMAINS:
            ids = np.sort(np.r_[splits['original'][domain]['train'], splits['original'][domain]['test']])
            pool, test = train_test_split(ids, test_size=.2, random_state=20261217, stratify=data['oracle'][ids])
            mapping[domain] = {'train': sorted(pool.tolist()), 'test': sorted(test.tolist())}
        splits['20261217'] = mapping
    code = {name: sha(Path(__file__).with_name(name)) for name in ['study.py', 'reliable.py']}
    code['coupled_model.py'] = sha(reliable.LEGACY/'coupled_model.py')
    code['registration.md'] = sha(Path(__file__).parents[1]/'README.md')
    return dict(created_utc=datetime.now(timezone.utc).isoformat(), phase=phase, splits=splits,
                arms=list(ARMS)[:4] if phase == 'pilot' else list(ARMS),
                seeds=[11] if phase == 'pilot' else [11,22,33], domains=DOMAINS,
                rounds=4 if phase == 'pilot' else 8, query_size=65, config=CONFIG, rule=RULE,
                code_sha256=code, cache_sha256={k:v for k,v in data['cache'].items() if k.endswith('sha256')},
                environment=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, gpu=torch.cuda.get_device_name(0)),
                scope='Exploratory extension on previously studied Office-Home images. Pilot chooses whether to expand, not hyperparameters. Resplit checks sensitivity, not independent external generalization.',
                gate='D-A mean AUC > 0; D-A AUC positive on at least two domains; D-C mean AUC >= 0.1pp; no D-A final loss worse than 2pp; each domain has a D round with >=65 pseudo samples; all verification passes.',
                budget='Each round purchases exactly 65 unique pool labels. Training and class reliability receive source labels and queried target labels only. Test labels are used for reporting and the disclosed pilot gate, never training or acquisition.',
                training='Same source initialization, reset per round, supervised sample sequence, optimizer and 3 epochs for every arm. SSL adds a fixed weighted soft-label loss from the preceding model; no image augmentation or consistency-loss claim.')


def benchmark(args):
    data = load(args)
    initial, adapter = initialization(data, 777)
    tail, source, val, oracle = (data[k] for k in ['tail','source','val','oracle'])
    # This benchmark does not access any target truth: simulate the two labeled streams using source labels.
    selected = np.random.default_rng(777).choice(source, 65, replace=False)
    source_train = source[~np.isin(source, selected)]
    pool = np.array(data['prior']['splits']['original']['Real']['train'])
    head = torch.nn.Linear(512,65).cuda()
    head.load_state_dict(initial)
    temperature, _ = calibrate(logits(head,data['frozen'],val),oracle[val])
    student = softmax(logits(head,data['frozen'],pool)/temperature)
    rel = reliability(data['teacher'], val, oracle[val], np.array([],dtype=np.int64), np.array([],dtype=np.int64))
    pseudo = pseudo_set(pool,student,data['teacher'],rel)
    known = np.full(len(oracle),-1,dtype=np.int64)
    known[source] = oracle[source]
    measurements = []
    for name, value in [('supervised',None),('ssl',pseudo)]:
        tail.load_adapter(adapter)
        torch.cuda.reset_peak_memory_stats()
        head, epochs, seconds = fit(tail,data['tokens'],data['frozen'],known,source_train,selected,777,initial,value)
        measurements.append(dict(mode=name,seconds=seconds,epochs=epochs,peak_cuda_mib=torch.cuda.max_memory_allocated()/1024**2,
                                 pseudo_samples=0 if value is None else len(value['ids'])))
    # Check source-head convergence without exposing target labels or changing the frozen recipe.
    diagnostics = []
    original_steps = CONFIG['source_head_steps']
    for steps in [200,400]:
        CONFIG['source_head_steps'] = steps
        state = source_head(data['frozen'],oracle,source,777)
        head.load_state_dict(state)
        probabilities = softmax(logits(head,data['frozen'],val))
        diagnostics.append(dict(steps=steps,source_validation_nll=float(-np.log(np.clip(probabilities[np.arange(len(val)),oracle[val]],1e-15,1)).mean()),
                                source_validation_accuracy=float((probabilities.argmax(1)==oracle[val]).mean())))
    CONFIG['source_head_steps'] = original_steps
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(),measurements=measurements,source_head_diagnostic=diagnostics,
                  target_labels_accessed=False,configuration_changed=False,
                  note='Timing uses two source-labeled streams and an unlabeled target pseudo pool. It is not an accuracy experiment. Retain the historical 200-step initial head and 3-epoch matched training budget.')
    atomic_json(args.output/'benchmark.json',result)
    print(json.dumps(result),flush=True)


def execute(args, phase):
    directory = args.output/phase
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/'execution_complete.json').exists():
        print('Completed phase retained: '+phase,flush=True)
        return
    if phase == 'full':
        assert read(args.output/'pilot/summary.json')['expand'], 'Pilot gate did not authorize full expansion'
    data = load(args)
    protocol = base_protocol(data,phase)
    path = directory/'protocol.json'
    if path.exists():
        existing = read(path)
        protocol['created_utc'] = existing['created_utc']
        assert protocol == existing, 'Protocol changed: archive the attempt and register a new experiment'
    else:
        atomic_json(path,protocol)
    tail, tokens, frozen, teacher, oracle, source, val = (data[k] for k in ['tail','tokens','frozen','teacher','oracle','source','val'])
    sources = {seed:initialization(data,seed) for seed in protocol['seeds']}
    base_state = {n:p.detach().cpu().clone() for n,p in tail.named_parameters() if n not in sources[protocol['seeds'][0]][1]}
    total = len(protocol['splits'])*len(DOMAINS)*len(protocol['seeds'])*len(protocol['arms'])
    started = time.perf_counter()
    completed = 0
    for split, mapping in protocol['splits'].items():
        for domain in DOMAINS:
            base_pool = np.array(mapping[domain]['train'])
            test = np.array(mapping[domain]['test'])
            infer_ids = np.sort(np.r_[val,base_pool,test])
            assert len(np.unique(infer_ids)) == len(infer_ids)
            for seed in protocol['seeds']:
                initial, adapter = sources[seed]
                for arm in protocol['arms']:
                    acquisition, semi = ARMS[arm]
                    run = directory/'runs'/split/domain/arm/str(seed)
                    run.mkdir(parents=True,exist_ok=True)
                    rows = read(run/'metrics.json') if (run/'metrics.json').exists() else []
                    completed += 1
                    if len(rows) == protocol['rounds']+1:
                        continue
                    labeled = np.array([item for row in rows for item in row['selected_ids']],dtype=np.int64)
                    pool = base_pool[~np.isin(base_pool,labeled)]
                    known = np.full(len(oracle),-1,dtype=np.int64)
                    known[source] = oracle[source]
                    known[labeled] = oracle[labeled]
                    tail.load_adapter(adapter)
                    head = torch.nn.Linear(512,65).cuda()
                    head.load_state_dict(initial)
                    rng = np.random.default_rng(seed)
                    features = frozen
                    if rows:
                        restore(run/f'round_{len(rows)-1:02d}.pt',head,tail)
                        rng.bit_generator.state = rows[-1]['rng_state']
                        if len(rows)>1:
                            features = refresh('lora',tail,tokens,frozen,infer_ids)
                    for round_index in range(len(rows),protocol['rounds']+1):
                        selected = np.array([],dtype=np.int64)
                        pseudo = {'ids':np.array([],dtype=np.int64),'targets':np.zeros((0,65),np.float32),'weights':np.zeros(0,np.float32)}
                        epochs = []
                        training_seconds = selection_seconds = 0.
                        temperature = None
                        if round_index:
                            begin = time.perf_counter()
                            raw = softmax(logits(head,features,pool))
                            temperature,_ = calibrate(logits(head,features,val),oracle[val])
                            student = softmax(logits(head,features,pool)/temperature)
                            rel = reliability(teacher,val,oracle[val],labeled,known[labeled])
                            if acquisition == 'reliable':
                                selected = query(features,pool,labeled,student,teacher,rel)
                            elif acquisition == 'badge':
                                selected = badge(features,pool,raw,65,rng)
                            else:
                                selected = select_batch(acquisition,features,pool,labeled,raw,65,rng)
                            assert len(selected)==65 and len(set(selected))==65 and set(selected).issubset(pool)
                            assert not np.intersect1d(selected,test).size
                            # Oracle boundary: reveal labels only after the query has been fixed.
                            known[selected] = oracle[selected]
                            labeled = np.r_[labeled,selected]
                            keep = ~np.isin(pool,selected)
                            pool = pool[keep]
                            if semi:
                                rel = reliability(teacher,val,oracle[val],labeled,known[labeled])
                                pseudo = pseudo_set(pool,student[keep],teacher,rel)
                            assert not np.intersect1d(pseudo['ids'],np.r_[test,labeled,source,val]).size
                            selection_seconds = time.perf_counter()-begin
                            tail.load_adapter(adapter)
                            head,epochs,training_seconds = fit(tail,tokens,frozen,known,source,labeled,seed,initial,pseudo if semi else None)
                            features = refresh('lora',tail,tokens,frozen,infer_ids)
                        probabilities = softmax(logits(head,features,test))
                        assert np.isfinite(probabilities).all()
                        assert len(labeled)==65*round_index
                        save_checkpoint(run/f'round_{round_index:02d}.pt',head,tail,'lora')
                        np.savez_compressed(run/f'round_{round_index:02d}.npz',test_ids=test,labeled_ids=labeled,probabilities=probabilities,
                                            pseudo_ids=pseudo['ids'],pseudo_targets=pseudo['targets'],pseudo_weights=pseudo['weights'])
                        rows.append(dict(split=split,domain=domain,seed=seed,arm=arm,round=round_index,budget=len(labeled),
                                         selected_ids=selected.tolist(),selected_labels=known[selected].tolist(),rng_state=rng.bit_generator.state,
                                         pseudo_count=len(pseudo['ids']),pseudo_classes=len(np.unique(pseudo['targets'].argmax(1))) if len(pseudo['ids']) else 0,
                                         training_seconds=training_seconds,selection_seconds=selection_seconds,epochs=epochs,temperature=temperature,
                                         **score(probabilities,oracle[test])))
                        atomic_json(run/'metrics.json',rows)
                        atomic_json(directory/'progress.json',dict(completed_runs=completed-1,total_runs=total,split=split,domain=domain,arm=arm,seed=seed,
                                                                   round=round_index,elapsed_seconds=time.perf_counter()-started))
                    for name,parameter in tail.named_parameters():
                        if name in base_state:
                            assert torch.equal(parameter.detach().cpu(),base_state[name])
                    print(f'{phase} {completed}/{total}: {split} {domain} {seed} {arm}',flush=True)
    atomic_json(directory/'execution_complete.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),runs=total,
                budget_points=total*(protocol['rounds']+1),wall_seconds=time.perf_counter()-started,
                peak_cuda_mib=torch.cuda.max_memory_allocated()/1024**2,frozen_parameters_unchanged=True))


def analyze(args, phase):
    directory = args.output/phase
    protocol = read(directory/'protocol.json')
    execution = read(directory/'execution_complete.json')
    data = load(args)
    for name in ['study.py','reliable.py']:
        assert sha(Path(__file__).with_name(name)) == protocol['code_sha256'][name]
    tail,tokens,frozen,oracle,source,val = (data[k] for k in ['tail','tokens','frozen','oracle','source','val'])
    summaries = []
    points = parity_points = reloads = 0
    training_replays = []
    for split,mapping in protocol['splits'].items():
        for domain in DOMAINS:
            base_pool = np.array(mapping[domain]['train'])
            test = np.array(mapping[domain]['test'])
            infer_ids = np.sort(np.r_[val,base_pool,test])
            for seed in protocol['seeds']:
                for arm in protocol['arms']:
                    run = directory/'runs'/split/domain/arm/str(seed)
                    rows = read(run/'metrics.json')
                    assert len(rows)==protocol['rounds']+1
                    purchased = []
                    pseudo_correct = pseudo_total = 0
                    for index,row in enumerate(rows):
                        saved = np.load(run/f'round_{index:02d}.npz')
                        purchased.extend(row['selected_ids'])
                        assert len(purchased)==65*index and len(set(purchased))==len(purchased)
                        assert set(purchased).issubset(base_pool) and not set(purchased).intersection(test)
                        assert np.array_equal(saved['labeled_ids'],purchased) and np.array_equal(saved['test_ids'],test)
                        recalculated = score(saved['probabilities'],oracle[test])
                        for key in ['accuracy','macro_recall']:
                            assert recalculated[key] == row[key]
                        ids = saved['pseudo_ids']
                        assert set(ids).issubset(set(base_pool)-set(purchased))
                        assert len(ids)==row['pseudo_count']
                        if len(ids):
                            assert np.allclose(saved['pseudo_targets'].sum(1),1)
                            assert np.all((saved['pseudo_weights']>0)&(saved['pseudo_weights']<=1))
                            pseudo_correct += int((saved['pseudo_targets'].argmax(1)==oracle[ids]).sum())
                            pseudo_total += len(ids)
                        points += 1
                    # A must exactly replay the old matched LoRA+combined experiment.
                    if split=='original' and arm=='A_supervised_combined':
                        old = read(ROOT/f'experiments/05_lora_active_learning/coupled_results/runs/{domain}/lora/combined/{seed}/metrics.json')
                        for row,reference in zip(rows,old):
                            for key in ['accuracy','macro_recall','selected_ids','selected_labels']:
                                assert row[key]==reference[key], (domain,seed,key,'historical baseline mismatch')
                            parity_points += 1
                    initial,adapter = initialization(data,seed)
                    head = torch.nn.Linear(512,65).cuda()
                    restore(run/f'round_{protocol["rounds"]:02d}.pt',head,tail)
                    features = refresh('lora',tail,tokens,frozen,infer_ids)
                    probabilities = softmax(logits(head,features,test))
                    final_saved = np.load(run/f'round_{protocol["rounds"]:02d}.npz')
                    assert np.array_equal(probabilities,final_saved['probabilities'])
                    reloads += 1
                    # Independently refit one SSL budget in every domain from saved inputs.
                    if split=='original' and seed==11 and arm=='D_ssl_reliable':
                        sample = np.load(run/'round_01.npz')
                        labeled = sample['labeled_ids']
                        known = np.full(len(oracle),-1,dtype=np.int64)
                        known[source] = oracle[source]
                        known[labeled] = oracle[labeled]
                        pseudo = dict(ids=sample['pseudo_ids'],targets=sample['pseudo_targets'],weights=sample['pseudo_weights'])
                        tail.load_adapter(adapter)
                        head,_,seconds = fit(tail,tokens,frozen,known,source,labeled,seed,initial,pseudo)
                        expected = torch.load(run/'round_01.pt',map_location='cpu',weights_only=True)
                        assert all(torch.equal(p.detach().cpu(),expected['head'][n]) for n,p in head.state_dict().items())
                        assert all(torch.equal(p,expected['adapter'][n]) for n,p in tail.adapter_state().items())
                        training_replays.append(dict(domain=domain,budget=65,exact=True,seconds=seconds))
                    values = np.array([row['accuracy'] for row in rows])
                    auc = float(np.trapezoid(values,dx=1)/(len(values)-1))
                    summaries.append(dict(split=split,domain=domain,seed=seed,arm=arm,accuracy=rows[-1]['accuracy'],macro_recall=rows[-1]['macro_recall'],
                                          auc=auc,pseudo_max=max(row['pseudo_count'] for row in rows),pseudo_occurrences=pseudo_total,
                                          pseudo_accuracy_posthoc=pseudo_correct/pseudo_total if pseudo_total else None,
                                          training_seconds=sum(row['training_seconds'] for row in rows)))
    assert len(summaries)==execution['runs'] and points==execution['budget_points']
    comparisons = {}
    for left,right in [('B_supervised_reliable','A_supervised_combined'),('C_ssl_combined','A_supervised_combined'),
                       ('D_ssl_reliable','A_supervised_combined'),('D_ssl_reliable','C_ssl_combined')]:
        key = left[:1]+'-'+right[:1]
        pairs = []
        for first in summaries:
            if first['arm']!=left:
                continue
            second = next(x for x in summaries if x['arm']==right and all(x[k]==first[k] for k in ['split','domain','seed']))
            pairs.append(dict(split=first['split'],domain=first['domain'],seed=first['seed'],
                              accuracy_pp=(first['accuracy']-second['accuracy'])*100,auc_pp=(first['auc']-second['auc'])*100))
        comparisons[key] = dict(mean_auc_pp=float(np.mean([p['auc_pp'] for p in pairs])),mean_accuracy_pp=float(np.mean([p['accuracy_pp'] for p in pairs])),pairs=pairs)
    gate = {}
    if phase=='pilot':
        da,dc = comparisons['D-A'],comparisons['D-C']
        gate = dict(mean_auc_improves=da['mean_auc_pp']>0,at_least_two_domains_improve=sum(p['auc_pp']>0 for p in da['pairs'])>=2,
                    query_adds_at_least_point_one_pp=dc['mean_auc_pp']>=.1,no_domain_loses_over_two_pp=min(p['accuracy_pp'] for p in da['pairs'])>=-2,
                    pseudo_coverage=all(x['pseudo_max']>=65 for x in summaries if x['arm']=='D_ssl_reliable'))
    result = dict(phase=phase,completed_utc=datetime.now(timezone.utc).isoformat(),execution=execution,rows=summaries,comparisons=comparisons,
                  verification=dict(runs=len(summaries),budget_points=points,historical_baseline_exact_points=parity_points,
                                    final_checkpoint_reloads=reloads,fresh_ssl_training_replays=training_replays,
                                    metrics_recomputed=True,source_test_and_pseudo_isolation=True),gate=gate,
                  expand=all(gate.values()) if phase=='pilot' else None)
    atomic_json(directory/'summary.json',result)
    print(json.dumps(dict(phase=phase,verification=result['verification'],gate=gate,expand=result['expand'],comparisons=comparisons)),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact-root',type=Path,default=ROOT/'artifacts')
    parser.add_argument('--use-local',action='store_true')
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--benchmark',action='store_true')
    choice.add_argument('--pilot',action='store_true')
    choice.add_argument('--full',action='store_true')
    choice.add_argument('--analyze',choices=['pilot','full'])
    args = parser.parse_args()
    args.output = args.artifact_root.resolve()/'replays/06_reliable_active_learning'
    assert not args.output.is_relative_to(ROOT/'experiments')
    args.output.mkdir(parents=True,exist_ok=True)
    with FileLock(args.output/'.execution.lock',timeout=0), threadpool_limits(limits=4):
        if args.benchmark:
            benchmark(args)
        elif args.analyze:
            analyze(args,args.analyze)
        else:
            execute(args,'pilot' if args.pilot else 'full')


if __name__=='__main__':
    main()
