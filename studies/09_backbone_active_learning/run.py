"""Matched frozen-backbone active learning with label-isolated acquisition."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[2]
SCREEN = ROOT/'studies/08_clip_backbone'
LEGACY = ROOT/'experiments/05_lora_active_learning/src'
RELIABLE = ROOT/'experiments/06_reliable_active_learning/src'
sys.path.insert(0, str(SCREEN))
from run import MODELS, DOMAINS, SEEDS, BATCH, digest, inputs, read, save
sys.path[:0] = [str(LEGACY), str(RELIABLE)]
from adaptive_strategies import badge, calibrate, softmax
from reliable import query, reliability
from strategies import select_batch

import clip
from filelock import FileLock
import numpy as np
from PIL import Image
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch

METHODS = ('combined', 'badge', 'reliable')
QUERY_SIZE = 65
ROUNDS = 8
FIXED_BUDGETS = (260, 520)


def context(args):
    paths = inputs(ROOT, args.artifact_root, args.use_local)
    manifest_path = paths['base_cache']/'manifest.json'
    manifest = read(manifest_path)
    prior_path = paths['adaptive_prior']/'adaptive_results/protocol.json'
    original = read(prior_path)['splits']['original']
    previous = ROOT/'experiments/06_reliable_active_learning/full_results/protocol.json'
    splits = read(previous)['splits']
    assert original == splits['original']
    assert all(original[key] == value for key, value in manifest['splits'].items())
    for split in splits.values():
        assert split['Product'] == original['Product']
        for domain in DOMAINS:
            assert set(split[domain]['train']).isdisjoint(split[domain]['test'])
            assert set(split[domain]['train']+split[domain]['test']) == set(original[domain]['train']+original[domain]['test'])
    sources = [Path(__file__), Path(__file__).with_name('README.md'), SCREEN/'run.py',
               LEGACY/'strategies.py', LEGACY/'adaptive_strategies.py', RELIABLE/'reliable.py']
    protocol = dict(splits=splits, methods=list(METHODS), seeds=list(SEEDS),
                    labels_per_round=QUERY_SIZE, rounds=ROUNDS, fixed_budgets=list(FIXED_BUDGETS),
                    manifest_sha256=digest(manifest_path), weights={k: v[1] for k,v in MODELS.items()},
                    code_sha256={str(path.relative_to(ROOT).as_posix()):digest(path) for path in sources},
                    classifier=dict(C=10, solver='lbfgs', max_iter=2000, tol=1e-6, domain_weights=[.5,.5]))
    return paths, manifest, protocol


def cache_paths(out, key):
    return [out/f'{key}_{name}.npy' for name in ('images','text')]


def cache_info(out, key):
    info = read(out/f'{key}_cache.json')
    assert info['protocol_sha256'] == digest(out/'protocol.json')
    assert info['array_hashes'] == [digest(path) for path in cache_paths(out,key)]
    return info


def prepare(paths, manifest, out):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    paths['clip_cache'].mkdir(parents=True, exist_ok=True)
    for key,(name,checksum) in MODELS.items():
        if (out/f'{key}_cache.json').exists():
            cache_info(out,key)
            continue
        weights = paths['clip_cache']/(name.replace('/','-')+'.pt')
        if not weights.exists():
            downloaded, _ = clip.load(name, device='cpu', download_root=str(paths['clip_cache']))
            del downloaded
        assert digest(weights) == checksum
        model, preprocess = clip.load(str(weights.resolve()), device='cuda', jit=False)
        model.eval().requires_grad_(False)

        def load_image(record):
            with Image.open(paths['data']/'images'/record['path']) as image:
                return preprocess(image)

        records = manifest['records']
        features = np.empty((len(records), 512), dtype=np.float32)
        prompts = ['a photo of a '+name.replace('_',' ').lower()+'.' for name in manifest['classes']]
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as pool, torch.inference_mode():
            for offset in range(0,len(records),BATCH):
                pixels = torch.stack(list(pool.map(load_image, records[offset:offset+BATCH]))).cuda()
                vectors = torch.nn.functional.normalize(model.encode_image(pixels).float(),dim=1)
                features[offset:offset+len(vectors)] = vectors.cpu().numpy()
                if offset % 2048 == 0:
                    print(f'{key} cache {min(offset+BATCH,len(records))}/{len(records)}',flush=True)
            text = torch.nn.functional.normalize(model.encode_text(clip.tokenize(prompts).cuda()).float(),dim=1).cpu().numpy()
            scale = float(model.logit_scale.exp())
        seconds = time.perf_counter()-start
        assert np.isfinite(features).all() and np.allclose(np.linalg.norm(features,axis=1),1,atol=2e-6)
        assert text.shape == (65,512) and np.isfinite(text).all()
        for path,array in zip(cache_paths(out,key),(features,text)):
            temp = path.with_suffix('.partial.npy')
            np.save(temp,array)
            temp.replace(path)
        info = dict(model=name, images=len(features), seconds=seconds,
                    peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20, batch=BATCH,
                    gpu=torch.cuda.get_device_name(), torch=torch.__version__, precision=str(model.dtype), scale=scale,
                    protocol_sha256=digest(out/'protocol.json'), array_hashes=[digest(path) for path in cache_paths(out,key)])
        save(out/f'{key}_cache.json',info)
        print(info,flush=True)
        del model
        torch.cuda.empty_cache()


def fit(features, source, source_truth, queried, query_truth):
    train = np.r_[source,queried]
    truth = np.r_[source_truth,query_truth]
    weights = None
    if len(queried):
        weights = len(train)*np.r_[np.full(len(source),.5/len(source)),np.full(len(queried),.5/len(queried))]
    classifier = LogisticRegression(C=10,solver='lbfgs',max_iter=2000,tol=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        classifier.fit(features[train],truth,sample_weight=weights)
    assert np.array_equal(classifier.classes_,np.arange(65))
    return classifier


def rollout(features, teacher, oracle, source, source_val, pool, test, seed, method, initial, warm=None):
    rng = np.random.default_rng(seed)
    queried = np.empty(0,dtype=np.int64)
    selected = queried
    model = initial
    rows,predictions = [],[]
    for round_index in range(ROUNDS+1):
        np.testing.assert_array_equal(np.intersect1d(queried,test),np.empty(0,dtype=np.int64))
        predictions.append(model.predict(features[test]))
        rows.append(dict(round=round_index,budget=len(queried),selected_ids=selected.tolist()))
        if round_index == ROUNDS:
            break
        available = np.setdiff1d(pool,queried)
        if not round_index:
            # Common initialization makes seed variation meaningful for deterministic strategies.
            selected = np.sort(rng.choice(available,QUERY_SIZE,replace=False))
        else:
            logits = model.decision_function(features[available])
            raw = softmax(logits)
            if method == 'combined':
                selected = select_batch(method,features,available,queried,raw,QUERY_SIZE,rng)
            elif method == 'badge':
                selected = badge(features,available,raw,QUERY_SIZE,rng)
            else:
                t,_ = calibrate(model.decision_function(features[source_val]),oracle[source_val])
                rel = reliability(teacher,source_val,oracle[source_val],queried,oracle[queried])
                selected = query(features,available,queried,softmax(logits/t),teacher,rel,QUERY_SIZE)
        assert len(set(selected)) == QUERY_SIZE and set(selected).issubset(available)
        queried = np.r_[queried,selected]
        if round_index == 0 and warm is not None and seed in warm:
            model = warm[seed]
        else:
            model = fit(features,source,oracle[source],queried,oracle[queried])
            if round_index == 0 and warm is not None:
                warm[seed] = model
    return rows,np.stack(predictions).astype(np.int16)


def groups(protocol):
    for split, mapping in protocol['splits'].items():
        for domain in DOMAINS:
            pool = np.asarray(mapping[domain]['train'])
            test = np.asarray(mapping[domain]['test'])
            for seed in SEEDS:
                yield split,domain,seed,pool,test


def arr_save(path, array):
    temp = path.with_suffix('.partial.npy')
    np.save(temp,array)
    temp.replace(path)


def execute(manifest, protocol, out, audit):
    oracle = np.asarray([record['label'] for record in manifest['records']])
    original = protocol['splits']['original']['Product']
    source, source_val = np.asarray(original['train']),np.asarray(original['test'])
    replays = 0
    started = time.perf_counter()
    for key in MODELS:
        info = cache_info(out,key)
        features = np.load(cache_paths(out,key)[0]).astype(np.float64)
        text = np.load(cache_paths(out,key)[1])
        teacher_logits = features @ text.T * info['scale']
        temperature,_ = calibrate(teacher_logits[source_val],oracle[source_val])
        teacher = softmax(teacher_logits/temperature)
        initial = fit(features,source,oracle[source],np.empty(0,dtype=int),np.empty(0,dtype=int))
        warm = {}
        for split,domain,seed,pool,test in groups(protocol):
            for method in METHODS:
                folder = out/'runs'/key/split/domain/str(seed)/method
                record = folder/'trajectory.json'
                if audit:
                    # Replay one trajectory per backbone/split/strategy, cycling the domain.
                    if seed != SEEDS[0] or domain != DOMAINS[METHODS.index(method)]:
                        continue
                elif record.exists():
                    continue
                start = time.perf_counter()
                rows, predictions = rollout(features,teacher,oracle,source,source_val,pool,test,seed,method,
                                            initial,warm.setdefault((split,domain),{}))
                if audit:
                    assert rows == read(record)['rows']
                    assert np.array_equal(predictions,np.load(folder/'predictions.npy'))
                    replays += 1
                else:
                    folder.mkdir(parents=True,exist_ok=True)
                    arr_save(folder/'predictions.npy',predictions)
                    save(record,dict(rows=rows,seconds=time.perf_counter()-start,teacher_temperature=temperature,
                                     prediction_sha256=digest(folder/'predictions.npy')))
                print(key,split,domain,seed,method,round(time.perf_counter()-start,1),'s',flush=True)
    if audit:
        assert replays==12
    else:
        b16 = np.load(cache_paths(out,'B16')[0]).astype(np.float64)
        for split,domain,seed,pool,test in groups(protocol):
            folder = out/'fixed'/split/domain/str(seed)
            folder.mkdir(parents=True,exist_ok=True)
            path = folder/'predictions.npy'
            if path.exists():
                continue
            rows = read(out/'runs/B32'/split/domain/str(seed)/'combined/trajectory.json')['rows']
            predictions = []
            for budget in FIXED_BUDGETS:
                labeled = np.asarray([index for row in rows[:budget//QUERY_SIZE+1] for index in row['selected_ids']])
                assert len(labeled)==budget and set(labeled).issubset(pool) and not set(labeled).intersection(test)
                model = fit(b16,source,oracle[source],labeled,oracle[labeled])
                predictions.append(model.predict(b16[test]))
            arr_save(path,np.stack(predictions).astype(np.int16))
    return replays,time.perf_counter()-started


def score(pred, truth):
    correct = pred==truth
    counts = np.bincount(truth,minlength=65)
    assert np.all(counts>0)
    return dict(accuracy=float(correct.mean()),
                macro_recall=float((np.bincount(truth,weights=correct,minlength=65)/counts).mean()))


def measure(manifest, protocol, out):
    oracle = np.asarray([record['label'] for record in manifest['records']])
    measured,fixed = [],[]
    for split,domain,seed,pool,test in groups(protocol):
        shared_first = None
        for key in MODELS:
            for method in METHODS:
                folder = out/'runs'/key/split/domain/str(seed)/method
                entry = read(folder/'trajectory.json')
                assert digest(folder/'predictions.npy') == entry['prediction_sha256']
                pred = np.load(folder/'predictions.npy')
                assert pred.shape==(ROUNDS+1,len(test))
                used = set()
                rows = entry['rows']
                assert len(rows)==ROUNDS+1
                for round_index,row in enumerate(rows):
                    chosen = row['selected_ids']
                    assert row['round']==round_index and len(chosen)==(QUERY_SIZE if round_index else 0)
                    assert len(chosen)==len(set(chosen)) and not used.intersection(chosen) and set(chosen).issubset(pool)
                    used.update(chosen)
                    assert len(used)==row['budget']==round_index*QUERY_SIZE
                    if round_index==1:
                        if shared_first is None:
                            shared_first=chosen
                        assert shared_first==chosen
                    row.update(score(pred[round_index],oracle[test]))
                auc = float(np.trapezoid([row['accuracy'] for row in rows],dx=1)/ROUNDS)
                measured.append(dict(backbone=key,split=split,domain=domain,seed=seed,method=method,
                                     rows=rows,nauc=auc,accuracy=rows[-1]['accuracy'],macro_recall=rows[-1]['macro_recall'],seconds=entry['seconds']))
                if key=='B32' and method=='combined':
                    replay = np.load(out/'fixed'/split/domain/str(seed)/'predictions.npy')
                    assert replay.shape==(len(FIXED_BUDGETS),len(test))
                    for budget,alternate in zip(FIXED_BUDGETS,replay):
                        fixed.append(dict(split=split,domain=domain,seed=seed,budget=budget,
                                          B32=rows[budget//QUERY_SIZE]['accuracy'],B16=score(alternate,oracle[test])['accuracy']))
    assert len(measured)==108 and len(fixed)==36
    return dict(trajectories=measured,fixed=fixed,cache={key:cache_info(out,key) for key in MODELS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['prepare','run','audit'])
    parser.add_argument('--artifact-root',type=Path,default=ROOT/'artifacts')
    parser.add_argument('--use-local',action='store_true')
    args = parser.parse_args()
    out = args.artifact_root/'study09'
    out.mkdir(parents=True,exist_ok=True)
    with FileLock(out/'.run.lock',timeout=0),threadpool_limits(limits=4):
        paths,manifest,protocol = context(args)
        path = out/'protocol.json'
        if path.exists():
            assert read(path)==protocol,'Protocol changed; use a separate artifact root.'
        else:
            assert args.phase=='prepare'
            save(path,protocol)
        if args.phase=='prepare':
            prepare(paths,manifest,out)
        else:
            audit = args.phase=='audit'
            replays,seconds = execute(manifest,protocol,out,audit)
            results = measure(manifest,protocol,out)
            if audit:
                assert results==read(out/'summary.json')['results']
                save(out/'audit.json',dict(passed=True,exact_trajectory_replays=replays,points_verified=972,
                                           fixed_points_verified=36,seconds=seconds))
            else:
                save(out/'summary.json',dict(results=results,execution_seconds=seconds))
            print(args.phase,'complete',seconds,flush=True)


if __name__ == '__main__':
    main()
