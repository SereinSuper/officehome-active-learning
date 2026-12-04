"""Evaluate frozen So400m propagation and closed-loop acquisition on Office-Home."""
import argparse
import importlib.util
from pathlib import Path
import sys
import time

from filelock import FileLock
import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
STAGE12 = ROOT / 'studies/12_siglip_followups'
sys.path.insert(0, str(STAGE12))
spec = importlib.util.spec_from_file_location('study12', STAGE12 / 'run.py')
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
prior, legacy = study.prior, study.legacy
read, write, sha, score = study.read, study.write, study.sha, study.score
BUDGETS = tuple(range(65, 521, 65))
FIXED_BUDGETS = (130, 260, 390, 520)
ACQUISITION = ('combined', 'reliable', 'cluster')
ARMS = ('fixed', 'propagation', *ACQUISITION)


def context(args):
    manifest, base, conditions, previous, source, source_val = study.context(args)
    cache = args.artifact_root / 'study12/so400m_features.npy'
    encoder_path = STAGE12 / 'results/so400m_encoder.json'
    encoder = read(encoder_path)
    assert sha(cache) == encoder['feature_sha256']
    assert previous == read(STAGE12 / 'results/protocol.json')
    required = np.unique(np.concatenate([source, source_val, *[np.r_[c[3], c[4]] for c in conditions]]))
    archive = STAGE12 / 'results/backbone.json'
    protocol = dict(
        previous_protocol_sha256=sha(STAGE12 / 'results/protocol.json'),
        previous_encoder_sha256=sha(encoder_path), previous_feature_sha256=encoder['feature_sha256'],
        previous_results_sha256=sha(archive), code_sha256=sha(Path(__file__)),
        registration_sha256=sha(Path(__file__).with_name('README.md')),
        budgets=list(BUDGETS), propagation_budgets=list(FIXED_BUDGETS), arms=list(ARMS),
        domains=['Real', 'Clipart', 'Art'], seeds=[41, 52, 63],
    )
    oracle = np.array([record['label'] for record in manifest['records']])
    return manifest, base, conditions, previous, source, source_val, oracle, required, cache, protocol


def fill_features(args, out, manifest, required, cache, protocol):
    path = out / 'features.npy'
    marker = out / 'encoder.json'
    old = np.load(cache)
    present = np.linalg.norm(old[required], axis=1) > .9
    missing = required[~present]
    if marker.exists():
        meta = read(marker)
        assert meta['feature_sha256'] == sha(path) and meta['protocol_sha256'] == sha(out / 'protocol.json')
        full = np.load(path)
    else:
        assert len(missing) > 0
        paths = legacy.inputs(ROOT, args.artifact_root, args.use_local)
        partial = out / 'encoded_missing'
        partial.mkdir(exist_ok=True)
        write(partial / 'protocol.json', protocol)
        rows = study.encode(args.model_dir, manifest, missing, [], protocol, partial, paths, args.vision_archive)
        extracted = read(partial / 'so400m_encoder.json')
        assert extracted['images'] == len(missing)
        weight = extracted['weight_source']
        if weight['format'] == 'official_google_big_vision_npz':
            from convert_so400m import VISION_MANIFEST_SHA256
            assert weight['visual_manifest_sha256'] == VISION_MANIFEST_SHA256
        else:
            assert weight == dict(format='official_huggingface_safetensors', sha256=study.WEIGHT_SHA)
        full = old.copy()
        full[missing] = rows[missing]
        legacy.arr_save(path, full)
        meta = dict(extracted, feature_sha256=sha(path), protocol_sha256=sha(out / 'protocol.json'),
                    previous_rows=int(present.sum()), new_rows=len(missing), required_rows=len(required))
        write(marker, meta)
    assert np.array_equal(full[required[present]], old[required[present]])
    assert np.isfinite(full).all() and np.allclose(np.linalg.norm(full[required], axis=1), 1, atol=2e-6)
    print(f'So400m cache: {meta["previous_rows"]} preserved, {meta["new_rows"]} added', flush=True)
    return full.astype(np.float64)


def teacher_probs(args, base, previous, source_val, oracle):
    path = args.artifact_root / 'study11/text_features.npy'
    assert sha(path) == previous['text_features_sha256']
    meta = read(study.STAGE11 / 'results/text_encoder.json')
    logits = base @ np.load(path).T * meta['scale'] + meta['bias']
    temperature, _ = legacy.calibrate(logits[source_val], oracle[source_val])
    return legacy.softmax(logits / temperature)


def cluster_first(features, pool, seed):
    x = features[pool].astype(np.float32)
    fit = KMeans(n_clusters=65, random_state=seed, n_init=5, max_iter=150).fit(x)
    distances = ((x - fit.cluster_centers_[fit.labels_]) ** 2).sum(axis=1)
    first = []
    for index in range(65):
        members = np.flatnonzero(fit.labels_ == index)
        first.append(pool[members[np.argmin(distances[members])]])
    return np.sort(first)


def fixed_predictions(arm, features, teacher, source, oracle, condition, graph):
    _, _, _, pool, test, original, _ = condition
    budgets = FIXED_BUDGETS if arm == 'propagation' else BUDGETS
    predictions, labels = [], []
    for budget in budgets:
        target = original[:budget]
        if arm == 'propagation':
            pseudo, classes = study.propagate(graph, pool, target, oracle, teacher)
            assert np.isin(pseudo, pool).all() and not np.isin(pseudo, np.r_[target, test]).any()
            model = study.train_with_pseudo(features, source, target, oracle, pseudo, classes)
            labels.append(dict(ids=pseudo.tolist(), labels=classes.tolist()))
        else:
            model = prior.classifier(features, source, target, oracle, True)
        predictions.append(model.predict(features[test]))
    return dict(ids=original.tolist(), pseudo=labels), np.asarray(predictions, dtype=np.int16)


def rollout(arm, features, teacher, source, source_val, oracle, condition):
    _, _, seed, pool, test, original, _ = condition
    rng = np.random.default_rng(seed)
    # Match the historical random acquisition and its RNG state for follow-up batches.
    shared_first = np.sort(rng.choice(pool, 65, replace=False))
    assert np.array_equal(shared_first, original[:65])
    queried = cluster_first(features, pool, seed) if arm == 'cluster' else shared_first
    predictions = []
    for budget in BUDGETS:
        assert len(set(queried)) == budget and np.isin(queried, pool).all() and not np.isin(queried, test).any()
        model = prior.classifier(features, source, queried, oracle, True)
        predictions.append(model.predict(features[test]))
        if budget < BUDGETS[-1]:
            available = np.setdiff1d(pool, queried)
            strategy = 'combined' if arm == 'combined' else 'reliable'
            next_ids = prior.acquire(strategy, features, model, teacher, source_val, oracle, available, queried, rng)
            queried = np.r_[queried, next_ids]
    return dict(ids=queried.tolist(), pseudo=[]), np.asarray(predictions, dtype=np.int16)


def folder_for(out, arm, condition):
    split, domain, seed = condition[:3]
    return out / 'runs' / arm / split / domain / str(seed)


def execute(arms, features, teacher, source, source_val, oracle, conditions, out, audit):
    graph_cache = {}
    completed = 0
    for arm in arms:
        started = time.perf_counter()
        for condition in conditions:
            split, domain, seed, pool = condition[:4]
            if audit and seed != 41:
                continue
            folder = folder_for(out, arm, condition)
            marker, predictions = folder / 'case.json', folder / 'predictions.npy'
            if not audit and marker.exists():
                assert sha(predictions) == read(marker)['prediction_sha256']
                continue
            if arm in ACQUISITION:
                labels, array = rollout(arm, features, teacher, source, source_val, oracle, condition)
            else:
                key = (split, domain)
                if arm == 'propagation' and key not in graph_cache:
                    graph_cache[key] = study.neighbor_graph(features, pool)
                labels, array = fixed_predictions(arm, features, teacher, source, oracle, condition, graph_cache.get(key))
            if audit:
                record = read(marker)
                assert all(record[key] == val for key, val in labels.items())
                assert np.array_equal(array, np.load(predictions))
            else:
                folder.mkdir(parents=True, exist_ok=True)
                legacy.arr_save(predictions, array)
                write(marker, dict(labels, prediction_sha256=sha(predictions)))
            completed += 1
            print(arm, split, domain, seed, 'replayed' if audit else 'done', flush=True)
        if not audit:
            elapsed = out / f'{arm}_timing.json'
            if not elapsed.exists():
                write(elapsed, dict(seconds=time.perf_counter() - started))
    return completed


def collect(arms, conditions, oracle, out):
    previous = {(row['split'], row['domain'], row['seed'], row['budget']): row['new']
                for row in read(STAGE12 / 'results/backbone.json')['rows']}
    rows = []
    for condition in conditions:
        split, domain, seed, pool, test, original, _ = condition
        for arm in arms:
            folder = folder_for(out, arm, condition)
            marker = read(folder / 'case.json')
            path = folder / 'predictions.npy'
            assert sha(path) == marker['prediction_sha256']
            array = np.load(path)
            ids = np.asarray(marker['ids'])
            assert len(set(ids)) == 520 and np.isin(ids, pool).all() and not np.isin(ids, test).any()
            if arm in ('fixed', 'propagation'):
                assert np.array_equal(ids, original)
            if arm in ('reliable', 'combined'):
                assert np.array_equal(ids[:65], original[:65])
            budgets = FIXED_BUDGETS if arm == 'propagation' else BUDGETS
            assert array.shape == (len(budgets), len(test))
            for index, (budget, predictions) in enumerate(zip(budgets, array)):
                metrics = score(predictions, oracle[test])
                key = (split, domain, seed, budget)
                if arm == 'fixed' and key in previous:
                    assert metrics == previous[key]
                row = dict(arm=arm, split=split, domain=domain, seed=seed, budget=budget, **metrics,
                           label_coverage=int(len(set(oracle[ids[:budget]]))))
                if arm == 'propagation':
                    pseudo = marker['pseudo'][index]['ids']
                    assert np.isin(pseudo, pool).all() and not np.isin(pseudo, np.r_[ids[:budget], test]).any()
                    row['pseudo_count'] = len(pseudo)
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['encode', 'propagation', 'acquisition', 'audit'])
    parser.add_argument('--artifact-root', type=Path, default=ROOT / 'artifacts')
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--vision-archive', type=Path)
    parser.add_argument('--use-local', action='store_true')
    args = parser.parse_args()
    out = args.artifact_root / 'study13'
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(out / '.study.lock', timeout=0), threadpool_limits(limits=4):
        manifest, base, conditions, previous, source, source_val, oracle, required, cache, protocol = context(args)
        lock = out / 'protocol.json'
        if lock.exists():
            assert read(lock) == protocol
        else:
            write(lock, protocol)
        features = fill_features(args, out, manifest, required, cache, protocol)
        if args.phase == 'encode':
            return
        teacher = teacher_probs(args, base, previous, source_val, oracle)
        arms = {'propagation': ('fixed', 'propagation'), 'acquisition': ACQUISITION, 'audit': ARMS}[args.phase]
        audit = args.phase == 'audit'
        count = execute(arms, features, teacher, source, source_val, oracle, conditions, out, audit)
        rows = collect(arms, conditions, oracle, out)
        if audit:
            assert count == 30 and len(rows) == 648
            for phase, group in [('propagation', ('fixed', 'propagation')), ('acquisition', ACQUISITION)]:
                assert [row for row in rows if row['arm'] in group] == read(out / f'{phase}.json')['rows']
            write(out / 'audit.json', dict(passed=True, representative_conditions=count, accuracy_points=len(rows),
                                           prior_matched_points=36, preserved_feature_rows=read(out / 'encoder.json')['previous_rows']))
        else:
            write(out / f'{args.phase}.json', dict(rows=rows, seconds={arm: read(out / f'{arm}_timing.json')['seconds'] for arm in arms}))
        print(args.phase, 'verified' if audit else 'complete', flush=True)


if __name__ == '__main__':
    main()
