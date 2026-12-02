"""Compare two frozen CLIP representations on identical budgeted labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
import warnings

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import clip
import numpy as np
from PIL import Image
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch


MODELS = {
    'B32': ('ViT-B/32', '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'),
    'B16': ('ViT-B/16', '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'),
}
DOMAINS = ('Real', 'Clipart', 'Art')
SEEDS = (41, 52, 63)
BUDGETS = (130, 260, 520)
BATCH = 32


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, data):
    temp = path.with_suffix('.partial.json')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inputs(repo, root, use_local):
    paths = dict(base_cache=root/'cache/base', clip_cache=root/'cache/clip', data=root/'data',
                 adaptive_prior=root/'replays/04_semantic_exploration')
    if use_local:
        paths.update({key: Path(value) for key, value in read(repo/'local_paths.json')['inputs'].items()})
    return paths


def make_protocol(manifest_path, prior_path):
    manifest = read(manifest_path)
    splits = read(prior_path)['splits']['original']
    assert all(splits[key] == value for key, value in manifest['splits'].items())
    source = splits['Product']['train']
    conditions = []
    for domain in DOMAINS:
        pool = np.asarray(splits[domain]['train'])
        test = set(splits[domain]['test'])
        for seed in SEEDS:
            order = np.random.default_rng(seed).permutation(pool)
            for budget in BUDGETS:
                selected = order[:budget].tolist()
                split_at = budget * 4 // 5
                assert len(set(selected)) == budget and not test.intersection(selected)
                conditions.append(dict(domain=domain, seed=seed, budget=budget,
                                       train=selected[:split_at], validation=selected[split_at:]))
    return dict(source=source, conditions=conditions, batch=BATCH,
                manifest_sha256=digest(manifest_path), prior_sha256=digest(prior_path),
                code_sha256=digest(Path(__file__)), registration_sha256=digest(Path(__file__).with_name('README.md')),
                weights={key: value[1] for key, value in MODELS.items()},
                test_used=False, classifier=dict(C=10, weight_source=.5, weight_target=.5, solver='lbfgs'),
                gate=dict(mean_pp=2, positive_domains=2, worst_domain_min_pp=-2))


def encode_models(paths, manifest, protocol, out):
    all_ids = set(protocol['source'])
    for condition in protocol['conditions']:
        all_ids.update(condition['train'] + condition['validation'])
    ids = np.asarray(sorted(all_ids))
    benchmark_ids = np.asarray(protocol['source'][:256])
    assert len(benchmark_ids) == 256
    paths['clip_cache'].mkdir(parents=True, exist_ok=True)
    protocol_hash = digest(out/'protocol.json')
    for key, (name, expected) in MODELS.items():
        weights = paths['clip_cache'] / (name.replace('/', '-') + '.pt')
        marker, feature_path = out/f'{key}_encoding.json', out/f'{key}_features.npy'
        if marker.exists():
            metadata = read(marker)
            assert metadata['protocol_sha256'] == protocol_hash and metadata['feature_sha256'] == digest(feature_path)
            yield key, ids, np.load(feature_path), metadata
            continue
        if not weights.exists():
            downloaded, _ = clip.load(name, device='cpu', download_root=str(paths['clip_cache']))
            del downloaded
        assert digest(weights) == expected, f'{name} weight checksum mismatch'
        model, preprocess = clip.load(str(weights), device='cuda', jit=False)
        model.eval().requires_grad_(False)

        def load_image(index):
            with Image.open(paths['data']/'images'/manifest['records'][index]['path']) as image:
                return preprocess(image)

        def encode(selected, pool):
            output = []
            with torch.inference_mode():
                for offset in range(0, len(selected), BATCH):
                    pixels = torch.stack(list(pool.map(load_image, selected[offset:offset+BATCH]))).cuda()
                    feature = torch.nn.functional.normalize(model.encode_image(pixels).float(), dim=1)
                    output.append(feature.cpu().numpy())
                    if len(selected) > 256 and offset % 1024 == 0:
                        print(f'{key} encoded {min(offset+BATCH, len(selected))}/{len(selected)}', flush=True)
            torch.cuda.synchronize()
            return np.concatenate(output)

        with ThreadPoolExecutor(max_workers=4) as pool:
            encode(benchmark_ids[:BATCH], pool)
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            encode(benchmark_ids, pool)
            seconds = time.perf_counter() - started
            benchmark = dict(seconds=seconds, images=len(benchmark_ids), images_per_second=len(benchmark_ids)/seconds,
                             peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
            print(f'{key} benchmark {json.dumps(benchmark)}', flush=True)
            started = time.perf_counter()
            features = encode(ids, pool)
            extraction_seconds = time.perf_counter() - started
        assert features.shape == (len(ids), 512) and np.isfinite(features).all()
        assert np.allclose(np.linalg.norm(features, axis=1), 1, atol=2e-6)
        np.save(out/f'{key}_features.partial.npy', features)
        (out/f'{key}_features.partial.npy').replace(feature_path)
        metadata = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, model=name,
                        precision=str(model.dtype), num_images=len(ids), benchmark=benchmark,
                        batch_size=BATCH, extraction_seconds=extraction_seconds, preprocessing=repr(preprocess),
                        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                        feature_sha256=digest(feature_path), protocol_sha256=protocol_hash)
        save(marker, metadata)
        del model
        torch.cuda.empty_cache()
        yield key, ids, features, metadata


def fit_and_score(ids, features, protocol, manifest):
    source = protocol['source']
    labels = lambda indices: np.asarray([manifest['records'][index]['label'] for index in indices])
    predictions = []
    for row in protocol['conditions']:
        train, validation = row['train'], row['validation']
        train_ids = source + train
        weights = np.r_[np.full(len(source), .5/len(source)), np.full(len(train), .5/len(train))] * len(train_ids)
        clf = LogisticRegression(C=10, solver='lbfgs', max_iter=2000, tol=1e-6)
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            clf.fit(features[np.searchsorted(ids, train_ids)], labels(train_ids), sample_weight=weights)
        predictions.append(clf.predict(features[np.searchsorted(ids, validation)]))
    return predictions


def summarize(protocol, manifest, predictions, metadata, seconds):
    rows = []
    for index, row in enumerate(protocol['conditions']):
        truth = np.asarray([manifest['records'][item]['label'] for item in row['validation']])
        accuracies = {key: float((value[index] == truth).mean()) for key, value in predictions.items()}
        rows.append(dict(domain=row['domain'], seed=row['seed'], budget=row['budget'],
                         accuracy=accuracies, delta_pp=100*(accuracies['B16']-accuracies['B32'])))
    domains = {domain: float(np.mean([row['delta_pp'] for row in rows if row['domain']==domain])) for domain in DOMAINS}
    budgets = {str(b): float(np.mean([row['delta_pp'] for row in rows if row['budget']==b])) for b in BUDGETS}
    average = float(np.mean([row['delta_pp'] for row in rows]))
    gate = protocol['gate']
    return dict(rows=rows, domain_delta_pp=domains, budget_delta_pp=budgets, mean_delta_pp=average,
                mean_accuracy={key: float(np.mean([row['accuracy'][key] for row in rows])) for key in MODELS},
                win_tie_loss=[sum(row['delta_pp']>1e-9 for row in rows), sum(abs(row['delta_pp'])<=1e-9 for row in rows), sum(row['delta_pp']< -1e-9 for row in rows)],
                expand=average>=gate['mean_pp'] and sum(value>0 for value in domains.values())>=gate['positive_domains'] and min(domains.values())>=gate['worst_domain_min_pp'],
                test_evaluated=False, encoding=metadata, wall_seconds=seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--artifact-root', type=Path)
    parser.add_argument('--use-local', action='store_true')
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    root = (args.artifact_root or args.repo_root/'artifacts').resolve()
    out = root/'study08'
    out.mkdir(parents=True, exist_ok=True)
    paths = inputs(args.repo_root, root, args.use_local)
    manifest_path = paths['base_cache']/'manifest.json'
    manifest = read(manifest_path)
    protocol = make_protocol(manifest_path, paths['adaptive_prior']/'adaptive_results/protocol.json')
    if (out/'protocol.json').exists():
        assert read(out/'protocol.json') == protocol, 'Protocol changed; choose a different artifact root.'
    else:
        assert not args.audit
        save(out/'protocol.json', protocol)
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    predictions, metadata = {}, {}
    if args.audit:
        assert all((out/f'{key}_encoding.json').is_file() for key in MODELS)
    for key, ids, features, metadata[key] in encode_models(paths, manifest, protocol, out):
        predictions[key] = fit_and_score(ids, features, protocol, manifest)
        prediction_path = out/f'{key}_predictions.json'
        if args.audit:
            assert read(prediction_path) == [row.tolist() for row in predictions[key]]
        else:
            save(prediction_path, [row.tolist() for row in predictions[key]])
    result = summarize(protocol, manifest, predictions, metadata, time.perf_counter()-started)
    if args.audit:
        recorded = read(out/'summary.json')
        assert all(result[key] == recorded[key] for key in result if key!='wall_seconds')
        save(out/'audit.json', dict(passed=True, exact_prediction_matches=54, pairwise_scores_checked=27,
                                    test_evaluated=False, seconds=result['wall_seconds'],
                                    method='Refit all classifiers from verified cached features; recompute validation metrics.'))
        print(json.dumps(read(out/'audit.json')), flush=True)
    else:
        save(out/'summary.json', result)
        print(json.dumps({key: value for key,value in result.items() if key not in ('rows','encoding')}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
