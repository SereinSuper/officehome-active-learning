"""Measure Office-Home accuracy through 1,560 labels and all target training labels."""

import argparse
import importlib.util
import os
from pathlib import Path
import time

import numpy as np
import scipy
import sklearn
from filelock import FileLock
from threadpoolctl import threadpool_limits

BUDGETS = (1300, 1560)
START = 1040
BATCH_SIZE = 65


def import_runner():
    path = Path(__file__).with_name("run.py")
    spec = importlib.util.spec_from_file_location("archived_high_budget_runner", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def fit_predictions(prior, features, source, selected, oracle, test):
    model = prior.classifier(features, source, selected, oracle, True)
    return model.predict(features[test]).astype(np.int16)


def continuation(stage, condition, prior_case, base, features, teacher, source, source_val, oracle, graph):
    _, _, seed, pool, test, original, _ = condition
    marker = stage.read(prior_case / "case.json")
    predictions_path = prior_case / "predictions.npz"
    assert stage.sha(predictions_path) == marker["prediction_sha256"] and marker["original_520_exact"]
    selected = np.asarray(marker["queried_ids"])
    assert len(selected) == len(set(selected)) == START
    np.testing.assert_array_equal(selected[:520], original)
    assert np.isin(selected, pool).all() and not np.intersect1d(pool, test).size
    rng = np.random.default_rng(seed)
    np.testing.assert_array_equal(np.sort(rng.choice(pool, BATCH_SIZE, replace=False)), original[:BATCH_SIZE])
    earlier = selected[:-BATCH_SIZE]
    model = stage.prior.classifier(base, source, earlier, oracle, True)
    replay = stage.prior.acquire("reliable_scheduled", base, model, teacher, source_val, oracle,
                                np.setdiff1d(pool, earlier), earlier, rng)
    np.testing.assert_array_equal(replay, selected[-BATCH_SIZE:])
    with np.load(predictions_path) as old:
        np.testing.assert_array_equal(old["fixed_1040"], fit_predictions(stage.prior, features, source, selected, oracle, test))

    predicted = {}
    while len(selected) < BUDGETS[-1]:
        available = np.setdiff1d(pool, selected)
        model = stage.prior.classifier(base, source, selected, oracle, True)
        chosen = stage.prior.acquire("reliable_scheduled", base, model, teacher, source_val, oracle, available, selected, rng)
        assert len(chosen) == len(set(chosen)) == BATCH_SIZE and np.isin(chosen, available).all()
        selected = np.r_[selected, chosen]
        budget = len(selected)
        if budget in BUDGETS:
            predicted[f"fixed_{budget}"] = fit_predictions(stage.prior, features, source, selected, oracle, test)
    assert len(set(selected)) == BUDGETS[-1]
    assert not np.intersect1d(selected, test).size
    pseudo, pseudo_labels = stage.study.propagate(graph, pool, selected, oracle, teacher)
    assert np.isin(pseudo, pool).all() and not np.intersect1d(pseudo, np.r_[selected, test]).size
    propagated = stage.study.train_with_pseudo(features, source, selected, oracle, pseudo, pseudo_labels)
    predicted["propagation_1560"] = propagated.predict(features[test]).astype(np.int16)
    return selected, len(pseudo), predicted


def save_case(stage, folder, predictions, metadata):
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder / "predictions.tmp.npz"
    final = folder / "predictions.npz"
    np.savez_compressed(temp, **predictions)
    os.replace(temp, final)
    stage.write(folder / "case.json", dict(metadata, prediction_sha256=stage.sha(final)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", required=True, choices=["original", "20261217"])
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    args.artifact_root = args.repo / "artifacts"
    args.use_local = (args.repo / "local_paths.json").is_file()
    output = args.output.resolve() / args.split
    output.mkdir(parents=True, exist_ok=True)
    runner = import_runner()
    stage = runner.load_stage(args.repo)
    archive = args.artifact_root / "study13"
    old_lock = stage.read(args.previous / "protocol.json")
    assert old_lock["code_sha256"] == stage.sha(Path(runner.__file__))
    assert old_lock["threads"] == args.threads
    assert (old_lock["numpy"], old_lock["scipy"], old_lock["sklearn"]) == (np.__version__, scipy.__version__, sklearn.__version__)
    started = time.perf_counter()
    with FileLock(output / ".lock", timeout=0), threadpool_limits(limits=args.threads):
        manifest, base, conditions, previous, source, source_val, oracle, required, cache, old_protocol = stage.context(args)
        assert len(conditions) == 18 and len(source) == 3849
        assert old_lock["archived_study13_protocol_sha256"] == stage.sha(archive / "protocol.json")
        assert old_lock["query_feature_sha256"] == previous["image_features_sha256"]
        assert old_lock["teacher_text_feature_sha256"] == previous["text_features_sha256"]
        assert old_lock["so400m_feature_sha256"] == stage.read(archive / "encoder.json")["feature_sha256"]
        features = stage.fill_features(args, archive, manifest, required, cache, old_protocol)
        teacher = stage.teacher_probs(args, base, previous, source_val, oracle)
        protocol = dict(
            split=args.split, cutoff_budgets=list(BUDGETS), propagation_budget=1560,
            source_train=len(source), first_budget=START, full_target_uses_every_pool_image=True,
            prior_protocol_sha256=stage.sha(args.previous / "protocol.json"),
            implementation_sha256=stage.sha(Path(__file__)),
        )
        lock = output / "protocol.json"
        if lock.exists():
            assert stage.read(lock) == protocol
        else:
            stage.write(lock, protocol)
        split_cases = [c for c in conditions if c[0] == args.split]
        assert len(split_cases) == 9
        graphs = {}
        for i, condition in enumerate(split_cases, 1):
            _, domain, seed, pool, test = condition[:5]
            assert len(pool) >= BUDGETS[-1] and not np.intersect1d(pool, test).size
            full_path = output / domain / "full"
            full_marker = full_path / "case.json"
            if not full_marker.exists():
                t0 = time.perf_counter()
                pred = fit_predictions(stage.prior, features, source, np.sort(pool), oracle, test)
                save_case(stage, full_path, {"fixed_full": pred},
                          dict(domain=domain, budget=len(pool), test_images=len(test),
                               metrics=stage.score(pred, oracle[test]), seconds=time.perf_counter() - t0))
                print(f"{args.split} {domain}: full {len(pool)}-label endpoint done", flush=True)
            else:
                assert stage.sha(full_path / "predictions.npz") == stage.read(full_marker)["prediction_sha256"]

            folder = output / domain / str(seed)
            marker = folder / "case.json"
            if marker.exists():
                assert stage.sha(folder / "predictions.npz") == stage.read(marker)["prediction_sha256"]
                print(f"{args.split} {i}/9 {domain} {seed}: verified saved result", flush=True)
                continue
            t0 = time.perf_counter()
            if domain not in graphs:
                graphs[domain] = stage.study.neighbor_graph(features, pool)
            selected, pseudo_count, predictions = continuation(
                stage, condition, args.previous / "cases" / args.split / domain / str(seed),
                base, features, teacher, source, source_val, oracle, graphs[domain],
            )
            rows = {}
            for label, pred in predictions.items():
                rows[label] = stage.score(pred, oracle[test])
            seconds = time.perf_counter() - t0
            save_case(stage, folder, predictions,
                      dict(domain=domain, seed=seed, queried_ids=selected.tolist(), rows=rows,
                           test_images=len(test), pseudo_count_at_1560=pseudo_count,
                           replay_1040_exact=True, seconds=seconds))
            print(f"{args.split} {i}/9 {domain} {seed}: 1040 replay exact, extra rounds done in {seconds:.1f}s", flush=True)
        stage.write(output / "timing.json", dict(seconds=time.perf_counter() - started, cases=9))


if __name__ == "__main__":
    main()
