"""Extend the archived SigLIP 2 Base queries and evaluate So400m at higher budgets."""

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

BUDGETS = (520, 780, 1040)
QUERY_SIZE = 65


def load_stage(repo):
    path = repo / "studies/13_so400m_active/run.py"
    spec = importlib.util.spec_from_file_location("study13", path)
    stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage)
    return stage


def extend_labels(prior, base, teacher, source, source_val, oracle, condition):
    _, _, seed, pool, test, original, _ = condition
    rng = np.random.default_rng(seed)
    np.testing.assert_array_equal(np.sort(rng.choice(pool, QUERY_SIZE, replace=False)), original[:QUERY_SIZE])
    # Verify that the historical decision immediately before the extension still agrees.
    earlier, last = original[:-QUERY_SIZE], original[-QUERY_SIZE:]
    model = prior.classifier(base, source, earlier, oracle, True)
    available = np.setdiff1d(pool, earlier)
    replayed = prior.acquire("reliable_scheduled", base, model, teacher, source_val, oracle, available, earlier, rng)
    np.testing.assert_array_equal(replayed, last)

    selected = original.copy()
    while len(selected) < BUDGETS[-1]:
        available = np.setdiff1d(pool, selected)
        model = prior.classifier(base, source, selected, oracle, True)
        batch = prior.acquire("reliable_scheduled", base, model, teacher, source_val, oracle, available, selected, rng)
        assert len(batch) == len(np.unique(batch)) == QUERY_SIZE and np.isin(batch, available).all()
        selected = np.r_[selected, batch]
    assert len(np.unique(selected)) == BUDGETS[-1]
    assert np.isin(selected, pool).all() and not np.intersect1d(selected, test).size
    return selected


def compare(stage, condition, base, features, teacher, source, source_val, oracle, graph, archive):
    _, _, _, pool, test, original, _ = condition
    assert not np.intersect1d(pool, test).size
    selected = extend_labels(stage.prior, base, teacher, source, source_val, oracle, condition)
    np.testing.assert_array_equal(selected[:520], original)
    result, predictions = [], {}
    for budget in BUDGETS:
        target = selected[:budget]
        fixed = stage.prior.classifier(features, source, target, oracle, True)
        pseudo, pseudo_labels = stage.study.propagate(graph, pool, target, oracle, teacher)
        assert np.isin(pseudo, pool).all() and not np.intersect1d(pseudo, np.r_[target, test]).size
        propagated = stage.study.train_with_pseudo(features, source, target, oracle, pseudo, pseudo_labels)
        fixed_pred = fixed.predict(features[test]).astype(np.int16)
        prop_pred = propagated.predict(features[test]).astype(np.int16)
        predictions[f"fixed_{budget}"] = fixed_pred
        predictions[f"propagation_{budget}"] = prop_pred
        if budget == 520:
            for name, prediction, prior_budgets in (
                ("fixed", fixed_pred, stage.BUDGETS), ("propagation", prop_pred, stage.FIXED_BUDGETS),
            ):
                directory = stage.folder_for(archive, name, condition)
                path = directory / "predictions.npy"
                metadata = stage.read(directory / "case.json")
                assert stage.sha(path) == metadata["prediction_sha256"]
                np.testing.assert_array_equal(prediction, np.load(path)[prior_budgets.index(520)])
                np.testing.assert_array_equal(original, metadata["ids"])
        result.append(dict(
            budget=budget, fixed=stage.score(fixed_pred, oracle[test]),
            propagation=stage.score(prop_pred, oracle[test]),
            test_images=len(test), pseudo_count=len(pseudo), target_class_coverage=len(np.unique(oracle[target])),
        ))
    return result, selected, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true", help="Process only the first paired condition.")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    args.artifact_root = args.repo / "artifacts"
    args.use_local = (args.repo / "local_paths.json").is_file()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    stage = load_stage(args.repo)
    archive = args.artifact_root / "study13"
    with FileLock(output / ".lock", timeout=0), threadpool_limits(limits=args.threads):
        manifest, base, conditions, previous, source, source_val, oracle, required, cache, old_protocol = stage.context(args)
        assert len(conditions) == 18 and len(required) == len(manifest["records"]) == 15176
        assert len(source) == 3849
        archived_encoder = stage.read(stage.ROOT / "studies/13_so400m_active/results/encoder.json")
        encoder = stage.read(archive / "encoder.json")
        for key in ("feature_sha256", "protocol_sha256"):
            assert encoder[key] == archived_encoder[key], f"Stage 13 encoder mismatch: {key}"
        assert stage.read(archive / "protocol.json") == old_protocol
        features = stage.fill_features(args, archive, manifest, required, cache, old_protocol)
        teacher = stage.teacher_probs(args, base, previous, source_val, oracle)
        protocol = dict(
            archived_study13_protocol_sha256=stage.sha(archive / "protocol.json"),
            so400m_feature_sha256=archived_encoder["feature_sha256"],
            query_feature_sha256=previous["image_features_sha256"],
            teacher_text_feature_sha256=previous["text_features_sha256"],
            code_sha256=stage.sha(Path(__file__)),
            numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
            threads=args.threads, budgets=list(BUDGETS), cases=len(conditions),
            batch_size=QUERY_SIZE, continuation="SigLIP 2 Base reliable_scheduled",
            query_uses_propagation=False, evaluation="matched fixed labels with frozen So400m",
        )
        locked = output / "protocol.json"
        if locked.exists():
            assert stage.read(locked) == protocol, "Output directory belongs to another protocol."
        else:
            stage.write(locked, protocol)
        graph_cache = {}
        selected_conditions = conditions[:1] if args.pilot else conditions
        started = time.perf_counter()
        all_cases = []
        for i, condition in enumerate(selected_conditions, start=1):
            split, domain, seed, pool = condition[:4]
            folder = output / "cases" / split / domain / str(seed)
            path, marker = folder / "predictions.npz", folder / "case.json"
            if marker.exists():
                record = stage.read(marker)
                assert stage.sha(path) == record["prediction_sha256"]
                print(f"{i}/{len(selected_conditions)} {split} {domain} {seed}: verified saved result", flush=True)
            else:
                t0 = time.perf_counter()
                key = (split, domain)
                if key not in graph_cache:
                    graph_cache[key] = stage.study.neighbor_graph(features, pool)
                rows, labels, predictions = compare(
                    stage, condition, base, features, teacher, source, source_val, oracle, graph_cache[key], archive,
                )
                folder.mkdir(parents=True, exist_ok=True)
                temporary = folder / "predictions.tmp.npz"
                np.savez_compressed(temporary, **predictions)
                os.replace(temporary, path)
                elapsed = time.perf_counter() - t0
                record = dict(split=split, domain=domain, seed=seed, queried_ids=labels.tolist(), rows=rows,
                              prediction_sha256=stage.sha(path), seconds=elapsed, original_520_exact=True)
                stage.write(marker, record)
                print(f"{i}/{len(selected_conditions)} {split} {domain} {seed}: 520 replay exact, new budgets done in {elapsed:.1f}s", flush=True)
            all_cases.append(record)
        stage.write(output / ("pilot_summary.json" if args.pilot else "summary.json"), dict(
            cases=all_cases, elapsed_seconds=time.perf_counter() - started,
            summed_case_seconds=sum(row["seconds"] for row in all_cases),
        ))


if __name__ == "__main__":
    main()
