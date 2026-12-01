"""Reproducible paired-seed active learning with resumable per-round artifacts."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, recall_score
from threadpoolctl import threadpool_limits

from prepare import atomic_json
from strategies import entropy, select_batch


METHODS = {
    "random": {"method": "random"},
    "entropy": {"method": "entropy"},
    "diversity": {"method": "diversity"},
    "combined": {"method": "combined"},
    "explore20": {"method": "explore", "exploration_fraction": 0.2},
    "explore40": {"method": "explore", "exploration_fraction": 0.4},
    "random_explore20": {"method": "explore", "exploration_fraction": 0.2, "exploration_random": True},
}


class Trainer:
    def __init__(self, features, labels):
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.features = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        self.labels = torch.as_tensor(labels, dtype=torch.long, device=self.device)

    def fit(self, source, labeled, seed, config):
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = torch.nn.Linear(512, 65).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"],
                                     weight_decay=config["regularization"])
        source = torch.as_tensor(source, device=self.device)
        target = torch.as_tensor(labeled, dtype=torch.long, device=self.device)
        started = time.perf_counter()
        for epoch in range(config["epochs"]):
            optimizer.zero_grad(set_to_none=True)
            source_loss = torch.nn.functional.cross_entropy(
                model(self.features[source]), self.labels[source])
            loss = source_loss
            if len(target):
                target_loss = torch.nn.functional.cross_entropy(
                    model(self.features[target]), self.labels[target])
                loss = 0.5 * source_loss + 0.5 * target_loss
            loss.backward()
            optimizer.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return model.eval(), time.perf_counter() - started

    def predict(self, model, indices):
        indices = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            values = model(self.features[indices])
            return torch.softmax(values, dim=1).cpu().numpy()


def tune(trainer, manifest, output):
    config_path = output / "frozen_config.json"
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config["manifest_sha256"] != fingerprint:
            raise ValueError("Frozen configuration belongs to a different dataset manifest")
        return config
    source = manifest["splits"]["Product"]["train"]
    validation = manifest["splits"]["Product"]["test"]
    labels = np.array([row["label"] for row in manifest["records"]])
    trials = []
    for lr in [0.01, 0.03]:
        for epochs in [100, 200]:
            candidate = {"lr": lr, "epochs": epochs, "regularization": 0.0001}
            model, seconds = trainer.fit(source, [], 11, candidate)
            probabilities = trainer.predict(model, validation)
            prediction = probabilities.argmax(axis=1)
            accuracy = float(accuracy_score(labels[validation], prediction))
            nll = float(-np.log(np.clip(probabilities[np.arange(len(validation)), labels[validation]], 1e-12, 1)).mean())
            trials.append({**candidate, "validation_accuracy": accuracy, "validation_nll": nll,
                           "training_seconds": seconds})
            print("source-validation", trials[-1], flush=True)
    chosen = sorted(trials, key=lambda row: (-row["validation_accuracy"], row["validation_nll"]))[0]
    config = {
        "lr": chosen["lr"], "epochs": chosen["epochs"], "regularization": chosen["regularization"],
        "batch_size": 65, "rounds": 8, "seeds": [11, 22, 33],
        "source_target_loss_weights": [0.5, 0.5],
        "feature_model": "ResNet18 IMAGENET1K_V1, frozen, 512 dimensions, L2 normalized",
        "split_seed": 20261129, "manifest_sha256": fingerprint,
        "selection_basis": "Product validation accuracy, ties by validation NLL",
        "trials": trials,
        "primary_comparisons": ["explore20 minus random", "explore20 minus combined"],
        "primary_exploration_fraction": 0.2,
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "platform": platform.platform(),
            "device": str(trainer.device),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
    atomic_json(config_path, config)
    return config


def acquire(config, method, features, pool, labeled, probabilities, rng):
    selected = select_batch(**METHODS[method], features=features, pool=pool,
                            labeled=labeled, probabilities=probabilities,
                            size=config["batch_size"], rng=rng)
    assert len(selected) == len(set(selected.tolist())) == config["batch_size"]
    assert set(selected.tolist()).issubset(set(pool.tolist()))
    return selected


def evaluate(labels, test, probabilities):
    predicted = probabilities.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(labels[test], predicted)),
        "macro_recall": float(recall_score(labels[test], predicted, labels=np.arange(65),
                                          average="macro", zero_division=0))
    }


def run_one(trainer, features, labels, manifest, config, output, domain, method, seed, rounds):
    directory = output / "runs" / domain / method / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / "metrics.json"
    rows = json.loads(result_path.read_text()) if result_path.exists() else []
    if len(rows) >= rounds + 1:
        return
    source = np.array(manifest["splits"]["Product"]["train"], dtype=np.int64)
    pool = np.array(manifest["splits"][domain]["train"], dtype=np.int64)
    test = np.array(manifest["splits"][domain]["test"], dtype=np.int64)
    assert not set(pool).intersection(test)
    labeled = np.array([], dtype=np.int64)
    rng = np.random.default_rng(seed)
    model, train_seconds = trainer.fit(source, labeled, seed, config)
    if rows:
        for row in rows[1:]:
            selected = np.asarray(row["selected_ids"], dtype=np.int64)
            labeled = np.concatenate((labeled, selected))
            pool = pool[~np.isin(pool, selected)]
        if len(labeled):
            model, _ = trainer.fit(source, labeled, seed, config)
        rng.bit_generator.state = rows[-1]["rng_state"]
    for round_index in range(len(rows), rounds + 1):
        query_seconds = 0.0
        selected = np.array([], dtype=np.int64)
        pre_predictions = []
        pre_confidences = []
        selected_entropies = []
        if round_index > 0:
            started = time.perf_counter()
            pool_probabilities = trainer.predict(model, pool)
            selected = acquire(config, method, features, pool, labeled, pool_probabilities, rng)
            query_seconds = time.perf_counter() - started
            positions = np.searchsorted(pool, selected)
            selected_probabilities = pool_probabilities[positions]
            pre_predictions = selected_probabilities.argmax(axis=1).tolist()
            pre_confidences = selected_probabilities.max(axis=1).astype(float).tolist()
            selected_entropies = entropy(selected_probabilities).astype(float).tolist()
            # The only newly revealed labels enter training after acquisition returns.
            labeled = np.concatenate((labeled, selected))
            pool = pool[~np.isin(pool, selected)]
            model, train_seconds = trainer.fit(source, labeled, seed, config)
        test_probabilities = trainer.predict(model, test)
        state = {
            "domain": domain, "method": method, "seed": seed, "round": round_index,
            "budget": len(labeled), "selected_ids": selected.tolist(),
            "selected_labels": labels[selected].tolist(),
            "pre_predictions": pre_predictions, "pre_confidences": pre_confidences,
            "selected_entropies": selected_entropies,
            "query_seconds": query_seconds, "training_seconds": train_seconds,
            "rng_state": rng.bit_generator.state,
            **evaluate(labels, test, test_probabilities),
        }
        assert len(labeled) == round_index * config["batch_size"]
        assert len(set(labeled.tolist())) == len(labeled)
        assert not set(labeled).intersection(test)
        np.savez_compressed(directory / f"round_{round_index:02d}.npz",
                            test_ids=test, probabilities=test_probabilities, labeled_ids=labeled)
        torch.save(model.state_dict(), directory / f"head_{round_index:02d}.pt")
        rows.append(state)
        atomic_json(result_path, rows)
        print(f"{domain} {method} seed={seed} round={round_index} budget={len(labeled)} "
              f"train={train_seconds:.3f}s query={query_seconds:.3f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    blas_limits = threadpool_limits(limits=4)
    cache = args.cache.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    features = np.load(cache / "features.npy")
    labels = np.array([row["label"] for row in manifest["records"]])
    trainer = Trainer(features, labels)
    started = time.perf_counter()
    config = tune(trainer, manifest, output)
    registry = {
        "domains": ["Real", "Clipart"], "main_methods": list(METHODS)[:5],
        "ablation_methods": list(METHODS)[5:], "seeds": config["seeds"],
        "rounds": config["rounds"], "batch_size": config["batch_size"],
        "primary_method": "explore20",
        "test_policy": "Fixed protocol before test evaluation; selection and training use no test feedback.",
        "config_sha256": hashlib.sha256((output / "frozen_config.json").read_bytes()).hexdigest(),
        "code_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ["prepare.py", "strategies.py", "experiment.py"]
        }
    }
    registry_path = output / "experiment_registry.json"
    if registry_path.exists():
        previous = json.loads(registry_path.read_text(encoding="utf-8"))
        if previous != registry:
            raise ValueError("The frozen protocol or training code changed. Use a new output directory.")
    else:
        atomic_json(registry_path, registry)
    if not args.pilot and (output / "execution_complete.json").exists():
        expected = [(domain, method, seed) for domain in ["Real", "Clipart"]
                    for method in list(METHODS)[:5] for seed in config["seeds"]]
        expected += [("Real", method, seed) for method in list(METHODS)[5:]
                     for seed in config["seeds"]]
        complete = True
        for domain, method, seed in expected:
            path = output / "runs" / domain / method / str(seed) / "metrics.json"
            if not path.exists() or len(json.loads(path.read_text())) != config["rounds"] + 1:
                complete = False
                break
        if complete:
            print("All predefined runs are complete; original execution records retained.", flush=True)
            return
    domains = ["Real"] if args.pilot else ["Real", "Clipart"]
    methods = ["random"] if args.pilot else list(METHODS)[:5]
    seeds = [11] if args.pilot else config["seeds"]
    rounds = 1 if args.pilot else config["rounds"]
    for domain in domains:
        for method in methods:
            for seed in seeds:
                run_one(trainer, features, labels, manifest, config, output,
                        domain, method, seed, rounds)
    if not args.pilot:
        for method in list(METHODS)[5:]:
            for seed in seeds:
                run_one(trainer, features, labels, manifest, config, output,
                        "Real", method, seed, config["rounds"])
    atomic_json(output / ("pilot_timing.json" if args.pilot else "execution_complete.json"), {
        "seconds_this_invocation": time.perf_counter() - started,
        "pilot": args.pilot, "device": str(trainer.device),
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated()/1024**2 if trainer.device.type == "cuda" else 0
    })
    print("invocation complete", time.perf_counter() - started, flush=True)


if __name__ == "__main__":
    main()
