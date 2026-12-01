"""Paired transfer-learning regimes and label-blind active learning on Office-Home."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from filelock import FileLock

from finetune import (
    ImageTrainer,
    TransferModel,
    build_head_views,
    build_image_cache,
    seed_everything,
    setup,
)
from prepare import atomic_json
from strategies import select_batch, entropy


METHODS = {
    "random": {"method": "random"},
    "entropy": {"method": "entropy"},
    "diversity": {"method": "diversity"},
    "combined": {"method": "combined"},
    "explore20": {"method": "explore", "exploration_fraction": 0.2},
    "explore40": {"method": "explore", "exploration_fraction": 0.4},
    "random_explore20": {
        "method": "explore",
        "exploration_fraction": 0.2,
        "exploration_random": True,
    },
}


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_checkpoint(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    torch.save(value, partial)
    partial.replace(path)


def load_checkpoint(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=False)
    return model


def trainable_state(model):
    parameter_names = {name for name, p in model.named_parameters() if p.requires_grad}
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
        if name in parameter_names
    }


def metrics(probabilities, labels):
    predicted = probabilities.argmax(axis=1)
    recalls = [(predicted[labels == value] == value).mean() for value in range(65)]
    return {
        "accuracy": float((predicted == labels).mean()),
        "macro_recall": float(np.mean(recalls)),
    }


def protocol_for(args, manifest):
    labels = np.array([row["label"] for row in manifest["records"]])
    splits = copy.deepcopy(manifest["splits"])
    art = np.array([row["id"] for row in manifest["records"] if row["domain"] == "Art"])
    train, test = train_test_split(art, stratify=labels[art], test_size=0.2, random_state=20261130)
    splits["Art"] = {"train": sorted(train.tolist()), "test": sorted(test.tolist())}
    return {
        "date": "2026-11-30",
        "base_manifest_sha256": file_hash(args.base_cache / "manifest.json"),
        "splits": splits,
        "seeds": [11, 22, 33],
        "batch_per_domain": 32,
        "query_size": 65,
        "rounds": 8,
        "adapt_epochs": 3,
        "warmup_epochs": 5,
        "encoder_lr": 0.0001,
        "head_lr": 0.001,
        "weight_decay": 0.0001,
        "precision": "BF16 autocast, FP32 parameters",
        "augmentation": "Same center crop as stage 1; random horizontal flip during training",
        "batchnorm": "Frozen running statistics; affine parameters follow the training regime",
        "training": "Reset to a shared source-trained checkpoint at each budget; new AdamW optimizer",
        "warmup_selection": "Best Product validation accuracy among epochs 0 through 5; earliest tie",
        "domain_loss": "0.5 mean source CE + 0.5 mean labeled-target CE",
        "target_sampling": "Uniform with replacement; one source traversal per epoch",
        "main_regimes": ["head", "layer4"],
        "full_network_anchor_budgets": [260, 520],
        "historical_test_use": "Real/Clipart test results were viewed in stage 1. Stage 2 is an extension; "
        "Art target-domain recognition was not previously evaluated.",
        "parameter_selection": "Schedule fixed from hardware timing and source validation only",
        "domains": {
            "Real": list(METHODS)[:5],
            "Clipart": list(METHODS)[:5],
            "Art": ["random", "combined", "explore20"],
        },
        "ablation": {
            "mode": "layer4",
            "domain": "Real",
            "methods": ["explore40", "random_explore20"],
        },
        "code_sha256": {
            name: file_hash(Path(__file__).with_name(name))
            for name in ["train_enhanced.py", "finetune.py", "strategies.py", "prepare.py"]
        },
        "environment": {"torch": torch.__version__, "device": torch.cuda.get_device_name(0)},
    }


def new_model(args, seed, mode):
    weights = args.base_cache / "torchhub/checkpoints/resnet18-f37072fd.pth"
    head = args.base_results / f"runs/Real/random/{seed}/head_00.pt"
    seed_everything(seed)
    return TransferModel(weights, head, mode).cuda()


def make_source(args, trainer, manifest, protocol, seed, mode):
    directory = args.output / "source" / mode / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    metadata_path = directory / "source.json"
    best_file = args.checkpoints / "source" / mode / str(seed) / "best.pt"
    if metadata_path.exists() and best_file.exists():
        return best_file
    model = new_model(args, seed, mode)
    source = np.array(manifest["splits"]["Product"]["train"])
    validation = np.array(manifest["splits"]["Product"]["test"])
    labels = np.array([row["label"] for row in manifest["records"]])
    probabilities, _ = trainer.predict(model, validation)
    initial = metrics(probabilities, labels[validation])
    best_accuracy = initial["accuracy"]
    best_epoch = 0
    atomic_checkpoint(best_file, trainable_state(model))
    trials = [{"epoch": 0, **initial}]
    optimizer = trainer.optimizer(model, protocol["encoder_lr"], protocol["head_lr"])
    rng = np.random.default_rng(seed + 70000)
    for epoch in range(1, protocol["warmup_epochs"] + 1):
        stats = trainer.train_epoch(model, optimizer, source, [], rng, protocol["batch_per_domain"])
        probabilities, _ = trainer.predict(model, validation)
        result = metrics(probabilities, labels[validation])
        trials.append({"epoch": epoch, **stats, **result})
        if result["accuracy"] > best_accuracy:
            best_accuracy, best_epoch = result["accuracy"], epoch
            atomic_checkpoint(best_file, trainable_state(model))
        print(f"source {mode} seed={seed} epoch={epoch} seconds={stats['seconds']:.2f}", flush=True)
    atomic_json(
        metadata_path,
        {
            "best_epoch": best_epoch,
            "trials": trials,
            "checkpoint_sha256": file_hash(best_file),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        },
    )
    return best_file


def train_budget(args, trainer, manifest, protocol, mode, seed, labeled, source_file):
    model = new_model(args, seed, mode)
    load_checkpoint(model, source_file)
    initial_state = trainable_state(model)
    optimizer = trainer.optimizer(model, protocol["encoder_lr"], protocol["head_lr"])
    rng = np.random.default_rng(seed + 100000 + len(labeled))
    source = np.array(manifest["splits"]["Product"]["train"])
    epochs = []
    for epoch in range(protocol["adapt_epochs"]):
        epochs.append(
            trainer.train_epoch(
                model, optimizer, source, labeled, rng, protocol["batch_per_domain"]
            )
        )
    updated = trainable_state(model)
    encoder_names = [name for name in updated if name.startswith("encoder.")]
    numerator = sum(
        float(torch.square(updated[name] - initial_state[name]).sum()) for name in encoder_names
    )
    denominator = sum(float(torch.square(initial_state[name]).sum()) for name in encoder_names)
    return model, epochs, float(np.sqrt(numerator / max(denominator, 1e-12)))


def run_active(args, trainer, manifest, protocol, source_file, mode, domain, method, seed):
    directory = args.output / "runs" / mode / domain / method / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "metrics.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    if len(rows) == protocol["rounds"] + 1:
        return
    labels = np.array([row["label"] for row in manifest["records"]])
    all_target = np.array(protocol["splits"][domain]["train"])
    test = np.array(protocol["splits"][domain]["test"])
    pool = all_target.copy()
    labeled = np.array([], dtype=np.int64)
    query_rng = np.random.default_rng(seed)
    if rows:
        for row in rows[1:]:
            labeled = np.concatenate((labeled, np.array(row["selected_ids"], dtype=np.int64)))
        pool = pool[~np.isin(pool, labeled)]
        query_rng.bit_generator.state = rows[-1]["rng_state"]
    model = new_model(args, seed, mode)
    if rows and rows[-1]["round"] > 0:
        checkpoint = (
            args.checkpoints
            / "runs"
            / mode
            / domain
            / method
            / str(seed)
            / f"round_{rows[-1]['round']:02d}.pt"
        )
        load_checkpoint(model, checkpoint)
    else:
        load_checkpoint(model, source_file)
    for round_index in range(len(rows), protocol["rounds"] + 1):
        selected = np.array([], dtype=np.int64)
        confidences = []
        predictions = []
        entropies = []
        query_seconds = 0.0
        epochs = []
        encoder_change = 0.0
        started = time.perf_counter()
        if round_index:
            # Embeddings change with the current fine-tuned backbone.
            probabilities, target_features = trainer.predict(model, all_target)
            global_features = np.zeros((len(labels), 512), dtype=np.float32)
            global_features[all_target] = target_features
            positions = np.searchsorted(all_target, pool)
            pool_probabilities = probabilities[positions]
            selected = select_batch(
                **METHODS[method],
                features=global_features,
                pool=pool,
                labeled=labeled,
                probabilities=pool_probabilities,
                size=protocol["query_size"],
                rng=query_rng,
            )
            assert len(selected) == len(set(selected.tolist())) == protocol["query_size"]
            assert set(selected).issubset(set(pool))
            selected_probabilities = pool_probabilities[np.searchsorted(pool, selected)]
            confidences = selected_probabilities.max(axis=1).astype(float).tolist()
            predictions = selected_probabilities.argmax(axis=1).tolist()
            entropies = entropy(selected_probabilities).astype(float).tolist()
            query_seconds = time.perf_counter() - started
            labeled = np.concatenate((labeled, selected))
            pool = pool[~np.isin(pool, selected)]
            del model
            model, epochs, encoder_change = train_budget(
                args, trainer, manifest, protocol, mode, seed, labeled, source_file
            )
            if mode != "head" and encoder_change <= 1e-8:
                raise RuntimeError("Backbone fine-tuning produced no parameter change")
        test_probabilities, _ = trainer.predict(model, test)
        checkpoint = (
            args.checkpoints
            / "runs"
            / mode
            / domain
            / method
            / str(seed)
            / f"round_{round_index:02d}.pt"
        )
        atomic_checkpoint(checkpoint, trainable_state(model))
        saved = directory / f"round_{round_index:02d}.npz"
        partial = saved.with_suffix(".partial")
        with partial.open("wb") as file:
            np.savez_compressed(
                file, test_ids=test, probabilities=test_probabilities, labeled_ids=labeled
            )
        partial.replace(saved)
        row = {
            "mode": mode,
            "domain": domain,
            "method": method,
            "seed": seed,
            "round": round_index,
            "budget": len(labeled),
            "selected_ids": selected.tolist(),
            "selected_labels": labels[selected].tolist(),
            "pre_predictions": predictions,
            "pre_confidences": confidences,
            "selected_entropies": entropies,
            "rng_state": query_rng.bit_generator.state,
            "query_seconds": query_seconds,
            "epochs": epochs,
            "training_seconds": sum(e["seconds"] for e in epochs),
            "wall_seconds": time.perf_counter() - started,
            "encoder_relative_l2_change": encoder_change,
            **metrics(test_probabilities, labels[test]),
        }
        assert len(labeled) == round_index * protocol["query_size"]
        assert len(set(labeled)) == len(labeled) and not set(labeled).intersection(test)
        rows.append(row)
        atomic_json(path, rows)
        atomic_json(
            args.output / "progress.json",
            {
                "mode": mode,
                "domain": domain,
                "method": method,
                "seed": seed,
                "round": round_index,
                "budget": len(labeled),
                "last_wall_seconds": row["wall_seconds"],
            },
        )
        print(
            f"{mode} {domain} {method} seed={seed} round={round_index} "
            f"train={row['training_seconds']:.1f}s query={query_seconds:.1f}s",
            flush=True,
        )
    del model


def full_anchors(args, trainer, manifest, protocol, source_files):
    labels = np.array([row["label"] for row in manifest["records"]])
    for domain, budgets in [("Real", [260, 520]), ("Clipart", [260, 520]), ("Art", [520])]:
        for seed in protocol["seeds"]:
            for budget in budgets:
                directory = args.output / "full_anchors" / domain / str(seed) / str(budget)
                result = directory / "metrics.json"
                if result.exists():
                    continue
                matched = (
                    args.output
                    / "runs"
                    / "layer4"
                    / domain
                    / "random"
                    / str(seed)
                    / f"round_{budget//65:02d}.npz"
                )
                samples = np.load(matched)
                started = time.perf_counter()
                model, epochs, change = train_budget(
                    args,
                    trainer,
                    manifest,
                    protocol,
                    "full",
                    seed,
                    samples["labeled_ids"],
                    source_files[seed],
                )
                test = np.array(protocol["splits"][domain]["test"])
                probabilities, _ = trainer.predict(model, test)
                directory.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    directory / "predictions.npz",
                    test_ids=test,
                    probabilities=probabilities,
                    labeled_ids=samples["labeled_ids"],
                )
                checkpoint = (
                    args.checkpoints
                    / "full_anchors"
                    / domain
                    / str(seed)
                    / str(budget)
                    / "model.pt"
                )
                atomic_checkpoint(checkpoint, trainable_state(model))
                atomic_json(
                    result,
                    {
                        "mode": "full",
                        "domain": domain,
                        "seed": seed,
                        "budget": budget,
                        "epochs": epochs,
                        "encoder_relative_l2_change": change,
                        "wall_seconds": time.perf_counter() - started,
                        **metrics(probabilities, labels[test]),
                    },
                )
                print(f"full anchor {domain} seed={seed} budget={budget}", flush=True)
                del model


def execute(args):
    setup()
    blas_limits = threadpool_limits(limits=4)
    manifest = json.loads((args.base_cache / "manifest.json").read_text())
    protocol = protocol_for(args, manifest)
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("Protocol changed. Use a new results directory.")
    else:
        atomic_json(protocol_path, protocol)
    complete = args.output / "execution_complete.json"
    if complete.exists():
        print("Enhanced execution already complete; original records retained.", flush=True)
        return
    started = time.perf_counter()
    pixel_file = build_image_cache(args.images, manifest, args.cache)
    pixels = np.load(pixel_file, mmap_mode="r")
    labels = np.array([row["label"] for row in manifest["records"]])
    weights = args.base_cache / "torchhub/checkpoints/resnet18-f37072fd.pth"
    head = args.base_results / "runs/Real/random/11/head_00.pt"
    views = build_head_views(pixels, labels, weights, head, args.cache)
    trainer = ImageTrainer(pixels, labels, cached_views=views)
    source_files = {}
    for mode in ["head", "layer4"]:
        source_files[mode] = {}
        for seed in protocol["seeds"]:
            source_files[mode][seed] = make_source(args, trainer, manifest, protocol, seed, mode)
        for domain, methods in protocol["domains"].items():
            for method in methods:
                for seed in protocol["seeds"]:
                    run_active(
                        args,
                        trainer,
                        manifest,
                        protocol,
                        source_files[mode][seed],
                        mode,
                        domain,
                        method,
                        seed,
                    )
    for method in protocol["ablation"]["methods"]:
        for seed in protocol["seeds"]:
            run_active(
                args,
                trainer,
                manifest,
                protocol,
                source_files["layer4"][seed],
                "layer4",
                "Real",
                method,
                seed,
            )
    source_files["full"] = {}
    for seed in protocol["seeds"]:
        source_files["full"][seed] = make_source(args, trainer, manifest, protocol, seed, "full")
    full_anchors(args, trainer, manifest, protocol, source_files["full"])
    atomic_json(
        complete,
        {
            "wall_seconds": time.perf_counter() - started,
            "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
            "active_runs": 84,
            "active_budget_points": 756,
            "full_anchors": 15,
        },
    )
    print("all enhanced experiments complete", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--base-cache", type=Path, required=True)
    parser.add_argument("--base-results", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for name, value in vars(args).items():
        setattr(args, name, value.resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(args.output / ".execution.lock", timeout=0):
        execute(args)


if __name__ == "__main__":
    main()
