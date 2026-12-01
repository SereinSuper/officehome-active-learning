"""Predeclared epoch diagnostics on fixed acquired sets; no model selection."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from finetune import ImageTrainer, setup
from prepare import atomic_json
from train_enhanced import load_checkpoint, metrics, new_model, trainable_state


def declare(results):
    protocol = {
        "declared_date": "2026-11-30",
        "domain": "Real",
        "mode": "layer4",
        "methods": ["random", "explore20"],
        "seeds": [11, 22, 33],
        "budgets": [65, 260, 520],
        "epochs": [0, 1, 2, 3],
        "fixed_acquired_sets": "Use saved main-run samples at each budget",
        "purpose": "Learning/overfitting diagnostics; main results keep the fixed 3-epoch model",
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    path = results / "epoch_diagnostics_protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Epoch diagnostic protocol changed")
    atomic_json(path, protocol)
    return protocol


def execute(args):
    setup()
    results = args.results.resolve()
    declaration = declare(results)
    if args.declare_only:
        print("Epoch diagnostics declared before enhanced result analysis", flush=True)
        return
    assert (results / "execution_complete.json").exists()
    protocol = json.loads((results / "protocol.json").read_text())
    manifest = json.loads((args.base_cache / "manifest.json").read_text())
    labels = np.array([row["label"] for row in manifest["records"]])
    pixels = np.load(args.cache / "pixels.npy", mmap_mode="r")
    trainer = ImageTrainer(pixels, labels)
    model_args = SimpleNamespace(base_cache=args.base_cache, base_results=args.base_results)
    source = np.array(manifest["splits"]["Product"]["train"])
    test = np.array(protocol["splits"]["Real"]["test"])
    verified = 0
    for method in declaration["methods"]:
        for seed in declaration["seeds"]:
            for budget in declaration["budgets"]:
                directory = results / "epoch_diagnostics" / method / str(seed) / str(budget)
                metrics_file = directory / "metrics.json"
                if metrics_file.exists():
                    verified += 1
                    continue
                samples = np.load(
                    results
                    / "runs/layer4/Real"
                    / method
                    / str(seed)
                    / f"round_{budget//65:02d}.npz"
                )
                target = samples["labeled_ids"]
                model = new_model(model_args, seed, "layer4")
                checkpoint = args.checkpoints / "source/layer4" / str(seed) / "best.pt"
                load_checkpoint(model, checkpoint)
                optimizer = trainer.optimizer(model, protocol["encoder_lr"], protocol["head_lr"])
                rng = np.random.default_rng(seed + 100000 + budget)
                directory.mkdir(parents=True, exist_ok=True)
                rows = []
                started = time.perf_counter()
                for epoch in declaration["epochs"]:
                    stats = {}
                    if epoch:
                        stats = trainer.train_epoch(
                            model, optimizer, source, target, rng, protocol["batch_per_domain"]
                        )
                    probabilities, _ = trainer.predict(model, test)
                    np.savez_compressed(
                        directory / f"epoch_{epoch}.npz",
                        test_ids=test,
                        probabilities=probabilities,
                        labeled_ids=target,
                    )
                    rows.append({"epoch": epoch, **stats, **metrics(probabilities, labels[test])})
                difference = float(np.max(np.abs(probabilities - samples["probabilities"])))
                if difference != 0:
                    raise AssertionError(
                        f"Diagnostic replay differs from the main model by {difference}"
                    )
                atomic_json(
                    metrics_file,
                    {
                        "method": method,
                        "seed": seed,
                        "budget": budget,
                        "rows": rows,
                        "main_model_probability_difference": difference,
                        "wall_seconds": time.perf_counter() - started,
                    },
                )
                verified += 1
                print(f"epoch replay {method} seed={seed} budget={budget} verified", flush=True)
                del model
    atomic_json(
        results / "epoch_diagnostics_complete.json",
        {"fixed_sample_replays": verified, "main_3epoch_models_exactly_reproduced": True},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--base-cache", type=Path, required=True)
    parser.add_argument("--base-results", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--declare-only", action="store_true")
    execute(parser.parse_args())
