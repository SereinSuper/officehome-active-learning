"""Post-hoc pool diagnosis after all acquisition policies and runs are fixed."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiment import Trainer
from prepare import atomic_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    assert (args.results / "execution_complete.json").exists()
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    labels = np.array([row["label"] for row in manifest["records"]])
    features = np.load(args.cache / "features.npy")
    trainer = Trainer(features, labels)
    diagnosis = {}
    for domain in ["Real", "Clipart"]:
        diagnosis[domain] = {}
        for method in ["random", "entropy", "diversity", "combined", "explore20"]:
            batch_errors = []
            selected_high_confidence_errors = []
            first_classes = []
            final_classes = []
            similarities = []
            high_confidence_pool_errors = []
            coverage = []
            for seed in [11, 22, 33]:
                directory = args.results / "runs" / domain / method / str(seed)
                rows = json.loads((directory / "metrics.json").read_text())
                labeled = set()
                covered_classes = set()
                all_pool = np.asarray(manifest["splits"][domain]["train"])
                for index in range(1, 9):
                    row = rows[index]
                    pool = all_pool[~np.isin(all_pool, list(labeled))]
                    model = torch.nn.Linear(512, 65).to(trainer.device)
                    model.load_state_dict(torch.load(
                        directory / f"head_{index-1:02d}.pt",
                        map_location=trainer.device, weights_only=True))
                    model.eval()
                    probabilities = trainer.predict(model, pool)
                    errors = probabilities.argmax(axis=1) != labels[pool]
                    high = probabilities.max(axis=1) >= 0.8
                    high_confidence_pool_errors.append(int((errors & high).sum()))
                    selected = np.asarray(row["selected_ids"])
                    batch_errors.append(float((np.asarray(row["pre_predictions"]) != labels[selected]).mean()))
                    selected_high_confidence_errors.append(float((
                        (np.asarray(row["pre_predictions"]) != labels[selected])
                        & (np.asarray(row["pre_confidences"]) >= 0.8)).mean()))
                    covered_classes.update(labels[selected].tolist())
                    coverage.append(len(covered_classes))
                    if index == 1:
                        first_classes.append(len(covered_classes))
                    labeled.update(selected.tolist())
                    values = features[selected]
                    similarity = values @ values.T
                    np.fill_diagonal(similarity, -np.inf)
                    similarities.append(float(similarity.max(axis=1).mean()))
                final_classes.append(len(covered_classes))
            diagnosis[domain][method] = {
                "mean_selected_error_fraction": float(np.mean(batch_errors)),
                "selected_high_confidence_error_fraction": float(np.mean(selected_high_confidence_errors)),
                "mean_classes_covered_round1": float(np.mean(first_classes)),
                "mean_classes_covered_round8": float(np.mean(final_classes)),
                "mean_within_batch_max_cosine": float(np.mean(similarities)),
                "max_remaining_pool_errors_confidence_at_least_0_8": int(max(high_confidence_pool_errors)),
                "mean_remaining_pool_errors_confidence_at_least_0_8": float(np.mean(high_confidence_pool_errors)),
            }
    atomic_json(args.results / "posthoc_diagnosis.json", {
        "timing": "After all predefined experiments, no acquisition or parameter updates",
        "confidence_threshold": 0.8, "domains": diagnosis,
        "interpretation": "Descriptive mechanism checks, not an additional model-selection stage"
    })
    print(json.dumps(diagnosis, indent=2), flush=True)


if __name__ == "__main__":
    main()
