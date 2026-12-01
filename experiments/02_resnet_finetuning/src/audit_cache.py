"""Audit BF16 frozen feature caching using source images only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from finetune import ImageTrainer, TransferModel, setup
from prepare import atomic_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-cache", type=Path, required=True)
    parser.add_argument("--base-results", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    setup()
    manifest = json.loads((args.base_cache / "manifest.json").read_text())
    pixels = np.load(args.cache / "pixels.npy", mmap_mode="r")
    views = np.load(args.cache / "head_views.npy", mmap_mode="r")
    trainer = ImageTrainer(pixels, np.array([r["label"] for r in manifest["records"]]))
    model = TransferModel(
        args.base_cache / "torchhub/checkpoints/resnet18-f37072fd.pth",
        args.base_results / "runs/Real/random/11/head_00.pt", "head"
    ).cuda().eval()
    rng = np.random.default_rng(20261130)
    rows = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for size in [32, 41, 64, 128]:
            ids = rng.choice(manifest["splits"]["Product"]["train"], size, replace=False)
            flips = rng.random(size) < 0.5
            direct = model.encode(trainer.images(ids, torch.as_tensor(flips, device="cuda")))
            cached = torch.as_tensor(np.array(views[flips.astype(int), ids]), device="cuda")
            difference = float((direct - cached).abs().max())
            probability_difference = float((torch.softmax(model.head(direct).float(), dim=1)
                - torch.softmax(model.head(cached).float(), dim=1)).abs().max())
            rows.append({"batch_size": size, "flipped_images": int(flips.sum()),
                         "feature_max_abs_difference": difference,
                         "probability_max_abs_difference": probability_difference})
    atomic_json(args.results / "cache_equivalence_audit.json", {
        "source_images_only": True, "original_and_horizontal_flip_checked": True,
        "batch_checks": rows,
    })
    print(json.dumps(rows), flush=True)


if __name__ == "__main__":
    main()
