"""Audit raw images, freeze label mappings/splits, and cache ResNet-18 features."""
import argparse
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


DOMAINS = {"art": "Art", "clipart": "Clipart", "product": "Product", "realworld": "Real"}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def audit(data_root, output):
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    records = []
    for path in sorted(data_root.rglob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        parts = path.relative_to(data_root).parts
        for index, part in enumerate(parts[:-2]):
            key = part.lower().replace(" ", "").replace("_", "").replace("-", "")
            if key in DOMAINS:
                records.append({
                    "path": path.relative_to(data_root).as_posix(),
                    "domain": DOMAINS[key],
                    "class_name": parts[index + 1],
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                })
                break
    counts = dict(Counter(row["domain"] for row in records))
    if set(counts) != set(DOMAINS.values()):
        raise ValueError(f"Expected four Office-Home domains, found {counts}")
    classes = sorted({row["class_name"] for row in records})
    if len(classes) != 65:
        raise ValueError(f"Expected 65 classes, found {len(classes)}")
    for domain in counts:
        assert {row["class_name"] for row in records if row["domain"] == domain} == set(classes)
    priority = {"Product": 0, "Real": 1, "Clipart": 2, "Art": 3}
    records.sort(key=lambda row: (priority[row["domain"]], row["path"]))
    seen = {}
    clean = []
    duplicates = []
    for row in records:
        if row["sha256"] in seen:
            duplicates.append({"removed": row["path"], "retained": seen[row["sha256"]]})
            continue
        seen[row["sha256"]] = row["path"]
        row["label"] = classes.index(row["class_name"])
        row["id"] = len(clean)
        clean.append(row)
    labels = np.array([row["label"] for row in clean])
    splits = {}
    for domain, test_size in [("Product", 0.1), ("Real", 0.2), ("Clipart", 0.2)]:
        indices = np.array([row["id"] for row in clean if row["domain"] == domain])
        train, test = train_test_split(
            indices, test_size=test_size, random_state=20261129, stratify=labels[indices]
        )
        splits[domain] = {"train": sorted(train.tolist()), "test": sorted(test.tolist())}
    manifest = {
        "classes": classes, "records": clean, "splits": splits,
        "audit": {"raw_counts": counts, "raw_total": len(records), "duplicates": duplicates,
                  "clean_counts": dict(Counter(row["domain"] for row in clean)),
                  "split_seed": 20261129,
                  "deduplication": "Exact-byte SHA256, priority Product, Real, Clipart, Art."}
    }
    atomic_json(manifest_path, manifest)
    print(json.dumps({"raw_counts": counts, "clean_counts": manifest["audit"]["clean_counts"],
                      "removed_duplicates": len(duplicates)}, ensure_ascii=False), flush=True)
    return manifest


def extract_features(data_root, output, batch_size, workers):
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision.models import ResNet18_Weights, resnet18

    manifest = audit(data_root, output)
    torch.hub.set_dir(str(output / "torchhub"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model = model.to(device).eval()
    transform = weights.transforms()

    class Images(Dataset):
        def __len__(self):
            return len(manifest["records"])

        def __getitem__(self, index):
            row = manifest["records"][index]
            with Image.open(data_root / row["path"]) as image:
                return transform(image.convert("RGB")), index

    # The dataset class is local, so Windows extraction uses a single loading process.
    # CPU parallelism is provided by PyTorch's intra-op threads.
    if workers != 0:
        raise ValueError("Use --workers 0 for this Windows-compatible dataset loader")
    feature_path = output / "features.npy"
    marker = output / "features_complete.json"
    if marker.exists() and feature_path.exists():
        print("feature cache already complete", flush=True)
        return
    torch.set_num_threads(4)
    npy_path = output / "features.partial.npy"
    features = np.lib.format.open_memmap(
        npy_path, mode="w+", dtype="float32", shape=(len(manifest["records"]), 512)
    )
    loader = DataLoader(Images(), batch_size=batch_size, shuffle=False,
                        num_workers=0, pin_memory=device.type == "cuda")
    started = time.perf_counter()
    last_print = started
    with torch.inference_mode():
        for images, indices in loader:
            values = model(images.to(device))
            values = torch.nn.functional.normalize(values, dim=1)
            features[indices.numpy()] = values.cpu().numpy()
            if time.perf_counter() - last_print > 15:
                print(f"features {int(indices[-1])+1}/{len(features)} "
                      f"elapsed={time.perf_counter()-started:.1f}s", flush=True)
                last_print = time.perf_counter()
    features.flush()
    del features
    npy_path.replace(feature_path)
    atomic_json(marker, {
        "model": "torchvision.resnet18", "weights": str(weights), "dimensions": 512,
        "normalization": "L2", "preprocessing": str(transform),
        "device": str(device), "seconds": time.perf_counter() - started,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0,
        "torch": torch.__version__, "image_count": len(manifest["records"]),
        "manifest_sha256": hashlib.sha256((output / "manifest.json").read_bytes()).hexdigest()
    })
    print(f"features ready in {time.perf_counter()-started:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if args.audit_only:
        audit(args.data_root.resolve(), args.cache.resolve())
    else:
        extract_features(args.data_root.resolve(), args.cache.resolve(), args.batch_size, args.workers)


if __name__ == "__main__":
    main()
