"""Measure and cache frozen official CLIP ViT-B/32 image/text embeddings."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import clip
import numpy as np
import torch
from PIL import Image

from prepare import atomic_json


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--base-cache", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--benchmark-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    args.cache.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.base_cache / "manifest.json").read_text())
    weights = args.cache / "ViT-B-32.pt"
    model, preprocess = clip.load(str(weights.resolve()), device="cuda", jit=False)
    model.eval().requires_grad_(False)
    assert all(not parameter.requires_grad for parameter in model.parameters())

    def read(index):
        with Image.open(args.images / manifest["records"][int(index)]["path"]) as image:
            return preprocess(image)

    def encode(ids, batch_size, destination=None):
        with ThreadPoolExecutor(max_workers=4) as executor, torch.inference_mode():
            for begin in range(0, len(ids), batch_size):
                batch_ids = ids[begin:begin+batch_size]
                pixels = torch.stack(list(executor.map(read, batch_ids))).cuda()
                features = torch.nn.functional.normalize(model.encode_image(pixels).float(), dim=1)
                if destination is not None:
                    destination[batch_ids] = features.cpu().numpy()
                if destination is not None and begin % (batch_size * 32) == 0:
                    print(f"CLIP images {min(begin+batch_size,len(ids))}/{len(ids)}", flush=True)
        torch.cuda.synchronize()

    benchmark_file = args.cache / "hardware_benchmark.json"
    if benchmark_file.exists():
        benchmark = json.loads(benchmark_file.read_text())
    else:
        source = np.array(manifest["splits"]["Product"]["train"][:256])
        encode(source[:16], 16)
        measurements = []
        for batch in [16, 32, 64]:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            encode(source, batch)
            seconds = time.perf_counter() - started
            row = {"batch_size": batch, "images": len(source), "seconds": seconds,
                   "images_per_second": len(source)/seconds,
                   "estimated_full_extraction_seconds": seconds*len(manifest["records"])/len(source),
                   "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated()/1024**2,
                   "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved()/1024**2}
            measurements.append(row)
            print(json.dumps(row), flush=True)
        benchmark = {"model": "OpenAI CLIP ViT-B/32", "device": torch.cuda.get_device_name(0),
                     "precision": "Official FP16 encoder, FP32 L2-normalized output",
                     "source_images_only": True, "includes_image_loading_and_preprocessing": True,
                     "measurements": measurements,
                     "selected_batch_size": min(measurements, key=lambda row: row["seconds"])["batch_size"]}
        atomic_json(benchmark_file, benchmark)
    if args.benchmark_only:
        return
    marker = args.cache / "features_complete.json"
    fingerprint = sha(args.base_cache / "manifest.json")
    if marker.exists():
        assert json.loads(marker.read_text())["manifest_sha256"] == fingerprint
        print("Existing frozen CLIP feature cache retained", flush=True)
        return
    partial = args.cache / "clip_features.partial.npy"
    features = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32,
                                         shape=(len(manifest["records"]), 512))
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    encode(np.arange(len(features)), benchmark["selected_batch_size"], features)
    features.flush()
    assert np.isfinite(features).all()
    assert np.allclose(np.linalg.norm(features, axis=1), 1, atol=2e-6)
    del features
    partial.replace(args.cache / "clip_features.npy")
    image_seconds = time.perf_counter() - started
    prompts = ["a photo of a " + name.replace("_", " ").lower() + "." for name in manifest["classes"]]
    with torch.inference_mode():
        text = torch.nn.functional.normalize(model.encode_text(clip.tokenize(prompts).cuda()).float(), dim=1)
    np.save(args.cache / "clip_text_features.npy", text.cpu().numpy())
    atomic_json(marker, {"model": "OpenAI CLIP ViT-B/32", "dimensions": 512,
        "images": len(manifest["records"]), "manifest_sha256": fingerprint,
        "weight_sha256": sha(weights), "features_sha256": sha(args.cache / "clip_features.npy"),
        "preprocessing": repr(preprocess), "precision": benchmark["precision"],
        "extraction_seconds": image_seconds, "batch_size": benchmark["selected_batch_size"],
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated()/1024**2,
        "trainable_encoder_parameters": 0, "prompts": prompts,
        "zero_shot_logit_scale": float(model.logit_scale.exp()),
        "code_sha256": sha(Path(__file__)), "torch": torch.__version__})
    print(f"Frozen CLIP features complete in {image_seconds:.2f}s", flush=True)


if __name__ == "__main__":
    main()
