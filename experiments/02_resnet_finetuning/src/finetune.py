"""Shared image cache, transfer model, and measured fine-tuning primitives."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import resnet18
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

from prepare import atomic_json


def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False


def build_image_cache(images, manifest, cache):
    """Cache the same center-cropped image pixels before GPU normalization."""
    destination = cache / "pixels.npy"
    marker = cache / "pixels_complete.json"
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if marker.exists():
        metadata = json.loads(marker.read_text())
        if metadata["manifest_sha256"] != fingerprint:
            raise ValueError("Image cache has a different dataset manifest")
        return destination
    cache.mkdir(parents=True, exist_ok=True)
    partial = cache / "pixels.partial.npy"
    pixels = np.lib.format.open_memmap(
        partial, mode="w+", dtype=np.uint8, shape=(len(manifest["records"]), 3, 224, 224)
    )

    def read(row):
        with Image.open(images / row["path"]) as picture:
            picture = picture.convert("RGB")
            picture = TF.resize(picture, 256, interpolation=InterpolationMode.BILINEAR)
            picture = TF.center_crop(picture, [224, 224])
            return np.array(picture, dtype=np.uint8).transpose(2, 0, 1)

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as executor:
        for begin in range(0, len(pixels), 256):
            rows = manifest["records"][begin : begin + 256]
            for offset, value in enumerate(executor.map(read, rows)):
                pixels[begin + offset] = value
            if begin % 1024 == 0:
                print(
                    f"cached images {min(begin+256,len(pixels))}/{len(pixels)} "
                    f"{time.perf_counter()-started:.1f}s",
                    flush=True,
                )
    pixels.flush()
    del pixels
    partial.replace(destination)
    atomic_json(
        marker,
        {
            "manifest_sha256": fingerprint,
            "shape": [len(manifest["records"]), 3, 224, 224],
            "dtype": "uint8",
            "seconds": time.perf_counter() - started,
            "preprocessing": "Resize short side 256, center crop 224, RGB",
        },
    )
    return destination


class TransferModel(torch.nn.Module):
    def __init__(self, weights_file, head_file, mode):
        super().__init__()
        self.encoder = resnet18(weights=None)
        self.encoder.load_state_dict(
            torch.load(weights_file, map_location="cpu", weights_only=True)
        )
        self.encoder.fc = torch.nn.Identity()
        self.head = torch.nn.Linear(512, 65)
        self.head.load_state_dict(torch.load(head_file, map_location="cpu", weights_only=True))
        for parameter in self.encoder.parameters():
            parameter.requires_grad = mode == "full"
        if mode == "layer4":
            for parameter in self.encoder.layer4.parameters():
                parameter.requires_grad = True
        self.mode = mode

    def train(self, mode=True):
        super().train(mode)
        # Fixed running statistics protect small target batches from unstable BN updates.
        for layer in self.encoder.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.eval()
        return self

    def encode(self, images):
        return torch.nn.functional.normalize(self.encoder(images).float(), dim=1)

    def forward(self, images):
        return self.head(self.encode(images))


class ImageTrainer:
    def __init__(self, pixels, labels, device="cuda", cached_views=None):
        self.pixels = pixels
        self.labels = torch.as_tensor(labels, dtype=torch.long, device=device)
        self.device = torch.device(device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        self.cached_views = (
            None
            if cached_views is None
            else torch.as_tensor(cached_views, dtype=torch.float32, device=device)
        )

    def images(self, ids, flips=None):
        # Advanced indexing copies only one batch from the disk-backed uint8 cache.
        batch = torch.from_numpy(np.asarray(self.pixels[ids]).copy()).to(self.device)
        batch = batch.float().div_(255)
        if flips is not None:
            batch[flips] = batch[flips].flip(-1)
        return (batch - self.mean) / self.std

    def optimizer(self, model, encoder_lr=0.0001, head_lr=0.001):
        groups = [{"params": model.head.parameters(), "lr": head_lr}]
        trainable = [p for p in model.encoder.parameters() if p.requires_grad]
        if trainable:
            groups.append({"params": trainable, "lr": encoder_lr})
        return torch.optim.AdamW(groups, weight_decay=0.0001)

    def train_epoch(
        self, model, optimizer, source, target, rng, batch_per_domain=32, max_steps=None
    ):
        model.train()
        order = rng.permutation(source)
        losses = []
        started = time.perf_counter()
        for step, begin in enumerate(range(0, len(order), batch_per_domain)):
            if max_steps is not None and step >= max_steps:
                break
            source_ids = order[begin : begin + batch_per_domain]
            if len(target):
                target_ids = rng.choice(target, batch_per_domain, replace=True)
                ids = np.concatenate((source_ids, target_ids))
            else:
                ids = source_ids
            flips = torch.as_tensor(rng.random(len(ids)) < 0.5, device=self.device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if model.mode == "head" and self.cached_views is not None:
                    positions = torch.as_tensor(ids, dtype=torch.long, device=self.device)
                    encoded = self.cached_views[flips.long(), positions]
                    logits = model.head(encoded)
                else:
                    logits = model(self.images(ids, flips))
                source_loss = torch.nn.functional.cross_entropy(
                    logits[: len(source_ids)], self.labels[source_ids]
                )
                loss = source_loss
                if len(target):
                    target_loss = torch.nn.functional.cross_entropy(
                        logits[len(source_ids) :], self.labels[target_ids]
                    )
                    loss = 0.5 * source_loss + 0.5 * target_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite fine-tuning loss")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        torch.cuda.synchronize()
        return {
            "seconds": time.perf_counter() - started,
            "mean_loss": float(np.mean(losses)),
            "steps": len(losses),
        }

    def predict(self, model, ids, batch_size=128):
        model.eval()
        features = []
        probabilities = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for begin in range(0, len(ids), batch_size):
                batch_ids = ids[begin : begin + batch_size]
                if model.mode == "head" and self.cached_views is not None:
                    encoded = self.cached_views[0, batch_ids]
                else:
                    encoded = model.encode(self.images(batch_ids))
                probabilities.append(
                    torch.softmax(model.head(encoded).float(), dim=1).cpu().numpy()
                )
                features.append(encoded.cpu().numpy())
        return np.concatenate(probabilities), np.concatenate(features)


def build_head_views(pixels, labels, weights, head, cache):
    destination = cache / "head_views.npy"
    marker = cache / "head_views_complete.json"
    if marker.exists() and destination.exists():
        return np.load(destination)
    trainer = ImageTrainer(pixels, labels)
    model = TransferModel(weights, head, "head").cuda().eval()
    partial = cache / "head_views.partial.npy"
    views = np.lib.format.open_memmap(
        partial, mode="w+", dtype=np.float32, shape=(2, len(pixels), 512)
    )
    started = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for begin in range(0, len(pixels), 128):
            ids = np.arange(begin, min(begin + 128, len(pixels)))
            images = trainer.images(ids)
            views[0, ids] = model.encode(images).cpu().numpy()
            views[1, ids] = model.encode(images.flip(-1)).cpu().numpy()
    views.flush()
    del views, model
    partial.replace(destination)
    atomic_json(
        marker,
        {
            "shape": [2, len(pixels), 512],
            "augmentation": "Original or horizontal flip with probability 0.5",
            "precision": "BF16 encoder, FP32 normalized features",
            "seconds": time.perf_counter() - started,
            "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        },
    )
    print(f"matched head views ready {time.perf_counter()-started:.1f}s", flush=True)
    return np.load(destination)


def benchmark(args):
    setup()
    manifest = json.loads((args.base_cache / "manifest.json").read_text())
    pixel_file = build_image_cache(args.images, manifest, args.cache)
    pixels = np.load(pixel_file, mmap_mode="r")
    labels = np.array([row["label"] for row in manifest["records"]])
    trainer = ImageTrainer(pixels, labels)
    source = np.array(manifest["splits"]["Product"]["train"])
    target = np.array(manifest["splits"]["Real"]["train"][:65])
    weights = args.base_cache / "torchhub/checkpoints/resnet18-f37072fd.pth"
    head = args.base_results / "runs/Real/random/11/head_00.pt"
    results = {}
    for mode in ["head", "layer4", "full"]:
        seed_everything(11)
        torch.cuda.reset_peak_memory_stats()
        model = TransferModel(weights, head, mode).cuda()
        optimizer = trainer.optimizer(model)
        trainer.train_epoch(
            model, optimizer, source, target, np.random.default_rng(11), max_steps=4
        )
        stats = trainer.train_epoch(
            model, optimizer, source, target, np.random.default_rng(12), max_steps=24
        )
        start = time.perf_counter()
        trainer.predict(model, np.array(manifest["splits"]["Real"]["train"][:1024]))
        stats["inference_1024_seconds"] = time.perf_counter() - start
        stats["seconds_per_step"] = stats["seconds"] / stats["steps"]
        stats["estimated_source_epoch_seconds"] = (
            math.ceil(len(source) / 32) * stats["seconds_per_step"]
        )
        stats["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 1024**2
        stats["trainable_parameters"] = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        results[mode] = stats
        print(mode, json.dumps(stats), flush=True)
        del model, optimizer
        torch.cuda.empty_cache()
    atomic_json(args.cache / "hardware_benchmark.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--base-cache", type=Path, required=True)
    parser.add_argument("--base-results", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    benchmark(parser.parse_args())
