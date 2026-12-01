"""Download pinned official CLIP code and checksum-verified ViT-B/32 weights."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import requests

COMMIT = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(url, destination, expected=None):
    if destination.exists() and (expected is None or digest(destination) == expected):
        return
    partial = destination.with_suffix(".partial")
    started = last = time.monotonic()
    with requests.get(url, stream=True, timeout=(30, 90)) as response:
        response.raise_for_status()
        with partial.open("wb") as stream:
            for chunk in response.iter_content(1024 * 1024):
                stream.write(chunk)
                if time.monotonic() - last > 10:
                    print(f"downloaded {stream.tell()/1024**2:.1f} MiB in {time.monotonic()-started:.1f}s", flush=True)
                    last = time.monotonic()
    if expected and digest(partial) != expected:
        raise ValueError("Official CLIP checkpoint SHA256 mismatch")
    partial.replace(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    archive = args.cache / f"CLIP-{COMMIT}.zip"
    code_url = f"https://codeload.github.com/openai/CLIP/zip/{COMMIT}"
    fetch(code_url, archive)
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-build-isolation", str(archive)], check=True)
    import clip
    import importlib
    module = importlib.import_module("clip.clip")
    url = module._MODELS["ViT-B/32"]
    expected = url.split("/")[-2]
    destination = args.cache / "ViT-B-32.pt"
    fetch(url, destination, expected)
    (args.cache / "download_provenance.json").write_text(json.dumps({
        "repository": "https://github.com/openai/CLIP", "commit": COMMIT,
        "code_archive_url": code_url, "code_archive_sha256": digest(archive),
        "weight_url": url, "weight_sha256": digest(destination),
        "weight_bytes": destination.stat().st_size,
    }, indent=2), encoding="utf-8")
    print("Pinned CLIP and official ViT-B/32 checkpoint ready", flush=True)


if __name__ == "__main__":
    main()
