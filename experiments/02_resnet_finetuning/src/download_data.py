"""Download the unchanged Office-Home ZIP mirror with resumable transfers."""

import argparse
import datetime
import hashlib
import json
import time
import zipfile
from pathlib import Path

import requests


URL = "https://huggingface.co/datasets/Kellter/OfficeHomeDataset/resolve/main/Office-Home.zip"
OFFICIAL = "https://www.hemanthdv.org/officeHomeDataset.html"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "Office-Home.zip"
    partial = root / "Office-Home.zip.partial"
    if not archive.exists():
        for attempt in range(6):
            offset = partial.stat().st_size if partial.exists() else 0
            try:
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                with requests.get(URL, headers=headers, stream=True, timeout=(30, 120)) as response:
                    response.raise_for_status()
                    append = offset > 0 and response.status_code == 206
                    if not append:
                        offset = 0
                    total = offset + int(response.headers.get("Content-Length", 0))
                    started = time.perf_counter()
                    last_print = started
                    written = offset
                    with partial.open("ab" if append else "wb") as output:
                        for chunk in response.iter_content(4 * 1024 * 1024):
                            output.write(chunk)
                            written += len(chunk)
                            now = time.perf_counter()
                            if now - last_print > 20:
                                print(
                                    f"download {written / 1e6:.1f}/{total / 1e6:.1f} MB "
                                    f"{(written-offset) / (now-started) / 1e6:.2f} MB/s",
                                    flush=True,
                                )
                                last_print = now
                if not zipfile.is_zipfile(partial):
                    raise ValueError("Downloaded file is not a ZIP archive")
                partial.replace(archive)
                break
            except (requests.RequestException, OSError, ValueError) as error:
                print(f"attempt {attempt+1}: {error}", flush=True)
                if attempt == 5:
                    raise
                time.sleep(5)
    checksum = hashlib.file_digest(archive.open("rb"), "sha256").hexdigest()
    provenance_path = root / "download_provenance.json"
    provenance = {
        "official_description": OFFICIAL,
        "download_url": URL,
        "archive_bytes": archive.stat().st_size,
        "sha256": checksum,
        "access_date": datetime.datetime.now(datetime.timezone.utc).date().isoformat(),
        "note": "Third-party ZIP mirror. Validate category/domain counts after extraction.",
    }
    if provenance_path.exists():
        previous = json.loads(provenance_path.read_text(encoding="utf-8"))
        if previous.get("sha256") == checksum:
            provenance = previous
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    extracted = root / "images"
    marker = root / "extraction_complete.json"
    if not marker.exists():
        extracted.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive) as zipped:
            bad = zipped.testzip()
            if bad:
                raise ValueError(f"Corrupt archive member: {bad}")
            for member in zipped.infolist():
                destination = (extracted / member.filename).resolve()
                if not destination.is_relative_to(extracted.resolve()):
                    raise ValueError("Unsafe archive path")
            zipped.extractall(extracted)
            count = len(zipped.infolist())
        marker.write_text(
            json.dumps({"archive_sha256": checksum, "members": count}), encoding="utf-8"
        )
    print(f"ready {extracted}", flush=True)


if __name__ == "__main__":
    main()
