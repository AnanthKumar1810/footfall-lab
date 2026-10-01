"""Download small official research assets, record hashes, and avoid shipping third-party data."""

from __future__ import annotations

import json
import urllib.request
import zipfile
from pathlib import Path

from footfall.io import file_hash, write_json

ASSETS = {
    "mot17-09": ("https://motchallenge.net/sequenceVideos/MOT17-09-DPM-raw.mp4", "data/mot17/MOT17-09.mp4"),
    "mot17-02": ("https://motchallenge.net/sequenceVideos/MOT17-02-DPM-raw.mp4", "data/mot17/MOT17-02.mp4"),
    "mot17-04": ("https://motchallenge.net/sequenceVideos/MOT17-04-DPM-raw.mp4", "data/mot17/MOT17-04.mp4"),
    "mot17-labels": ("https://motchallenge.net/data/MOT17Labels.zip", "data/mot17/MOT17Labels.zip"),
    "yolo11n": (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
        "models/yolo11n.pt",
    ),
}


def fetch(root, names):
    root = Path(root)
    manifest_path = root / "data/assets.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for name in names:
        url, relative = ASSETS[name]
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            temp = target.with_suffix(target.suffix + ".partial")
            request = urllib.request.Request(url, headers={"User-Agent": "FootfallLab/0.1 research"})
            try:
                with urllib.request.urlopen(request, timeout=60) as response, temp.open("wb") as out:
                    total = 0
                    while chunk := response.read(1024 * 1024):
                        total += len(chunk)
                        if total > 750 * 1024 * 1024:
                            raise ValueError("Asset exceeded 750 MB download limit.")
                        out.write(chunk)
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
        manifest[name] = {
            "url": url,
            "path": relative,
            "bytes": target.stat().st_size,
            "sha256": file_hash(target),
        }
        print(f"{name}: {target.stat().st_size / 1e6:.1f} MB", flush=True)
        if name == "mot17-labels":
            with zipfile.ZipFile(target) as archive:
                # Explicit members only: never extract an arbitrary archive path.
                for sequence in ("02", "04", "09"):
                    for suffix in ("gt/gt.txt", "seqinfo.ini"):
                        candidates = [
                            n
                            for n in archive.namelist()
                            if n.endswith(f"train/MOT17-{sequence}-DPM/{suffix}")
                        ]
                        if len(candidates) != 1:
                            raise ValueError(f"Expected a unique annotation member for {sequence}/{suffix}.")
                        member = archive.getinfo(candidates[0])
                        if member.file_size > 20 * 1024 * 1024:
                            raise ValueError("Annotation member exceeds size limit.")
                        destination = root / f"data/mot17/MOT17-{sequence}/{suffix}"
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        destination.write_bytes(archive.read(member))
        write_json(manifest_path, manifest)
    return manifest


def canonical_sequence(name):
    import re

    match = re.search(r"MOT(?:16|17)-(\d{2})", name, re.IGNORECASE)
    return f"MOT-{match[1]}" if match else name


def validate_split(splits):
    seen = {}
    for split, sequences in splits.items():
        for name in sequences:
            identity = canonical_sequence(name)
            if identity in seen:
                raise ValueError(f"Sequence leakage: {name} is also in {seen[identity]}.")
            seen[identity] = split
    return True
