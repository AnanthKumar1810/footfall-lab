"""Generate explicitly labelled GT-derived crossing proxies; never call these human annotations."""

from __future__ import annotations

import argparse
import configparser
import csv
from collections import defaultdict
from pathlib import Path

from footfall.geometry import intersection, signed_distance
from footfall.io import config_hash, file_hash, write_json
from footfall.schema import AnalyticsConfig


def build(root, sequence, config_path, output):
    root = Path(root)
    config = AnalyticsConfig.model_validate_json(Path(config_path).read_text())
    parser = configparser.ConfigParser()
    parser.read(root / f"data/mot17/MOT17-{sequence}/seqinfo.ini")
    info = parser["Sequence"]
    width, height = int(info["imWidth"]), int(info["imHeight"])
    fps = float(info["frameRate"])
    trajectories = defaultdict(list)
    with (root / f"data/mot17/MOT17-{sequence}/gt/gt.txt").open() as handle:
        for row in csv.reader(handle):
            f, identity = int(row[0]), int(row[1])
            x, y, w, h = map(float, row[2:6])
            if int(row[6]) != 1 or int(row[7]) != 1:
                continue
            trajectories[identity].append((f, ((x - 1 + w / 2) / width, (y - 1 + h) / height), float(row[8])))
    events = []
    for identity, samples in trajectories.items():
        samples.sort()
        for (f0, p0, v0), (f1, p1, v1) in zip(samples, samples[1:]):
            if f1 - f0 != 1:
                continue
            for line in config.lines:
                d0, d1 = signed_distance(p0, line.start, line.end), signed_distance(p1, line.start, line.end)
                hit = intersection(p0, p1, line.start, line.end)
                if d0 * d1 < 0 and hit:
                    fraction, point = hit
                    events.append(
                        {
                            "line": line.name,
                            "direction": "in" if d1 * line.in_side > 0 else "out",
                            "time_seconds": (f0 - 1 + fraction) / fps,
                            "point": point,
                            "note": f"GT track {identity}; interpolated footpoint; visibility {min(v0, v1):.3f}",
                        }
                    )
    events.sort(key=lambda e: e["time_seconds"])
    value = {
        "provenance": "gt-derived-proxy",
        "source_sha256": file_hash(root / f"data/mot17/MOT17-{sequence}.mp4"),
        "config_sha256": config_hash(config),
        "duration_seconds": int(info["seqLength"]) / fps,
        "events": events,
        "notes": "Computed from consecutive marked pedestrian GT box bottom-centres, linear interpolation, "
        "no hysteresis/confirmation or production Counter used. Includes low-visibility labelled people. "
        "Not human-reviewed entry/exit annotations; box jitter, occlusion and body truncation affect truth.",
    }
    write_json(output, value)
    return value


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--sequence", required=True, choices=["02", "04", "09"])
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    result = build(a.root, a.sequence, a.config, a.output)
    print(f"Generated {len(result['events'])} GT-derived proxy events.")
