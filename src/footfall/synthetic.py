"""Deterministic trajectory fixtures. These validate analytics, NOT person detection."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from footfall.io import config_hash, file_hash, write_json
from footfall.schema import AnalyticsConfig, LineConfig, ZoneConfig


def create_demo(directory, seed=42):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config = AnalyticsConfig(
        lines=[LineConfig(start=(0.2, 0.5), end=(0.8, 0.5), hysteresis=0.018)],
        zones=[
            ZoneConfig(
                name="waiting", points=[(0.6, 0.58), (0.92, 0.58), (0.92, 0.9), (0.6, 0.9)], dwell_seconds=2
            )
        ],
    )
    write_json(directory / "config.json", config.model_dump())
    width, height, fps, frames = 960, 540, 20, 240
    video = directory / "demo.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("OpenCV cannot create MP4 on this system.")
    rng = np.random.default_rng(seed)
    rows = []
    for f in range(1, frames + 1):
        t = (f - 1) / fps
        canvas = np.full((height, width, 3), (28, 23, 16), dtype=np.uint8)
        for x in range(0, width, 48):
            cv2.line(canvas, (x, 0), (x, height), (44, 37, 27), 1)
        for y in range(0, height, 48):
            cv2.line(canvas, (0, y), (width, y), (44, 37, 27), 1)
        # Independent scripted truth: first passes down, second up, third jitters, fourth waits.
        people = [
            (1, 0.34, 0.12 + 0.065 * t),
            (2, 0.53, 0.90 - 0.055 * t),
            (3, 0.68, 0.5 + rng.uniform(-0.009, 0.009)),
            (4, 0.77, 0.78),
        ]
        for identity, x, y in people:
            if not 0.03 < y < 0.97:
                continue
            # Short dropout away from the crossing tests state survival without changing truth.
            if identity == 1 and 40 <= f <= 42:
                continue
            x1, y1, x2, y2 = x * width - 20, y * height - 70, x * width + 20, y * height
            rows.append([f, identity, x1 + 1, y1 + 1, x2 - x1, y2 - y1, 0.95, -1, -1, -1])
            cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (126, 212, 141), 2)
            cv2.circle(canvas, (int(x * width), int(y1 + 15)), 10, (126, 212, 141), -1)
            cv2.putText(
                canvas,
                f"fixture {identity}",
                (int(x1) - 5, int(y1) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (220, 220, 220),
                1,
            )
        cv2.putText(
            canvas,
            "SYNTHETIC ANALYTICS FIXTURE / no detector accuracy claim",
            (26, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (225, 230, 237),
            1,
        )
        writer.write(canvas)
    writer.release()
    from footfall.media import browser_encode

    encoded = directory / "browser.mp4"
    browser_encode(video, encoded)
    encoded.replace(video)
    with (directory / "tracks.txt").open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(rows)
    reference = {
        "provenance": "synthetic-scenario",
        "source_sha256": file_hash(video),
        "config_sha256": config_hash(config),
        "duration_seconds": frames / fps,
        "events": [
            {
                "line": "entrance",
                "direction": "in",
                "time_seconds": (0.5 - 0.12) / 0.065,
                "point": [0.34, 0.5],
            },
            {
                "line": "entrance",
                "direction": "out",
                "time_seconds": (0.9 - 0.5) / 0.055,
                "point": [0.53, 0.5],
            },
        ],
        "notes": "Analytic times from scripted motion, independent of crossing engine. Seed 42. "
        "Track IDs are provided; this is NOT detection/tracking validation.",
    }
    write_json(directory / "reference.json", reference)
    return video, directory / "tracks.txt", config
