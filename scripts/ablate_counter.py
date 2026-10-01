"""Compare raw sign-change counting with confirmed hysteresis, on identical cached tracks."""

from __future__ import annotations

import json
from pathlib import Path

from footfall.evaluation import evaluate_events
from footfall.geometry import intersection, signed_distance
from footfall.io import read_jsonl, write_json
from footfall.schema import AnalyticsConfig, ReferenceSet
from footfall.vision import load_mot_tracks


def naive_events(run, config):
    summary = json.loads((run / "summary.json").read_text())
    fps = summary["source"]["fps"]
    w = summary["source"]["width"]
    h = summary["source"]["height"]
    frames = load_mot_tracks(run / "tracks.txt")
    states = {}
    events = []
    for f in range(1, summary["frames_processed"] + 1):
        for track in frames.get(f, []):
            point = track.foot(w, h)
            for line in config.lines:
                key = (line.name, track.track_id)
                previous = states.get(key)
                if previous and (f - previous[0]) / fps <= line.max_gap_seconds:
                    f0, p0 = previous
                    d0 = signed_distance(p0, line.start, line.end)
                    d1 = signed_distance(point, line.start, line.end)
                    hit = intersection(p0, point, line.start, line.end)
                    if d0 * d1 < 0 and hit:
                        fraction, position = hit
                        events.append(
                            {
                                "line": line.name,
                                "direction": "in" if d1 * line.in_side > 0 else "out",
                                "time_seconds": (f0 - 1 + fraction * (f - f0)) / fps,
                                "point": position,
                            }
                        )
                states[key] = (f, point)
    return events


if __name__ == "__main__":
    rows = []
    for name, reference_path in [
        ("demo", "data/demo/reference.json"),
        ("mot17-09-byte", "data/mot17/reference-09.json"),
        ("mot17-02-byte", "data/mot17/reference-02.json"),
    ]:
        run = Path("runs") / name
        config = AnalyticsConfig.model_validate_json((run / "config.json").read_text())
        reference = ReferenceSet.model_validate_json(Path(reference_path).read_text())
        naive = naive_events(run, config)
        robust = read_jsonl(run / "events.jsonl")
        row = {
            "run": name,
            "provenance": reference.provenance,
            "raw_sign_change": evaluate_events(naive, reference),
            "confirmed_hysteresis": evaluate_events(robust, reference),
        }
        rows.append(row)
    write_json("reports/counter_ablation.json", rows)
    print(
        json.dumps(
            [
                {k: v for k, v in row.items() if k in {"run", "provenance"}}
                | {
                    method: {"events": row[method]["prediction_count"], "f1": row[method]["f1"]}
                    for method in ["raw_sign_change", "confirmed_hysteresis"]
                }
                for row in rows
            ],
            indent=2,
        )
    )
