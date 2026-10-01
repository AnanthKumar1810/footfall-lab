"""Run a fixed, sequential matrix; source/config/model hashes accompany every result."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from footfall.datasets import validate_split
from footfall.evaluation import evaluate_events, validate_pair
from footfall.io import read_jsonl, write_json
from footfall.pipeline import run_video
from footfall.render import html_report
from footfall.schema import AnalyticsConfig, ReferenceSet

MATRIX = [
    ("mot17-09-byte", "09", "bytetrack", "none", "pt", None),
    ("mot17-09-bot", "09", "botsort", "none", "pt", "mot17-09-byte"),
    ("mot17-09-dim", "09", "bytetrack", "dim", "pt", None),
    ("mot17-09-blur", "09", "bytetrack", "blur", "pt", None),
    ("mot17-09-drop", "09", "bytetrack", "drop", "pt", None),
    ("mot17-09-onnx", "09", "bytetrack", "none", "onnx", None),
    ("mot17-02-byte", "02", "bytetrack", "none", "pt", None),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--tracking-metrics", action="store_true")
    a = parser.parse_args()
    root = a.root.resolve()
    validate_split(json.loads((root / "configs/splits.json").read_text()))
    from build_proxy_reference import build

    for sequence in ["09", "02"]:
        build(
            root,
            sequence,
            root / f"configs/mot17-{sequence}.json",
            root / f"data/mot17/reference-{sequence}.json",
        )
    rows = []
    for name, sequence, tracker, effect, extension, cache in MATRIX:
        print(f"Experiment: {name}", flush=True)
        output = root / "runs" / name
        config = AnalyticsConfig.model_validate_json((root / f"configs/mot17-{sequence}.json").read_text())
        if not (output / "summary.json").exists():
            run_video(
                root / f"data/mot17/MOT17-{sequence}.mp4",
                output,
                config,
                model=root / f"models/yolo11n.{extension}",
                tracker=tracker,
                effect=effect,
                detection_cache=root / f"runs/{cache}/detections.jsonl" if cache else None,
            )
        summary = json.loads((output / "summary.json").read_text())
        reference = ReferenceSet.model_validate_json(
            (root / f"data/mot17/reference-{sequence}.json").read_text()
        )
        validate_pair(summary, reference)
        evaluation = evaluate_events(read_jsonl(output / "events.jsonl"), reference)
        write_json(output / "evaluation.json", evaluation)
        html_report(output / "report.html", summary, evaluation)
        if a.tracking_metrics:
            subprocess.run(
                [
                    sys.executable,
                    str(root / "scripts/evaluate_mot.py"),
                    "--run",
                    str(output),
                    "--sequence",
                    sequence,
                    "--root",
                    str(root),
                    "--trackeval",
                    str(root / ".local/TrackEval"),
                ],
                check=True,
            )
        tracking = (
            json.loads((output / "tracking_evaluation.json").read_text())
            if (output / "tracking_evaluation.json").exists()
            else None
        )
        report_dir = root / "reports" / name
        for filename, value in [
            ("summary.json", summary),
            ("evaluation.json", evaluation),
            ("tracking.json", tracking),
        ]:
            if value is not None:
                write_json(report_dir / filename, value)
        row = {
            "run": name,
            "sequence": sequence,
            "tracker": tracker,
            "effect": effect,
            "backend": extension,
            "detections_replayed": bool(cache),
            "event_f1_proxy": evaluation["f1"],
            "event_precision_proxy": evaluation["precision"],
            "event_recall_proxy": evaluation["recall"],
            "predicted_events": evaluation["prediction_count"],
            "reference_proxy_events": evaluation["reference_count"],
            "loop_fps": summary["loop_fps_including_render_and_writes"],
            "inference_tracking_ms_p95": summary["inference_tracking_ms_p95"],
        }
        if tracking:
            row.update({k: tracking[k] for k in ["HOTA", "IDF1", "MOTA", "ID_switches"]})
        rows.append(row)
        write_json(root / "reports/experiments.json", rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
