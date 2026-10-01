"""Use the authors' TrackEval, preserving MOT17 distractor/ignore preprocessing.

Evaluates a complete downscaled archival video against original-coordinate annotations.
These are local train-sequence results, NOT an official test-set leaderboard submission.
"""

from __future__ import annotations

import argparse
import configparser
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from footfall.io import write_json


def evaluate(run, sequence, root, trackeval_root):
    run, root, trackeval_root = Path(run), Path(root), Path(trackeval_root)
    summary = json.loads((run / "summary.json").read_text())
    info = configparser.ConfigParser()
    info.read(root / f"data/mot17/MOT17-{sequence}/seqinfo.ini")
    info = info["Sequence"]
    if (
        summary["frames_processed"] != int(info["seqLength"])
        or abs(summary["source"]["fps"] - float(info["frameRate"])) > 0.001
    ):
        raise ValueError("MOT evaluation requires full frame-aligned sequences at the original FPS.")
    seqname = f"MOT17-{sequence}-DPM"
    destination = root / ".local/mot-eval"
    gt = destination / "gt" / seqname / "gt"
    gt.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / f"data/mot17/MOT17-{sequence}/gt/gt.txt", gt / "gt.txt")
    tracks = destination / "trackers" / run.name / "data"
    tracks.mkdir(parents=True, exist_ok=True)
    sx = int(info["imWidth"]) / summary["source"]["width"]
    sy = int(info["imHeight"]) / summary["source"]["height"]
    with (run / "tracks.txt").open() as src, (tracks / f"{seqname}.txt").open("w", newline="") as dst:
        writer = csv.writer(dst)
        for row in csv.reader(src):
            row[2] = (float(row[2]) - 1) * sx + 1
            row[3] = (float(row[3]) - 1) * sy + 1
            row[4] = float(row[4]) * sx
            row[5] = float(row[5]) * sy
            writer.writerow(row)
    sys.path.insert(0, str(trackeval_root.resolve()))
    # Upstream commit uses removed aliases. Equivalent builtin dtypes preserve its metric logic.
    np.float = float
    np.int = int
    import trackeval

    dataset = trackeval.datasets.MotChallenge2DBox(
        {
            "GT_FOLDER": str(destination / "gt"),
            "TRACKERS_FOLDER": str(destination / "trackers"),
            "OUTPUT_FOLDER": str(destination / "results"),
            "TRACKERS_TO_EVAL": [run.name],
            "SEQ_INFO": {seqname: int(info["seqLength"])},
            "SKIP_SPLIT_FOL": True,
            "DO_PREPROC": True,
            "PRINT_CONFIG": False,
            "BENCHMARK": "MOT17",
            "SPLIT_TO_EVAL": "train",
        }
    )
    evaluator = trackeval.Evaluator(
        {
            "PRINT_RESULTS": False,
            "PRINT_CONFIG": False,
            "TIME_PROGRESS": False,
            "PLOT_CURVES": False,
            "BREAK_ON_ERROR": True,
        }
    )
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    result, _ = evaluator.evaluate([dataset], metrics)
    values = result["MotChallenge2DBox"][run.name][seqname]["pedestrian"]
    revision = subprocess.run(
        [
            "git",
            "-c",
            f"safe.directory={trackeval_root.resolve().as_posix()}",
            "-C",
            str(trackeval_root),
            "rev-parse",
            "HEAD",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    output = {
        "protocol": "TrackEval MOT17 train-sequence evaluation on downscaled archival video",
        "sequence": seqname,
        "trackeval_commit": revision,
        "do_preproc": True,
        "coordinate_scale_to_original": [sx, sy],
        "frames": summary["frames_processed"],
        "HOTA": float(np.mean(values["HOTA"]["HOTA"])) * 100,
        "DetA": float(np.mean(values["HOTA"]["DetA"])) * 100,
        "AssA": float(np.mean(values["HOTA"]["AssA"])) * 100,
        "IDF1": float(values["Identity"]["IDF1"]) * 100,
        "MOTA": float(values["CLEAR"]["MOTA"]) * 100,
        "ID_switches": int(values["CLEAR"]["IDSW"]),
        "ground_truth_detections": int(values["Count"]["GT_Dets"]),
        "notes": "Not the full benchmark or an official test result. No model fine-tuning performed.",
    }
    write_json(run / "tracking_evaluation.json", output)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--sequence", required=True, choices=["02", "04", "09"])
    p.add_argument("--root", default=Path("."), type=Path)
    p.add_argument("--trackeval", default=Path(".local/TrackEval"), type=Path)
    a = p.parse_args()
    print(json.dumps(evaluate(a.run, a.sequence, a.root, a.trackeval), indent=2))
