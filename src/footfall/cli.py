"""Command-line entry points: fetch, demo, run, evaluate, serve, export, and split audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from footfall.io import read_jsonl, write_json
from footfall.schema import AnalyticsConfig, ReferenceSet


def main():
    parser = argparse.ArgumentParser(
        prog="footfall", description="Footfall Lab · reproducible video analytics"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="Download explicit public assets")
    fetch.add_argument(
        "assets", nargs="+", choices=["mot17-09", "mot17-02", "mot17-04", "mot17-labels", "yolo11n"]
    )
    fetch.add_argument("--root", type=Path, default=Path("."))
    demo = commands.add_parser("demo", help="Generate and run the deterministic analytics fixture")
    demo.add_argument("--root", type=Path, default=Path("."))
    run = commands.add_parser("run", help="Process one video to a new artifact directory")
    run.add_argument("--source", required=True, type=Path)
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--config", required=True, type=Path)
    run.add_argument("--model", type=Path, default=Path("models/yolo11n.pt"))
    run.add_argument("--tracker", choices=["bytetrack", "botsort"], default="bytetrack")
    run.add_argument("--device", default="cpu")
    run.add_argument("--imgsz", type=int, default=640)
    run.add_argument("--threads", type=int, default=4)
    run.add_argument("--tracks", type=Path, help="Replay existing MOT-format tracks; skips detector/tracker")
    run.add_argument("--effect", choices=["none", "dim", "blur", "drop"], default="none")
    run.add_argument("--max-frames", type=int)
    run.add_argument("--detection-cache", type=Path)
    evaluation = commands.add_parser(
        "evaluate", help="Score crossing events against an independent reference"
    )
    evaluation.add_argument("--run", required=True, type=Path)
    evaluation.add_argument("--reference", required=True, type=Path)
    evaluation.add_argument("--tolerance", type=float, default=0.75)
    serve = commands.add_parser("serve", help="Launch the local dashboard")
    serve.add_argument("--root", type=Path, default=Path("."))
    serve.add_argument("--port", type=int, default=8765)
    export = commands.add_parser("export", help="Export trusted local YOLO weights to ONNX")
    export.add_argument("--model", type=Path, default=Path("models/yolo11n.pt"))
    export.add_argument("--imgsz", type=int, default=640)
    split = commands.add_parser("check-split", help="Reject duplicate scenes across experiment splits")
    split.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.command == "fetch":
        from footfall.datasets import fetch as download

        download(args.root, args.assets)
    elif args.command == "demo":
        from footfall.evaluation import evaluate_events, validate_pair
        from footfall.pipeline import run_video
        from footfall.render import html_report
        from footfall.synthetic import create_demo

        video, tracks, config = create_demo(args.root / "data/demo")
        output = args.root / "runs/demo"
        summary = run_video(video, output, config, tracks_path=tracks)
        reference = ReferenceSet.model_validate_json((video.parent / "reference.json").read_text())
        validate_pair(summary, reference)
        metrics = evaluate_events(read_jsonl(output / "events.jsonl"), reference)
        write_json(output / "evaluation.json", metrics)
        html_report(output / "report.html", summary, metrics)
        print(json.dumps(metrics, indent=2))
    elif args.command == "run":
        from footfall.pipeline import run_video

        config = AnalyticsConfig.model_validate_json(args.config.read_text(encoding="utf-8-sig"))
        summary = run_video(
            args.source,
            args.output,
            config,
            model=args.model,
            tracker=args.tracker,
            device=args.device,
            imgsz=args.imgsz,
            threads=args.threads,
            tracks_path=args.tracks,
            effect=args.effect,
            max_frames=args.max_frames,
            detection_cache=args.detection_cache,
            progress=lambda s: print(f"Frame {s['frame']}/{s['total_frames']}", flush=True),
        )
        print(json.dumps(summary, indent=2))
    elif args.command == "evaluate":
        from footfall.evaluation import evaluate_events, validate_pair
        from footfall.render import html_report

        summary = json.loads((args.run / "summary.json").read_text())
        reference = ReferenceSet.model_validate_json(args.reference.read_text())
        validate_pair(summary, reference)
        metrics = evaluate_events(read_jsonl(args.run / "events.jsonl"), reference, args.tolerance)
        write_json(args.run / "evaluation.json", metrics)
        html_report(args.run / "report.html", summary, metrics)
        print(json.dumps(metrics, indent=2))
    elif args.command == "serve":
        import uvicorn

        from footfall.api import create_app

        uvicorn.run(create_app(args.root.resolve()), host="127.0.0.1", port=args.port)
    elif args.command == "export":
        from ultralytics import YOLO

        if not args.model.is_file():
            parser.error("Model missing; run footfall fetch yolo11n first.")
        print(
            YOLO(str(args.model)).export(
                format="onnx", imgsz=args.imgsz, dynamic=False, simplify=True, opset=17, device="cpu"
            )
        )
    elif args.command == "check-split":
        from footfall.datasets import validate_split

        validate_split(json.loads(args.path.read_text()))
        print("Split audit passed: no shared MOT16/MOT17 scene identities.")


if __name__ == "__main__":
    main()
