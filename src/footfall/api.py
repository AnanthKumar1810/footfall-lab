"""Local single-worker dashboard API. Explicit files, bounded uploads, no arbitrary path execution."""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import cv2
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from footfall.evaluation import evaluate_events, validate_pair
from footfall.io import file_hash, read_jsonl, write_json
from footfall.media import video_info
from footfall.schema import AnalyticsConfig, ReferenceSet, StrictModel


class RunRequest(StrictModel):
    source_id: str
    config: AnalyticsConfig
    tracker: Literal["bytetrack", "botsort"] = "bytetrack"
    device: Literal["cpu", "0"] = "cpu"
    backend: Literal["pytorch", "onnx"] = "pytorch"
    imgsz: Literal[320, 640, 960] = 640
    effect: Literal["none", "dim", "blur", "drop"] = "none"


class ReviewRequest(StrictModel):
    reference: ReferenceSet
    tolerance: float = Field(default=0.75, gt=0, le=5)


def create_app(root: Path):
    root = root.resolve()
    (root / "runs").mkdir(parents=True, exist_ok=True)
    (root / "data/uploads").mkdir(parents=True, exist_ok=True)
    pool = ThreadPoolExecutor(max_workers=1)
    lock = threading.Lock()
    active = {}
    # Interrupted processes must not leave an apparently running job forever.
    for path in (root / "runs").glob("*/status.json"):
        status = json.loads(path.read_text())
        if status.get("status") in {"running", "encoding", "queued"}:
            write_json(
                path,
                {"status": "interrupted", "error": "Server restarted before completion; create a new run."},
            )

    @asynccontextmanager
    async def lifespan(app):
        yield
        with lock:
            for event in active.values():
                event.set()
        pool.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(title="Footfall Lab", version="0.1.0", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @app.middleware("http")
    async def local_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        expected = str(request.base_url).rstrip("/")
        if request.method in {"POST", "DELETE", "PUT", "PATCH"} and origin and origin != expected:
            return Response("Cross-origin writes are disabled.", status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    def sources():
        result = {}
        for path in (root / "data").rglob("*"):
            if path.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv"} or not path.is_file():
                continue
            if not path.resolve().is_relative_to((root / "data").resolve()):
                continue
            identity = hashlib.sha256(str(path.relative_to(root)).encode()).hexdigest()[:16]
            result[identity] = path
        return result

    def source_path(identity):
        path = sources().get(identity)
        if path is None:
            raise HTTPException(404, "Source not found.")
        return path

    def run_path(identity):
        if not identity or not all(c.isalnum() or c in "-_" for c in identity):
            raise HTTPException(404, "Invalid run ID.")
        path = root / "runs" / identity
        if not path.is_dir() or not path.resolve().is_relative_to((root / "runs").resolve()):
            raise HTTPException(404, "Run not found.")
        return path

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": "0.1.0", "local_only": True}

    @app.get("/api/config")
    def defaults():
        return AnalyticsConfig().model_dump()

    @app.get("/api/sources")
    def list_sources():
        result = []
        for identity, path in sources().items():
            try:
                info = video_info(path)
                result.append({"id": identity, "name": path.name, **info})
            except ValueError:
                continue
        return result

    @app.get("/api/sources/{identity}/video")
    def source_video(identity: str):
        return FileResponse(source_path(identity))

    @app.get("/api/sources/{identity}/preview")
    def source_preview(identity: str):
        cap = cv2.VideoCapture(str(source_path(identity)))
        try:
            ok, frame = cap.read()
            if not ok:
                raise HTTPException(422, "Video cannot be decoded.")
            ok, encoded = cv2.imencode(".jpg", frame)
            if not ok:
                raise HTTPException(500, "Preview encoding failed.")
            return Response(encoded.tobytes(), media_type="image/jpeg")
        finally:
            cap.release()

    @app.get("/api/sources/{identity}/reference-template")
    def reference_template(identity: str, run: str):
        path = source_path(identity)
        summary = json.loads((run_path(run) / "summary.json").read_text())
        if file_hash(path) != summary["source_sha256"]:
            raise HTTPException(422, "Source does not match the run.")
        return {
            "provenance": "human-reviewed",
            "source_sha256": summary["source_sha256"],
            "config_sha256": summary["config_sha256"],
            "duration_seconds": summary["duration_seconds"],
            "events": [],
            "notes": "Independently annotated by replaying source footage.",
        }

    @app.post("/api/upload", status_code=201)
    async def upload(file: UploadFile = File(...)):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
            raise HTTPException(415, "Use an MP4, AVI, MOV or MKV video.")
        path = root / "data/uploads" / (uuid.uuid4().hex + suffix)
        size = 0
        try:
            with path.open("wb") as handle:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > 512 * 1024 * 1024:
                        raise HTTPException(413, "Upload limit is 512 MB.")
                    handle.write(chunk)
            info = video_info(path)
        except Exception as error:
            path.unlink(missing_ok=True)
            if isinstance(error, HTTPException):
                raise
            raise HTTPException(422, "The uploaded file is not a supported readable video.") from error
        finally:
            await file.close()
        identity = next(k for k, v in sources().items() if v == path)
        return {"id": identity, "name": file.filename, **info}

    @app.get("/api/runs")
    def list_runs():
        result = []
        for path in sorted(
            (root / "runs").glob("*/status.json"), key=lambda p: p.stat().st_mtime, reverse=True
        ):
            item = {"id": path.parent.name, **json.loads(path.read_text())}
            if (path.parent / "summary.json").exists():
                item["summary"] = json.loads((path.parent / "summary.json").read_text())
            result.append(item)
        return result

    @app.post("/api/runs", status_code=202)
    def start_run(payload: RunRequest):
        source = source_path(payload.source_id)
        model = root / "models" / ("yolo11n.onnx" if payload.backend == "onnx" else "yolo11n.pt")
        if not model.is_file():
            raise HTTPException(
                409, "Model missing. Use footfall fetch yolo11n; for ONNX also run footfall export."
            )
        if payload.backend == "onnx" and payload.device != "cpu":
            raise HTTPException(422, "This ONNX preset uses CPU execution.")
        # Export preset is fixed at 640; never silently alter requested resolution.
        if payload.backend == "onnx" and payload.imgsz != 640:
            raise HTTPException(422, "The dashboard ONNX preset is exported at 640 pixels.")
        identity = "run-" + uuid.uuid4().hex[:12]
        with lock:
            if active:
                raise HTTPException(
                    409, "A run is already active. Wait or cancel it before starting another."
                )
            cancel = threading.Event()
            active[identity] = cancel
            output = root / "runs" / identity
            output.mkdir()
            write_json(output / "status.json", {"status": "queued"})
            write_json(output / "request.json", payload.model_dump())

        def work():
            try:
                from footfall.pipeline import run_video

                run_video(
                    source,
                    output,
                    payload.config,
                    model=model,
                    tracker=payload.tracker,
                    device=payload.device,
                    imgsz=payload.imgsz,
                    effect=payload.effect,
                    cancel=cancel,
                )
            except Exception as error:
                if (
                    not (output / "status.json").exists()
                    or json.loads((output / "status.json").read_text()).get("status") == "queued"
                ):
                    write_json(output / "status.json", {"status": "failed", "error": str(error)})
            finally:
                with lock:
                    active.pop(identity, None)

        pool.submit(work)
        return {"id": identity}

    @app.post("/api/runs/{identity}/cancel")
    def cancel_run(identity: str):
        run_path(identity)
        with lock:
            event = active.get(identity)
            if event is None:
                raise HTTPException(409, "Run is not active.")
            event.set()
        return {"status": "cancellation-requested"}

    @app.get("/api/runs/{identity}")
    def detail(identity: str):
        path = run_path(identity)
        result = {"id": identity, "status": json.loads((path / "status.json").read_text())}
        for name in ["summary", "config", "evaluation", "request"]:
            if (path / f"{name}.json").exists():
                result[name] = json.loads((path / f"{name}.json").read_text())
        if result["status"]["status"] == "completed":
            result["events"] = read_jsonl(path / "events.jsonl")
            frames = read_jsonl(path / "frames.jsonl")
            stride = max(1, len(frames) // 360)
            result["timeline"] = frames[::stride]
        return result

    @app.get("/api/runs/{identity}/files/{filename}")
    def artifact(identity: str, filename: str):
        allowed = {
            "annotated.mp4",
            "preview.jpg",
            "events.csv",
            "events.jsonl",
            "summary.json",
            "config.json",
            "evaluation.json",
            "reference.json",
            "report.html",
            "tracks.txt",
        }
        path = run_path(identity) / filename
        if filename not in allowed or not path.is_file():
            raise HTTPException(404, "Artifact not found.")
        return FileResponse(path)

    @app.post("/api/runs/{identity}/evaluate")
    def evaluate(identity: str, payload: ReviewRequest):
        path = run_path(identity)
        if not (path / "summary.json").exists():
            raise HTTPException(409, "Run must finish before evaluation.")
        summary = json.loads((path / "summary.json").read_text())
        try:
            validate_pair(summary, payload.reference)
            metrics = evaluate_events(read_jsonl(path / "events.jsonl"), payload.reference, payload.tolerance)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        write_json(path / "reference.json", payload.reference.model_dump())
        write_json(path / "evaluation.json", metrics)
        from footfall.render import html_report

        html_report(path / "report.html", summary, metrics)
        return metrics

    app.mount("/", StaticFiles(directory=Path(__file__).parent / "web", html=True), name="web")
    return app
