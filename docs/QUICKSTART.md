# Run Footfall Lab

## Already set up on this laptop

Double-click `launch.cmd` in the project folder, then open http://127.0.0.1:8765. The local environment, samples, models and completed runs have already been generated. Keep the terminal open while using the dashboard. Ctrl+C stops it.

## Fresh Windows checkout (Python 3.12 recommended)

Install Python from its official distribution first if `py` is unavailable.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[vision,export,dev]"
.\.venv\Scripts\footfall.exe fetch mot17-09 mot17-02 mot17-labels yolo11n
.\.venv\Scripts\footfall.exe demo
.\.venv\Scripts\footfall.exe serve
```

If an existing `runs/demo` is present, keep it and use another workspace for the demo; run outputs are never overwritten silently.

## macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[vision,export,dev]"
footfall fetch mot17-09 mot17-02 mot17-labels yolo11n
footfall demo
footfall serve
```

Use the PyTorch installation instructions for your platform if a CPU-only build or CUDA build is needed. All shipped measurements used the CPU build. A CUDA-capable GPU is optional; GPU execution was not benchmarked.

## Minimal demo without PyTorch

```bash
python -m pip install -e ".[dev]"
footfall demo
footfall serve
```

This uses provided synthetic tracks. It demonstrates counting, reports and playback, not a person detector.

## Process real video

```bash
footfall run --source data/mot17/MOT17-09.mp4 --config configs/mot17-09.json --output runs/my-first-real-run
```

The dashboard lets you choose/upload a video, draw a finite line, reverse its IN direction, define a polygon zone, choose a tracker, choose a stress condition and start a run. Use the original footage in Crossing review to annotate an entire clip independently before evaluating real event accuracy.

## Reproduce the reported experiment matrix

```bash
footfall export
git clone https://github.com/JonathonLuiten/TrackEval.git .local/TrackEval
git -C .local/TrackEval checkout 12c8791b303e0a0b50f753af204249e622d0281a
python -m pip install pycocotools tabulate tqdm
python scripts/run_experiments.py --tracking-metrics
python scripts/ablate_counter.py
python scripts/check_model_parity.py
```

Completed matching runs are reused. To perform a fresh timing measurement, move their folders out of `runs` first, or use new run names. Do not compare cached-detection FPS with end-to-end inference FPS.

## Tests

```bash
python -m pytest --cov=footfall --cov-report=term-missing
python -m ruff check src tests scripts
python -m ruff format --check src tests scripts
footfall check-split configs/splits.json
```

## Common issues

- **No model:** run `footfall fetch yolo11n`.
- **CUDA unavailable:** select CPU. The installed environment on this laptop uses CPU PyTorch despite the available NVIDIA GPU.
- **ONNX missing:** run `footfall export`. Dashboard ONNX is fixed at 640 pixels.
- **No crossings:** inspect line placement, direction, feet visibility and confirmation settings. A track appearing on one side is not itself a crossing.
- **Counts differ from unique visitors:** repeat trips count again; ID fragmentation can cause errors. These are crossing events, not persistent visitor identities.
- **Port in use:** use `footfall serve --port 8766` and open that port.
- **Corrupt/truncated video:** the run fails explicitly; partial artifacts remain. Re-encode to constant-frame-rate H.264 before retrying.
- **Server restarted mid-run:** the old run is marked interrupted. Start a new run; tracker state is not checkpointed.
- **Browser cannot play source upload:** use H.264 MP4. Annotated exports are transcoded to H.264 automatically.
