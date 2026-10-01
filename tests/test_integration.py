import json
import threading

import pytest

from footfall.evaluation import evaluate_events, validate_pair
from footfall.io import read_jsonl
from footfall.pipeline import Cancelled, run_video
from footfall.schema import ReferenceSet
from footfall.synthetic import create_demo


def test_full_synthetic_run_and_independent_analytic_truth(tmp_path):
    video, tracks, config = create_demo(tmp_path / "data")
    summary = run_video(video, tmp_path / "run", config, tracks_path=tracks)
    ref = ReferenceSet.model_validate_json((video.parent / "reference.json").read_text())
    validate_pair(summary, ref)
    metrics = evaluate_events(read_jsonl(tmp_path / "run/events.jsonl"), ref)
    assert metrics["f1"] == 1
    assert summary["mode"] == "provided-track-analytics"
    assert not summary["accuracy_evaluated"]
    assert (tmp_path / "run/annotated.mp4").stat().st_size > 1000
    with pytest.raises(FileExistsError):
        run_video(video, tmp_path / "run", config, tracks_path=tracks)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        run_video(video, tmp_path / "cancelled", config, tracks_path=tracks, cancel=cancel)
    assert json.loads((tmp_path / "cancelled/status.json").read_text())["status"] == "cancelled"
