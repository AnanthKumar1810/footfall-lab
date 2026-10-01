import sqlite3

import pytest
from pydantic import ValidationError

from footfall.datasets import validate_split
from footfall.io import EventStore
from footfall.schema import AnalyticsConfig, CrossingEvent, LineConfig, Track, ZoneConfig


@pytest.mark.parametrize(
    "points",
    [[(0, 0), (1, 1), (0, 1), (1, 0)], [(0, 0), (0.5, 0.5), (1, 1)], [(0, 0), (1, 0), (1, 0), (0, 1)]],
)
def test_invalid_polygons_rejected(points):
    with pytest.raises(ValidationError):
        ZoneConfig(name="bad", points=points)


@pytest.mark.parametrize("point", [(2, 0.5), (-1, 0.5), (float("nan"), 0.5)])
def test_invalid_line_coordinates(point):
    with pytest.raises(ValidationError):
        LineConfig(start=point)


def test_unique_line_zone_names():
    with pytest.raises(ValidationError):
        AnalyticsConfig(lines=[LineConfig(), LineConfig()])


def test_zero_line_rejected():
    with pytest.raises(ValidationError):
        LineConfig(start=(0.5, 0.5), end=(0.5, 0.5))


def test_invalid_bbox_rejected():
    with pytest.raises(ValidationError):
        Track(track_id=1, bbox=(5, 5, 1, 1), confidence=0.9)


def test_storage_is_idempotent(tmp_path):
    path = tmp_path / "events.sqlite"
    store = EventStore(path)
    e = CrossingEvent(
        event_id="abc",
        run_id="run",
        line="door",
        track_id=1,
        direction="in",
        frame=1,
        time_seconds=0,
        confirmed_at=1,
        point=(0.5, 0.5),
        confidence=0.9,
    )
    store.append([e, e])
    store.close()
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT count(*) FROM events").fetchone()[0] == 1


@pytest.mark.parametrize("a,b", [("MOT17-09-DPM", "MOT17-09-SDP"), ("MOT16-09", "MOT17-09-FRCNN")])
def test_split_audit_rejects_duplicate_scene_aliases(a, b):
    with pytest.raises(ValueError, match="leakage"):
        validate_split({"dev": [a], "test": [b]})


def test_split_audit_distinct_scenes():
    assert validate_split({"dev": ["MOT17-02-DPM"], "test": ["MOT17-09-DPM"]})
