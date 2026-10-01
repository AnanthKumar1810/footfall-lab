"""Validated, resolution-independent configuration and interoperable output schemas."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Point = tuple[float, float]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


def validate_point(p: Point) -> Point:
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in p):
        raise ValueError("Coordinates must be finite and normalized to [0, 1].")
    return p


class LineConfig(StrictModel):
    name: str = Field(default="entrance", pattern=r"^[a-zA-Z0-9_-]{1,40}$")
    start: Point = (0.15, 0.55)
    end: Point = (0.85, 0.55)
    in_side: Literal[-1, 1] = 1
    hysteresis: float = Field(default=0.012, ge=0, le=0.2)
    confirm_frames: int = Field(default=3, ge=1, le=60)
    max_gap_seconds: float = Field(default=0.5, gt=0, le=10)

    _points = field_validator("start", "end")(validate_point)

    @model_validator(mode="after")
    def nonzero(self):
        if math.dist(self.start, self.end) < 0.02:
            raise ValueError("Counting line is too short.")
        return self


class ZoneConfig(StrictModel):
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,40}$")
    points: list[Point] = Field(min_length=3, max_length=32)
    dwell_seconds: float = Field(default=10, gt=0)

    @field_validator("points")
    @classmethod
    def polygon(cls, points):
        for p in points:
            validate_point(p)
        from footfall.geometry import valid_polygon

        if not valid_polygon(points):
            raise ValueError("Zone must be a simple nonzero-area polygon without repeated vertices.")
        return points


class AnalyticsConfig(StrictModel):
    lines: list[LineConfig] = Field(default_factory=lambda: [LineConfig()], min_length=1, max_length=8)
    zones: list[ZoneConfig] = Field(default_factory=list, max_length=8)
    initial_occupancy: int | None = Field(default=None, ge=0)
    quality_stride: int = Field(default=10, ge=1, le=100)
    scene_cut_threshold: float = Field(default=0.75, gt=0, le=1)

    @model_validator(mode="after")
    def unique(self):
        names = [x.name for x in self.lines + self.zones]
        if len(names) != len(set(names)):
            raise ValueError("Line and zone names must be unique.")
        if self.initial_occupancy is not None and len(self.lines) != 1:
            raise ValueError("Occupancy balance requires exactly one monitored entrance line.")
        return self


class Track(StrictModel):
    track_id: int = Field(ge=0)
    bbox: tuple[float, float, float, float]
    confidence: float = Field(ge=0, le=1)

    @field_validator("bbox")
    @classmethod
    def valid_box(cls, box):
        if not all(math.isfinite(v) for v in box) or box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("bbox must be finite xyxy with positive width/height.")
        return box

    def foot(self, width: int, height: int) -> Point:
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / (2 * width), y2 / height)


class CrossingEvent(StrictModel):
    event_id: str
    run_id: str
    line: str
    track_id: int
    direction: Literal["in", "out"]
    frame: int = Field(ge=1)
    time_seconds: float = Field(ge=0)
    confirmed_at: float = Field(ge=0)
    point: Point
    confidence: float = Field(ge=0, le=1)


class ReferenceEvent(StrictModel):
    line: str
    direction: Literal["in", "out"]
    time_seconds: float = Field(ge=0)
    point: Point | None = None
    note: str = ""

    @field_validator("point")
    @classmethod
    def optional_point(cls, value):
        return validate_point(value) if value is not None else None


class ReferenceSet(StrictModel):
    provenance: Literal["human-reviewed", "synthetic-scenario", "gt-derived-proxy"]
    source_sha256: str
    config_sha256: str
    duration_seconds: float = Field(gt=0)
    events: list[ReferenceEvent]
    notes: str = ""

    @model_validator(mode="after")
    def bounds(self):
        if any(e.time_seconds > self.duration_seconds for e in self.events):
            raise ValueError("Reference event is beyond the annotated duration.")
        return self
