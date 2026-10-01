"""Finite-line crossing with hysteresis, confirmation, and gap-aware state."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from footfall.geometry import inside, intersection, signed_distance
from footfall.schema import AnalyticsConfig, CrossingEvent, Track


@dataclass
class State:
    point: tuple[float, float]
    time: float
    stable_side: int = 0
    candidate_side: int = 0
    candidate_count: int = 0
    pending: tuple | None = None
    confidence: float = 1.0


class Counter:
    def __init__(self, config: AnalyticsConfig, run_id: str):
        self.config, self.run_id = config, run_id
        self.states: dict[tuple, State] = {}
        self.counts = {line.name: {"in": 0, "out": 0} for line in config.lines}
        self.dwell: dict[tuple, tuple] = {}
        self.last_time = -1.0
        self.last_frame = 0
        self.sequence = 0

    def reset_tracks(self):
        """Scene boundary resets identity-dependent state; accumulated counts survive."""
        self.states.clear()
        self.dwell.clear()

    def step(self, frame: int, time: float, tracks: list[Track], width: int, height: int):
        if frame <= self.last_frame or time <= self.last_time or width <= 0 or height <= 0:
            raise ValueError("Frames/timestamps must increase strictly; dimensions must be positive.")
        if len({t.track_id for t in tracks}) != len(tracks):
            raise ValueError("Duplicate track IDs in one frame.")
        events = []
        feet = [(track, track.foot(width, height)) for track in tracks]
        visible_ids = {track.track_id for track in tracks}
        for line in self.config.lines:
            for key in list(self.states):
                if key[0] == line.name and time - self.states[key].time > line.max_gap_seconds:
                    del self.states[key]
                elif key[0] == line.name and (key[1] not in visible_ids or frame != self.last_frame + 1):
                    self.states[key].candidate_count = 0
                    self.states[key].candidate_side = 0
            for track, point in feet:
                key = (line.name, track.track_id)
                distance = signed_distance(point, line.start, line.end)
                side = 1 if distance > line.hysteresis else -1 if distance < -line.hysteresis else 0
                state = self.states.get(key)
                if state is None:
                    state = State(point, time)
                    self.states[key] = state
                if state.stable_side and distance * state.stable_side >= 0:
                    state.pending = None
                # Track the actual path through the finite segment, not a chord across a long band stay.
                hit = intersection(state.point, point, line.start, line.end)
                if (
                    hit
                    and state.stable_side
                    and (signed_distance(point, line.start, line.end) * state.stable_side < 0)
                ):
                    fraction, crossing_point = hit
                    state.pending = (state.time + fraction * (time - state.time), crossing_point, frame)
                    state.confidence = min(track.confidence, state.confidence)
                if side == 0:
                    state.candidate_count = 0
                    state.candidate_side = 0
                elif side == state.stable_side:
                    state.candidate_count = 0
                    state.candidate_side = 0
                    state.pending = None
                    state.confidence = track.confidence
                else:
                    if side != state.candidate_side:
                        state.candidate_side, state.candidate_count = side, 0
                    state.candidate_count += 1
                    state.confidence = min(state.confidence, track.confidence)
                    if state.candidate_count >= line.confirm_frames:
                        if state.stable_side and state.pending:
                            crossed_at, crossing_point, crossed_frame = state.pending
                            direction = "in" if side == line.in_side else "out"
                            self.sequence += 1
                            event_id = hashlib.sha256(
                                f"{self.run_id}:{line.name}:{track.track_id}:{self.sequence}".encode()
                            ).hexdigest()[:24]
                            events.append(
                                CrossingEvent(
                                    event_id=event_id,
                                    run_id=self.run_id,
                                    line=line.name,
                                    track_id=track.track_id,
                                    direction=direction,
                                    frame=crossed_frame,
                                    time_seconds=max(0, crossed_at),
                                    confirmed_at=time,
                                    point=crossing_point,
                                    confidence=state.confidence,
                                )
                            )
                            self.counts[line.name][direction] += 1
                        state.stable_side, state.candidate_count = side, 0
                        state.pending = None
                state.point, state.time = point, time

        zone_counts, dwell_alerts = {}, []
        active_dwell = {}
        for zone in self.config.zones:
            occupants = [(t, p) for t, p in feet if inside(p, zone.points)]
            zone_counts[zone.name] = len(occupants)
            for track, _ in occupants:
                key = (zone.name, track.track_id)
                previous = self.dwell.get(key)
                duration = 0.0
                if previous and previous[0] == frame - 1:
                    duration = previous[2] + time - previous[1]
                active_dwell[key] = (frame, time, duration)
                if duration >= zone.dwell_seconds:
                    dwell_alerts.append(
                        {
                            "zone": zone.name,
                            "track_id": track.track_id,
                            "observed_seconds": round(duration, 3),
                        }
                    )
        self.dwell = active_dwell  # No unseen or departed tracks silently accumulate dwell.
        self.last_frame, self.last_time = frame, time
        net = sum(c["in"] - c["out"] for c in self.counts.values())
        balance = self.config.initial_occupancy
        balance = None if balance is None else balance + net
        snapshot = {
            "frame": frame,
            "time_seconds": time,
            "observed_people": len(tracks),
            "counts": {name: dict(value) for name, value in self.counts.items()},
            "net_flow": net,
            "occupancy_balance": balance,
            "occupancy_warning": balance is not None and balance < 0,
            "zones": zone_counts,
            "dwell_alerts": dwell_alerts,
        }
        return events, snapshot
