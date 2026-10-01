import pytest

from footfall.counting import Counter
from footfall.schema import AnalyticsConfig, LineConfig, Track, ZoneConfig


def person(x, y, identity=1):
    return Track(track_id=identity, bbox=(x * 100 - 2, y * 100 - 10, x * 100 + 2, y * 100), confidence=0.9)


def engine(**kwargs):
    return Counter(AnalyticsConfig(lines=[LineConfig(start=(0.2, 0.5), end=(0.8, 0.5), **kwargs)]), "test")


def feed(counter, ys, x=0.5, start=1):
    events = []
    for frame, y in enumerate(ys, start):
        result, snapshot = counter.step(frame, frame / 10, [person(x, y)] if y is not None else [], 100, 100)
        events.extend(result)
    return events, snapshot


def test_one_crossing_interpolated_and_delayed_confirmation():
    c = engine()
    events, _ = feed(c, [0.3, 0.3, 0.3, 0.45, 0.55, 0.6, 0.6])
    assert len(events) == 1
    assert events[0].direction == "in"
    assert events[0].time_seconds == pytest.approx(0.45)
    assert events[0].confirmed_at == 0.7


@pytest.mark.parametrize("x", [0.0, 0.1, 0.9, 1.0])
def test_finite_segment_rejects_crossing_extension(x):
    events, _ = feed(engine(), [0.3] * 3 + [0.7] * 3, x)
    assert not events


@pytest.mark.parametrize("offset", [-0.01, -0.005, 0, 0.005, 0.01])
def test_deadband_jitter_produces_no_events(offset):
    events, _ = feed(engine(hysteresis=0.02), [0.3] * 3 + [0.5 + offset, 0.5 - offset] * 20 + [0.3] * 3)
    assert not events


def test_early_reversal_never_confirms():
    events, _ = feed(engine(), [0.3] * 3 + [0.7] + [0.3] * 3)
    assert not events


def test_actual_return_trip_counts_twice():
    events, snapshot = feed(engine(), [0.3] * 3 + [0.7] * 3 + [0.3] * 3)
    assert [e.direction for e in events] == ["in", "out"]
    assert snapshot["net_flow"] == 0
    assert len({e.event_id for e in events}) == 2


def test_starting_on_line_does_not_imply_entry():
    events, _ = feed(engine(), [0.5] * 4 + [0.7] * 4)
    assert not events


def test_long_gap_resets_state():
    events, _ = feed(engine(max_gap_seconds=0.2), [0.3] * 3 + [None] * 4 + [0.7] * 3)
    assert not events


def test_short_gap_preserves_identity_state():
    events, _ = feed(engine(max_gap_seconds=0.5), [0.3] * 3 + [None] + [0.7] * 3)
    assert len(events) == 1


def test_direction_inversion():
    events, _ = feed(engine(in_side=-1), [0.3] * 3 + [0.7] * 3)
    assert events[0].direction == "out"


def test_no_occupancy_claim_without_initial_value():
    _, snapshot = feed(engine(), [0.3] * 3 + [0.7] * 3)
    assert snapshot["occupancy_balance"] is None


def test_negative_occupancy_exposes_inconsistency():
    config = AnalyticsConfig(initial_occupancy=0)
    c = Counter(config, "run")
    _, snapshot = feed(c, [0.8] * 3 + [0.2] * 3)
    assert snapshot["occupancy_balance"] == -1
    assert snapshot["occupancy_warning"]


def test_scene_reset_preserves_counts_but_drops_identity_history():
    c = engine()
    feed(c, [0.3] * 3 + [0.7] * 3)
    c.reset_tracks()
    events, snapshot = feed(c, [0.3] * 3, start=7)
    assert not events
    assert snapshot["counts"]["entrance"]["in"] == 1


def test_duplicate_track_ids_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        engine().step(1, 0, [person(0.4, 0.4), person(0.5, 0.5)], 100, 100)


def test_non_monotonic_timestamps_rejected():
    c = engine()
    c.step(1, 1, [], 100, 100)
    with pytest.raises(ValueError, match="increase"):
        c.step(2, 0.5, [], 100, 100)


def test_dwell_excludes_unobserved_intervals():
    config = AnalyticsConfig(
        zones=[ZoneConfig(name="z", points=[(0, 0), (1, 0), (1, 1), (0, 1)], dwell_seconds=0.15)]
    )
    c = Counter(config, "dwell")
    _, s = feed(c, [0.7, 0.7, 0.7])
    assert s["dwell_alerts"]
    _, s = feed(c, [None, 0.7], start=4)
    assert s["zones"]["z"] == 1
    assert not s["dwell_alerts"]


def test_many_missing_ids_are_evicted():
    c = engine(max_gap_seconds=0.1)
    for i in range(1, 100):
        c.step(i, float(i), [person(0.5, 0.3, i)], 100, 100)
    assert len(c.states) == 1


def test_boundary_contact_and_return_is_not_crossing():
    events, _ = feed(engine(), [0.3] * 3 + [0.5] * 5 + [0.3] * 3)
    assert not events


def test_around_endpoint_does_not_create_event():
    c = engine(confirm_frames=1)
    for frame, (x, y) in enumerate([(0.5, 0.3), (0.9, 0.3), (0.9, 0.7), (0.5, 0.7)], 1):
        events, _ = c.step(frame, frame / 10, [person(x, y)], 100, 100)
        assert not events


def test_confirmation_requires_consecutive_observations():
    c = engine()
    events, _ = feed(c, [0.3] * 3 + [0.7, None, 0.7, 0.7])
    assert not events
    events, _ = feed(c, [0.7], start=8)
    assert len(events) == 1
