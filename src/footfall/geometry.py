"""Small geometry primitives, independent of detectors and video I/O."""

from __future__ import annotations

import math


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def signed_distance(point, start, end):
    """Positive is screen-left of the directed line (down for a horizontal rightward line)."""
    return cross(sub(end, start), sub(point, start)) / math.dist(start, end)


def intersection(a, b, c, d):
    """Return (fraction along a->b, intersection) only for two finite segments."""
    r, s = sub(b, a), sub(d, c)
    denom = cross(r, s)
    if abs(denom) < 1e-12:
        return None
    t, u = cross(sub(c, a), s) / denom, cross(sub(c, a), r) / denom
    if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
        return t, (a[0] + t * r[0], a[1] + t * r[1])
    return None


def inside(point, polygon):
    """Ray casting; polygon boundary counts as visible inside."""
    x, y = point
    result = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        if abs(cross(sub(b, a), sub(point, a))) < 1e-10 and (
            min(a[0], b[0]) <= x <= max(a[0], b[0]) and min(a[1], b[1]) <= y <= max(a[1], b[1])
        ):
            return True
        if (a[1] > y) != (b[1] > y):
            result ^= x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]
    return result


def valid_polygon(points):
    if len(set(points)) != len(points):
        return False
    area = sum(cross(a, b) for a, b in zip(points, points[1:] + points[:1]))
    if abs(area) < 1e-5:
        return False
    n = len(points)
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue
            if intersection(points[i], points[(i + 1) % n], points[j], points[(j + 1) % n]):
                return False
    return True
