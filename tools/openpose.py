"""Read OpenPose points without changing source JSON; unavailable points are None."""

import math


def read_points(person, key, count):
    """Convert [x, y, confidence, ...] to XY points, rejecting the (0, 0) sentinel."""
    values = person.get(key)
    if not values:
        return [None] * count
    if len(values) != count * 3:
        raise ValueError(f"{key}: expected {count * 3} values, got {len(values)}")
    return [
        [x, y] if confidence > 0 and (x, y) != (0, 0)
        and all(map(math.isfinite, (x, y, confidence))) else None
        for x, y, confidence in zip(values[::3], values[1::3], values[2::3])
    ]


def valid_edges(points, edges):
    """Yield only segments whose two endpoints are available."""
    for start, end in edges:
        if points[start] is not None and points[end] is not None:
            yield points[start], points[end]
