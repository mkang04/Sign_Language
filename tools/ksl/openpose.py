"""Read OpenPose points without changing source JSON; unavailable points are None."""

import math
from collections import Counter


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


def bad_pose_joints(person, far=3.0):
    """BODY_25 pose joints whose 3D point is unusable, as a set of indices (empty if there is no 3D data).

    In the Korean data the 2D points of the L / R / U / D views are the 3D skeleton (pose_keypoints_3d, the same
    in all five view files) projected into each camera, so a bad 3D point gives a wrong 2D point with
    confidence 1.0 that read_points() cannot catch:
      - shared: undetected joints are filled with one made-up 3D point, so they all project to the same spot
                (kr_yes REAL04: knees, ankles and feet all at (404.4, 150.7) in the R view);
      - far:    a failed triangulation puts the joint far off in depth; it looks right in F but jumps away in
                the other views (kr_yes REAL05 left ear 18: z 4.6 m behind a head at 2.35 m).
                Measured from the neck (1) in shoulder widths (2-5), so mm and m takes are handled alike.
    Use it on every view of a take, F included: the joint is just as unreliable there.
    """
    values = person.get("pose_keypoints_3d")
    if not values or len(values) % 4:
        return set()
    pts = [tuple(values[i:i + 3]) for i in range(0, len(values), 4)]
    usable = [all(map(math.isfinite, q)) and q != (0, 0, 0) for q in pts]
    counts = Counter(q for q, u in zip(pts, usable) if u)
    bad = {i for i, (q, u) in enumerate(zip(pts, usable)) if u and counts[q] > 1}
    if len(pts) > 5 and all(usable[i] and i not in bad for i in (1, 2, 5)):
        width = math.dist(pts[2], pts[5])
        if width > 0:
            bad |= {i for i, (q, u) in enumerate(zip(pts, usable))
                    if u and math.dist(q, pts[1]) > far * width}
    return bad
