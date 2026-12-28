"""Read OpenPose points and export frontal KSL keypoints in MediaPipe landmark order.

Run with: python tools/ksl/prepare_reference.py
Each sequence is saved to output/keypoints/<kr_label>/<sequence>.json.
Points are [x, y] in source pixels. Missing or invalid detections become null.
face_anchors stores shared anatomical XY anchors; pose_openpose (25) and
face_openpose (70) retain original topology for review, not MediaPipe face indices.
"""

import json
import math
from collections import Counter
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools" / "ksl"), str(ROOT / "tools")]
from face_anchors import openpose_anchors  # noqa: E402

INPUT_ROOT = ROOT / "data" / "keypoint"
OUTPUT_ROOT = ROOT / "output" / "keypoints"

# OpenPose BODY_25 index -> MediaPipe Pose index.
# Use matching upper-body landmarks. OpenPose does not supply the same face mesh.
POSE_MAP = {
    0: 0,    # nose
    2: 12,   # right shoulder
    3: 14,   # right elbow
    4: 16,   # right wrist
    5: 11,   # left shoulder
    6: 13,   # left elbow
    7: 15,   # left wrist
}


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


def convert_frame(path, index):
    try:
        people = json.loads(path.read_text(encoding="utf-8-sig"))["people"]
        if isinstance(people, list):
            if len(people) > 1:
                raise ValueError("expected at most one reference signer")
            person = people[0] if people else {}
        else:
            person = people
        body = read_points(person, "pose_keypoints_2d", 25)
        face = read_points(person, "face_keypoints_2d", 70)
        pose = [None] * 33
        for source, target in POSE_MAP.items():
            pose[target] = body[source]
        return {
            "frame": index,
            "pose": pose,
            "pose_openpose": body,
            "face_openpose": face,
            "face_anchors": openpose_anchors(body, face),
            "left_hand": read_points(person, "hand_left_keypoints_2d", 21),
            "right_hand": read_points(person, "hand_right_keypoints_2d", 21),
        }
    except (KeyError, AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def convert_sequence(sequence):
    frame_paths = {}
    prefix = f"{sequence.name}_"
    for path in sequence.glob(f"{prefix}*_keypoints.json"):
        index = int(path.name.removeprefix(prefix).removesuffix("_keypoints.json"))
        if index in frame_paths:
            raise ValueError(f"{sequence}: duplicate frame {index}")
        frame_paths[index] = path
    if not frame_paths:
        print(f"Skipped empty sequence: {sequence.relative_to(ROOT)}")
        return 0

    output = {
        "source": sequence.relative_to(ROOT).as_posix(),
        "view": "F",
        "coordinate_format": "source_pixels_xy",
        "pose_indices": sorted(POSE_MAP.values()),
        "face_topology": "openpose_70 (not mediapipe_468)",
        "frames": [convert_frame(frame_paths[index], index) for index in sorted(frame_paths)],
    }
    destination = OUTPUT_ROOT / sequence.parent.parent.name / f"{sequence.name}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=destination.parent, delete=False
    ) as temporary:
        temp_path = Path(temporary.name)
        try:
            json.dump(output, temporary, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            temporary.close()
            temp_path.replace(destination)
        finally:
            temp_path.unlink(missing_ok=True)
    print(f"{destination.relative_to(ROOT)} ({len(frame_paths)} frames)")
    return len(frame_paths)


def main():
    sequences = sorted(path for path in INPUT_ROOT.glob("kr_*/REAL*/*_F") if path.is_dir())
    if not sequences:
        raise SystemExit(f"No frontal KSL sequences found in {INPUT_ROOT}")
    counts = [convert_sequence(sequence) for sequence in sequences]
    print(f"Converted {sum(count > 0 for count in counts)} sequences, {sum(counts)} frames.")


if __name__ == "__main__":
    main()
