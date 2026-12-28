"""Export frontal KSL keypoints in MediaPipe landmark order for 2D comparison.

Run with: python tools/ksl/prepare_reference.py
Each sequence is saved to output/keypoints/<kr_label>/<sequence>.json.
Points are [x, y] in source pixels. A null point means unavailable.
face_anchors stores shared anatomical XY anchors; pose_openpose (25) and
face_openpose (70) retain original topology for review, not MediaPipe face indices.
"""

import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools" / "ksl"), str(ROOT / "tools")]
from openpose import read_points  # noqa: E402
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
