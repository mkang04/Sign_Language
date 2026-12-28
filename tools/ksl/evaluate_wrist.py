"""Compare frontal wrist motion and finger shape in KSL and MediaPipe keypoint JSON.

evaluation_ranges.json overrides annotated frame ranges; --reference-range takes precedence.

선택적 --rules JSON은 left/right별 객체입니다. 생략한 항목은 기준 미설정입니다.
shape_joint_error_max: 손가락 관절별 평균 각도 오차 중 최댓값의 허용치(도).
height_range: [최솟값, 최댓값], 어깨 중심 0 / 어깨너비 1 / 아래쪽 양수.
    유효 비교 시점의 손목 높이가 한 번이라도 벗어나면 범위 초과입니다.
amplitude_error_max: 평균 이동 거리의 기준 대비 절대 차이 허용치.
    어깨너비 단위, 30단계 진행률의 연속 시점 사이 거리 평균이며 초당 속도가 아닙니다.
    같은 평균 이동 거리의 다른 경로는 기존 movement_error로 별도 확인합니다.
예: {"right": {"shape_joint_error_max": 값, "height_range": [하한, 상한],
                "amplitude_error_max": 값}} (값은 사용자가 검증 후 정할 수치).
수어별 실행 시 --word로 제한하세요. 일괄 실행의 --rules는 모든 선택 수어에 동일 적용됩니다.
"""

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import sys


ROOT = Path(__file__).resolve().parents[2]
RANGE_SETTINGS = Path(__file__).with_name("evaluation_ranges.json")
DEFAULT_REFERENCE = ROOT / "output/keypoints/kr_what/NIA_SL_SEN0336_REAL01_F.json"
SIGN_PROFILES = {
    "what": (DEFAULT_REFERENCE, "right"),
    "hello": (ROOT / "output/keypoints/kr_hello/NIA_SL_SEN0354_REAL01_F.json", "both"),
    "yes": (ROOT / "output/keypoints/kr_yes/NIA_SL_WORD1174_REAL01_F.json", "right"),
    "you": (ROOT / "output/keypoints/kr_you/NIA_SL_SEN0021_REAL01_F.json", "right"),
    "no": (ROOT / "output/keypoints/kr_no/NIA_SL_SEN1045_REAL01_F.json", "right"),
}
WRISTS = {"left": 15, "right": 16}
UPPER_BODY = {0: 0, 11: 12, 12: 11, 13: 14, 14: 13, 15: 16, 16: 15}
UPPER_BODY_EDGES = ((0, 11), (0, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))
HAND_EDGES = ((0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)) + tuple(
    (joint, joint + 1) for base in (1, 5, 9, 13, 17) for joint in range(base, base + 3)
)
FINGER_JOINTS = tuple((base + offset, base + offset + 1, base + offset + 2)
                      for base in (1, 5, 9, 13, 17) for offset in (0, 1))
SAMPLES = 30
MIN_COVERAGE = 0.75
HEIGHT_THRESHOLD = 0.15  # Shoulder widths; provisional demo setting.


def pose_point(frame, index):
    pose = frame.get("pose")
    point = pose[index] if pose and index < len(pose) else None
    if point is None or not all(math.isfinite(value) for value in point[:2]):
        return None
    # The MediaPipe export includes pose visibility as its fourth value.
    if len(point) >= 4 and (not math.isfinite(point[3]) or point[3] < 0.5):
        return None
    return point[:2]


def frames_in_range(record, bounds):
    ordered = sorted(record["frames"], key=lambda frame: frame["frame"])
    start, end = bounds if bounds else (ordered[0]["frame"], ordered[-1]["frame"])
    if start >= end or start < ordered[0]["frame"] or end > ordered[-1]["frame"]:
        raise ValueError(f"Invalid inclusive frame range: {start} to {end}")
    return start, end, (frame for frame in ordered if start <= frame["frame"] <= end)


def trajectory(record, joint, bounds, *, hand=None):
    start, end, frames = frames_in_range(record, bounds)
    points = {}
    for frame in frames:
        left, right = (pose_point(frame, i) for i in (11, 12))
        if hand is None:
            point = pose_point(frame, joint)
        else:
            landmarks = frame.get(f"{hand}_hand") or []
            point = landmarks[joint] if joint < len(landmarks) else None
            if point is not None:
                point = point[:2]
                if len(point) != 2 or not all(map(math.isfinite, point)):
                    point = None
        if left is None or right is None or point is None:
            continue
        scale = math.dist(left, right)
        if scale < 1:
            continue
        center = [(a + b) / 2 for a, b in zip(left, right)]
        points[frame["frame"]] = tuple((value - origin) / scale for value, origin in zip(point, center))
    return resample(points, start, end)


def resample(points, start, end):
    samples = []
    for step in range(SAMPLES):
        position = start + (end - start) * step / (SAMPLES - 1)
        low, high = math.floor(position), math.ceil(position)
        if low not in points or high not in points:
            samples.append(None)
            continue
        weight = position - low
        samples.append(tuple(a + weight * (b - a) for a, b in zip(points[low], points[high])))
    return samples


def finger_angles(record, hand, bounds):
    start, end, frames = frames_in_range(record, bounds)
    angles = {}
    for frame in frames:
        points = frame.get(f"{hand}_hand")
        if not points or len(points) < 21:
            continue
        joints = []
        for a, b, c in FINGER_JOINTS:
            triplet = (points[a], points[b], points[c])
            if any(p is None or len(p) < 2 or not all(map(math.isfinite, p[:2])) for p in triplet):
                break
            first, center, last = triplet
            ux, uy = first[0] - center[0], first[1] - center[1]
            vx, vy = last[0] - center[0], last[1] - center[1]
            if not math.hypot(ux, uy) or not math.hypot(vx, vy):
                break
            joints.append(math.degrees(math.atan2(abs(ux * vy - uy * vx), ux * vx + uy * vy)))
        if len(joints) == len(FINGER_JOINTS):
            angles[frame["frame"]] = joints
    return resample(angles, start, end)


def dtw_error(expected, actual):
    """Mean wrist distance along the minimum cumulative-distance DTW path."""
    expected = [point for point in expected if point is not None]
    actual = [point for point in actual if point is not None]
    if not expected or not actual:
        raise ValueError("DTW requires visible points in both trajectories.")
    previous = [(math.inf, 0)] * (len(actual) + 1)
    previous[0] = (0.0, 0)
    for first in expected:
        current = [(math.inf, 0)]
        for j, second in enumerate(actual, 1):
            cost, length = min((previous[j - 1], previous[j], current[j - 1]),
                               key=lambda item: item[0])
            current.append((cost + math.dist(first, second), length + 1))
        previous = current
    cost, length = previous[-1]
    return cost / length


def validate_rules(rules):
    """Optional per-hand limits; absent limits are never treated as passes."""
    if not isinstance(rules, dict) or set(rules) - set(WRISTS):
        raise ValueError("Rules must be an object keyed by left/right")
    for limits in rules.values():
        if not isinstance(limits, dict) or set(limits) - {"shape_joint_error_max", "height_range", "amplitude_error_max"}:
            raise ValueError("Unknown evaluation rule")
        for key, value in limits.items():
            if key == "height_range":
                if (not isinstance(value, list) or len(value) != 2
                        or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)
                        or value[0] >= value[1]):
                    raise ValueError("height_range requires two finite ascending bounds")
            elif type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} requires a finite nonnegative number")
    return rules


def compare(reference, attempt, hands, reference_range=None, attempt_range=None, *,
            mirror_attempt=False, dtw=False, rules=None):
    rules = validate_rules({} if rules is None else rules)
    results = {}
    for hand in hands:
        attempt_hand = hand
        if mirror_attempt:
            attempt_hand = "left" if hand == "right" else "right"
        expected = trajectory(reference, WRISTS[hand], reference_range)
        actual = trajectory(attempt, WRISTS[attempt_hand], attempt_range)
        if mirror_attempt:
            actual = [(-point[0], point[1]) if point is not None else None for point in actual]
        pairs = list(zip(expected, actual))
        visible = [(a, b) for a, b in pairs if a is not None and b is not None]
        movement_errors = [
            math.dist((a1[0] - a0[0], a1[1] - a0[1]), (b1[0] - b0[0], b1[1] - b0[1]))
            for (a0, b0), (a1, b1) in zip(pairs, pairs[1:])
            if all(point is not None for point in (a0, b0, a1, b1))
        ]
        coverage = len(visible) / SAMPLES
        # Compare the same adjacent samples on both sides when detections are missing.
        steps = [(math.dist(a0, a1), math.dist(b0, b1))
                 for (a0, b0), (a1, b1) in zip(pairs, pairs[1:])
                 if all(point is not None for point in (a0, b0, a1, b1))]
        movement_coverage = len(movement_errors) / (SAMPLES - 1)
        result = {"position_coverage": coverage, "movement_coverage": movement_coverage}
        limits = rules.get(hand, {})
        for name, key in (("shape", "shape_joint_error_max"), ("height", "height_range"),
                          ("amplitude", "amplitude_error_max")):
            result[f"{name}_status"] = "insufficient_data" if key in limits else "unconfigured"
        # Unsigned joint angles are invariant under reflection.
        shape_pairs = [
            (a, b) for a, b in zip(finger_angles(reference, hand, reference_range),
                                   finger_angles(attempt, attempt_hand, attempt_range))
            if a is not None and b is not None
        ]
        shape_coverage = len(shape_pairs) / SAMPLES
        result["shape_coverage"] = shape_coverage
        if shape_coverage >= MIN_COVERAGE:
            result["shape_error"] = mean(abs(a - b) for first, second in shape_pairs
                                         for a, b in zip(first, second))
            result["shape_joint_error_max"] = max(
                mean(abs(first[j] - second[j]) for first, second in shape_pairs)
                for j in range(len(FINGER_JOINTS)))
            if "shape_joint_error_max" in limits:
                result["shape_status"] = ("pass" if result["shape_joint_error_max"] <= limits["shape_joint_error_max"]
                                          else "fail")
        if min(coverage, movement_coverage) < MIN_COVERAGE:
            result.update(status="insufficient_data", feedback="어깨와 손목이 화면에 보이도록 다시 촬영해 주세요.")
            results[attempt_hand] = result
            continue

        vertical_offsets = [b[1] - a[1] for a, b in visible]
        offset = median(vertical_offsets)
        if sum(value >= HEIGHT_THRESHOLD for value in vertical_offsets) / len(visible) >= 0.7:
            feedback = "손을 조금 더 높여 주세요."
        elif sum(value <= -HEIGHT_THRESHOLD for value in vertical_offsets) / len(visible) >= 0.7:
            feedback = "손을 조금 더 낮춰 주세요."
        else:
            feedback = "일관된 높이 차이가 감지되지 않았어요."
        result.update(
            status="ok",
            position_error=mean(math.dist(a, b) for a, b in visible),
            movement_error=mean(movement_errors),
            vertical_offset=offset,
            feedback=feedback,
            reference_amplitude=mean(a for a, b in steps),
            amplitude=mean(b for a, b in steps),
            amplitude_error=abs(mean(b for a, b in steps) - mean(a for a, b in steps)),
            height_min=min(b[1] for a, b in visible),
            height_max=max(b[1] for a, b in visible),
        )
        if "height_range" in limits:
            low, high = limits["height_range"]
            result["height_outside_fraction"] = sum(not low <= b[1] <= high for a, b in visible) / len(visible)
            result["height_status"] = "fail" if result["height_outside_fraction"] else "pass"
        if "amplitude_error_max" in limits:
            result["amplitude_status"] = "pass" if result["amplitude_error"] <= limits["amplitude_error_max"] else "fail"
        if dtw:
            # shortcut: missing samples are omitted after coverage checks; use gap-aware DTW for sparse tracks.
            result["dtw_error"] = dtw_error(expected, actual)
        results[attempt_hand] = result
    return results


def show_results(title, results):
    print(title)
    labels = {"left": "왼손", "right": "오른손"}
    for hand, result in results.items():
        labels_status = {"pass": "범위 내", "fail": "범위 초과", "unconfigured": "기준 미설정",
                         "insufficient_data": "검출 부족"}
        for key, label in (("shape", "손 모양"), ("height", "높이"), ("amplitude", "이동 범위")):
            print(f'  {label}: {labels_status[result[key + "_status"]]}')
        if "amplitude" in result:
            print(f'  평균 이동 거리: 기준 {result["reference_amplitude"]:.4f} / 수행 {result["amplitude"]:.4f}'
                  f' · 차이 {result["amplitude_error"]:.4f} (진행 단계당 어깨너비)')
            print(f'  손목 높이 구간: {result["height_min"]:.3f}~{result["height_max"]:.3f}'
                  ' (어깨 중심 0, 아래쪽 양수)')
        print(f'  {labels[hand]} · 위치 검출 {result["position_coverage"]:.0%}'
              f' · 이동 검출 {result["movement_coverage"]:.0%}')
        if result["status"] == "ok":
            print(f'    평균 위치 오차 {result["position_error"]:.3f} · '
                  f'시점 간 평균 이동 오차 {result["movement_error"]:.3f} · '
                  f'높이 차이 중앙값 {result["vertical_offset"]:+.3f} (어깨 너비 단위)')
        print(f'    {result["feedback"]}')
        if "dtw_error" in result:
            print(f'    DTW 평균 손목 위치 오차 {result["dtw_error"]:.3f} (어깨 너비 단위)')
        shape = f'    수형 비교 가능 {result["shape_coverage"]:.0%}'
        if "shape_error" in result:
            print(f'{shape} · 평균 손가락 관절 각도 차이 {result["shape_error"]:.1f}°')
        else:
            print(f"{shape} · 손가락 검출 부족으로 평가 불가")


def overlay_tracks(record, bounds, mirror=False):
    tracks = {
        joint: trajectory(record, opposite if mirror else joint, bounds)
        for joint, opposite in UPPER_BODY.items()
    }
    for hand, opposite in (("left", "right"), ("right", "left")):
        for joint in range(21):
            tracks[hand, joint] = trajectory(record, joint, bounds, hand=opposite if mirror else hand)
    if mirror:
        return {joint: [(-p[0], p[1]) if p is not None else None for p in samples]
                for joint, samples in tracks.items()}
    return tracks


def write_overlay(path, reference, attempt, reference_range, attempt_range, mirror_attempt):
    import cv2
    import numpy as np

    expected = overlay_tracks(reference, reference_range)
    actual = overlay_tracks(attempt, attempt_range, mirror_attempt)
    hand_edges = [((hand, a), (hand, b)) for hand in WRISTS for a, b in HAND_EDGES]

    extent = max(
        (max(map(abs, point))
         for skeleton in (expected, actual) for samples in skeleton.values()
         for point in samples if point is not None),
        default=1,
    )
    scale = 240 / max(extent, 1)
    width, height = 800, 600
    reference_color, attempt_color = (255, 190, 65), (75, 175, 255)
    attempt_label = "Attempt (mirrored)" if mirror_attempt else "Attempt"
    path.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), 10, (width, height))
        if writer.isOpened():
            break
        writer.release()
    else:
        raise OSError(f"Cannot write overlay video: {path}")

    try:
        for step in range(SAMPLES):
            image = np.full((height, width, 3), 24, dtype=np.uint8)
            for skeleton, color, thickness in ((expected, reference_color, 7),
                                               (actual, attempt_color, 3)):
                pixels = {}
                for joint, samples in skeleton.items():
                    if samples[step] is not None:
                        x, y = samples[step]
                        pixels[joint] = (round(400 + x * scale), round(320 + y * scale))
                for start, end in UPPER_BODY_EDGES:
                    if start in pixels and end in pixels:
                        cv2.line(image, pixels[start], pixels[end], color, thickness, cv2.LINE_AA)
                for start, end in hand_edges:
                    if start in pixels and end in pixels:
                        cv2.line(image, pixels[start], pixels[end], color, thickness // 2 + 1, cv2.LINE_AA)
                for joint, pixel in pixels.items():
                    radius = thickness + 1 if joint in UPPER_BODY else thickness // 2 + 1
                    cv2.circle(image, pixel, radius, color, -1, cv2.LINE_AA)

            for label, origin, color in (
                ("Reference", (24, 36), reference_color),
                (attempt_label, (220, 36), attempt_color),
                (f"Aligned motion  {step + 1}/{SAMPLES}", (24, 576), (220, 220, 220)),
            ):
                cv2.putText(image, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
            writer.write(image)
    finally:
        writer.release()


def read_record(path):
    record = json.loads(path.read_text(encoding="utf-8-sig"))
    if not record.get("frames"):
        raise ValueError(f"No frames found in {path}")
    return record


def captured_attempt_range(attempt, reference_path, video_path=None):
    """Use frame indices recorded with the full-length capture guide, if available."""
    video_path = video_path or attempt.get("video")
    if not video_path:
        return None
    video_path = Path(video_path)
    if not video_path.is_absolute():
        video_path = ROOT / video_path
    metadata_path = video_path.with_suffix(".capture.json")
    if not metadata_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    if not isinstance(metadata, dict):
        raise ValueError(f"Invalid capture metadata: {metadata_path}")
    if metadata.get("complete") is not True:
        raise ValueError(f"Recording ended before the guide motion finished: {video_path}")
    reference_name = metadata.get("reference")
    if not isinstance(reference_name, str):
        raise ValueError(f"Missing capture guide reference: {metadata_path}")
    if (ROOT / reference_name).resolve() != reference_path.resolve():
        raise ValueError(f"Capture guide reference differs; use an explicit attempt range: {metadata_path}")
    reference = read_record(reference_path)
    current_range = annotated_reference_range(reference)
    recorded_range = metadata.get("reference_range")
    if recorded_range is not None and (not isinstance(recorded_range, list) or len(recorded_range) != 2
                                       or any(type(v) is not int for v in recorded_range)):
        raise ValueError(f"Invalid captured reference range: {metadata_path}")
    if recorded_range is None:
        recorded_range = annotated_reference_range(reference, use_overrides=False)
    if current_range is not None and tuple(recorded_range or ()) != current_range:
        raise ValueError(f"Capture guide interval changed; set --attempt-range or record again: {metadata_path}")
    bounds = metadata.get("attempt_range")
    if not isinstance(bounds, list) or len(bounds) != 2 or any(type(v) is not int for v in bounds):
        raise ValueError(f"Invalid captured motion range: {metadata_path}")
    frames_in_range(attempt, bounds)
    return tuple(bounds)


def annotated_morpheme_range(reference, index, pad=0):
    """Inclusive frame range of one labelled morpheme (data/morpheme, item `index`), widened by `pad` frames on both
    sides (clipped to the clip). Used for a word cut out of a phrase recording, e.g. 이름 from 이름 무엇."""
    source = Path(reference.get("source", ""))
    annotation = ROOT / "data/morpheme" / Path(*source.parts[2:]).with_name(f"{source.name}_morpheme.json")
    if source.parts[:2] != ("data", "keypoint") or not annotation.is_file():
        raise ValueError(f"No morpheme labels for {source}")
    label = json.loads(annotation.read_text(encoding="utf-8-sig"))
    item, duration = label["data"][index], label["metaData"]["duration"]
    first = min(frame["frame"] for frame in reference["frames"])
    last = max(frame["frame"] for frame in reference["frames"])
    fps = reference.get("fps") or (last + 1) / duration
    bounds = (max(first, math.floor(item["start"] * fps) - pad), min(last, math.ceil(item["end"] * fps) + pad))
    frames_in_range(reference, bounds)
    return bounds


def annotated_reference_range(reference, *, use_overrides=True):
    """Read source timing and optionally apply the project's reviewed inclusive frame range.
    The reviewed range may be narrower or wider than the label, anywhere inside the recording."""
    source = Path(reference.get("source", ""))
    if source.parts[:2] != ("data", "keypoint"):
        return None
    annotation = ROOT / "data/morpheme" / Path(*source.parts[2:]).with_name(
        f"{source.name}_morpheme.json"
    )
    if not annotation.is_file():
        # New bonus references have no original labels; explicit reviewed frame bounds are required.
        if use_overrides and RANGE_SETTINGS.is_file():
            settings = json.loads(RANGE_SETTINGS.read_text(encoding="utf-8-sig"))
            if not isinstance(settings, dict):
                raise ValueError(f"Expected a reference-to-range mapping in {RANGE_SETTINGS}")
            entry = settings.get(source.name)
            if entry is not None:
                if (not isinstance(entry, dict) or type(entry.get("start_frame")) is not int
                        or type(entry.get("end_frame")) is not int):
                    raise ValueError(f"Explicit start_frame/end_frame required for {source.name}")
                bounds = (entry["start_frame"], entry["end_frame"])
                frames_in_range(reference, bounds)
                return bounds
        return None

    label = json.loads(annotation.read_text(encoding="utf-8-sig"))
    intervals = label["data"]
    compound = source.parts[2] == "kr_what_name"
    if compound:
        names = [[a.get("name") for a in item.get("attributes", [])] for item in intervals]
        if names != [["이름"], ["무엇"]]:
            raise ValueError(f"Expected 이름 then 무엇 in {annotation}")
    elif len(intervals) != 1:
        raise ValueError(f"Expected one motion interval in {annotation}; use --reference-range.")
    duration = label["metaData"]["duration"]
    previous_end = 0
    for interval in intervals:
        start, end = interval["start"], interval["end"]
        if not previous_end <= start < end <= duration or not math.isfinite(duration):
            raise ValueError(f"Invalid motion interval in {annotation}")
        previous_end = end
    # Keep the transition between 이름 and 무엇 in the continuous bonus phrase.
    start, end = intervals[0]["start"], intervals[-1]["end"]
    last_frame = max(frame["frame"] for frame in reference["frames"])
    # Converted KSL records have no FPS. Estimate it from the zero-based
    # frame span and the full video duration in the matching annotation.
    fps = reference.get("fps") or (last_frame + 1) / duration
    bounds = (math.ceil(start * fps), min(last_frame, math.floor(end * fps)))
    if use_overrides and RANGE_SETTINGS.is_file():
        settings = json.loads(RANGE_SETTINGS.read_text(encoding="utf-8-sig"))
        if not isinstance(settings, dict):
            raise ValueError(f"Expected a reference-to-range mapping in {RANGE_SETTINGS}")
        if source.name in settings:
            entry = settings[source.name]
            start_frame = entry.get("start_frame", bounds[0]) if isinstance(entry, dict) else None
            end_frame = entry.get("end_frame") if isinstance(entry, dict) else None
            first_frame = min(frame["frame"] for frame in reference["frames"])
            if (type(start_frame) is not int or type(end_frame) is not int
                    or not first_frame <= start_frame < end_frame <= last_frame):
                raise ValueError(f"Invalid frame range for {source.name} in {RANGE_SETTINGS}")
            bounds = (start_frame, end_frame)
    frames_in_range(reference, bounds)
    return bounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sign", choices=SIGN_PROFILES,
                        help="Select the reference and hand defaults for a KSL sign")
    parser.add_argument("--reference", type=Path,
                        help="Override the reference keypoint JSON")
    parser.add_argument("--attempt", type=Path, help="MediaPipe or converted KSL keypoint JSON")
    parser.add_argument("--overlay", type=Path, metavar="MP4",
                        help="Override the overlay MP4 path (default: output/check)")
    parser.add_argument("--mirror-attempt", action="store_true",
                        help="Mirror the attempt for opposite-handed signing")
    parser.add_argument("--dtw", action="store_true",
                        help="Also report DTW wrist distance (speed-aligned; overlay unchanged)")
    parser.add_argument("--hand", choices=("left", "right", "both"),
                        help="Override the reference hand (default without --sign: both)")
    parser.add_argument("--reference-range", nargs=2, type=int, metavar=("START", "END"),
                        help="Override the annotated reference interval with inclusive frame indices")
    parser.add_argument("--attempt-range", nargs=2, type=int, metavar=("START", "END"),
                        help="Inclusive attempt frame indices")
    parser.add_argument("--rules", type=Path, help="Optional per-hand evaluation limits JSON")
    args = parser.parse_args()
    if args.overlay is not None:
        if args.attempt is None:
            parser.error("--overlay requires --attempt.")
        if args.overlay.suffix.lower() != ".mp4":
            parser.error("--overlay requires an .mp4 output path.")
    reference_path, hand = SIGN_PROFILES.get(args.sign, (DEFAULT_REFERENCE, "both"))
    hand = args.hand or hand
    hands = tuple(WRISTS) if hand == "both" else (hand,)
    try:
        rules = validate_rules(json.loads(args.rules.read_text(encoding="utf-8-sig"))) if args.rules else None
        reference_path = args.reference or reference_path
        reference = read_record(reference_path)
        reference_range = args.reference_range
        if reference_range is None:
            reference_range = annotated_reference_range(reference)
            if reference_range is not None:
                print(f"기준 동작 구간: {reference_range[0]}~{reference_range[1]} 프레임")
        if args.attempt is not None:
            attempt = read_record(args.attempt)
            attempt_range = args.attempt_range
            if attempt_range is None:
                attempt_range = captured_attempt_range(attempt, reference_path)
            if attempt_range is not None:
                print(f"촬영 동작 구간: {attempt_range[0]}~{attempt_range[1]} 프레임")
            show_results("기준과 따라 하기 비교", compare(
                reference, attempt, hands, reference_range, attempt_range,
                mirror_attempt=args.mirror_attempt, dtw=args.dtw, rules=rules,
            ))
            reference_name = reference_path.stem
            if args.sign and args.reference is None:
                reference_name = args.sign
            overlay = args.overlay or (
                ROOT / "output/check" / f"{reference_name}_{args.attempt.stem}_overlay.mp4"
            )
            write_overlay(overlay, reference, attempt, reference_range,
                          attempt_range, args.mirror_attempt)
            print(f"Overlay: {overlay}")
            if os.name == "nt":
                try:
                    os.startfile(overlay.resolve())
                except OSError as exc:
                    print(f"Could not open overlay player: {exc}", file=sys.stderr)
            return
        if args.attempt_range is not None:
            parser.error("--attempt-range requires --attempt.")
        if args.mirror_attempt:
            parser.error("--mirror-attempt requires --attempt.")

        lowered = deepcopy(reference)
        for frame in lowered["frames"]:
            left, right = (pose_point(frame, index) for index in (11, 12))
            if left is None or right is None:
                continue
            for hand in hands:
                wrist = WRISTS[hand]
                if pose_point(frame, wrist) is not None:
                    frame["pose"][wrist][1] += math.dist(left, right) * 0.30
        show_results("기준 JSON을 자기 자신과 비교", compare(
            reference, reference, hands, reference_range, reference_range, dtw=args.dtw
        ))
        show_results("예제 · 손목을 어깨 너비의 30%만큼 낮춘 좌표", compare(
            reference, lowered, hands, reference_range, reference_range, dtw=args.dtw
        ))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
