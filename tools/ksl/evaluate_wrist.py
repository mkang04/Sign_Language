"""Compare frontal wrist motion in converted KSL and MediaPipe keypoint JSON."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE = ROOT / "output/keypoints/kr_what/NIA_SL_SEN0336_REAL01_F.json"
WRISTS = {"left": 15, "right": 16}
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


def trajectory(record, wrist, bounds):
    ordered = sorted(record["frames"], key=lambda frame: frame["frame"])
    start, end = bounds if bounds else (ordered[0]["frame"], ordered[-1]["frame"])
    if start >= end or start < ordered[0]["frame"] or end > ordered[-1]["frame"]:
        raise ValueError(f"Invalid inclusive frame range: {start} to {end}")
    points = {}
    for frame in ordered:
        index = frame["frame"]
        if not start <= index <= end:
            continue
        left, right, hand = (pose_point(frame, i) for i in (11, 12, wrist))
        if left is None or right is None or hand is None:
            continue
        scale = math.dist(left, right)
        if scale < 1:
            continue
        center = [(a + b) / 2 for a, b in zip(left, right)]
        points[index] = tuple((value - origin) / scale for value, origin in zip(hand, center))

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


def compare(reference, attempt, hands, reference_range=None, attempt_range=None):
    results = {}
    for hand in hands:
        wrist = WRISTS[hand]
        expected = trajectory(reference, wrist, reference_range)
        actual = trajectory(attempt, wrist, attempt_range)
        pairs = list(zip(expected, actual))
        visible = [(a, b) for a, b in pairs if a is not None and b is not None]
        movement_errors = [
            math.dist((a1[0] - a0[0], a1[1] - a0[1]), (b1[0] - b0[0], b1[1] - b0[1]))
            for (a0, b0), (a1, b1) in zip(pairs, pairs[1:])
            if all(point is not None for point in (a0, b0, a1, b1))
        ]
        coverage = len(visible) / SAMPLES
        movement_coverage = len(movement_errors) / (SAMPLES - 1)
        result = {"position_coverage": coverage, "movement_coverage": movement_coverage}
        if min(coverage, movement_coverage) < MIN_COVERAGE:
            result.update(status="insufficient_data", feedback="어깨와 손목이 화면에 보이도록 다시 촬영해 주세요.")
            results[hand] = result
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
        )
        results[hand] = result
    return results


def show_results(title, results):
    print(title)
    labels = {"left": "왼손", "right": "오른손"}
    for hand, result in results.items():
        print(f'  {labels[hand]} · 위치 검출 {result["position_coverage"]:.0%}'
              f' · 이동 검출 {result["movement_coverage"]:.0%}')
        if result["status"] == "ok":
            print(f'    평균 위치 오차 {result["position_error"]:.3f} · '
                  f'시점 간 평균 이동 오차 {result["movement_error"]:.3f} · '
                  f'높이 차이 중앙값 {result["vertical_offset"]:+.3f} (어깨 너비 단위)')
        print(f'    {result["feedback"]}')


def read_record(path):
    record = json.loads(path.read_text(encoding="utf-8-sig"))
    if not record.get("frames"):
        raise ValueError(f"No frames found in {path}")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--attempt", type=Path, help="MediaPipe or converted KSL keypoint JSON")
    parser.add_argument("--hand", choices=("left", "right", "both"), default="both")
    parser.add_argument("--reference-range", nargs=2, type=int, metavar=("START", "END"),
                        help="Inclusive original frame indices")
    parser.add_argument("--attempt-range", nargs=2, type=int, metavar=("START", "END"),
                        help="Inclusive attempt frame indices")
    args = parser.parse_args()
    hands = tuple(WRISTS) if args.hand == "both" else (args.hand,)
    try:
        reference = read_record(args.reference)
        if args.attempt is not None:
            attempt = read_record(args.attempt)
            show_results("기준과 따라 하기 비교", compare(
                reference, attempt, hands, args.reference_range, args.attempt_range
            ))
            return
        if args.attempt_range is not None:
            parser.error("--attempt-range requires --attempt.")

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
            reference, reference, hands, args.reference_range, args.reference_range
        ))
        show_results("예제 · 손목을 어깨 너비의 30%만큼 낮춘 좌표", compare(
            reference, lowered, hands, args.reference_range, args.reference_range
        ))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
