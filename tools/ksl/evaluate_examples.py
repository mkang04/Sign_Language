"""촬영한 KSL 예제 영상(data/example)을 한 번에 평가한다: 키포인트 추출 -> evaluate_wrist 비교 -> 키프레임 영상.

ksl_capture.py로 찍은 영상마다:
    1. keypoints.extract_keypoints (extract_all.py와 같은 팀 고정 MediaPipe 설정)로 키포인트 추출
    2. evaluate_wrist.compare로 단어별 기준(SIGN_PROFILES, output/keypoints/kr_*)과 비교
    3. evaluate_wrist.write_overlay로 기준(파랑) vs 촬영(주황) 스켈레톤을 30개 키프레임으로 맞춘 영상 저장
기준 키포인트(output/keypoints/kr_*)가 없으면 먼저 실행:  .venv\\Scripts\\python.exe tools\\ksl\\prepare_reference.py

사용법 (어디서 실행해도 됨; 경로는 프로젝트 루트 기준):
    .venv\\Scripts\\python.exe tools\\ksl\\evaluate_examples.py
    .venv\\Scripts\\python.exe tools\\ksl\\evaluate_examples.py --example-root "D:/다른 폴더/data/example"
    .venv\\Scripts\\python.exe tools\\ksl\\evaluate_examples.py --word hello --dtw
    .venv\\Scripts\\python.exe tools\\ksl\\evaluate_examples.py --unmirror
        # 카메라가 좌우 반전된 영상을 저장한 경우 (화면 오른쪽 손 = 실제 오른손). 프레임을 되돌린 뒤 추출
    이미 추출한 키포인트는 다시 추출하지 않는다 (--re-extract로 강제, --unmirror 설정이 바뀌면 자동으로 다시 추출).

출력: output/example_evaluate/
    keypoint/<word>/<class>/<video>.json    촬영 영상의 키포인트 (keypoints.py 형식)
    <word>/<class>/<video>_overlay.mp4      기준 vs 촬영 키프레임 비교 영상
    results.csv                             영상 x 손 한 줄씩: 검출률, 위치 / 이동 / 높이 / 수형 오차, 피드백
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "tools")]
import evaluate_wrist as ew  # noqa: E402

OUT = ROOT / "output" / "example_evaluate"
FIELDS = ["word", "class", "video", "hand", "status", "position_coverage", "movement_coverage",
          "position_error", "movement_error", "vertical_offset", "shape_coverage", "shape_error",
          "dtw_error", "reference_amplitude", "amplitude", "amplitude_error",
          "shape_joint_error_max", "height_min", "height_max", "height_outside_fraction",
          "shape_status", "height_status", "amplitude_status", "feedback"]


def extract(video, unmirror):
    """keypoints.extract_keypoints와 같은 처리. unmirror면 프레임을 좌우로 되돌린 뒤 추출한다
    (좌우 반전 영상을 저장하는 카메라용: MediaPipe 왼손/오른손 라벨은 반전되지 않은 영상 기준)."""
    import cv2
    from keypoints import Extractor, dominant_hand
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = []
    with Extractor() as ex:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            frames.append({"frame": len(frames), **ex.process(cv2.flip(img, 1) if unmirror else img)})
    cap.release()
    return {"video": str(video), "width": w, "height": h, "fps": fps, "unmirrored": unmirror,
            "dominant_hand": dominant_hand(frames), "frames": frames}


def main():
    parser = argparse.ArgumentParser(description="KSL 예제 영상 일괄 평가")
    parser.add_argument("--example-root", type=Path, default=ROOT / "data" / "example")
    parser.add_argument("--word", action="append", choices=ew.SIGN_PROFILES, help="이 단어만 (여러 번 가능)")
    parser.add_argument("--dtw", action="store_true", help="DTW 손목 오차도 계산")
    parser.add_argument("--re-extract", action="store_true", help="이미 있는 키포인트도 다시 추출")
    parser.add_argument("--unmirror", action="store_true",
                        help="카메라가 좌우 반전 영상을 저장한 경우: 프레임을 되돌린 뒤 추출")
    parser.add_argument("--rules", type=Path, help="항목별 허용 범위 JSON (선택한 모든 수어에 적용)")
    args = parser.parse_args()
    rules = ew.validate_rules(json.loads(args.rules.read_text(encoding="utf-8-sig"))) if args.rules else None
    sys.stdout.reconfigure(errors="replace")

    videos = sorted(p for p in args.example_root.glob("*/*/*.mp4") if p.parts[-3] in ew.SIGN_PROFILES
                    and (not args.word or p.parts[-3] in args.word))
    if not videos:
        raise SystemExit(f"영상이 없습니다: {args.example_root}/<word>/<class>/*.mp4")

    from keypoints import save_json
    references = {}
    rows = []
    for i, video in enumerate(videos, 1):
        word, cls = video.parts[-3], video.parts[-2]
        kp_path = OUT / "keypoint" / word / cls / f"{video.stem}.json"
        attempt = ew.read_record(kp_path) if kp_path.is_file() and not args.re_extract else None
        if attempt is None or attempt.get("unmirrored", False) != args.unmirror:
            kp_path.parent.mkdir(parents=True, exist_ok=True)
            save_json(extract(video, args.unmirror), str(kp_path))
            attempt = ew.read_record(kp_path)

        if word not in references:
            ref_path, hand = ew.SIGN_PROFILES[word]
            reference = ew.read_record(ref_path)
            references[word] = (reference, ew.annotated_reference_range(reference),
                                tuple(ew.WRISTS) if hand == "both" else (hand,))
        reference, ref_range, hands = references[word]

        attempt_range = ew.captured_attempt_range(attempt, ew.SIGN_PROFILES[word][0], video)
        results = ew.compare(reference, attempt, hands, ref_range, attempt_range, dtw=args.dtw, rules=rules)
        ew.write_overlay(OUT / word / cls / f"{video.stem}_overlay.mp4", reference, attempt,
                         ref_range, attempt_range, False)
        for hand, r in results.items():
            rows.append({"word": word, "class": cls, "video": video.name, "hand": hand,
                         **{k: (f"{v:.4f}" if isinstance(v, float) else v)
                            for k, v in r.items() if k in FIELDS}})
        summary = " | ".join(f'{h} {r["status"]} pos={r.get("position_error", float("nan")):.3f}'
                             for h, r in results.items())
        print(f"[{i}/{len(videos)}] {word}/{cls}/{video.name}  {summary}")

    with open(OUT / "results.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"완료: 영상 {len(videos)}개 -> {OUT}")


if __name__ == "__main__":
    main()
