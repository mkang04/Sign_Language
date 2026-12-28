"""live_demo 기록(output/live/<날짜_시간>/)을 KSL 학습용 정답(tools/ksl/references/kr_<단어>/)으로 옮긴다.

    .venv\\Scripts\\python.exe tools\\ksl\\import_live.py 20261228_103523 --signer 19 --dry-run    # 무엇이 옮겨질지만 보기
    .venv\\Scripts\\python.exe tools\\ksl\\import_live.py 20261228_103523 --signer 19              # 실제로 옮기기
    폴더는 여러 개 쓸 수 있다 (이름 또는 경로). 한 번 실행에 수어자는 한 명: 사람이 다르면 나눠서 실행한다.

옮기는 것: log.csv의 truth(live_demo에서 1~6으로 누른 정답)가 단어인 결과만. 모델의 예측(label)은 쓰지 않는다.
건너뛰는 것: 정답을 안 누른 것, 수어가 아닌 것(0 = not_sign), 이미 옮긴 것, 키포인트가 부족한 것. 원본 기록은 그대로 둔다.

파일 이름: OWN_<단어>_<날짜>_<시각>_REAL19_F.json (add_reference.py와 같은 규칙, 시각 = 그 결과가 나온 시각).
수어자 번호가 있어야 cnn_baseline.py가 학습에 쓰고, 평가할 때 같은 사람의 영상을 함께 뺀다.
구간: 자동으로 잘린 것은 그대로 쓰고, Space로 녹화한 것(manual)은 Segmenter로 수어 구간만 자른다.

주의: references/는 DTW 인식기의 정답이기도 하다. 옮기면 재학습하지 않아도 DTW 결과가 바로 달라진다.
      옮긴 기록은 더 이상 인식률 평가에 쓰지 않는다 (학습한 것으로 평가하게 된다).
"""
import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import add_reference as ar  # noqa: E402
import recognize_dtw as rd  # noqa: E402

LIVE_ROOT = rd.ROOT / "output" / "live"
WORDS = rd.WORDS + tuple(rd.PART_WORDS)
FIRST_OWN_SIGNER = 19             # REAL01-18 = NIA 수어자 (ksl_capture.py와 같음)
MIN_FRAMES = 4                    # 어깨와 손이 함께 보이는 프레임이 이보다 적으면 쓰지 않는다


def session_dir(value):
    """폴더 이름 또는 경로 -> log.csv가 있는 기록 폴더."""
    for path in (Path(value), LIVE_ROOT / value):
        if (path / "log.csv").is_file():
            return path.resolve()
    raise SystemExit(f"log.csv가 있는 기록 폴더가 아닙니다: {value}")


def stamp(session, clock):
    """폴더 이름의 날짜 + log.csv의 시각 -> 'YYYYmmdd_HHMMSS'. 자정을 넘긴 기록은 다음 날로 본다."""
    start = datetime.strptime(session.name, "%Y%m%d_%H%M%S")
    at = datetime.combine(start.date(), datetime.strptime(clock, "%H:%M:%S").time())
    return (at if at >= start else at + timedelta(days=1)).strftime("%Y%m%d_%H%M%S")


def import_session(session, signer, out_root=None, dry_run=False):
    """기록 폴더 하나를 옮긴다 -> Counter (단어별 옮긴 수, 건너뛴 이유별 수)."""
    out_root, count = Path(out_root or rd.OWN_REF_ROOT), Counter()
    with open(session / "log.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        word, source = (row.get("truth") or "").strip(), row["keypoints"]
        if word not in WORDS:
            count["정답 없음" if not word else "수어 아님" if word == "not_sign" else f"모르는 정답 {word}"] += 1
            continue
        when = stamp(session, row["time"])
        old = next(out_root.glob(f"kr_*/OWN_*_{when}_REAL*_F.json"), None)     # 다른 단어 / 수어자로 옮긴 것도 찾는다
        if old:
            count["이미 옮김"] += 1
            print(f"  {source}: 이미 있음 ({old.name})")
            continue
        path = session / source
        if not path.is_file():
            count["파일 없음"] += 1
            print(f"  {source}: 파일이 없습니다")
            continue
        record = rd.ew.read_record(path)
        ids = [f["frame"] for f in record["frames"]]
        whole = (min(ids), max(ids)) if len(ids) > 1 else None
        ref = ar.slim(record, f"live_{session.name}/{path.stem}", None if row["mode"] == "manual" else whole)
        usable = sum(bool(f["pose"] and (f["left_hand"] or f["right_hand"])) for f in ref["frames"]) if ref else 0
        if usable < MIN_FRAMES:
            count["키포인트 부족"] += 1
            print(f"  {source}: 어깨와 손이 보이는 프레임이 {usable}개뿐이라 건너뜀")
            continue
        target = out_root / f"kr_{word}" / f"{ar.reference_name(word, f'{word}_live_{when}', signer)}.json"
        if not dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(ref, separators=(",", ":")), encoding="utf-8")
        count[word] += 1
        note = "" if row["label"] == word else f", 모델 예측은 {row['label'] or '없음'}"
        print(f"  {source} -> {target.parent.name}/{target.name}  ({len(ref['frames'])} frames, {row['mode']}{note})")
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sessions", nargs="+", help="기록 폴더 (예: 20261228_103523)")
    parser.add_argument("--signer", required=True, help="수어자 번호 (19 또는 REAL19)")
    parser.add_argument("--dry-run", action="store_true", help="저장하지 않고 무엇이 옮겨질지만 보기")
    args = parser.parse_args(argv)
    signer = ar.signer_id(args.signer)
    if int(signer[4:]) < FIRST_OWN_SIGNER:
        raise SystemExit(f"{signer}은 NIA 수어자 번호입니다. 직접 찍은 사람은 {FIRST_OWN_SIGNER}번부터 씁니다.")
    sessions = list(dict.fromkeys(map(session_dir, args.sessions)))     # 하나라도 잘못되면 시작 전에 멈춘다
    total = Counter()
    for session in sessions:
        print(session.name)
        total += import_session(session, signer, dry_run=args.dry_run)
    moved = {w: total[w] for w in WORDS if total[w]}
    skipped = {k: n for k, n in total.items() if k not in WORDS}
    show = lambda d: ", ".join(f"{k} {n}" for k, n in d.items()) or "없음"  # noqa: E731
    print(f"\n{'옮길 것 (저장 안 함)' if args.dry_run else '옮김'}: {sum(moved.values())}개 ({show(moved)})  /  건너뜀: {show(skipped)}")
    return total


if __name__ == "__main__":
    main()
