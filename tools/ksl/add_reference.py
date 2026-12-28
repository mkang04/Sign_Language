"""Add our own KSL recordings as reference templates (tools/ksl/references/kr_<word>/, kept in git).

Used where the NIA reference does not match the sign the app teaches. 아니: the NIA recordings (SEN1045) are a
one-handed variant (right hand only, fingers up), but the answer video and the app ask for both hands, so its
references are our own two-handed recordings (recognize_dtw.OWN_ONLY_WORDS drops the NIA ones).
안녕하세요 gets our own recordings too, next to the NIA ones: with only the 아니 references coming from us, our own
안녕하세요 came out closer to 아니 than to the NIA 안녕하세요.
이름 (name) has no NIA recording of its own, only the 이름 part cut out of 이름 무엇; our own 이름 recordings are added
next to those cut-outs.

Input: keypoint JSON of one clip (keypoints.py / evaluate_examples.py format, unmirrored: the person's right hand =
right_hand). The sign interval is cut with the live Segmenter, the same as for a live attempt. Only that interval is
kept, with pose / hands rounded, so a reference is small.

    .venv\\Scripts\\python.exe tools\\ksl\\add_reference.py no output/example_evaluate/keypoint/no/normal/*.json
    .venv\\Scripts\\python.exe tools\\ksl\\add_reference.py no --signer 19 <json> ...

    python tools/ksl/add_reference.py --live 20261228_103523 --signer 19 --dry-run

Signer: a reference is named OWN_<word>_<HHMMSS>_F (each file counted as its own "signer", as before), or, with a
signer ID, OWN_<word>_<YYYYmmdd>_<HHMMSS>_REAL19_F. The ID comes from --signer (19 or REAL19) or from the clip name
(ksl_capture.py --signer writes it there). The NIA data has REAL01-18, so 19 onwards are our own signers: then the
leave-one-signer-out checks (cnn_baseline, evaluate_recognizer) hold out all of that
person's clips together.

Interval set by hand: frame_review.py --own ([ and ] keys) writes it to evaluation_ranges.json under the reference
name, in frame numbers of the whole clip, and cuts the reference again. Such an entry replaces the Segmenter here too.
"""
import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timedelta
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_wrist as ew  # noqa: E402
import recognize_dtw as rd  # noqa: E402


def _round(points, digits=(1, 1, 3, 2)):
    if not points:
        return points
    return [None if p is None else [round(float(v), digits[min(i, len(digits) - 1)]) for i, v in enumerate(p)]
            for p in points]


def slim(record, source, bounds=None):
    """The sign interval of `record` as a small reference record (or None: no sign found).
    bounds: inclusive frame range set by hand; None = the Segmenter's."""
    if bounds is None:
        bounds = rd.segment(record)
    else:
        ew.frames_in_range(record, bounds)
    if bounds is None:
        return None
    lo, hi = bounds
    frames = [{"frame": f["frame"] - lo, **{k: _round(f.get(k)) for k in ("pose", "left_hand", "right_hand")}}
              for f in record["frames"] if lo <= f["frame"] <= hi]
    return {"source": source, "fps": record.get("fps"), "width": record.get("width"),
            "height": record.get("height"), "range": [0, hi - lo], "frames": frames}


def set_bounds(name):
    """Interval set by hand for reference `name` (evaluation_ranges.json), or None."""
    if not ew.RANGE_SETTINGS.is_file():
        return None
    entry = json.loads(ew.RANGE_SETTINGS.read_text(encoding="utf-8-sig")).get(name)
    return (entry["start_frame"], entry["end_frame"]) if entry else None


def signer_id(value):
    """19 / '19' / 'REAL19' / 'real19' -> 'REAL19'. None -> None."""
    if value is None:
        return None
    m = re.fullmatch(r"(?:REAL)?0*(\d{1,3})", str(value).strip(), re.IGNORECASE)
    if not m or int(m[1]) == 0:
        raise SystemExit(f"bad signer ID: {value!r} (e.g. 19 or REAL19)")
    return f"REAL{int(m[1]):02d}"


def reference_name(word, stem, signer=None):
    """Clip name (<word>_<class>[_REALnn]_<YYYYmmdd>_<HHMMSS>) -> reference file stem."""
    found = re.search(r"_(REAL\d+)_", f"_{stem}_")
    signer = signer or (found[1] if found else None)
    parts = stem.split("_")
    if signer is None:
        return f"OWN_{word}_{parts[-1]}_F"                                 # *_<id>_F: one "signer" per file
    return f"OWN_{word}_{'_'.join(parts[-2:])}_{signer}_F"                  # *_REALnn_F: the real signer


def add(word, paths, out_root=None, signer=None):
    allowed = WORDS          # name (이름): next to the ones cut out of the NIA 이름 무엇
    if word not in allowed:
        raise SystemExit(f"unknown word: {word} ({', '.join(allowed)})")
    out = Path(out_root or rd.OWN_REF_ROOT) / f"kr_{word}"
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for path in map(Path, paths):
        name = reference_name(word, path.stem, signer)
        ref = slim(ew.read_record(path), path.stem, set_bounds(name))
        if ref is None:
            print(f"no sign interval found, skipped: {path}")
            continue
        target = out / f"{name}.json"
        target.write_text(json.dumps(ref, separators=(",", ":")), encoding="utf-8")
        written.append(target)
        print(f"{path.name} -> {target}  ({len(ref['frames'])} frames)")
    return written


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
        ref = slim(record, f"live_{session.name}/{path.stem}", None if row["mode"] == "manual" else whole)
        usable = sum(bool(f["pose"] and (f["left_hand"] or f["right_hand"])) for f in ref["frames"]) if ref else 0
        if usable < MIN_FRAMES:
            count["키포인트 부족"] += 1
            print(f"  {source}: 어깨와 손이 보이는 프레임이 {usable}개뿐이라 건너뜀")
            continue
        target = out_root / f"kr_{word}" / f"{reference_name(word, f'{word}_live_{when}', signer)}.json"
        if not dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(ref, separators=(",", ":")), encoding="utf-8")
        count[word] += 1
        note = "" if row["label"] == word else f", 모델 예측은 {row['label'] or '없음'}"
        print(f"  {source} -> {target.parent.name}/{target.name}  ({len(ref['frames'])} frames, {row['mode']}{note})")
    return count


def live_main(argv=None):
    parser = argparse.ArgumentParser(description="Import labeled live_demo sessions", formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sessions", nargs="+", help="기록 폴더 (예: 20261228_103523)")
    parser.add_argument("--signer", required=True, help="수어자 번호 (19 또는 REAL19)")
    parser.add_argument("--dry-run", action="store_true", help="저장하지 않고 무엇이 옮겨질지만 보기")
    args = parser.parse_args(argv)
    signer = signer_id(args.signer)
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
    argv = sys.argv[1:]
    if argv[:1] == ["--live"]:
        live_main(argv[1:])
        sys.exit(0)
    sig = None
    if "--signer" in argv:
        i = argv.index("--signer")
        if i + 1 >= len(argv):
            raise SystemExit("--signer needs a value, e.g. --signer 19")
        sig = signer_id(argv[i + 1])
        del argv[i:i + 2]
    if len(argv) < 2:
        raise SystemExit(__doc__)
    add(argv[0], argv[1:], signer=sig)
