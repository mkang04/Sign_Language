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

Signer: a reference is named OWN_<word>_<HHMMSS>_F (each file counted as its own "signer", as before), or, with a
signer ID, OWN_<word>_<YYYYmmdd>_<HHMMSS>_REAL19_F. The ID comes from --signer (19 or REAL19) or from the clip name
(ksl_capture.py --signer writes it there). The NIA data has REAL01-18, so 19 onwards are our own signers: then the
leave-one-signer-out checks (recognize_dtw --check, cnn_baseline, evaluate_recognizer) hold out all of that
person's clips together.

Interval set by hand: frame_review.py --own ([ and ] keys) writes it to evaluation_ranges.json under the reference
name, in frame numbers of the whole clip, and cuts the reference again. Such an entry replaces the Segmenter here too.
"""
import json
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
    allowed = rd.WORDS + tuple(rd.PART_WORDS)          # name (이름): next to the ones cut out of the NIA 이름 무엇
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


if __name__ == "__main__":
    argv = sys.argv[1:]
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
