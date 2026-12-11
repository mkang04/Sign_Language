"""Add our own KSL recordings as reference templates (tools/ksl/references/kr_<word>/, kept in git).

Used where the NIA reference does not match the sign the app teaches. 아니: the NIA recordings (SEN1045) are a
one-handed variant (right hand only, fingers up), but the answer video and the app ask for both hands, so its
references are our own two-handed recordings (recognize_dtw.OWN_ONLY_WORDS drops the NIA ones).
안녕하세요 gets our own recordings too, next to the NIA ones: with only the 아니 references coming from us, our own
안녕하세요 came out closer to 아니 than to the NIA 안녕하세요.

Input: keypoint JSON of one clip (keypoints.py / evaluate_examples.py format, unmirrored: the person's right hand =
right_hand). The sign interval is cut with the live Segmenter, the same as for a live attempt. Only that interval is
kept, with pose / hands rounded, so a reference is small.

    .venv\\Scripts\\python.exe tools\\ksl\\add_reference.py no output/example_evaluate/keypoint/no/normal/*.json
"""
import json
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


def slim(record, source):
    """The Segmenter's sign interval of `record` as a small reference record (or None: no sign found)."""
    bounds = rd.segment(record)
    if bounds is None:
        return None
    lo, hi = bounds
    frames = [{"frame": f["frame"] - lo, **{k: _round(f.get(k)) for k in ("pose", "left_hand", "right_hand")}}
              for f in record["frames"] if lo <= f["frame"] <= hi]
    return {"source": source, "fps": record.get("fps"), "width": record.get("width"),
            "height": record.get("height"), "range": [0, hi - lo], "frames": frames}


def add(word, paths, out_root=None):
    if word not in rd.WORDS:
        raise SystemExit(f"unknown word: {word} ({', '.join(rd.WORDS)})")
    out = Path(out_root or rd.OWN_REF_ROOT) / f"kr_{word}"
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for path in map(Path, paths):
        ref = slim(ew.read_record(path), path.stem)
        if ref is None:
            print(f"no sign interval found, skipped: {path}")
            continue
        target = out / f"OWN_{word}_{path.stem.split('_')[-1]}_F.json"     # *_<id>_F: one "signer" per file
        target.write_text(json.dumps(ref, separators=(",", ":")), encoding="utf-8")
        written.append(target)
        print(f"{path.name} -> {target}  ({len(ref['frames'])} frames)")
    return written


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    add(sys.argv[1], sys.argv[2:])
