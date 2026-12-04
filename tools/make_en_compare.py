"""English counterpart of make_preview.py's compare video: one signer, all 5 words, skeleton only, side by side.

Uses the trimmed keypoints (data/keypoint_trim = the sign only, what the model is trained on), drawn in the same
layout as preview/compare_5words_REAL01_F.mp4 (480x270 panels, 3 columns, black background) so the KR and EN
videos can be put next to each other. Each clip is letterboxed into its panel keeping its aspect ratio.

usage (from anywhere; paths are resolved from the project root):
    .venv\\Scripts\\python.exe tools\\make_en_compare.py           # signer P50
    .venv\\Scripts\\python.exe tools\\make_en_compare.py P35       # another signer (must have all 5 words)

output:
    preview/en_compare_5words_<signer>.mp4
"""
import csv
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from make_en_overlay import COL_FACE, COL_LEFT, COL_POSE, COL_RIGHT, FACE_PAIRS, HAND_PAIRS, POSE_PAIRS, draw_part  # noqa: E402
from make_preview import FPS, HOLD, PANEL_H, PANEL_W  # noqa: E402

WORDS = ["hello", "no", "what", "yes", "you"]
DEFAULT_SIGNER = "P50"          # train split, ASL Citizen, right hand in every clip


def pick_clips(signer):
    """{word: meta row} for the signer: the first clip per word (by video name)."""
    meta = list(csv.DictReader(open("data/processed/en_T32/meta.csv", encoding="utf-8-sig")))
    clips = {}
    for r in sorted(meta, key=lambda r: r["video"]):
        if r["signer"] == signer:
            clips.setdefault(r["word"], r)
    missing = [w for w in WORDS if w not in clips]
    if missing:
        full = sorted({r["signer"] for r in meta
                       if all(any(m["signer"] == r["signer"] and m["word"] == w for m in meta) for w in WORDS)})
        raise SystemExit(f"{signer} has no clip for {missing}. Signers with all 5 words: {', '.join(full)}")
    return [clips[w] for w in WORDS]


def render(f, d, label, idx, total):
    img = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
    s = min(PANEL_W / d["width"], PANEL_H / d["height"])
    ox, oy = (PANEL_W - d["width"] * s) / 2, (PANEL_H - d["height"] * s) / 2
    draw_part(img, f["face"], FACE_PAIRS, COL_FACE, s, ox, oy, dots=False)
    draw_part(img, f["pose"], POSE_PAIRS, COL_POSE, s, ox, oy, thick=2)
    draw_part(img, f["left_hand"], HAND_PAIRS, COL_LEFT, s, ox, oy)
    draw_part(img, f["right_hand"], HAND_PAIRS, COL_RIGHT, s, ox, oy)
    cv2.putText(img, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"{min(idx, total - 1) + 1}/{total}", (8, PANEL_H - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
    return img


def main(signer):
    clips = pick_clips(signer)
    data = [json.load(open(r["keypoint"], encoding="utf-8")) for r in clips]
    labels = [f"en_{r['word']} {signer}" for r in clips]
    cols = 3
    rows = -(-len(data) // cols)
    n = max(len(d["frames"]) for d in data) + HOLD
    path = f"preview/en_compare_5words_{signer}.mp4"
    os.makedirs("preview", exist_ok=True)
    for cc in ("avc1", "mp4v"):     # H.264 first (plays in VS Code / browsers), mp4v as fallback
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*cc), FPS, (PANEL_W * cols, PANEL_H * rows))
        if vw.isOpened():
            break
    blank = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
    for i in range(n):
        panels = [render(d["frames"][min(i, len(d["frames"]) - 1)], d, lab, i, len(d["frames"]))
                  for d, lab in zip(data, labels)]
        panels += [blank] * (rows * cols - len(panels))
        vw.write(np.vstack([np.hstack(panels[r * cols:(r + 1) * cols]) for r in range(rows)]))
    vw.release()
    print(f"{path}  ({n} frames)")
    for r in clips:
        print(f"  {r['word']:6s} {r['video']:34s} {r['frames']:>3s} frames  hand {r['hand']}")


if __name__ == "__main__":
    os.chdir(ROOT)
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SIGNER)
