"""Draw the Korean OpenPose keypoints (data/keypoint) as skeleton preview videos.

usage (from anywhere; paths are resolved from the project root):
    .venv\\Scripts\\python.exe tools\\make_preview.py            # front view (F)
    .venv\\Scripts\\python.exe tools\\make_preview.py L          # other view: D / F / L / R / U

outputs:
    preview/<word>_<WORDID>_REAL01-05_<view>.mp4    one word, 5 signers side by side
    preview/compare_<n>words_REAL01_<view>.mp4      every word, signer REAL01 side by side
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KP_ROOT = "data/keypoint"
OUT = "preview"
SRC_W, SRC_H = 1920, 1080          # original video size (camera principal point ~ 955, 570)
PANEL_W, PANEL_H = 480, 270        # each panel = 1/4 scale
FPS = 30
HOLD = 15                          # frames to hold the last pose before looping ends

BODY_PAIRS = [(1, 8), (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (8, 9), (9, 10), (10, 11),
              (8, 12), (12, 13), (13, 14), (1, 0), (0, 15), (15, 17), (0, 16), (16, 18)]
HAND_PAIRS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11),
              (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
COL_BODY, COL_FACE = (200, 200, 200), (120, 120, 120)
COL_LEFT, COL_RIGHT = (255, 140, 60), (60, 60, 255)   # signer's left = blue, right = red (BGR)


def pts(flat):
    """[x, y, c, x, y, c, ...] -> (N, 3) array scaled to the panel."""
    a = np.array(flat, dtype=float).reshape(-1, 3)
    a[:, 0] *= PANEL_W / SRC_W
    a[:, 1] *= PANEL_H / SRC_H
    return a


def valid(a):
    """Detected points. Some takes (kr_yes REAL03-05) store undetected knees / ankles / feet / ears as (0, 0) with
    confidence 1.0, so a point at exactly (0, 0) counts as missing whatever its confidence."""
    return (a[:, 2] > 0) & ~((a[:, 0] == 0) & (a[:, 1] == 0))


def draw_skel(img, a, pairs, col, thick):
    ok = valid(a)
    for i, j in pairs:
        if ok[i] and ok[j]:
            cv2.line(img, (int(a[i, 0]), int(a[i, 1])), (int(a[j, 0]), int(a[j, 1])), col, thick, cv2.LINE_AA)
    for (x, y, _), k in zip(a, ok):
        if k:
            cv2.circle(img, (int(x), int(y)), 2, col, -1, cv2.LINE_AA)


def load_seq(folder):
    """One take folder -> list of OpenPose 'people' dicts in frame order."""
    files = sorted(glob.glob(os.path.join(folder, "*_keypoints.json")))
    return [json.load(open(f, encoding="utf-8"))["people"] for f in files]


def render(p, label, idx, total):
    img = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
    if p:
        for x, y, c in pts(p["face_keypoints_2d"]):
            if c > 0:
                cv2.circle(img, (int(x), int(y)), 1, COL_FACE, -1)
        draw_skel(img, pts(p["pose_keypoints_2d"]), BODY_PAIRS, COL_BODY, 2)
        draw_skel(img, pts(p["hand_left_keypoints_2d"]), HAND_PAIRS, COL_LEFT, 1)
        draw_skel(img, pts(p["hand_right_keypoints_2d"]), HAND_PAIRS, COL_RIGHT, 1)
    cv2.putText(img, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"{min(idx, total - 1) + 1}/{total}", (8, PANEL_H - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
    return img


def write_grid(path, seqs, labels, cols):
    """seqs side by side in a grid; shorter takes hold their last frame."""
    n = max(len(s) for s in seqs) + HOLD
    rows = -(-len(seqs) // cols)
    vw = None
    for cc in ("avc1", "mp4v"):  # H.264 first (plays in VS Code / browsers), mp4v as fallback
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*cc), FPS, (PANEL_W * cols, PANEL_H * rows))
        if vw.isOpened():
            break
    blank = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
    for i in range(n):
        panels = [render(s[min(i, len(s) - 1)], lab, i, len(s)) for s, lab in zip(seqs, labels)]
        panels += [blank] * (rows * cols - len(panels))
        vw.write(np.vstack([np.hstack(panels[r * cols:(r + 1) * cols]) for r in range(rows)]))
    vw.release()
    print(f"{path}  ({len(seqs)} takes, {n} frames)")


def main(view):
    os.makedirs(OUT, exist_ok=True)
    first = []  # (word, REAL01 sequence) for the comparison video
    for wdir in sorted(glob.glob(os.path.join(KP_ROOT, "kr_*"))):
        word = os.path.basename(wdir)
        takes = sorted(glob.glob(os.path.join(wdir, "REAL*", f"*_{view}")))
        if not takes:
            print(f"{word}: no {view} view, skip")
            continue
        seqs = [load_seq(t) for t in takes]
        reals = [os.path.basename(os.path.dirname(t)) for t in takes]
        word_id = os.path.basename(takes[0]).split("_")[2]           # NIA_SL_<WORDID>_REALxx_<view>
        write_grid(f"{OUT}/{word}_{word_id}_{reals[0]}-{reals[-1][-2:]}_{view}.mp4",
                   seqs, [f"{word} {r}" for r in reals], cols=len(seqs))
        first.append((word, seqs[0], reals[0]))

    if first:
        write_grid(f"{OUT}/compare_{len(first)}words_REAL01_{view}.mp4",
                   [s for _, s, _ in first], [f"{w} {r}" for w, _, r in first], cols=min(len(first), 3))


if __name__ == "__main__":
    os.chdir(ROOT)
    main(sys.argv[1].upper() if len(sys.argv) > 1 else "F")
