"""Overlay the saved English keypoints (data/keypoint/en_*/*.json, made by extract_all.py) on the real videos.

One grid video per word: every video of that word, each panel = real frame + its saved keypoints.
Draws from the saved JSON (MediaPipe is not re-run), so it shows exactly what was stored.

usage (from anywhere; paths are resolved from the project root):
    .venv\\Scripts\\python.exe tools\\make_en_overlay.py              # every en_* word
    .venv\\Scripts\\python.exe tools\\make_en_overlay.py en_hello     # one word

outputs:
    preview/<word>_overlay.mp4     panel label: video id, signer, split, dominant hand
"""
import glob
import json
import os
import sys

import cv2
import mediapipe as mp
import numpy as np

from extract_all import KP_ROOT, ROOT, VIDEO_ROOT, load_splits

OUT = "preview"
PANEL_W, PANEL_H = 320, 240
COLS = 6
HOLD = 15                                 # frames to hold the last frame at the end

POSE_PAIRS = [(a, b) for a, b in mp.solutions.pose.POSE_CONNECTIONS if a > 10 and b > 10]  # body only, face drawn separately
HAND_PAIRS = list(mp.solutions.hands.HAND_CONNECTIONS)
FACE_PAIRS = list(mp.solutions.face_mesh.FACEMESH_CONTOURS)
COL_POSE, COL_FACE = (230, 230, 230), (160, 200, 160)
COL_LEFT, COL_RIGHT = (255, 140, 60), (60, 60, 255)   # MediaPipe left = blue, right = red (BGR), same as check videos


def draw_part(img, pts, pairs, col, scale, ox, oy, thick=1, dots=True):
    if pts is None:
        return
    p = [(int(x * scale + ox), int(y * scale + oy)) for x, y, *_ in pts]
    for a, b in pairs:
        cv2.line(img, p[a], p[b], col, thick, cv2.LINE_AA)
    if dots:
        for q in p:
            cv2.circle(img, q, 2, col, -1, cv2.LINE_AA)


class Panel:
    """One video + its keypoint JSON, letterboxed into a PANEL_W x PANEL_H tile."""

    def __init__(self, video, kp, label):
        self.cap = cv2.VideoCapture(video)
        d = json.load(open(kp, encoding="utf-8"))
        self.frames, self.label = d["frames"], label
        self.scale = min(PANEL_W / d["width"], PANEL_H / d["height"])
        self.ox = (PANEL_W - d["width"] * self.scale) / 2
        self.oy = (PANEL_H - d["height"] * self.scale) / 2
        self.size = (round(d["width"] * self.scale), round(d["height"] * self.scale))
        self.i, self.last = 0, None

    def next(self):
        ok, img = self.cap.read() if self.i < len(self.frames) else (False, None)
        if ok:
            tile = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
            x0, y0 = int(self.ox), int(self.oy)
            tile[y0:y0 + self.size[1], x0:x0 + self.size[0]] = cv2.resize(img, self.size)[:PANEL_H - y0, :PANEL_W - x0]
            f = self.frames[self.i]
            args = (self.scale, self.ox, self.oy)
            draw_part(tile, f["face"], FACE_PAIRS, COL_FACE, *args, dots=False)
            draw_part(tile, f["pose"], POSE_PAIRS, COL_POSE, *args, thick=2)
            draw_part(tile, f["left_hand"], HAND_PAIRS, COL_LEFT, *args)
            draw_part(tile, f["right_hand"], HAND_PAIRS, COL_RIGHT, *args)
            cv2.rectangle(tile, (0, 0), (PANEL_W, 20), (0, 0, 0), -1)
            cv2.putText(tile, self.label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(tile, f"{self.i + 1}/{len(self.frames)}", (4, PANEL_H - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            self.last, self.i = tile, self.i + 1
        return self.last if self.last is not None else np.zeros((PANEL_H, PANEL_W, 3), np.uint8)


def make_word(word, splits):
    panels, fps = [], 30
    for v in sorted(glob.glob(os.path.join(VIDEO_ROOT, word, "*.mp4"))):
        name = os.path.splitext(os.path.basename(v))[0]
        kp = f"{KP_ROOT}/{word}/{name}.json"
        if not os.path.exists(kp):
            print(f"  no keypoints, skip: {v}  (run extract_all.py first)")
            continue
        split, signer = splits.get(os.path.basename(v), ("-", "-"))
        hand = json.load(open(kp, encoding="utf-8"))["dominant_hand"][0].upper()
        panels.append(Panel(v, kp, f"{name.split('-')[0][:10]} {signer} {split} {hand}"))
        fps = panels[0].cap.get(cv2.CAP_PROP_FPS) or 30
    if not panels:
        return
    rows = -(-len(panels) // COLS)
    n = max(len(p.frames) for p in panels) + HOLD
    out = f"{OUT}/{word}_overlay.mp4"
    vw = None
    for cc in ("avc1", "mp4v"):  # H.264 first (plays in VS Code / browsers), mp4v as fallback
        vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*cc), fps, (PANEL_W * COLS, PANEL_H * rows))
        if vw.isOpened():
            break
    blank = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
    for _ in range(n):
        tiles = [p.next() for p in panels] + [blank] * (rows * COLS - len(panels))
        vw.write(np.vstack([np.hstack(tiles[r * COLS:(r + 1) * COLS]) for r in range(rows)]))
    vw.release()
    print(f"{out}  ({len(panels)} videos, {n} frames)")


def main(words):
    os.makedirs(OUT, exist_ok=True)
    splits = load_splits()
    for w in words or sorted(os.path.basename(d) for d in glob.glob(os.path.join(VIDEO_ROOT, "en_*"))):
        make_word(w, splits)


if __name__ == "__main__":
    os.chdir(ROOT)
    main(sys.argv[1:])
