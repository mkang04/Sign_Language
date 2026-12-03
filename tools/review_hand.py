"""Manually check which hand actually signs, for the English videos auto-classified as left-handed.

extract_all.py labels dominant_hand by "which hand MediaPipe detected in more frames", which can be wrong.
This plays each video with its saved keypoints and records which MediaPipe hand label really does the sign.

    BLUE = MediaPipe "left_hand"     RED = MediaPipe "right_hand"
    The answer is recorded as the MediaPipe label (left/right) of the signing hand, so it can be used directly
    to decide which videos to mirror, whatever the screen orientation.

usage (from anywhere; paths are resolved from the project root):
    .venv\\Scripts\\python.exe tools\\review_hand.py            # videos auto-labeled left, not yet reviewed
    .venv\\Scripts\\python.exe tools\\review_hand.py --all      # every video, not yet reviewed
    .venv\\Scripts\\python.exe tools\\review_hand.py --redo     # include already reviewed ones (with --all too)
    .venv\\Scripts\\python.exe tools\\review_hand.py --conflicts
        # videos whose hand disagrees with the same signer's other videos + left videos not yet reviewed
    .venv\\Scripts\\python.exe tools\\review_hand.py 5082858473744953 wlasl_27180
        # just these videos (part of the name is enough), even if already reviewed: re-answer to change it

keys:
    b  blue (MediaPipe left) signs        r  red (MediaPipe right) signs
    t  two hands, both sign equally       u  unclear / bad video
    space  pause / play    a  previous video    d  skip (no answer)    q / Esc  quit (progress is saved)

output:
    output/hand_review.csv   word, video, signer, split, auto_dominant, motion_left, motion_right, review
"""
import csv
import json
import os
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np

from extract_all import KP_ROOT, ROOT, VIDEO_ROOT
from make_en_overlay import COL_FACE, COL_LEFT, COL_POSE, COL_RIGHT, FACE_PAIRS, HAND_PAIRS, POSE_PAIRS, draw_part

SUMMARY = "output/summary.csv"
OUT = "output/hand_review.csv"
FIELDS = ["word", "video", "signer", "split", "auto_dominant", "motion_left", "motion_right", "review"]
KEYS = {ord("b"): "left", ord("r"): "right", ord("t"): "both", ord("u"): "unclear"}
VIEW_H = 540           # display height
INFO_H = 110           # text area under the video


def wrist_motion(frames, part, sw):
    """Total wrist path length / shoulder width, over frames where the hand is detected in consecutive frames.
    The signing hand normally moves much more than the resting one."""
    total, prev = 0.0, None
    for f in frames:
        h = f[part]
        cur = np.array(h[0][:2]) if h else None
        if cur is not None and prev is not None:
            total += float(np.linalg.norm(cur - prev))
        prev = cur
    return round(total / sw, 2) if sw else 0.0


def shoulder_width(frames):
    """Median distance between pose points 11 and 12 (left/right shoulder), in pixels."""
    d = [np.linalg.norm(np.array(f["pose"][11][:2]) - np.array(f["pose"][12][:2])) for f in frames if f["pose"]]
    return float(np.median(d)) if d else 0.0


def load_reviews():
    if not os.path.exists(OUT):
        return {}
    return {(r["word"], r["video"]): r for r in csv.DictReader(open(OUT, encoding="utf-8-sig"))}


def save_reviews(reviews):
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(sorted(reviews.values(), key=lambda r: (r["word"], r["video"])))


def render(img, f, scale, info_lines):
    view = cv2.resize(img, (round(img.shape[1] * scale), VIEW_H))
    draw_part(view, f["face"], FACE_PAIRS, COL_FACE, scale, 0, 0, dots=False)
    draw_part(view, f["pose"], POSE_PAIRS, COL_POSE, scale, 0, 0, thick=2)
    draw_part(view, f["left_hand"], HAND_PAIRS, COL_LEFT, scale, 0, 0, thick=2)
    draw_part(view, f["right_hand"], HAND_PAIRS, COL_RIGHT, scale, 0, 0, thick=2)
    panel = np.zeros((INFO_H, max(view.shape[1], 760), 3), np.uint8)
    for k, (text, col) in enumerate(info_lines):
        cv2.putText(panel, text, (10, 24 + k * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 1, cv2.LINE_AA)
    canvas = np.zeros((VIEW_H + INFO_H, panel.shape[1], 3), np.uint8)
    canvas[:VIEW_H, :view.shape[1]] = view
    canvas[VIEW_H:] = panel
    return canvas


def play(item, idx, total, prev_answer):
    """Loop the video until a decision key. Returns 'left'/'right'/'both'/'unclear', 'back', 'skip' or 'quit'."""
    d = json.load(open(item["json"], encoding="utf-8"))
    frames = d["frames"]
    scale = VIEW_H / d["height"]
    sw = shoulder_width(frames)
    item["motion_left"] = wrist_motion(frames, "left_hand", sw)
    item["motion_right"] = wrist_motion(frames, "right_hand", sw)
    delay = max(1, int(1000 / (d["fps"] or 30)))
    cap = cv2.VideoCapture(item["path"])
    i, paused, img = 0, False, None
    while True:
        if not paused or img is None:
            ok, img_new = cap.read() if i < len(frames) else (False, None)
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                i = 0
                continue
            img = img_new
            cur = i
            i += 1
        f = frames[cur]
        info = [
            (f"[{idx + 1}/{total}] {item['word']}  {item['video']}  signer {item['signer']} ({item['split']})"
             f"  frame {cur + 1}/{len(frames)}{'  PAUSED' if paused else ''}", (255, 255, 255)),
            (f"auto: {item['auto_dominant']}   detected L {item['left_hand_detected']} / R {item['right_hand_detected']}"
             f"   wrist motion L {item['motion_left']} / R {item['motion_right']}"
             f"{'   previous answer: ' + prev_answer if prev_answer else ''}"
             f"{'   this signer: ' + item['signer_hands'] if item.get('signer_hands') else ''}", (200, 200, 200)),
            ("b = BLUE (MP left) signs", COL_LEFT),
            ("r = RED (MP right) signs     t both   u unclear   space pause   a back   d skip   q quit", (60, 60, 255)),
        ]
        cv2.imshow("review_hand", render(img, f, scale, info))
        k = cv2.waitKey(delay) & 0xFF
        if k in KEYS:
            return KEYS[k]
        if k == ord(" "):
            paused = not paused
        elif k == ord("a"):
            return "back"
        elif k == ord("d"):
            return "skip"
        elif k in (ord("q"), 27) or cv2.getWindowProperty("review_hand", cv2.WND_PROP_VISIBLE) < 1:
            return "quit"


def hand_of(r, reviews):
    """Signing hand of a video: the manual review if there is one, else the automatic guess.
    Returns (label, reviewed?); label is left / right / both / unclear."""
    rv = reviews.get((r["word"], r["video"]), {}).get("review")
    return (rv, True) if rv else (r["dominant_hand"], False)


def signer_hands(rows, reviews):
    """{signer: Counter(left/right)} over that signer's one-hand videos (both / unclear not counted)."""
    out = defaultdict(Counter)
    for r in rows:
        h, _ = hand_of(r, reviews)
        if h in ("left", "right"):
            out[r["signer"]][h] += 1
    return out


def conflicts(rows, reviews):
    """Videos whose hand disagrees with the rest of the same signer (the minority hand; on a tie, all of them),
    plus left-labeled videos never reviewed."""
    hands = signer_hands(rows, reviews)
    picked = []
    for r in rows:
        h, reviewed = hand_of(r, reviews)
        c = hands[r["signer"]]
        other = "right" if h == "left" else "left"
        if h in ("left", "right") and c[other] and c[h] <= c[other]:
            picked.append(r)
        elif h == "left" and not reviewed:
            picked.append(r)
    return picked


def main(args):
    rows = list(csv.DictReader(open(SUMMARY, encoding="utf-8-sig")))
    reviews = load_reviews()
    names = [a for a in args if not a.startswith("--")]
    if names:                                   # given videos (part of the name is enough), reviewed or not
        todo = [r for r in rows if any(n in r["video"] for n in names)]
        missing = [n for n in names if not any(n in r["video"] for r in rows)]
        if missing:
            print(f"not found in {SUMMARY}: {missing}")
    elif "--conflicts" in args:
        todo = conflicts(rows, reviews)
    else:
        todo = [r for r in rows
                if ("--all" in args or r["dominant_hand"] == "left")
                and ("--redo" in args or (r["word"], r["video"]) not in reviews)]
    hands = signer_hands(rows, reviews)
    for r in todo:
        r["auto_dominant"] = r["dominant_hand"]
        r["path"] = f"{VIDEO_ROOT}/{r['word']}/{r['video']}.mp4"
        r["json"] = f"{KP_ROOT}/{r['word']}/{r['video']}.json"
        c = hands[r["signer"]]
        r["signer_hands"] = f"L {c['left']} / R {c['right']}"
    print(f"{len(todo)} videos to review  (already reviewed: {len(reviews)})")
    for r in todo:
        h, reviewed = hand_of(r, reviews)
        print(f"  {r['word']:9s} {r['video']:32s} {r['signer']:5s} now {h} ({'review' if reviewed else 'auto'})"
              f"   signer's videos {r['signer_hands']}")

    i = 0
    while 0 <= i < len(todo):
        item = todo[i]
        prev = reviews.get((item["word"], item["video"]), {}).get("review", "")
        ans = play(item, i, len(todo), prev)
        if ans == "quit":
            break
        if ans == "back":
            i = max(0, i - 1)
            continue
        if ans != "skip":
            reviews[(item["word"], item["video"])] = {k: item.get(k, "") for k in FIELDS} | {"review": ans}
            save_reviews(reviews)
            print(f"{item['word']:10s} {item['video']:30s} auto {item['auto_dominant']:5s} -> {ans}")
        i += 1
    cv2.destroyAllWindows()
    print(f"saved: {OUT}  ({len(reviews)} reviewed)")


if __name__ == "__main__":
    os.chdir(ROOT)
    main(sys.argv[1:])
