"""왼손잡이로 자동 분류된 영어 영상에서, 실제로 어느 손이 수어를 하는지 직접 확인한다.

extract_all.py는 dominant_hand를 "MediaPipe가 더 많은 프레임에서 감지한 손"으로 정하기 때문에 틀릴 수 있다.
이 도구는 저장된 키포인트와 함께 영상을 재생하고, 실제로 수어를 하는 손의 MediaPipe 라벨을 기록한다.

    파랑 = MediaPipe "left_hand"     빨강 = MediaPipe "right_hand"
    답은 수어하는 손의 MediaPipe 라벨(left/right)로 기록되므로, 화면 방향과 상관없이
    어떤 영상을 좌우 반전할지 바로 결정하는 데 쓸 수 있다.

사용법 (어디서 실행해도 됨; 경로는 프로젝트 루트 기준):
    .venv\\Scripts\\python.exe tools\\asl\\review_hand.py            # 자동으로 left로 분류됐고 아직 검토 안 한 영상
    .venv\\Scripts\\python.exe tools\\asl\\review_hand.py --all      # 아직 검토 안 한 모든 영상
    .venv\\Scripts\\python.exe tools\\asl\\review_hand.py --redo     # 이미 검토한 영상도 포함 (--all과 함께도 가능)
    .venv\\Scripts\\python.exe tools\\asl\\review_hand.py --conflicts
        # 같은 수어자의 다른 영상과 손이 다른 영상 + 아직 검토 안 한 left 영상
    .venv\\Scripts\\python.exe tools\\asl\\review_hand.py 5082858473744953 wlasl_27180
        # 지정한 영상만 (이름 일부만 써도 됨), 이미 검토했어도 표시: 다시 답하면 변경됨

키:
    b  파랑(MediaPipe left)이 수어함        r  빨강(MediaPipe right)이 수어함
    t  두 손이 똑같이 수어함                u  불분명 / 불량 영상
    space  일시정지 / 재생    a  이전 영상    d  건너뛰기 (답 없음)    q / Esc  종료 (진행 상황 저장됨)

출력:
    output/hand_review.csv   word, video, signer, split, auto_dominant, motion_left, motion_right, review
"""
import csv
import json
import os
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)),
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]  # tools/asl, tools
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
