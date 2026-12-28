"""data/video의 영어 영상에서 키포인트를 일괄 추출하고, 확인용 영상을 만든다.

추출 자체는 tools/keypoints.py가 한다 (추론 코드, 따라하기 평가와 같은 코드).
팀원 모두가 똑같은 키포인트를 얻어야 하므로 requirements.txt의 버전을 정확히 설치하고
(Python 3.12, mediapipe 0.10.21), keypoints.HOLISTIC_SETTINGS는 바꾸지 않는다.

설치 (최초 1회):
    py -3.12 -m venv .venv
    .venv\\Scripts\\python.exe -m pip install -r requirements.txt

입력:
    data/video/en_<word>/<video>.mp4           예: data/video/en_hello/081380748015633-HELLO.mp4
    data/asl_citizen/{train,val,test}.csv      ASL Citizen 분할 (선택; summary.csv에 split/signer가 추가됨)

사용법 (어디서 실행해도 됨; 경로는 프로젝트 루트 기준):
    .venv\\Scripts\\python.exe tools\\asl\\extract_all.py                     # data/video의 모든 영상
    .venv\\Scripts\\python.exe tools\\asl\\extract_all.py data/video/en_hello/xxxx-HELLO.mp4   # 영상 하나 (+ 확인용 영상)
    이미 추출한 영상은 건너뛰므로, 중간에 끊겼으면 그냥 다시 실행하면 된다.

출력:
    data/keypoint/<word>/<video>.json      영상별 프레임 단위 키포인트 (한국어 kr_* 키포인트와 같은 폴더)
                                           {"video", "width", "height", "fps", "dominant_hand",
                                            "frames": [{"frame", "pose"[33], "left_hand"[21], "right_hand"[21],
                                                        "face"[468]}]}
                                           각 점 = [x_px, y_px, z, visibility]; 감지되지 않은 부위는 null
    output/check/<word>_<video>.mp4         오버레이 영상, 왼쪽: 원본 + 키포인트, 오른쪽: 키포인트만
                                            (전체 모드: 단어당 1개, 첫 번째 오른손잡이 영상, 없으면 첫 영상)
    output/summary.csv                      영상별 split/signer (data/asl_citizen/{train,val,test}.csv 기준), 프레임 수,
                                            부위별 감지 수, 주로 쓰는 손 (전체 모드)
"""
import csv
import glob
import json
import os
import sys
import time

import cv2
import mediapipe as mp
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]   # tools/asl, tools (shared keypoints.py)
from keypoints import PARTS, extract_keypoints, save_json  # noqa: E402  (shared extraction)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VIDEO_ROOT = "data/video"
KP_ROOT = "data/keypoint"

mp_h = mp.solutions.holistic
mp_draw = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles


def draw_all(img, r):
    mp_draw.draw_landmarks(img, r.face_landmarks, mp_h.FACEMESH_CONTOURS, None,
                           mp_style.get_default_face_mesh_contours_style())
    mp_draw.draw_landmarks(img, r.pose_landmarks, mp_h.POSE_CONNECTIONS,
                           mp_style.get_default_pose_landmarks_style())
    # MediaPipe "left"/"right" labels -> blue / red wrist dot + text, to check mirroring
    for lms, name, col in ((r.left_hand_landmarks, "left", (255, 140, 60)),
                           (r.right_hand_landmarks, "right", (60, 60, 255))):
        if lms is None:
            continue
        mp_draw.draw_landmarks(img, lms, mp_h.HAND_CONNECTIONS,
                               mp_style.get_default_hand_landmarks_style(),
                               mp_style.get_default_hand_connections_style())
        h, w = img.shape[:2]
        x, y = int(lms.landmark[0].x * w), int(lms.landmark[0].y * h)
        cv2.circle(img, (x, y), 8, col, -1)
        cv2.putText(img, name, (x + 10, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)


def extract(path, make_video=True, verbose=True):
    """Extract one video. Returns a summary dict. A new Holistic per video so tracking never leaks between videos."""
    word = os.path.basename(os.path.dirname(path))
    name = os.path.splitext(os.path.basename(path))[0]
    os.makedirs(f"{KP_ROOT}/{word}", exist_ok=True)

    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    out_video = None
    vw = None
    if make_video:
        os.makedirs("output/check", exist_ok=True)
        out_video = f"output/check/{word}_{name}.mp4"
        for cc in ("avc1", "mp4v"):  # H.264 first (plays in VS Code / browsers), mp4v as fallback
            vw = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*cc), fps, (w * 2, h))
            if vw.isOpened():
                break

    def draw(i, img, r):
        left, right = img.copy(), np.zeros_like(img)
        draw_all(left, r)
        draw_all(right, r)
        cv2.putText(right, f"frame {i + 1}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        vw.write(np.hstack([left, right]))

    kp = extract_keypoints(path, on_frame=draw if vw is not None else None)
    if vw is not None:
        vw.release()

    frames, dominant = kp["frames"], kp["dominant_hand"]
    n = len(frames)
    hits = {k: sum(f[k] is not None for f in frames) for k in PARTS}
    out_json = f"{KP_ROOT}/{word}/{name}.json"
    save_json(kp, out_json)

    if verbose:
        print(f"video : {path}  ({w}x{h}, {fps:.0f}fps, {n} frames)")
        for k, hit in hits.items():
            print(f"  {k:10s} detected {hit:4d}/{n}  ({hit / max(n, 1):.0%})")
        print(f"  dominant hand: {dominant}")
        print(f"json  : {out_json}")
        if out_video:
            print(f"video : {out_video}")
    return {"word": word, "video": name, "frames": n, "dominant_hand": dominant, "json": out_json,
            "check_video": out_video, **{k + "_detected": hit for k, hit in hits.items()}}


def load_done(path):
    """If this video was already extracted by a previous (interrupted) run, rebuild its summary from the JSON.
    Returns None when the JSON is missing, unreadable (killed mid-write) or from the old format."""
    word = os.path.basename(os.path.dirname(path))
    name = os.path.splitext(os.path.basename(path))[0]
    out_json = f"{KP_ROOT}/{word}/{name}.json"
    try:
        d = json.load(open(out_json, encoding="utf-8"))
        if "dominant_hand" not in d:
            return None
    except (OSError, ValueError):
        return None
    fr = d["frames"]
    return {"word": word, "video": name, "frames": len(fr), "dominant_hand": d["dominant_hand"],
            "json": out_json, "check_video": None,
            **{k + "_detected": sum(f[k] is not None for f in fr) for k in PARTS}}


def load_splits():
    """ASL Citizen split CSVs (data/asl_citizen/train.csv, val.csv, test.csv) -> {video file: (split, participant id)}.
    Files still in the old place (data/train.csv, ...) are read too.
    Signers never overlap between splits."""
    m = {}
    for split in ("train", "val", "test"):
        p = f"data/asl_citizen/{split}.csv"
        if not os.path.exists(p):
            p = f"data/{split}.csv"
        if os.path.exists(p):
            for r in csv.DictReader(open(p, encoding="utf-8-sig")):
                m[r["Video file"]] = (split, r["Participant ID"])
    # WLASL clips: signer-independent split made by tools/asl/split_wlasl.py (not WLASL's own per-video split)
    p = "data/wlasl_meta.csv"
    if os.path.exists(p):
        for r in csv.DictReader(open(p, encoding="utf-8-sig")):
            if r["status"] != "excluded" and r.get("split"):
                m[r["video"] + ".mp4"] = (r["split"], "W" + r["signer_id"])
    return m


def main():
    splits = load_splits()
    videos = sorted(glob.glob(os.path.join(VIDEO_ROOT, "*", "*.mp4")))
    print(f"{len(videos)} videos")
    t0 = time.time()
    rows = []
    for i, v in enumerate(videos, 1):
        s = load_done(v)
        skipped = s is not None
        if not skipped:
            s = extract(v, make_video=False, verbose=False)
        s["path"] = v
        s["split"], s["signer"] = splits.get(os.path.basename(v), ("", ""))
        rows.append(s)
        if skipped:
            print(f"[{i:3d}/{len(videos)}] {s['word']:12s} {s['video'][:40]:40s} already done, skip", flush=True)
        else:
            print(f"[{i:3d}/{len(videos)}] {s['word']:12s} {s['video'][:40]:40s} {s['frames']:4d} frames  "
                  f"L {s['left_hand_detected']:4d}  R {s['right_hand_detected']:4d}  -> {s['dominant_hand']}"
                  f"   ({time.time() - t0:.0f}s)", flush=True)

    # one check video per word: prefer a right-handed signer (same dominant hand as the Korean data)
    for word in sorted({r["word"] for r in rows}):
        cands = [r for r in rows if r["word"] == word]
        pick = next((r for r in cands if r["dominant_hand"] == "right"), cands[0])
        s = extract(pick["path"], make_video=True, verbose=False)
        pick["check_video"] = s["check_video"]
        print(f"check video: {s['check_video']}")

    keys = ["word", "video", "split", "signer", "frames", "dominant_hand", "pose_detected", "left_hand_detected",
            "right_hand_detected", "face_detected", "json", "check_video"]
    with open("output/summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    print(f"summary: output/summary.csv   total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        arg = os.path.relpath(os.path.abspath(sys.argv[1]), ROOT)  # resolve before chdir
        os.chdir(ROOT)
        extract(arg.replace(os.sep, "/"))
    else:
        os.chdir(ROOT)
        main()
