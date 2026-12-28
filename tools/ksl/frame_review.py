"""브라우저에서 확인용 영상(기본: render_face_review.py 결과)을 한 프레임씩 넘겨 보고, 이상한 프레임에 표시를 남긴다.

ASL clip_review.py처럼 서버가 영상을 프레임별 JPEG로 풀어서 보내므로, 코덱(mp4v / H.264)과 상관없이 정확히 한
프레임씩 볼 수 있다. 영상과 키포인트는 바꾸지 않는다.

사용법 (어디서 실행해도 됨; 경로는 프로젝트 루트 기준):
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py                      # http://127.0.0.1:8767 열림
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py --root <영상 폴더>            # 다른 폴더의 영상
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py --own                  # 직접 찍은 영상 (data/example)
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py --own --signer 19 21    # 그 수어자 영상만
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py --port 8800 --no-browser
    Ctrl+C로 종료.

키:  ← →  또는 A D  1프레임 (Shift: 10프레임)   Space  재생 / 멈춤   Home End  처음 / 끝
     ↑ ↓  이전 / 다음 영상             M  이 프레임 표시 (메모와 함께) / 표시 지우기
     R    이 영상의 키포인트 JSON 전체를 "이상함"으로 표시 / 다시 누르면 해제 (메모 칸 내용이 이유로 저장)
     E    이 영상의 Evaluation 구간(evaluation_ranges.json의 start/end_frame)을 다시 정해야 함 / 다시 누르면 해제
          (누른 프레임과 메모 칸 내용이 함께 저장)
     [ ]  지금 프레임을 Evaluation 구간의 시작 / 끝으로 정해 evaluation_ranges.json에 바로 저장
          (화면 아래에 지금 구간과 키포인트 프레임 번호가 보인다. "구간 원래대로" 버튼 = 그 영상 줄 삭제)
          라벨(data/morpheme) 구간보다 넓혀도 되고, 영상 안 어디든 정할 수 있다. 직접 찍은 영상(--own)은 인식용 템플릿(references/kr_<word>/OWN_*.json)도 새 구간으로 바로 다시 잘라 쓴다 (아직 없으면 구간만 저장)
     K    양손 확대 화면의 관절 번호 (0~20) 표시 / 숨기기
     T    (--own) 원본 영상을 키포인트 아래에 보이기 / 숨기기. 처음에는 키포인트만 보인다
영상 속 "frame N" 글자는 원본 키포인트 프레임 번호이고, 화면 아래 "영상 프레임"은 이 영상의 프레임 번호다.
표시는 <root>/frame_marks.csv 에 바로 저장된다: video, frame (영상 프레임, 0부터), seconds, note, time.
R 표시는 <root>/bad_files.csv: video, keypoint (그 영상의 키포인트 JSON / 폴더, 프로젝트 기준), note, time.
E 표시는 <root>/range_redo.csv: video, keypoint, reference (evaluation_ranges.json에 쓰는 이름), frame (누른 영상 프레임),
note, time.

--own (data/example, live_demo.py 촬영 화면에서 찍은 원본 영상): 그 영상의 키포인트(evaluate_examples.py --extract-only 결과,
output/example_evaluate/keypoint/<word>/<class>/<video>.json)가 있으면 몸·손 점을 그리고 오른쪽에 왼손 /
오른손 확대를 붙인다. 처음에는 점만 어두운 바탕에 보이고, T를 누르면 원본 영상이 점 아래에 깔린다 (파랑 = 수어자 왼손, 빨강 = 수어자 오른손, 앱과 같은 색). 키포인트가 없으면 원본만 보인다.
여기서는 영상 프레임 = 키포인트 프레임 번호다.
"""
import argparse
import bisect
import math
from functools import lru_cache
import csv
import json
import os
import sys
import threading
import time
import webbrowser
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_ROOT = ROOT / "output/check/face_anchor_review_all"
OWN_ROOT = ROOT / "data/example"
OWN_KEYPOINTS = ROOT / "output/example_evaluate/keypoint"
BODY = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24))
HAND = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20))
COLORS = {"left_hand": (255, 140, 60), "right_hand": (60, 60, 255)}   # BGR: left blue, right red (app colours)
VIEW_H, PANEL_W = 720, 420      # own videos: picture scaled to 720 high, hand panel on the right
MARK_FIELDS = ["video", "frame", "seconds", "note", "time"]
BAD_FIELDS = ["video", "keypoint", "note", "time"]
RANGE_FIELDS = ["video", "keypoint", "reference", "frame", "note", "time"]
REVIEW_FPS = 30                  # render_face_review.py writes every review video at 30 fps
CACHE_VIDEOS = 6                 # decoded videos kept in memory

lock = threading.Lock()
cache = OrderedDict()            # video -> {"fps", "w", "h", "frames": [jpeg bytes]}
state = {"root": DEFAULT_ROOT, "signers": None, "run": str(int(time.time()))}   # run: changes every start


class Server(ThreadingHTTPServer):
    # Windows lets a second server bind a port that is already taken when SO_REUSEADDR is on, and the browser then
    # talks to whichever one answers (an old one without --own shows no keypoints). One server per port.
    allow_reuse_address = False


def videos(root, signers=None):
    """Review videos under root (relative, '/'), comparison videos first, then each word folder.
    signers: only videos whose name has one of these IDs (REAL19 ...)."""
    found = [p.relative_to(root).as_posix() for p in root.rglob("*.mp4")]
    if signers:
        found = [v for v in found if any(f"_{s}_" in f"_{Path(v).stem}_" for s in signers)]
    return sorted(found, key=lambda v: (v.count("/"), v))


def keypoints_for(path):
    """Keypoint frames of an own recording (data/example/...mp4), by frame number, or None."""
    try:
        rel = path.resolve().relative_to(OWN_ROOT.resolve())
    except ValueError:
        return None
    kp = OWN_KEYPOINTS / rel.with_suffix(".json")
    if not kp.is_file():
        return None
    return {f["frame"]: f for f in json.loads(kp.read_text(encoding="utf-8"))["frames"]}


def _line(img, pts, pairs, color, scale, ox=0.0, oy=0.0, thick=2):
    if not pts:
        return
    xy = [None if p is None else (round(p[0] * scale + ox), round(p[1] * scale + oy)) for p in pts]
    for a, b in pairs:
        if a < len(xy) and b < len(xy) and xy[a] and xy[b]:
            cv2.line(img, xy[a], xy[b], color, thick, cv2.LINE_AA)
    for p in xy:
        if p:
            cv2.circle(img, p, thick + 1, color, -1, cv2.LINE_AA)


def hand_zoom(points, color, size, label, original=None):
    """One hand enlarged to fill its box (the box follows the hand), 'no hand' if it was not found."""
    w, h = size
    tile = np.full((h, w, 3), 26, np.uint8)
    pts = [p for p in (points or []) if p is not None]
    if pts:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        scale = min((w - 40) / max(max(xs) - min(xs), 1), (h - 60) / max(max(ys) - min(ys), 1))
        ox = w / 2 - (min(xs) + max(xs)) / 2 * scale
        oy = (h + 20) / 2 - (min(ys) + max(ys)) / 2 * scale
        _line(tile, original, HAND, (0, 225, 255), scale, ox, oy, 5)
        _line(tile, points, HAND, color, scale, ox, oy, 2)
    else:
        cv2.putText(tile, "no hand", (16, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (90, 90, 230), 2, cv2.LINE_AA)
    cv2.putText(tile, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return tile


def compose(img, frame, index, show_video=False, original=None):
    """Own recording frame + its keypoints (720 high), hands enlarged on the right.
    show_video=False: the points on a dark background (default view); True: on the camera picture (T key)."""
    scale = VIEW_H / img.shape[0]
    size = (round(img.shape[1] * scale), VIEW_H)
    view = (cv2.resize(img, size, interpolation=cv2.INTER_AREA) if show_video
            else np.full((VIEW_H, size[0], 3), 24, np.uint8))
    panel = np.full((VIEW_H, PANEL_W, 3), 20, np.uint8)
    if frame is not None:
        _line(view, frame.get("pose"), BODY, (230, 230, 230), scale)
        face = (frame.get("pose") or [])[:11]                     # nose, eyes, ears, mouth: where the head is
        _line(view, face, (), (200, 200, 200), scale)
        for hand, color in COLORS.items():
            if original is not None:
                _line(view, original.get(hand), HAND, (0, 225, 255), scale, thick=5)
            _line(view, frame.get(hand), HAND, color, scale)
        half = (VIEW_H - 40) // 2
        for j, (hand, color) in enumerate(COLORS.items()):
            label = hand.split("_")[0].upper() + " hand"
            raw = original.get(hand) if original is not None else None
            panel[j*half:(j+1)*half] = hand_zoom(frame.get(hand), color, (PANEL_W, half), label, raw)
        text = f"frame {index}"
    else:
        text = f"frame {index} | no keypoints"
    cv2.putText(panel, text, (10, VIEW_H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
    return np.hstack([view, panel])


def resolve(root, video):
    """A listed video path -> absolute path, or None (outside root / not an mp4)."""
    path = (root / video).resolve()
    if path.suffix.lower() != ".mp4" or not path.is_file() or root.resolve() not in path.parents:
        return None
    return path


def decode(path, quality=88):
    """All frames of a video as JPEG bytes (exact frames, whatever the codec)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"영상을 열 수 없습니다: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, videos_, w, h = [], [], 0, 0
    kp = keypoints_for(path)
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            i = len(frames)
            if kp is not None:                                     # own recording: points only + points on video
                source_shape = img.shape
                ok, jpg = cv2.imencode(".jpg", compose(img, kp.get(i), i, True), [cv2.IMWRITE_JPEG_QUALITY, quality])
                videos_.append(jpg.tobytes())
                img = compose(img, kp.get(i), i)
            h, w = img.shape[:2]
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
            frames.append(jpg.tobytes())
    finally:
        cap.release()
    if not frames:
        raise OSError(f"프레임이 없습니다: {path}")
    data = {"fps": fps, "w": w, "h": h, "frames": frames, "video_frames": videos_ or None}
    if kp is not None:
        data["source_shape"] = source_shape
        data["own"] = [kp.get(i, {"frame": i}) for i in range(len(frames))]
    return data


REFERENCES = ROOT / "tools/ksl/references"


def own_json_files():
    signers = state["signers"]
    return {p.relative_to(REFERENCES).as_posix(): p for p in sorted(REFERENCES.glob("kr_*/OWN_*.json"))
            if p.resolve().is_relative_to(REFERENCES.resolve())
            and (not signers or any(f"_{s}_" in p.stem for s in signers))}


def decode_json(path):
    record = json.loads(path.read_text(encoding="utf-8-sig"))
    w, h, fps = record["width"], record["height"], float(record["fps"])
    frames = sorted(record["frames"], key=lambda f: f["frame"])
    if not frames or min(w, h, fps) <= 0 or max(w, h) > 8192 or w > 5*h:
        raise ValueError("Invalid OWN metadata")
    canvas = np.empty((h, w, 3), np.uint8)
    images = []
    for frame in frames:
        image = compose(canvas, frame, frame["frame"])
        images.append(cv2.imencode(".jpg", image)[1].tobytes())
    return {"fps": fps, "w": w, "h": h, "frames": images, "video_frames": None, "own": frames}


def smooth_hands(frames, fps, mode):
    result = [dict(frame) for frame in frames]
    for hand in COLORS:
        previous = {}
        for i, frame in enumerate(frames):
            if i and frame["frame"] != frames[i-1]["frame"] + 1:
                previous.clear()
            points = frame.get(hand) or []
            result[i][hand] = points.copy()
            for j, point in enumerate(points):
                if point is None:
                    previous.pop(j, None)
                    continue
                xy = np.array(point[:2])
                if mode == "mean":
                    if not 0 < i < len(frames)-1:
                        continue
                    neighbors = []
                    for offset in (-1, 1):
                        other = frames[i+offset]
                        adj = other.get(hand) or []
                        if other["frame"] == frame["frame"] + offset and j < len(adj) and adj[j] is not None:
                            neighbors.append(np.array(adj[j][:2]))
                    if len(neighbors) != 2:
                        continue
                    filtered = .6 * xy + .2 * (neighbors[0] + neighbors[1])
                else:
                    # One Euro, velocity in pixels per second.
                    raw, last, velocity = previous.get(j, (xy, xy, np.zeros(2)))
                    velocity += ((xy - raw) * fps - velocity) / (1 + fps / math.tau)
                    cutoff = 1 + .02 * np.linalg.norm(velocity)
                    filtered = last + (xy - last) / (1 + fps / (math.tau * cutoff))
                    previous[j] = xy, filtered, velocity
                result[i][hand][j] = filtered.tolist() + point[2:]
            if mode == "euro":
                previous = {j: value for j, value in previous.items() if j < len(points)}
    return result


def video_data(video):
    with lock:
        if video in cache:
            cache.move_to_end(video)
            return cache[video]
    if video.endswith(".json"):
        data = decode_json(own_json_files()[video])
    else:
        path = resolve(state["root"], video)
        if path is None:
            raise FileNotFoundError(video)
        data = decode(path)
    with lock:
        cache[video] = data
        while len(cache) > CACHE_VIDEOS:
            cache.popitem(last=False)
    return data


def keypoint_source(video):
    """The keypoint file behind a listed video, relative to the project ('' if unknown):
    own recording -> output/example_evaluate/keypoint/<word>/<class>/<video>.json,
    face review video <word>/REALnn.mp4 -> data/keypoint/kr_<word>/REALnn (the NIA frame folder)."""
    path = resolve(state["root"], video)
    if path is None:
        return ""
    try:
        rel = path.relative_to(OWN_ROOT.resolve())
        kp = OWN_KEYPOINTS / rel.with_suffix(".json")
        return kp.relative_to(ROOT).as_posix() if kp.is_file() else ""
    except ValueError:
        pass
    parts = Path(video).parts
    if len(parts) == 2 and parts[1].startswith("REAL"):
        folders = sorted((ROOT / "data/keypoint" / f"kr_{parts[0]}" / Path(parts[1]).stem).glob("*_F"))
        if folders:
            return folders[0].relative_to(ROOT).as_posix()
    return ""


def draw_numbers(img, points, pixel):
    """Label visible hand joints using their original indices."""
    occupied = []
    for i, point in enumerate(points or []):
        if point is None:
            continue
        x, y = pixel(point)
        label = str(i)
        (w, h), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .45, 1)
        candidates = [(x+dx, y+dy) for dx, dy in
                      ((5,-5), (5,16), (-w-5,-5), (-w-5,16), (15,4), (-w-15,4))]
        candidates = [(max(2, min(img.shape[1]-w-2, u)),
                       max(h+2, min(img.shape[0]-base-2, v))) for u,v in candidates]
        def score(pos):
            u,v = pos
            return sum(not (u+w < a or u > c or v < b or v-h > d)
                       for a,b,c,d in occupied)
        u,v = min(candidates, key=score)
        occupied.append((u-2,v-h-2,u+w+2,v+base+2))
        cv2.line(img, (x,y), (u+w//2,v-h//2), (170,170,170), 1, cv2.LINE_AA)
        cv2.putText(img, label, (u,v), cv2.FONT_HERSHEY_SIMPLEX, .45, (24,24,24), 3, cv2.LINE_AA)
        cv2.putText(img, label, (u,v), cv2.FONT_HERSHEY_SIMPLEX, .45, (250,250,250), 1, cv2.LINE_AA)


@lru_cache(maxsize=18)
def review_source(source):
    from tools.ksl import render_face_review as rv
    return rv.load(Path(source))


def review_sources(video):
    source = keypoint_source(video)
    if source:
        return [source]
    manifest = state["root"] / "manifest.json"
    if manifest.is_file():
        for word, entry in json.loads(manifest.read_text(encoding="utf-8")).items():
            for group in entry.get("groups", []):
                if Path(group["comparison"]).name == video:
                    return [str(next((ROOT / "data/keypoint" / f"kr_{word}" / item["signer"]).glob("*_F"), ""))
                            for item in group["signers"]]
    return []


def numbered_frame(video, index, jpeg, fps, frame=None):
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    path = resolve(state["root"], video)
    own = {index: frame} if frame is not None else (video_data(video)["own"] if video.endswith(".json") else keypoints_for(path))
    if own is not None:
        frame = own[index] if isinstance(own, list) else own.get(index, {})
        half = (VIEW_H - 40) // 2
        for j, hand in enumerate(COLORS):
            points = frame.get(hand)
            pts = [p for p in (points or []) if p is not None]
            if not pts:
                continue
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            scale = min((PANEL_W-40)/max(max(xs)-min(xs),1), (half-60)/max(max(ys)-min(ys),1))
            ox = PANEL_W/2-(min(xs)+max(xs))/2*scale
            oy = (half+20)/2-(min(ys)+max(ys))/2*scale
            tile = img[j*half:(j+1)*half, -PANEL_W:]
            draw_numbers(tile, points, lambda p: (round(p[0]*scale+ox), round(p[1]*scale+oy)))
    else:
        from tools.ksl import render_face_review as rv
        sources = review_sources(video)
        for j, source in enumerate(sources):
            if not source:
                continue
            data = review_source(str(ROOT / source))
            idx = max(0, bisect.bisect_right(data["frame_ids"], index/fps*data["fps"])-1)
            frame = data["frames"][idx]
            grouped = len(sources)>1 or "/" not in video
            panel = img[j//3*480:(j//3+1)*480, j%3*640:(j%3+1)*640] if grouped else img
            for hand, x in (("left_hand",430), ("right_hand",700)):
                points = frame.get(hand)
                x0,y0,x1,y1 = rv.extent(points or [])
                scale = min(200/max(x1-x0,1),180/max(y1-y0,1))
                sx,sy = panel.shape[1]/rv.W,panel.shape[0]/rv.H
                draw_numbers(panel, points, lambda p: (round((x+125+(p[0]-(x0+x1)/2)*scale)*sx),
                                                       round((435+120+(p[1]-(y0+y1)/2)*scale)*sy)))
    ok, encoded = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return encoded.tobytes() if ok else jpeg


def bad_path():
    return state["root"] / "bad_files.csv"


def read_bad():
    path = bad_path()
    if not path.is_file():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def set_bad(video, bad, note=""):
    """Mark (bad=True) or unmark one video's keypoint file as wrong. Returns that video's row or None."""
    with lock:
        rows = [r for r in read_bad() if r["video"] != video]
        row = None
        if bad:
            row = {"video": video, "keypoint": keypoint_source(video), "note": note,
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            rows.append(row)
        with open(bad_path(), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=BAD_FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: r["video"]))
        return row


def range_path():
    return state["root"] / "range_redo.csv"


def read_range():
    path = range_path()
    if not path.is_file():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def set_range(video, redo, frame=0, note=""):
    """Mark (redo=True) or unmark one video as needing its evaluation range set again. Returns its row or None.
    reference: the key evaluation_ranges.json uses for that keypoint file (NIA_..._REALnn_F / OWN_...)."""
    with lock:
        rows = [r for r in read_range() if r["video"] != video]
        row = None
        if redo:
            kp = keypoint_source(video)
            row = {"video": video, "keypoint": kp, "reference": Path(kp).stem if kp else "", "frame": str(frame),
                   "note": note, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            rows.append(row)
        with open(range_path(), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=RANGE_FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: r["video"]))
        return row


def range_record(video):
    """NIA review video <word>/REALnn.mp4 -> its keypoint record (frame numbers only), or None."""
    kp = keypoint_source(video)
    if not kp.startswith("data/keypoint/"):
        return None
    folder = ROOT / kp
    prefix = folder.name + "_"
    ids = sorted(int(f.name[len(prefix):-len("_keypoints.json")]) for f in folder.glob(prefix + "*_keypoints.json"))
    if not ids:
        return None
    return {"source": kp, "frames": [{"frame": i} for i in ids]}


def own_reference(video):
    """Own recording with keypoints -> (word, clip record, reference path), else None. The path may not exist yet:
    the clip was not added with add_reference.py."""
    from tools.ksl import add_reference as ar
    path = resolve(state["root"], video)
    try:
        rel = path.relative_to(OWN_ROOT.resolve())
    except (AttributeError, ValueError):
        return None
    word, kp = rel.parts[0], OWN_KEYPOINTS / rel.with_suffix(".json")
    if not kp.is_file() or word not in ar.rd.WORDS + tuple(ar.rd.PART_WORDS):
        return None
    folder = ar.rd.OWN_REF_ROOT / f"kr_{word}"
    source = f'"source":{json.dumps(path.stem)}'
    target = next((p for p in sorted(folder.glob("OWN_*.json"))                # added with --signer: other name
                   if source in p.read_text(encoding="utf-8")[:400]), None)
    return word, json.loads(kp.read_text(encoding="utf-8")), target or folder / f"{ar.reference_name(word, path.stem)}.json"


def own_range_info(video, n):
    """range_info of an own recording (video frame = keypoint frame). label: the Segmenter's interval."""
    from tools.ksl import add_reference as ar
    own = own_reference(video)
    if own is None or not own[1]["frames"]:
        return None
    _, record, target = own
    ids = [f["frame"] for f in record["frames"]]
    entry = read_ranges().get(target.stem)
    auto = ar.rd.segment(record)
    return {"reference": target.stem, "kp_frames": list(range(n)), "label": auto,
            "current": (entry["start_frame"], entry["end_frame"]) if entry else auto,
            "limit": (min(ids), max(ids)), "overridden": entry is not None, "own": True, "template": target.is_file()}


def cut_own_reference(video, bounds):
    """Cut an own recording's reference again (bounds None: the Segmenter's interval). Not added yet: only checked."""
    from tools.ksl import add_reference as ar
    _, record, target = own_reference(video)
    ref = ar.slim(record, Path(video).stem, bounds)
    if ref is None or not any(f.get("left_hand") or f.get("right_hand") for f in ref["frames"]):
        raise ValueError("이 구간에는 손 키포인트가 없어서 정답 템플릿으로 쓸 수 없어요.")
    if target.is_file():
        target.write_text(json.dumps(ref, separators=(",", ":")), encoding="utf-8")


def range_info(video, n):
    """Evaluation range of a NIA review video or an own recording (own_range_info), in keypoint frame numbers:
    kp_frames: keypoint frame shown at each video frame (as render_face_review.py samples them),
    current: range in use now (label + evaluation_ranges.json), label: range from data/morpheme (None: no label),
    limit: what evaluation_ranges.json may hold (the whole clip, also outside the label), overridden: has an entry."""
    from tools.ksl import evaluate_wrist as ew
    record = range_record(video)
    if record is None:
        return own_range_info(video, n)
    ids = [f["frame"] for f in record["frames"]]
    source = Path(record["source"])
    annotation = ROOT / "data/morpheme" / Path(*source.parts[2:]).with_name(f"{source.name}_morpheme.json")
    fps = REVIEW_FPS
    if annotation.is_file():
        fps = (ids[-1] + 1) / json.loads(annotation.read_text(encoding="utf-8-sig"))["metaData"]["duration"]
    kp_frames = [ids[max(0, bisect.bisect_right(ids, step / REVIEW_FPS * fps) - 1)] for step in range(n)]
    label = ew.annotated_reference_range(record, use_overrides=False)
    try:
        current = ew.annotated_reference_range(record)
    except ValueError:                                           # a broken entry: show the label range
        current = label
    settings = read_ranges()
    return {"reference": source.name, "kp_frames": kp_frames, "current": current, "label": label,
            "limit": (ids[0], ids[-1]), "overridden": source.name in settings}


def check_nia_range(video, bounds):
    """Refuse a range the recognizer could not load as a reference (no hand in it; 이름 무엇: one word cut off)."""
    from tools.ksl import evaluate_wrist as ew
    source = Path(keypoint_source(video))
    path = ROOT / "output/keypoints" / source.parts[2] / f"{source.name}.json"
    if not path.is_file():
        return
    record = ew.read_record(path)
    if not any(f.get("left_hand") or f.get("right_hand") for f in ew.frames_in_range(record, bounds)[2]):
        raise ValueError("이 구간에는 손 키포인트가 없어서 정답으로 쓸 수 없어요.")
    if source.parts[2] == "kr_what_name":
        first, second = (ew.annotated_morpheme_range(record, i) for i in (0, 1))
        if bounds[0] >= first[1] - 1 or bounds[1] <= second[0] + 1:
            raise ValueError(f"이름({first[0]}~{first[1]})과 무엇({second[0]}~{second[1]})이 모두 들어가야 해요.")


def read_ranges():
    from tools.ksl import evaluate_wrist as ew
    if not ew.RANGE_SETTINGS.is_file():
        return {}
    return json.loads(ew.RANGE_SETTINGS.read_text(encoding="utf-8-sig"))


def write_ranges(settings):
    """evaluation_ranges.json in its own layout: one reference per line, existing order kept."""
    from tools.ksl import evaluate_wrist as ew
    body = ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in settings.items())
    with open(ew.RANGE_SETTINGS, "w", encoding="utf-8", newline="\r\n") as f:
        f.write("{\n" + body + "\n}\n")


def set_eval_range(video, start=None, end=None, reset=False):
    """Save (or with reset remove) the evaluation range of a video, in keypoint frame numbers.
    Own recording: its reference is cut again to that range.
    start / end None: keep the current one. Returns the new range_info (without kp_frames)."""
    n = len(video_data(video)["frames"])                      # before the lock: video_data takes it too
    with lock:
        info = range_info(video, n)
        if info is None:
            raise ValueError("이 영상은 구간을 정할 수 없어요 (키포인트가 없거나 비교 영상이에요).")
        settings = read_ranges()
        bounds = None
        if reset:
            settings.pop(info["reference"], None)
        else:
            cur = info["current"] or info["limit"]
            lo, hi = info["limit"]
            a, b = cur[0] if start is None else int(start), cur[1] if end is None else int(end)
            if not a < b:
                raise ValueError(f"시작({a})이 끝({b})보다 앞이어야 해요.")
            if a < lo or b > hi:
                raise ValueError(f"영상 {lo}~{hi} 안에서만 정할 수 있어요 (지금 {a}~{b}).")
            bounds = (a, b)
            settings[info["reference"]] = {"start_frame": a, "end_frame": b}
        if info.get("own"):                                       # first: a refused range is not saved
            cut_own_reference(video, bounds)
        elif bounds:
            check_nia_range(video, bounds)
        write_ranges(settings)
        info = range_info(video, n)
        info.pop("kp_frames")
        return info


def marks_path():
    return state["root"] / "frame_marks.csv"


def read_marks():
    path = marks_path()
    if not path.is_file():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_marks(rows):
    with open(marks_path(), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MARK_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["video"], int(r["frame"]))))


def set_mark(video, frame, note, fps, remove=False):
    """Add / replace (or remove) the mark of one video frame. Returns that video's marks."""
    with lock:
        rows = [r for r in read_marks() if not (r["video"] == video and int(r["frame"]) == frame)]
        if not remove:
            rows.append({"video": video, "frame": str(frame), "seconds": f"{frame / fps:.2f}", "note": note,
                         "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        write_marks(rows)
        return [r for r in rows if r["video"] == video]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype, cache_ok=False):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600" if cache_ok else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def js(self, obj, code=200):
        self.send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
            if url.path == "/api/videos":
                files = videos(state["root"], state["signers"])
                if not files and (references := own_json_files()):
                    return self.js({"root": str(REFERENCES), "run": state["run"], "videos": list(references), "own": True})
                return self.js({"root": str(state["root"]), "run": state["run"],
                                "videos": files,
                                "bad": {r["video"]: r["note"] for r in read_bad()},
                                "range": {r["video"]: r["note"] for r in read_range()}})
            if url.path == "/api/info":
                d = video_data(q["v"])
                if q["v"].endswith(".json"):
                    return self.js({"n": len(d["frames"]), "fps": d["fps"], "w": d["w"], "h": d["h"],
                                    "marks": [], "has_video": False, "frame_ids": [f["frame"] for f in d["own"]]})
                marks = [r for r in read_marks() if r["video"] == q["v"]]
                bad = next((r for r in read_bad() if r["video"] == q["v"]), None)
                return self.js({"n": len(d["frames"]), "fps": d["fps"], "w": d["w"], "h": d["h"], "marks": marks,
                                "has_video": d["video_frames"] is not None,
                                "bad": bad, "keypoint": keypoint_source(q["v"]),
                                "range": next((r for r in read_range() if r["video"] == q["v"]), None),
                                "eval": range_info(q["v"], len(d["frames"]))})
            if url.path == "/frame":
                d = video_data(q["v"])
                i = int(q["i"])
                frames = d["video_frames"] if q.get("bg") == "1" and d["video_frames"] else d["frames"]
                if 0 <= i < len(frames):
                    body = frames[i]
                    frame = None
                    mode = q.get("filter")
                    if mode in ("mean", "euro") and "own" in d:
                        with lock:
                            if mode not in d:
                                d[mode] = smooth_hands(d["own"], d["fps"], mode)
                        frame = d[mode][i]
                        canvas = np.empty(d.get("source_shape", (d["h"], d["w"], 3)), np.uint8)
                        raw = d["own"][i] if q.get("overlay") == "1" else None
                        image = compose(canvas, frame, frame["frame"], original=raw)
                        body = cv2.imencode(".jpg", image)[1].tobytes()
                    if q.get("k") == "1":
                        body = numbered_frame(q["v"], i, body, d["fps"], frame)
                    return self.send(200, body, "image/jpeg", cache_ok=True)
        except (KeyError, ValueError, FileNotFoundError):
            pass
        except OSError as e:
            return self.js({"error": str(e)}, 500)
        self.send(404, b"not found", "text/plain")

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if urlparse(self.path).path == "/api/bad" and resolve(state["root"], body["video"]):
                return self.js({"bad": set_bad(body["video"], bool(body.get("bad")), str(body.get("note", "")))})
            if urlparse(self.path).path == "/api/range" and resolve(state["root"], body["video"]):
                return self.js({"range": set_range(body["video"], bool(body.get("redo")), int(body.get("frame", 0)),
                                                   str(body.get("note", "")))})
            if urlparse(self.path).path == "/api/eval" and resolve(state["root"], body["video"]):
                return self.js(set_eval_range(body["video"], body.get("start"), body.get("end"), bool(body.get("reset"))))
            if urlparse(self.path).path == "/api/mark" and resolve(state["root"], body["video"]):
                fps = video_data(body["video"])["fps"]
                return self.js(set_mark(body["video"], int(body["frame"]), str(body.get("note", "")), fps,
                                        bool(body.get("remove"))))
            self.js({"error": "not found"}, 404)
        except PermissionError:
            self.js({"error": "frame_marks.csv / bad_files.csv / range_redo.csv / evaluation_ranges.json이 다른 프로그램(Excel 등)에서 열려 있어요. 닫고 다시 해 주세요."}, 409)
        except (KeyError, ValueError, TypeError) as e:
            self.js({"error": str(e)}, 400)


PAGE = r"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>프레임 단위 확인</title>
<style>
body{margin:0;font-family:"Malgun Gothic",system-ui,sans-serif;background:#16141d;color:#e8e4f0;display:flex;height:100vh}
#side{width:270px;overflow:auto;border-right:1px solid #2c2838;padding:8px;font-size:13px;flex:none}
#side .dir{color:#9a93ad;margin:10px 4px 4px;font-weight:700}
#side a{display:flex;align-items:center;gap:2px;padding:4px 8px;border-radius:6px;color:#d8d2e6;text-decoration:none;cursor:pointer}
#side a.on{background:#3b3550;color:#fff}#side a .n{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#side a .m{color:#ffb22c;flex:none;margin-left:4px}#side a .x,#side a .e{flex:none}#side a .x{color:#ff5b6e;font-weight:700;margin-left:4px}
#side a .e{color:#5bc8ff;font-weight:700;margin-left:4px}
#rangebox{display:none;background:#123a52;color:#cdeeff;border:1px solid #5bc8ff;border-radius:6px;padding:4px 10px}
#evalbox{color:#9be6a8}#evalbox b{color:#c8ffd0}
#slider{accent-color:#6fd88a}
#badbox{display:none;background:#5a1622;color:#ffd0d6;border:1px solid #ff5b6e;border-radius:6px;padding:4px 10px}
#main{flex:1;display:flex;flex-direction:column;min-width:0;padding:10px;gap:8px}
#view{flex:1;display:flex;align-items:center;justify-content:center;min-height:0;background:#0d0c12;border-radius:8px}
#img{max-width:100%;max-height:100%;image-rendering:auto}
#bar{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
button,select,input{font:inherit;background:#2a2638;color:#eee;border:1px solid #3d3850;border-radius:6px;padding:5px 10px}
button:hover{background:#3a3550}#slider{flex:1;min-width:200px}
#pos{font-variant-numeric:tabular-nums;min-width:230px}
#note{flex:1;min-width:160px}#marks{font-size:13px;max-height:110px;overflow:auto}
#marks span{display:inline-block;margin:2px 6px 2px 0;padding:2px 8px;border-radius:10px;background:#4a3a14;color:#ffd27a;cursor:pointer}
#marks span.on{outline:2px solid #ffb22c}
.mk{color:#ffb22c;font-weight:700}.help{color:#8c859f;font-size:12px}#err{color:#ff7b8c}
</style></head><body>
<div id="side"></div>
<div id="main">
 <div id="bar"><b id="title">영상을 고르세요</b><span id="badbox"></span><span id="rangebox"></span><span id="evalbox"></span><span id="err"></span></div>
 <div id="view"><img id="img" alt=""></div>
 <div id="bar">
  <button onclick="seek(0)">⏮</button><button onclick="step(-10)">-10</button><button onclick="step(-1)">◀</button>
  <button id="play" onclick="toggle()">▶ 재생</button>
  <button onclick="step(1)">▶</button><button onclick="step(10)">+10</button><button onclick="seek(n-1)">⏭</button>
  <select id="speed"><option value="0.25">0.25배</option><option value="0.5">0.5배</option><option value="1" selected>1배</option></select>
  <input id="slider" type="range" min="0" value="0" oninput="pause();seek(+this.value)">
  <span id="pos">-</span>
 </div>
 <div id="bar">
  <input id="note" placeholder="메모 (예: 오른손 엄지 튐)" onkeydown="if(event.key==='Enter'){event.preventDefault();mark();this.blur()}else if(event.key==='Escape')this.blur()">
  <button onclick="mark()">M 이 프레임 표시</button><button onclick="unmark()">표시 지우기</button>
  <button onclick="toggleBad()">R 이 JSON 이상함 표시 / 해제</button>
  <button onclick="toggleRange()">E 구간 재지정 필요 / 해제</button>
  <span id="evalctl" style="display:none"><button onclick="setEval('start')">[ 여기서 시작</button><button onclick="setEval('end')">] 여기서 끝</button><button onclick="resetEval()">구간 원래대로</button></span>
  <button id="kbtn" onclick="toggleNumbers()">K 번호 표시</button>
  <span id="filters" hidden>
    <button onclick="selectFilter('')" data-filter="">원본</button>
    <button onclick="selectFilter('mean')" data-filter="mean">가중평균</button>
    <button onclick="selectFilter('euro')" data-filter="euro">One Euro</button>
    <button onclick="compareOriginal()" id="overlay">P 원본 겹치기</button>
  </span>
  <button id="vbtn" onclick="toggleVideo()" style="display:none">T 영상 보기</button>
 </div>
 <div id="marks"></div>
 <div class="help">← → 또는 A D 1프레임 (Shift 10) · Space 재생 · Home/End · ↑ ↓ 영상 이동 · M 프레임 표시 · [ ] Evaluation 구간 시작/끝 (evaluation_ranges.json에 저장) · T 영상 보기/숨기기 (직접 찍은 영상) · R 이 영상의 JSON 전체 이상함 · E Evaluation 구간 재지정 필요 (R·E 모두 메모 칸 = 이유, 메모 후 Esc → R/E) · 표시는 frame_marks.csv / bad_files.csv / range_redo.csv에 저장</div>
</div>
<script>
let run='',showNumbers=false,showVideo=false,hasVideo=false,list=[],cur=null,n=0,fps=30,fi=0,timer=null,imgs=[],marks=[],counts={},badMap={},curBad=null,curKp='',rangeMap={},curRange=null,ev=null;
const $=id=>document.getElementById(id);
async function init(){
  const r=await (await fetch('/api/videos')).json();list=r.videos;badMap=r.bad||{};rangeMap=r.range||{};run=r.run;
  ownMode=Boolean(r.own);
  if(ownMode){
    $('title').textContent='JSON을 고르세요';
    const bar=$('note').parentElement;
    for(const control of bar.children)if(!['kbtn','filters'].includes(control.id))control.hidden=true;
    document.querySelector('.help').textContent='← → 프레임 이동 · Shift 10프레임 · Space 재생 · Home/End · ↑ ↓ 파일 이동 · K 번호 표시';
    for(const v of list){
      const link=document.createElement('a');
      link.dataset.v=v;
      link.textContent=v.replace(/\.json$/,'');
      link.onclick=()=>open_(v);
      $('side').append(link);
    }
    if(list.length)open_(list[0]);
    else $('err').textContent='OWN JSON 파일이 없습니다.';
    return;
  }
  let html='',dir=null;
  for(const v of list){const d=v.includes('/')?v.slice(0,v.lastIndexOf('/')):'비교 영상';
    if(d!==dir){html+=`<div class="dir">${d}</div>`;dir=d}
    html+=`<a data-v="${v}" title="${v}" onclick="open_('${v}')"><span class="n">${label(v)}</span><span class="x">${v in badMap?'✖':''}</span><span class="e">${v in rangeMap?'⟷':''}</span><span class="m"></span></a>`}
  $('side').innerHTML=html||'<p>영상이 없습니다: '+r.root+'</p>';
  if(list.length)open_(list[0]);
}
function label(v){   // file name without what the folder already says: hello/normal/hello_normal_REAL21_20261223_152211.mp4 -> REAL21 12-23 15:22:11
  const parts=v.split('/');let f=parts.pop().replace(/\.mp4$/i,'');
  const pre=parts.join('_')+'_';if(parts.length&&f.startsWith(pre))f=f.slice(pre.length);
  return f.replace(/(?:^|_)\d{4}(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})$/,(m,mo,d,h,mi,se)=>(m.startsWith('_')?' ':'')+`${mo}-${d} ${h}:${mi}:${se}`)}
async function open_(v){
  pause();cur=v;$('err').textContent='';$('title').textContent=v+' (불러오는 중...)';
  document.querySelectorAll('#side a').forEach(a=>a.classList.toggle('on',a.dataset.v===v));
  const res=await fetch('/api/info?v='+encodeURIComponent(v));const d=await res.json();
  if(d.error||!res.ok){$('err').textContent=d.error||'열 수 없음';return}
  if(cur!==v)return;
  frameIds=d.frame_ids;
  n=d.n;fps=d.fps;marks=d.marks;curBad=d.bad;curKp=d.keypoint||'';curRange=d.range;ev=d.eval;showBad();showRange();$('slider').max=n-1;$('title').textContent=`${v}  (${d.w}×${d.h}, ${fps.toFixed(1)} fps, ${n}프레임)`;
  hasVideo=d.has_video;activeFilter='';overlay=false;$('filters').hidden=!(ownMode||hasVideo);
  loadImgs();showMode();$('evalctl').style.display=ev?'':'none';
  seek(0);showMarks();
}
let activeFilter='',overlay=false;
function selectFilter(mode){
  if(!n||$('filters').hidden)return;
  pause();
  showVideo=false;
  activeFilter=mode;
  if(!mode)overlay=false;
  loadImgs();showMode();seek(fi);
}
function compareOriginal(){
  if(!activeFilter)return;
  overlay=!overlay;
  loadImgs();showMode();seek(fi);
}
function loadImgs(){const bg=hasVideo&&showVideo&&!activeFilter?1:0;   // preload the frames of the current view
  imgs=[];for(let i=0;i<n;i++){const im=new Image();im.src=`/frame?v=${encodeURIComponent(cur)}&i=${i}&bg=${bg}&k=${showNumbers?1:0}&run=${run}&filter=${activeFilter}&overlay=${+overlay}`;imgs.push(im)}}
function showMode(){const b=$('vbtn');b.style.display=hasVideo&&!activeFilter?'':'none';
  for(const button of $('filters').querySelectorAll('button')){
    const selected=button.id==='overlay'?overlay:button.dataset.filter===activeFilter;
    button.setAttribute('aria-pressed',selected);
    button.style.outline=selected?'2px solid #5bc8ff':'';
  }
  $('overlay').disabled=!activeFilter;
  $('overlay').textContent=overlay?'P 원본 숨기기 (노란색)':'P 원본 겹치기';
  $('overlay').style.color=overlay?'#ffe100':'';
  b.textContent=showVideo?'T 영상 숨기기 (키포인트만)':'T 영상 보기 (키포인트 아래)'}
function toggleNumbers(){showNumbers=!showNumbers;$('kbtn').textContent=showNumbers?'K 번호 숨기기':'K 번호 표시';if(cur&&n){loadImgs();seek(fi)}}
function toggleVideo(){if(!hasVideo||activeFilter)return;showVideo=!showVideo;loadImgs();showMode();seek(fi)}
function seek(i){if(!cur)return;fi=Math.max(0,Math.min(n-1,i));$('img').src=imgs[fi].src;$('slider').value=fi;
  if(ownMode){
    $('pos').textContent=`키포인트 프레임 ${frameIds[fi]} · ${fi+1} / ${n} · ${((frameIds[fi]-frameIds[0])/fps).toFixed(2)}s`;
    return;
  }
  const m=marks.find(r=>+r.frame===fi);
  $('pos').innerHTML=`영상 프레임 <b>${fi}</b> / ${n-1} · ${(fi/fps).toFixed(2)}s`+(ev?` · 키포인트 프레임 <b>${ev.kp_frames[fi]}</b>`:'')+(m?` <span class="mk">● 표시됨</span>`:'');
  showEval();
  $('note').value=m?m.note:'';document.querySelectorAll('#marks span').forEach(s=>s.classList.toggle('on',+s.dataset.f===fi))}
function step(d){pause();seek(fi+d)}
function play(){if(timer||!cur)return;$('play').textContent='❚❚ 멈춤';
  timer=setInterval(()=>{if(fi>=n-1){pause();return}seek(fi+1)},1000/(fps*+$('speed').value))}
function pause(){clearInterval(timer);timer=null;$('play').textContent='▶ 재생'}
function toggle(){timer?pause():play()}
async function post(body){const r=await fetch('/api/mark',{method:'POST',body:JSON.stringify(body)});const d=await r.json();
  if(!r.ok){$('err').textContent=d.error;return}marks=d;showMarks();seek(fi)}
function mark(){if(cur)post({video:cur,frame:fi,note:$('note').value})}
function unmark(){if(cur)post({video:cur,frame:fi,remove:true})}
function showMarks(){
  $('marks').innerHTML=marks.length?'표시한 프레임: '+marks.map(r=>`<span data-f="${r.frame}" onclick="pause();seek(${r.frame})" title="${(r.note||'').replace(/"/g,'&quot;')}">${r.frame}${r.note?' · '+r.note:''}</span>`).join(''):'';
  const a=document.querySelector(`#side a[data-v="${cur}"] .m`);if(a)a.textContent=marks.length?'●'+marks.length:'';
}
function showBad(){const b=$('badbox');
  if(curBad){b.style.display='inline-block';b.textContent='✖ 이상한 JSON'+(curBad.note?' · '+curBad.note:'')+(curKp?'  ('+curKp+')':'')}
  else b.style.display='none';
  const a=document.querySelector(`#side a[data-v="${cur}"] .x`);if(a)a.textContent=curBad?'✖':''}
async function toggleBad(){if(!cur)return;
  const r=await fetch('/api/bad',{method:'POST',body:JSON.stringify({video:cur,bad:!curBad,note:$('note').value})});const d=await r.json();
  if(!r.ok){$('err').textContent=d.error;return}curBad=d.bad;if(curBad)badMap[cur]=curBad.note;else delete badMap[cur];showBad()}
function showRange(){const b=$('rangebox');
  if(curRange){b.style.display='inline-block';b.textContent='⟷ 구간 재지정 필요 (프레임 '+curRange.frame+')'+(curRange.note?' · '+curRange.note:'')}
  else b.style.display='none';
  const a=document.querySelector(`#side a[data-v="${cur}"] .e`);if(a)a.textContent=curRange?'⟷':''}
async function toggleRange(){if(!cur)return;
  const r=await fetch('/api/range',{method:'POST',body:JSON.stringify({video:cur,redo:!curRange,frame:fi,note:$('note').value})});const d=await r.json();
  if(!r.ok){$('err').textContent=d.error;return}curRange=d.range;if(curRange)rangeMap[cur]=curRange.note;else delete rangeMap[cur];showRange()}
function showEval(){const b=$('evalbox');if(!ev){b.textContent='';$('slider').style.background='';return}
  const c=ev.current,k=ev.kp_frames[fi],inR=c&&c[0]<=k&&k<=c[1];
  b.innerHTML=c?`Evaluation <b>${c[0]}~${c[1]}</b>${ev.overridden?' (직접 지정)':ev.own?' (자동)':' (라벨)'} ${ev.overridden&&ev.label?` · ${ev.own?'자동':'라벨'} ${ev.label[0]}~${ev.label[1]}`:''} · 지정 가능 ${ev.limit[0]}~${ev.limit[1]} · 지금 ${inR?'<b>구간 안</b>':'구간 밖'}${ev.own&&!ev.template?' · 아직 정답 템플릿에 없음':''}`:'Evaluation 구간 없음 · [ ]로 지정';
  if(c){const first=ev.kp_frames.findIndex(x=>x>=c[0]),last=ev.kp_frames.reduce((a,x,i)=>x<=c[1]?i:a,-1);   // range on the slider
    const p=i=>(i/Math.max(n-1,1)*100).toFixed(2)+'%';
    $('slider').style.background=first>=0&&last>=first?`linear-gradient(90deg,#2a2638 ${p(first)},#2f6b3d ${p(first)},#2f6b3d ${p(last)},#2a2638 ${p(last)})`:''}}
async function postEval(body){const r=await fetch('/api/eval',{method:'POST',body:JSON.stringify({video:cur,...body})});const d=await r.json();
  if(!r.ok){$('err').textContent=d.error;return}$('err').textContent='';Object.assign(ev,d);showEval()}
function setEval(which){if(cur&&ev)postEval({[which]:ev.kp_frames[fi]})}
function resetEval(){if(cur&&ev&&confirm(`이 영상의 evaluation_ranges.json 줄을 지우고 ${ev.own?'자동으로 찾은':'라벨'} 구간으로 되돌릴까요?`))postEval({reset:true})}
function nav(d){const i=list.indexOf(cur)+d;if(i>=0&&i<list.length)open_(list[i])}
document.addEventListener('keydown',e=>{
  if(ownMode && ['KeyM','KeyR','KeyE','BracketLeft','BracketRight'].includes(e.code))return;
  if(e.target.tagName==='INPUT'&&e.target.type!=='range')return;const k=e.code;
  if(k==='Space'){e.preventDefault();toggle()}
  else if(['ArrowRight','ArrowLeft','KeyD','KeyA'].includes(k)&&!e.ctrlKey&&!e.metaKey&&!e.altKey){e.preventDefault();step((k==='ArrowRight'||k==='KeyD'?1:-1)*(e.shiftKey?10:1))}
  else if(k==='ArrowDown'){e.preventDefault();nav(1)}else if(k==='ArrowUp'){e.preventDefault();nav(-1)}
  else if(k==='Home'){e.preventDefault();step(-n)}else if(k==='End'){e.preventDefault();step(n)}
  else if(k==='KeyM'){e.preventDefault();pause();$('note').focus()}
  else if(k==='KeyR'){e.preventDefault();toggleBad()}
  else if(k==='KeyE'){e.preventDefault();toggleRange()}
  else if(e.key==='['){e.preventDefault();setEval('start')}else if(e.key===']'){e.preventDefault();setEval('end')}
  else if(k==='KeyP'&&!e.ctrlKey&&!e.metaKey&&!e.altKey){e.preventDefault();if(!e.repeat)compareOriginal()}
  else if(k==='KeyK'){e.preventDefault();if(!e.repeat)toggleNumbers()}
  else if(k==='KeyT'){e.preventDefault();toggleVideo()}});
let ownMode=false;
let frameIds=[];
init();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description="확인용 영상을 프레임 단위로 보기")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="영상 폴더 (기본: output/check/face_anchor_review_all)")
    ap.add_argument("--own", action="store_true", help="직접 찍은 영상 (data/example) + 추출한 키포인트")
    ap.add_argument("--signer", nargs="+", help="이 수어자 영상만, 예: --signer 19 21 22 23")
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")
    root = OWN_ROOT if a.own else a.root if a.root.is_absolute() else ROOT / a.root
    if a.signer:
        from tools.ksl.add_reference import signer_id
        state["signers"] = [signer_id(s) for s in a.signer]
    if not root.is_dir() and not own_json_files():
        raise SystemExit(f"폴더가 없습니다: {root} (먼저 tools/ksl/render_face_review.py 실행)")
    state["root"] = root.resolve()
    os.chdir(ROOT)
    try:
        srv = Server(("127.0.0.1", a.port), Handler)
    except OSError:
        raise SystemExit(f"포트 {a.port}을(를) 이미 다른 프로그램이 쓰고 있어요. 예전에 켠 frame_review가 있으면 그 창에서 "
                         f"Ctrl+C로 끄거나, --port 8768처럼 다른 포트로 실행하세요.")
    url = f"http://127.0.0.1:{a.port}/"
    count = len(videos(state["root"], state["signers"]))
    print(f"프레임 단위 확인: {url}   ({count}개 영상, {state['root']})  Ctrl+C로 종료", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
