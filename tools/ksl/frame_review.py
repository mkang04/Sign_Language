"""브라우저에서 확인용 영상(기본: render_face_review.py 결과)을 한 프레임씩 넘겨 보고, 이상한 프레임에 표시를 남긴다.

ASL trim_review.py처럼 서버가 영상을 프레임별 JPEG로 풀어서 보내므로, 코덱(mp4v / H.264)과 상관없이 정확히 한
프레임씩 볼 수 있다. 영상과 키포인트는 바꾸지 않는다.

사용법 (어디서 실행해도 됨; 경로는 프로젝트 루트 기준):
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py                      # http://127.0.0.1:8767 열림
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py --root output/check/face_anchor_review
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py --own                  # 직접 찍은 영상 (data/example)
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py --own --signer 19 21    # 그 수어자 영상만
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py --port 8800 --no-browser
    Ctrl+C로 종료.

키:  ← →  1프레임 (Shift: 10프레임)   Space  재생 / 멈춤   Home End  처음 / 끝
     ↑ ↓  이전 / 다음 영상             M  이 프레임 표시 (메모와 함께) / 표시 지우기
     R    이 영상의 키포인트 JSON 전체를 "이상함"으로 표시 / 다시 누르면 해제 (메모 칸 내용이 이유로 저장)
     K    양손 확대 화면의 관절 번호 (0~20) 표시 / 숨기기
     T    (--own) 원본 영상을 키포인트 아래에 보이기 / 숨기기. 처음에는 키포인트만 보인다
영상 속 "frame N" 글자는 원본 키포인트 프레임 번호이고, 화면 아래 "영상 프레임"은 이 영상의 프레임 번호다.
표시는 <root>/frame_marks.csv 에 바로 저장된다: video, frame (영상 프레임, 0부터), seconds, note, time.
R 표시는 <root>/bad_files.csv: video, keypoint (그 영상의 키포인트 JSON / 폴더, 프로젝트 기준), note, time.

--own (data/example, ksl_capture.py로 찍은 원본 영상): 그 영상의 키포인트(extract_examples.py 결과,
output/example_evaluate/keypoint/<word>/<class>/<video>.json)가 있으면 몸·손 점을 그리고 오른쪽에 왼손 /
오른손 확대를 붙인다. 처음에는 점만 어두운 바탕에 보이고, T를 누르면 원본 영상이 점 아래에 깔린다 (파랑 = 수어자 왼손, 빨강 = 수어자 오른손, 앱과 같은 색). 키포인트가 없으면 원본만 보인다.
여기서는 영상 프레임 = 키포인트 프레임 번호다.
"""
import argparse
import bisect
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


def hand_zoom(points, color, size, label):
    """One hand enlarged to fill its box (the box follows the hand), 'no hand' if it was not found."""
    w, h = size
    tile = np.full((h, w, 3), 26, np.uint8)
    pts = [p for p in (points or []) if p is not None]
    if pts:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        scale = min((w - 40) / max(max(xs) - min(xs), 1), (h - 60) / max(max(ys) - min(ys), 1))
        ox = w / 2 - (min(xs) + max(xs)) / 2 * scale
        oy = (h + 20) / 2 - (min(ys) + max(ys)) / 2 * scale
        _line(tile, points, HAND, color, scale, ox, oy, 2)
    else:
        cv2.putText(tile, "no hand", (16, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (90, 90, 230), 2, cv2.LINE_AA)
    cv2.putText(tile, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return tile


def compose(img, frame, index, show_video=False):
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
            _line(view, frame.get(hand), HAND, color, scale)
        half = (VIEW_H - 40) // 2
        panel[0:half] = hand_zoom(frame.get("left_hand"), COLORS["left_hand"], (PANEL_W, half), "LEFT hand")
        panel[half:2 * half] = hand_zoom(frame.get("right_hand"), COLORS["right_hand"], (PANEL_W, half), "RIGHT hand")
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
    return {"fps": fps, "w": w, "h": h, "frames": frames, "video_frames": videos_ or None}


def video_data(video):
    with lock:
        if video in cache:
            cache.move_to_end(video)
            return cache[video]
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


def numbered_frame(video, index, jpeg, fps):
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    path = resolve(state["root"], video)
    own = keypoints_for(path)
    if own is not None:
        frame = own.get(index, {})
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
                return self.js({"root": str(state["root"]), "run": state["run"],
                                "videos": videos(state["root"], state["signers"]),
                                "bad": {r["video"]: r["note"] for r in read_bad()}})
            if url.path == "/api/info":
                d = video_data(q["v"])
                marks = [r for r in read_marks() if r["video"] == q["v"]]
                bad = next((r for r in read_bad() if r["video"] == q["v"]), None)
                return self.js({"n": len(d["frames"]), "fps": d["fps"], "w": d["w"], "h": d["h"], "marks": marks,
                                "has_video": d["video_frames"] is not None,
                                "bad": bad, "keypoint": keypoint_source(q["v"])})
            if url.path == "/frame":
                d = video_data(q["v"])
                i = int(q["i"])
                frames = d["video_frames"] if q.get("bg") == "1" and d["video_frames"] else d["frames"]
                if 0 <= i < len(frames):
                    body = numbered_frame(q["v"], i, frames[i], d["fps"]) if q.get("k") == "1" else frames[i]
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
            if urlparse(self.path).path == "/api/mark" and resolve(state["root"], body["video"]):
                fps = video_data(body["video"])["fps"]
                return self.js(set_mark(body["video"], int(body["frame"]), str(body.get("note", "")), fps,
                                        bool(body.get("remove"))))
            self.js({"error": "not found"}, 404)
        except PermissionError:
            self.js({"error": "frame_marks.csv / bad_files.csv가 다른 프로그램(Excel 등)에서 열려 있어요. 닫고 다시 해 주세요."}, 409)
        except (KeyError, ValueError, TypeError) as e:
            self.js({"error": str(e)}, 400)


PAGE = r"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>프레임 단위 확인</title>
<style>
body{margin:0;font-family:"Malgun Gothic",system-ui,sans-serif;background:#16141d;color:#e8e4f0;display:flex;height:100vh}
#side{width:270px;overflow:auto;border-right:1px solid #2c2838;padding:8px;font-size:13px;flex:none}
#side .dir{color:#9a93ad;margin:10px 4px 4px;font-weight:700}
#side a{display:block;padding:4px 8px;border-radius:6px;color:#d8d2e6;text-decoration:none;cursor:pointer}
#side a.on{background:#3b3550;color:#fff}#side a .m{color:#ffb22c;float:right}#side a .x{color:#ff5b6e;font-weight:700;margin-left:4px}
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
 <div id="bar"><b id="title">영상을 고르세요</b><span id="badbox"></span><span id="err"></span></div>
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
  <button id="kbtn" onclick="toggleNumbers()">K 번호 표시</button>
  <button id="vbtn" onclick="toggleVideo()" style="display:none">T 영상 보기</button>
 </div>
 <div id="marks"></div>
 <div class="help">← → 1프레임 (Shift 10) · Space 재생 · Home/End · ↑ ↓ 영상 이동 · M 프레임 표시 · T 영상 보기/숨기기 (직접 찍은 영상) · R 이 영상의 JSON 전체 이상함 (메모 칸 = 이유, 메모 후 Esc → R) · 표시는 frame_marks.csv / bad_files.csv에 저장</div>
</div>
<script>
let run='',showNumbers=false,showVideo=false,hasVideo=false,list=[],cur=null,n=0,fps=30,fi=0,timer=null,imgs=[],marks=[],counts={},badMap={},curBad=null,curKp='';
const $=id=>document.getElementById(id);
async function init(){
  const r=await (await fetch('/api/videos')).json();list=r.videos;badMap=r.bad||{};run=r.run;
  let html='',dir=null;
  for(const v of list){const d=v.includes('/')?v.slice(0,v.lastIndexOf('/')):'비교 영상';
    if(d!==dir){html+=`<div class="dir">${d}</div>`;dir=d}
    html+=`<a data-v="${v}" onclick="open_('${v}')">${v.split('/').pop()}<span class="x">${v in badMap?'✖':''}</span><span class="m"></span></a>`}
  $('side').innerHTML=html||'<p>영상이 없습니다: '+r.root+'</p>';
  if(list.length)open_(list[0]);
}
async function open_(v){
  pause();cur=v;$('err').textContent='';$('title').textContent=v+' (불러오는 중...)';
  document.querySelectorAll('#side a').forEach(a=>a.classList.toggle('on',a.dataset.v===v));
  const res=await fetch('/api/info?v='+encodeURIComponent(v));const d=await res.json();
  if(d.error||!res.ok){$('err').textContent=d.error||'열 수 없음';return}
  if(cur!==v)return;
  n=d.n;fps=d.fps;marks=d.marks;curBad=d.bad;curKp=d.keypoint||'';showBad();$('slider').max=n-1;$('title').textContent=`${v}  (${d.w}×${d.h}, ${fps.toFixed(1)} fps, ${n}프레임)`;
  hasVideo=d.has_video;loadImgs();showMode();
  seek(0);showMarks();
}
function loadImgs(){const bg=hasVideo&&showVideo?1:0;   // preload the frames of the current view
  imgs=[];for(let i=0;i<n;i++){const im=new Image();im.src=`/frame?v=${encodeURIComponent(cur)}&i=${i}&bg=${bg}&k=${showNumbers?1:0}&run=${run}`;imgs.push(im)}}
function showMode(){const b=$('vbtn');b.style.display=hasVideo?'':'none';
  b.textContent=showVideo?'T 영상 숨기기 (키포인트만)':'T 영상 보기 (키포인트 아래)'}
function toggleNumbers(){showNumbers=!showNumbers;$('kbtn').textContent=showNumbers?'K 번호 숨기기':'K 번호 표시';if(cur&&n){loadImgs();seek(fi)}}
function toggleVideo(){if(!hasVideo)return;showVideo=!showVideo;loadImgs();showMode();seek(fi)}
function seek(i){if(!cur)return;fi=Math.max(0,Math.min(n-1,i));$('img').src=imgs[fi].src;$('slider').value=fi;
  const m=marks.find(r=>+r.frame===fi);
  $('pos').innerHTML=`영상 프레임 <b>${fi}</b> / ${n-1} · ${(fi/fps).toFixed(2)}s`+(m?` <span class="mk">● 표시됨</span>`:'');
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
function nav(d){const i=list.indexOf(cur)+d;if(i>=0&&i<list.length)open_(list[i])}
document.addEventListener('keydown',e=>{
  if(e.target.tagName==='INPUT'&&e.target.type!=='range')return;const k=e.code;
  if(k==='Space'){e.preventDefault();toggle()}
  else if(k==='ArrowRight'||k==='ArrowLeft'){e.preventDefault();step((k==='ArrowRight'?1:-1)*(e.shiftKey?10:1))}
  else if(k==='ArrowDown'){e.preventDefault();nav(1)}else if(k==='ArrowUp'){e.preventDefault();nav(-1)}
  else if(k==='Home'){e.preventDefault();step(-n)}else if(k==='End'){e.preventDefault();step(n)}
  else if(k==='KeyM'){e.preventDefault();pause();$('note').focus()}
  else if(k==='KeyR'){e.preventDefault();toggleBad()}
  else if(k==='KeyK'){e.preventDefault();if(!e.repeat)toggleNumbers()}
  else if(k==='KeyT'){e.preventDefault();toggleVideo()}});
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
    if not root.is_dir():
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
