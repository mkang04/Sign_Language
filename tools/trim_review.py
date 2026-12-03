"""Review every English clip in the browser and keep only the sign (+ a few frames of margin). Originals stay untouched.

For each clip: play it frame by frame with the keypoints drawn, set the start / end frame, and press 완료.
The cut clip and its keypoints are written right away to separate folders:

    original (read only)                       trimmed copy (written by this tool)
    data/video/en_<word>/<video>.mp4      ->   data/video_trim/en_<word>/<video>.mp4
    data/keypoint/en_<word>/<video>.json  ->   data/keypoint_trim/en_<word>/<video>.json

The trimmed keypoints are the original JSON's frames start..end (not re-extracted), so the values are exactly the
team's extraction; "frame" is renumbered from 0 and "trim" records the source and range.

Cut rule: start = MARGIN (5) frames before the motion starts; end = exactly where the sign ends, before the hands
drop (lowering the hands is the same for every word, so it is left out). The "motion" range is first .. last frame
where MediaPipe found a hand; the page shows the start margin against it, A sets start = motion start - MARGIN,
and E sets the end at the playhead.
Hands resting in view also count as detected, so check the motion markers by eye.

usage (from anywhere; paths are resolved from the project root):
    .venv\\Scripts\\python.exe tools\\trim_review.py                    # opens http://127.0.0.1:8766
    .venv\\Scripts\\python.exe tools\\trim_review.py --port 8800 --no-browser
    Stop with Ctrl+C. Keep data/trim_meta.csv closed in Excel while the tool runs (it rewrites the file).

data/trim_meta.csv (one row per clip, saved as you go):
    word, video, n, motion_start, motion_end, trim_start, trim_end (1-based, inclusive),
    status   todo (미검토) / done (완료: trimmed copy written) / hold (보류) / excluded (제외: no copy, old copy removed)
    note, saved ("done|start|end" last written to the trim folders)
    hand_gaps   frames inside the kept range where a hand drops out between two detections of that same hand,
                e.g. "R 33-35, 40 | L 51" (original 1-based frames). Only hands seen in >= GAP_MIN_SHARE of the kept
                frames are checked, so a resting hand flickering in and out does not count. Updated on every change.
    gap_frames, max_gap   total / longest dropout in frames
    gap_mark    "" = follow the automatic check, "yes" / "no" = set by the reviewer (G key)
    A clip "has hand gaps" when gap_mark is yes, or gap_mark is empty and gap_frames > 0.
"""
import argparse
import csv
import glob
import json
import os
import sys
import threading
import webbrowser
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from extract_all import load_splits  # noqa: E402
from keypoints import dominant_hand  # noqa: E402

META = "data/trim_meta.csv"
FIELDS = ["word", "video", "n", "motion_start", "motion_end", "trim_start", "trim_end", "status", "note", "saved",
          "hand_gaps", "gap_frames", "max_gap", "gap_mark"]
STATUSES = ("todo", "done", "hold", "excluded")
MARGIN = 5
GAP_MIN_SHARE = 0.2           # a hand must be seen in >= 20% of the kept frames to be checked for dropouts
VIEW_H = 360

lock = threading.RLock()
decode_lock = threading.Lock()
rows, by_name, extra = [], {}, {}
frame_cache, thumb_cache, kp_cache = OrderedDict(), {}, {}


def src_video(r): return f"data/video/en_{r['word']}/{r['video']}.mp4"
def src_kp(r): return f"data/keypoint/en_{r['word']}/{r['video']}.json"
def out_video(r): return f"data/video_trim/en_{r['word']}/{r['video']}.mp4"
def out_kp(r): return f"data/keypoint_trim/en_{r['word']}/{r['video']}.json"
def sig(r): return f"done|{r['trim_start']}|{r['trim_end']}" if r["status"] == "done" else r["status"]


def save_meta():
    tmp = META + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, META)


def motion_range(frames):
    """1-based first / last frame with any hand detected; whole clip if no hand at all."""
    hit = [i for i, f in enumerate(frames) if f["left_hand"] or f["right_hand"]]
    return (hit[0] + 1, hit[-1] + 1) if hit else (1, len(frames))


def hand_gaps(present, s, e):
    """Dropout runs (1-based original frames) of one hand inside [s, e]: missing frames that lie between two frames
    where that hand was detected. [] when the hand is seen in < GAP_MIN_SHARE of the range (resting / absent hand)."""
    seg = present[s - 1:e]
    hit = [i for i, p in enumerate(seg) if p]
    if not seg or len(hit) < GAP_MIN_SHARE * len(seg):
        return []
    runs, start = [], None
    for i in range(hit[0], hit[-1] + 1):
        if not seg[i] and start is None:
            start = i
        elif seg[i] and start is not None:
            runs.append([s + start, s + i - 1])
            start = None
    return runs


def refresh_gaps(r):
    """Recompute the gap columns of a row for its current kept range."""
    pres, s, e = extra[r["video"]]["present"], int(r["trim_start"]), int(r["trim_end"])
    g = {h: hand_gaps(pres[h], s, e) for h in ("R", "L")}
    fmt = lambda runs: ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs)  # noqa: E731
    r["hand_gaps"] = " | ".join(f"{h} {fmt(v)}" for h, v in g.items() if v)
    lens = [b - a + 1 for v in g.values() for a, b in v]
    r["gap_frames"], r["max_gap"] = str(sum(lens)), str(max(lens, default=0))
    return g


def has_gaps(r):
    return r.get("gap_mark") == "yes" or (not r.get("gap_mark") and int(r.get("gap_frames") or 0) > 0)


def setup():
    """Load data/trim_meta.csv and add a row for every English clip not in it yet. Safe to run again."""
    global rows
    old = {}
    if os.path.exists(META):
        old = {(r["word"], r["video"]): r for r in csv.DictReader(open(META, encoding="utf-8-sig"))}
    splits = load_splits()
    reviews = {}
    if os.path.exists("output/hand_review.csv"):
        reviews = {r["video"]: r["review"] for r in csv.DictReader(open("output/hand_review.csv", encoding="utf-8-sig"))}
    rows = []
    for v in sorted(glob.glob("data/video/en_*/*.mp4")):
        word = os.path.basename(os.path.dirname(v))[3:]
        name = os.path.splitext(os.path.basename(v))[0]
        r = old.get((word, name))
        kp = json.load(open(src_kp({"word": word, "video": name}), encoding="utf-8"))
        if r is None:
            n = len(kp["frames"])
            ms, me = motion_range(kp["frames"])
            r = {"word": word, "video": name, "n": str(n), "motion_start": str(ms), "motion_end": str(me),
                 "trim_start": "1", "trim_end": str(n), "status": "todo", "note": "", "saved": "todo"}
        for c in FIELDS:
            r.setdefault(c, "")
        rows.append(r)
        by_name[name] = r
        split, signer = splits.get(name + ".mp4", ("", ""))
        extra[name] = {"split": split, "signer": signer, "dataset": "WLASL" if name.startswith("wlasl_") else "ASL Citizen",
                       "hand": reviews.get(name, ""), "fps": kp["fps"], "w": kp["width"], "h": kp["height"],
                       "dominant": kp["dominant_hand"],
                       "present": {"L": [f["left_hand"] is not None for f in kp["frames"]],
                                   "R": [f["right_hand"] is not None for f in kp["frames"]]}}
        refresh_gaps(r)
    gone = [k for k in old if k[1] not in by_name]
    if gone:
        print(f"note: {len(gone)} rows in {META} have no video in data/video any more (kept out of the list): {gone[:5]}")
    save_meta()


def clip_json(r):
    out = {**r, **{k: v for k, v in extra[r["video"]].items() if k != "present"}}
    out["gaps"] = refresh_gaps(r)
    out["gap_flag"] = has_gaps(r)
    for c in ("n", "motion_start", "motion_end", "trim_start", "trim_end"):
        out[c] = int(r[c])
    out["pending"] = r["status"] == "done" and sig(r) != r["saved"]
    return out


def frames(name):
    with decode_lock:
        if name in frame_cache:
            frame_cache.move_to_end(name)
            return frame_cache[name]
        cap, out = cv2.VideoCapture(src_video(by_name[name])), []
        while True:
            ok, img = cap.read()
            if not ok:
                break
            h, w = img.shape[:2]
            s = VIEW_H / h
            img = cv2.resize(img, (round(w * s / 2) * 2, VIEW_H),
                             interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            out.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
        frame_cache[name] = out
        while len(frame_cache) > 12:
            frame_cache.popitem(last=False)
        return out


def thumb(name):
    if name not in thumb_cache:
        r = by_name[name]
        cap = cv2.VideoCapture(src_video(r))
        cap.set(cv2.CAP_PROP_POS_FRAMES, (int(r["motion_start"]) + int(r["motion_end"])) // 2)
        ok, img = cap.read()
        if not ok:
            return b""
        h, w = img.shape[:2]
        img = cv2.resize(img, (int(w * 108 / h), 108), interpolation=cv2.INTER_AREA)
        thumb_cache[name] = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    return thumb_cache[name]


def kp_compact(name):
    """Keypoints for the overlay only: pose 0-24 [x, y, vis], hands [x, y]."""
    if name not in kp_cache:
        d = json.load(open(src_kp(by_name[name]), encoding="utf-8"))
        xy = lambda pts: [[round(p[0], 1), round(p[1], 1)] for p in pts] if pts else None  # noqa: E731
        kp_cache[name] = [{"p": [[round(p[0], 1), round(p[1], 1), p[3]] for p in f["pose"][:25]] if f["pose"] else None,
                           "l": xy(f["left_hand"]), "r": xy(f["right_hand"])} for f in d["frames"]]
    return kp_cache[name]


def cut_video(src, s, e, dst):
    cap = cv2.VideoCapture(src)
    fps, w, h = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst[:-4] + ".tmp.mp4"
    vw = None
    for cc in ("avc1", "mp4v"):  # H.264 first (plays in VS Code / browsers), mp4v as fallback
        vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*cc), fps, (w, h))
        if vw.isOpened():
            break
    i = written = 0
    while i < e:
        ok, img = cap.read()
        if not ok:
            break
        if i >= s - 1:
            vw.write(img)
            written += 1
        i += 1
    vw.release()
    cap.release()
    os.replace(tmp, dst)
    return written


def write_trim(r):
    """Write the cut clip + the sliced keypoints for a clip marked done."""
    s, e = int(r["trim_start"]), int(r["trim_end"])
    d = json.load(open(src_kp(r), encoding="utf-8"))
    frames_ = [{**f, "frame": i} for i, f in enumerate(d["frames"][s - 1:e])]
    n = cut_video(src_video(r), s, e, out_video(r))
    if n != len(frames_):
        raise RuntimeError(f"{r['video']}: wrote {n} video frames but {len(frames_)} keypoint frames")
    os.makedirs(os.path.dirname(out_kp(r)), exist_ok=True)
    kp = {"video": out_video(r), "width": d["width"], "height": d["height"], "fps": d["fps"],
          "dominant_hand": dominant_hand(frames_), "frames": frames_,
          "trim": {"source_video": src_video(r), "source_keypoint": src_kp(r), "start": s, "end": e,
                   "source_frames": len(d["frames"])}}
    with open(out_kp(r), "w", encoding="utf-8") as f:
        json.dump(kp, f)


def remove_trim(r):
    for p in (out_video(r), out_kp(r)):
        if os.path.exists(p):
            os.remove(p)


def update(name, body):
    r, n = by_name[name], int(by_name[name]["n"])
    if "note" in body:
        r["note"] = str(body["note"])[:500].replace("\r", " ").replace("\n", " ")
    if "trim_start" in body or "trim_end" in body:
        s, e = int(body.get("trim_start", r["trim_start"])), int(body.get("trim_end", r["trim_end"]))
        if not 1 <= s < e <= n:
            raise ValueError(f"구간은 1 ≤ 시작 < 끝 ≤ {n} 이어야 해요")
        r["trim_start"], r["trim_end"] = str(s), str(e)
    if "motion_start" in body or "motion_end" in body:     # the reviewer corrected the motion markers by eye
        s, e = int(body.get("motion_start", r["motion_start"])), int(body.get("motion_end", r["motion_end"]))
        if not 1 <= s <= e <= n:
            raise ValueError(f"동작 구간은 1 ≤ 시작 ≤ 끝 ≤ {n} 이어야 해요")
        r["motion_start"], r["motion_end"] = str(s), str(e)
    if "gap_mark" in body:
        if body["gap_mark"] not in ("", "yes", "no"):
            raise ValueError("bad gap_mark")
        r["gap_mark"] = body["gap_mark"]
    refresh_gaps(r)
    if "status" in body:
        if body["status"] not in STATUSES:
            raise ValueError("bad status")
        r["status"] = body["status"]
        if r["status"] == "done":
            write_trim(r)
        elif r["status"] == "excluded" or r["saved"].startswith("done"):
            remove_trim(r)        # only a clip currently marked done has a trimmed copy
        r["saved"] = sig(r)
        print(f"{r['video']}: {r['status']}" + (f" {r['trim_start']}-{r['trim_end']} -> {out_video(r)}"
                                                 if r["status"] == "done" else ""), flush=True)
    save_meta()
    return clip_json(r)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype, cache=False):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def js(self, obj, code=200):
        self.send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        parts = unquote(self.path.split("?")[0]).strip("/").split("/")
        if parts == [""]:
            return self.send(200, PAGE.replace("__MARGIN__", str(MARGIN)).encode(), "text/html; charset=utf-8")
        if parts == ["api", "clips"]:
            with lock:
                return self.js([clip_json(r) for r in rows])
        if len(parts) == 3 and parts[:2] == ["api", "kp"] and parts[2] in by_name:
            return self.js(kp_compact(parts[2]))
        if len(parts) == 3 and parts[0] == "frame" and parts[1] in by_name and parts[2].removesuffix(".jpg").isdigit():
            fr, i = frames(parts[1]), int(parts[2].removesuffix(".jpg"))
            if i < len(fr):
                return self.send(200, fr[i], "image/jpeg", cache=True)
        if len(parts) == 2 and parts[0] == "thumb" and parts[1].removesuffix(".jpg") in by_name:
            return self.send(200, thumb(parts[1].removesuffix(".jpg")), "image/jpeg", cache=True)
        self.send(404, b"not found", "text/plain")

    def do_POST(self):
        parts = unquote(self.path.split("?")[0]).strip("/").split("/")
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            with lock:
                if len(parts) == 3 and parts[:2] == ["api", "clip"] and parts[2] in by_name:
                    return self.js(update(parts[2], body))
            self.js({"error": "not found"}, 404)
        except PermissionError:
            self.js({"error": f"{META}가 다른 프로그램(Excel 등)에서 열려 있어서 저장하지 못했어요. 닫고 다시 해 주세요."}, 409)
        except (ValueError, RuntimeError) as e:
            self.js({"error": str(e)}, 400)


PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EN 동작 구간 자르기</title>
<style>
:root{--bg:#f4f4f2;--fg:#1a1a1a;--mute:#6b6b6b;--card:#fff;--line:#deded9;--ok:#15803d;--rev:#b45309;--ex:#b91c1c;--acc:#1d4ed8;--sel:#e6edfb;--track:#e4e4e0;--keep:#bcd0f7;--mot:#15803d}
@media(prefers-color-scheme:dark){:root{--bg:#121212;--fg:#ececec;--mute:#9a9a9a;--card:#1d1d1d;--line:#333;--ok:#4ade80;--rev:#fbbf24;--ex:#f87171;--acc:#93b4ff;--sel:#1d2840;--track:#2a2a2a;--keep:#2d4373;--mot:#4ade80}}
*{box-sizing:border-box}html,body{height:100%;margin:0}[hidden]{display:none!important}
body{font:14px/1.45 system-ui,"Malgun Gothic",sans-serif;background:var(--bg);color:var(--fg);display:grid;grid-template-rows:auto 1fr}
button,input{font:inherit;color:inherit}
button{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:4px 10px;cursor:pointer;white-space:nowrap}
button:hover:not(:disabled){border-color:var(--mute)}button.on{background:var(--fg);color:var(--bg);border-color:var(--fg)}button:disabled{opacity:.45;cursor:default}
input{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:4px 8px}
.top{display:flex;align-items:center;gap:16px;padding:10px 16px;border-bottom:1px solid var(--line);background:var(--card)}
.top h1{font-size:16px;margin:0}#counts{color:var(--mute);font-size:13px}#where{margin-left:auto;color:var(--mute);font-size:12px}
.layout{display:grid;grid-template-columns:340px 1fr;min-height:0}
aside{border-right:1px solid var(--line);display:flex;flex-direction:column;min-height:0;background:var(--card)}
.tabs{display:flex;flex-wrap:wrap;gap:4px;padding:10px;border-bottom:1px solid var(--line)}
#list{overflow:auto;flex:1}
.item{display:flex;gap:10px;padding:7px 10px;border-bottom:1px solid var(--line);cursor:pointer;align-items:center}
.item:hover{background:var(--bg)}.item.sel{background:var(--sel)}
.item img{width:96px;height:58px;object-fit:cover;border-radius:4px;background:#000;flex:none}
.nm{font-family:ui-monospace,Consolas,monospace;font-size:12.5px;word-break:break-all}.sub{color:var(--mute);font-size:12px}
.badge{display:inline-block;font-size:11px;line-height:16px;padding:0 6px;border-radius:999px;border:1px solid currentColor;margin:2px 4px 0 0}
.s-todo{color:var(--mute)}.s-done{color:var(--ok)}.s-hold{color:var(--rev)}.s-excluded{color:var(--ex)}.b-trim{color:var(--acc)}.b-gap{color:var(--rev);background:color-mix(in srgb,var(--rev) 12%,transparent)}.b-pend{color:var(--ex);border-style:dashed}
main{overflow:auto;padding:14px 20px 30px;min-width:0}
.ehead{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.ehead h2{font:600 17px ui-monospace,Consolas,monospace;margin:0}
.ehead .nav{margin-left:auto;display:flex;gap:6px}
.meta{color:var(--mute);font-size:13px;margin:4px 0 10px}
.stage{position:relative;background:#000;border-radius:8px;display:flex;justify-content:center;min-height:200px}
#cv{max-width:100%;max-height:52vh;display:block}
#loading{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:#ddd;background:rgba(0,0,0,.6)}
#tl{width:100%;height:72px;display:block;margin-top:10px;cursor:pointer;touch-action:none}
.legend{font-size:12px;color:var(--mute);margin-top:2px}.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 10px;vertical-align:-1px}
.row{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:10px}
.row .grp{display:flex;gap:4px;align-items:center}.sep{width:1px;height:22px;background:var(--line);margin:0 6px}
#fno{font-family:ui-monospace,Consolas,monospace;min-width:90px;text-align:center}
.row input[type=number]{width:72px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px;margin-top:12px}
.panel h3{font-size:13px;margin:0 0 6px;color:var(--mute);font-weight:600}
.margins{display:flex;gap:10px;margin-top:8px;flex-wrap:wrap}
.mg{border:1px solid var(--line);border-radius:8px;padding:6px 12px;min-width:200px}
.mg b{font-size:20px;font-variant-numeric:tabular-nums}.mg .sub{display:block}
.mg.good{border-color:var(--ok)}.mg.good b{color:var(--ok)}.mg.warn{border-color:var(--rev)}.mg.warn b{color:var(--rev)}.mg.bad{border-color:var(--ex)}.mg.bad b{color:var(--ex)}
.dec button{padding:7px 16px;font-weight:600}
.dec button[data-s=done].on{background:var(--ok);border-color:var(--ok);color:#fff}
.dec button[data-s=hold].on{background:var(--rev);border-color:var(--rev);color:#fff}
.dec button[data-s=excluded].on{background:var(--ex);border-color:var(--ex);color:#fff}
@media(prefers-color-scheme:dark){.dec button.on{color:#111!important}}
#note{flex:1;min-width:240px}#saved{font-size:12px;color:var(--mute);min-width:70px}#saved.err{color:var(--ex)}
.help{font-size:12px;color:var(--mute);margin-top:14px;line-height:1.8}
kbd{font:11px ui-monospace,Consolas,monospace;border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 5px;background:var(--card)}
</style></head><body>
<div class="top"><h1>EN 동작 구간 자르기</h1><span id="counts"></span><span id="where">원본은 그대로 · 완료한 클립만 data/video_trim, data/keypoint_trim에 저장</span></div>
<div class="layout">
<aside><div class="tabs" id="tabs"></div><div id="list"></div></aside>
<main>
  <div class="ehead"><h2 id="eName"></h2><span id="eBadges"></span>
    <span class="nav"><button id="prevClip" title="이전 클립 (W 또는 ↑)">↑ 이전 <kbd>W</kbd></button><button id="nextClip" title="저장하지 않고 다음 클립 (↓)">다음 ↓</button></span></div>
  <p class="meta" id="eMeta"></p>
  <div class="stage"><canvas id="cv" width="640" height="360"></canvas><div id="loading">불러오는 중…</div></div>
  <canvas id="tl"></canvas>
  <div class="legend">타임라인: <i style="background:rgb(60,140,255)"></i>왼손 감지<i style="background:rgb(255,60,60)"></i>오른손 감지<i style="background:#facc15"></i>손 끊김<i style="background:var(--mot)"></i>동작 구간(손 감지 처음~끝)<i style="background:var(--keep)"></i>남길 구간 · 파란 손잡이를 끌어서 조절, 나머지를 클릭하면 그 프레임으로 이동</div>
  <div class="row">
    <span class="grp"><button id="bPrev" title="이전 프레임 (←)">◀</button><button id="bPlay" title="재생/정지 (Space)">▶ 재생</button><button id="bNext" title="다음 프레임 (→)">▶</button></span>
    <span id="fno"></span><span class="sep"></span>
    <span class="grp">속도 <button data-r="0.25">0.25×</button><button data-r="0.5">0.5×</button><button data-r="1" class="on">1×</button></span><span class="sep"></span>
    <label><input type="checkbox" id="cOverlay" checked> 키포인트 표시</label>
    <label><input type="checkbox" id="cLoop" checked> 남길 구간만 반복</label>
  </div>
  <div class="panel"><h3>남길 구간 (원본 프레임 번호, 1부터)</h3>
    <div class="row" style="margin-top:0">시작 <input type="number" id="ts" min="1"> 끝 <input type="number" id="te" min="1">
      <button id="setS">지금 프레임을 시작으로 <kbd>I</kbd></button><button id="setE">지금 프레임을 끝으로 <kbd>E</kbd></button>
      <button id="autoT">시작 = 동작 시작 −__MARGIN__ <kbd>A</kbd></button><button id="resetT">전체 구간</button></div>
    <div class="margins"><div class="mg" id="mgS"></div><div class="mg" id="mgE"></div><div class="mg" id="mgN"></div></div>
    <div class="row sub" style="margin-top:6px">동작 구간 = 손이 처음 감지된 프레임 ~ 마지막으로 감지된 프레임 (<span id="motTxt"></span>).
      손을 내린 채 화면에 보이면 그때도 감지되니 영상을 보고 판단해 주세요.
      <button id="setMS" title="지금 프레임을 동작 시작으로">동작 시작 = 지금</button><button id="setME" title="지금 프레임을 동작 끝으로">동작 끝 = 지금</button></div>
    <div class="row" style="margin-top:6px"><span id="gapTxt"></span>
      <button id="gapT">손 끊김 표시/해제 <kbd>G</kbd></button><button id="gapA" title="수동 지정을 지우고 자동 판정을 따름">자동 판정으로</button></div></div>
  <div class="panel"><h3>이 클립을</h3>
    <div class="row dec" style="margin-top:0"><button data-s="done">완료 · 저장 <kbd>1</kbd> <kbd>S</kbd></button><button data-s="hold">보류 <kbd>2</kbd></button><button data-s="excluded">제외 <kbd>3</kbd></button>
      <label><input type="checkbox" id="cAdv" checked> 완료하면 다음 클립으로</label>
      <input id="note" placeholder="메모 (이유 등)"><span id="saved"></span></div></div>
  <p class="help">
    <kbd>Space</kbd> 재생/정지 · <kbd>←</kbd><kbd>→</kbd> 한 프레임 (<kbd>Shift</kbd>+ 10프레임) · <kbd>I</kbd> 시작 · <kbd>E</kbd>(또는 <kbd>O</kbd>) 끝 = 재생바 위치 · <kbd>A</kbd> 시작을 동작 시작 −__MARGIN__으로 · <kbd>G</kbd> 손 끊김 표시/해제 ·
    <kbd>1</kbd> 완료(저장) <kbd>2</kbd> 보류 <kbd>3</kbd> 제외 · <kbd>S</kbd> 완료로 저장하고 다음 클립 (보류·제외는 그대로 두고 넘어감) · <kbd>W</kbd>/<kbd>↑</kbd> 이전 클립 · <kbd>↓</kbd> 저장 없이 다음 클립<br>
    <b>완료</b>를 누르면 그 순간 잘라낸 영상과 키포인트가 따로 저장돼요. 완료한 뒤 구간을 바꾸면 "다시 저장 필요"가 붙으니 다시 <kbd>1</kbd>을 눌러 주세요.
    제외하면 따로 저장한 사본만 지워져요. data/video, data/keypoint 원본은 어떤 경우에도 바뀌지 않아요.</p>
</main></div>
<script>
const $=id=>document.getElementById(id);const MARGIN=__MARGIN__;
const ST={todo:'미검토',done:'완료',hold:'보류',excluded:'제외'};
const WORDS=['hello','no','what','yes','you'];
const HP=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[0,9],[9,10],[10,11],[11,12],[0,13],[13,14],[14,15],[15,16],[0,17],[17,18],[18,19],[19,20]];
const PP=[[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[0,1],[1,2],[2,3],[0,4],[4,5],[5,6],[9,10]];
let clips=[],tab='todo',shown=[],cur=null,imgs=[],kp=null,fi=0,playing=false,speed=1,acc=0,last=0,tok=0,saveT=null,drag=null,pendingBody={};

async function api(url,body){const r=await fetch(url,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);return j}
const trimmed=c=>c.trim_start!==1||c.trim_end!==c.n;
function inTab(c,t){return t==='all'||(t==='todo'?c.status==='todo'||c.status==='hold'||c.pending:t==='gap'?c.gap_flag:c.word===t)}

async function init(){clips=await api('/api/clips');setTab(location.hash.slice(1)||'todo');}
function setTab(t){tab=t;shown=clips.filter(c=>inTab(c,t)).map(c=>c.video);location.hash=t;renderTabs();renderList();
  if(!cur||!shown.includes(cur.video)){if(shown.length)open(shown[0]);}}
function renderTabs(){const n=t=>clips.filter(c=>inTab(c,t)).length,d=w=>clips.filter(c=>c.word===w&&c.status!=='todo').length;
  $('tabs').innerHTML=[['todo','남은 것',n('todo')],...WORDS.map(w=>[w,w,`${d(w)}/${n(w)}`]),['gap','손 끊김',n('gap')],['all','전체',clips.length]].map(([t,l,k])=>`<button data-t="${t}" class="${t===tab?'on':''}">${l} ${k}</button>`).join('');
  $('tabs').querySelectorAll('button').forEach(b=>b.onclick=()=>setTab(b.dataset.t));
  const k=s=>clips.filter(c=>c.status===s).length;
  $('counts').textContent=`완료 ${k('done')} · 보류 ${k('hold')} · 제외 ${k('excluded')} · 미검토 ${k('todo')} / 전체 ${clips.length}`;}
function badges(c){return `<span class="badge s-${c.status}">${ST[c.status]}</span>`+(trimmed(c)?`<span class="badge b-trim">${c.trim_start}–${c.trim_end}</span>`:'')+(c.gap_flag?`<span class="badge b-gap">손 끊김${+c.gap_frames?' '+c.gap_frames+'f':''}${c.gap_mark?' (직접)':''}</span>`:'')+(c.pending?'<span class="badge b-pend">다시 저장 필요</span>':'')}
function renderList(){$('list').innerHTML=shown.map(v=>{const c=clips.find(x=>x.video===v);
  return `<div class="item${cur&&cur.video===v?' sel':''}" data-v="${v}"><img loading="lazy" src="/thumb/${v}.jpg"><div><div class="nm">${v}</div><div class="sub">${c.word} · ${c.dataset} · ${c.n}f</div><div>${badges(c)}</div></div></div>`}).join('');
  $('list').querySelectorAll('.item').forEach(e=>e.onclick=()=>open(e.dataset.v));}
function refreshItem(c){const e=$('list').querySelector(`[data-v="${c.video}"]`);if(e)e.lastElementChild.lastElementChild.innerHTML=badges(c);
  if(cur&&cur.video===c.video)$('eBadges').innerHTML=badges(c);renderTabs();}

async function open(v){const my=++tok;pause();cur=clips.find(c=>c.video===v);imgs=[];kp=null;
  document.querySelectorAll('.item').forEach(e=>e.classList.toggle('sel',e.dataset.v===v));
  const s=$('list').querySelector(`[data-v="${v}"]`);if(s)s.scrollIntoView({block:'nearest'});
  $('eName').textContent=v;$('eBadges').innerHTML=badges(cur);
  $('eMeta').textContent=`${cur.word.toUpperCase()} · ${cur.dataset} · ${cur.split||'-'} · signer ${cur.signer||'-'} · ${cur.w}×${cur.h} · ${(+cur.fps).toFixed(2)}fps · ${cur.n}프레임 · 주동작 손 ${cur.hand?cur.hand+' (검수)':cur.dominant+' (자동)'}`;
  $('note').value=cur.note||'';$('saved').textContent='';$('saved').className='';syncControls();
  $('loading').hidden=false;$('loading').textContent='불러오는 중…';
  const k=await api('/api/kp/'+v);if(my!==tok)return;kp=k;
  let done=0;const list=new Array(cur.n);
  await Promise.all([...Array(cur.n).keys()].map(i=>new Promise(res=>{const im=new Image();im.onload=im.onerror=()=>{done++;if(my===tok)$('loading').textContent=`불러오는 중… ${done}/${cur.n}`;res()};im.src=`/frame/${v}/${i}.jpg`;list[i]=im})));
  if(my!==tok)return;imgs=list;const cv=$('cv');cv.width=imgs[0].naturalWidth||640;cv.height=imgs[0].naturalHeight||360;
  $('loading').hidden=true;fi=cur.trim_start-1;draw();play();}

function drawKp(g,f,sx,sy){g.lineWidth=2;
  const part=(pts,pairs,col,vis)=>{if(!pts)return;g.strokeStyle=g.fillStyle=col;
    for(const[a,b]of pairs){if(vis&&Math.min(pts[a][2],pts[b][2])<.5)continue;g.beginPath();g.moveTo(pts[a][0]*sx,pts[a][1]*sy);g.lineTo(pts[b][0]*sx,pts[b][1]*sy);g.stroke()}
    pts.forEach(p=>{if(vis&&p[2]<.5)return;g.beginPath();g.arc(p[0]*sx,p[1]*sy,2.5,0,7);g.fill()})};
  part(f.p,PP,'rgba(235,235,235,.85)',true);part(f.l,HP,'rgb(60,140,255)');part(f.r,HP,'rgb(255,60,60)')}
function draw(){const cv=$('cv'),g=cv.getContext('2d');$('fno').textContent=cur?`${fi+1} / ${cur.n}`:'';drawTL();
  if(!imgs.length)return;const im=imgs[fi];if(im&&im.naturalWidth)g.drawImage(im,0,0,cv.width,cv.height);
  if($('cOverlay').checked&&kp&&kp[fi])drawKp(g,kp[fi],cv.width/cur.w,cv.height/cur.h);
  const out=fi<cur.trim_start-1||fi>cur.trim_end-1,inMot=fi>=cur.motion_start-1&&fi<=cur.motion_end-1;
  if(out){g.fillStyle='rgba(0,0,0,.55)';g.fillRect(0,0,cv.width,cv.height)}
  g.font='bold 14px system-ui,sans-serif';const lab=`frame ${fi+1}/${cur.n}`+(out?'  · 잘라낼 구간':inMot?'  · 동작 구간':'  · 여유');
  g.fillStyle='rgba(0,0,0,.6)';g.fillRect(6,6,g.measureText(lab).width+14,24);g.fillStyle=out?'#fbbf24':inMot?'#4ade80':'#fff';g.fillText(lab,13,23)}
function css(v){return getComputedStyle(document.documentElement).getPropertyValue(v).trim()}
function drawTL(){const c=$('tl'),d=devicePixelRatio||1,W=c.clientWidth,H=72;if(c.width!==W*d){c.width=W*d;c.height=H*d}
  const g=c.getContext('2d');g.setTransform(d,0,0,d,0,0);g.clearRect(0,0,W,H);if(!cur)return;const n=cur.n,cw=W/n;
  g.fillStyle=css('--track');g.fillRect(0,0,W,H);
  if(kp)kp.forEach((f,i)=>{if(f.l){g.fillStyle='rgb(60,140,255)';g.fillRect(i*cw,2,Math.max(cw,1),8)}if(f.r){g.fillStyle='rgb(255,60,60)';g.fillRect(i*cw,12,Math.max(cw,1),8)}});
  if(cur.gaps){g.fillStyle='#facc15';for(const[h,y]of[['L',2],['R',12]])for(const[a,b]of cur.gaps[h]||[])g.fillRect((a-1)*cw,y,(b-a+1)*cw,8)}
  const m0=(cur.motion_start-1)*cw,m1=cur.motion_end*cw;g.fillStyle=css('--mot');g.fillRect(m0,22,m1-m0,5);
  const x0=(cur.trim_start-1)*cw,x1=cur.trim_end*cw;g.fillStyle=css('--keep');g.fillRect(x0,30,x1-x0,36);
  g.strokeStyle=css('--mot');g.setLineDash([3,3]);g.lineWidth=1;for(const x of[m0,m1]){g.beginPath();g.moveTo(x,22);g.lineTo(x,66);g.stroke()}g.setLineDash([]);
  g.fillStyle=css('--acc');for(const x of[x0,x1]){g.fillRect(x-3,28,6,40)}
  if(n<=200){g.fillStyle=css('--mute');for(let i=0;i<n;i++)if((i+1)%10===0)g.fillRect((i+.5)*cw,62,1,6)}
  const px=(fi+.5)*cw;g.fillStyle=css('--fg');g.fillRect(px-1,0,2,H)}

function play(){playing=true;$('bPlay').textContent='⏸ 정지';last=performance.now();acc=0}
function pause(){playing=false;$('bPlay').textContent='▶ 재생'}
function bounds(){return $('cLoop').checked?[cur.trim_start-1,cur.trim_end-1]:[0,cur.n-1]}
function seek(i){fi=Math.max(0,Math.min(cur.n-1,i));draw()}
function tick(t){if(playing&&imgs.length){acc+=(t-last)/1000*cur.fps*speed;let moved=false;const[lo,hi]=bounds();
    while(acc>=1){acc-=1;fi++;if(fi>hi||fi<lo)fi=lo;moved=true}if(moved)draw()}last=t;requestAnimationFrame(tick)}
requestAnimationFrame(tick);

function mgBox(el,title,v,sub){const cls=v<0?'bad':Math.abs(v-MARGIN)<=2?'good':'warn';el.className='mg '+cls;
  el.innerHTML=`<span class="sub">${title}</span><b>${v<0?'동작 '+(-v)+'프레임 잘림':v+'프레임'}</b><span class="sub">${sub}</span>`}
function syncControls(){$('ts').value=cur.trim_start;$('te').value=cur.trim_end;$('ts').max=$('te').max=cur.n;
  mgBox($('mgS'),'앞 여유 (시작 → 동작 시작)',cur.motion_start-cur.trim_start,`남길 시작 ${cur.trim_start} · 동작 시작 ${cur.motion_start}`);
  {const d=cur.trim_end-cur.motion_end;$('mgE').className='mg';   // end is cut where the sign ends (before the hands drop): no target margin
   $('mgE').innerHTML=`<span class="sub">끝 위치 (손 감지 마지막 대비)</span><b>${d===0?'같음':d<0?(-d)+'프레임 앞':d+'프레임 뒤'}</b><span class="sub">남길 끝 ${cur.trim_end} · 손 감지 마지막 ${cur.motion_end}</span>`}
  const k=cur.trim_end-cur.trim_start+1;$('mgN').className='mg';$('mgN').innerHTML=`<span class="sub">남는 길이</span><b>${k}프레임</b><span class="sub">원본 ${cur.n}프레임 · ${(k/cur.fps).toFixed(2)}초</span>`;
  $('motTxt').textContent=`${cur.motion_start}~${cur.motion_end}프레임`;
  const gs=cur.gaps?['R','L'].filter(h=>cur.gaps[h]&&cur.gaps[h].length).map(h=>`${h==='R'?'오른손':'왼손'} ${cur.gaps[h].map(([a,b])=>a===b?a:a+'–'+b).join(', ')}`):[];
  $('gapTxt').innerHTML=(cur.gap_flag?'<span class="badge b-gap">손 끊김</span> ':'<span class="sub">손 끊김 없음</span> ')
    +`<span class="sub">${gs.length?'남길 구간 안 끊긴 프레임: '+gs.join(' · ')+` (총 ${cur.gap_frames}f, 최장 ${cur.max_gap}f)`:'자동 판정: 끊김 없음'}${cur.gap_mark?` · 직접 ${cur.gap_mark==='yes'?'표시':'해제'}함`:''}</span>`;
  document.querySelectorAll('.dec button').forEach(b=>b.classList.toggle('on',b.dataset.s===cur.status))}
function setTrim(s,e,save=true){s=Math.round(s);e=Math.round(e);s=Math.max(1,Math.min(s,cur.n-1));e=Math.max(s+1,Math.min(e,cur.n));
  cur.trim_start=s;cur.trim_end=e;if(cur.status==='done')cur.pending=cur.saved!==`done|${s}|${e}`;syncControls();draw();refreshItem(cur);if(save)queueSave({trim_start:s,trim_end:e})}
function setMotion(s,e){cur.motion_start=Math.max(1,Math.min(s,e));cur.motion_end=Math.min(cur.n,Math.max(s,e));syncControls();draw();queueSave({motion_start:cur.motion_start,motion_end:cur.motion_end},0)}
async function setStatus(s,advance=false){clearTimeout(saveT);const body={...pendingBody,status:s,trim_start:cur.trim_start,trim_end:cur.trim_end};pendingBody={};
  const c=cur;$('saved').className='';$('saved').textContent=s==='done'?'자르는 중…':'저장 중…';
  try{const u=await api('/api/clip/'+c.video,body);Object.assign(c,u);refreshItem(c);if(cur===c){syncControls();$('saved').textContent=s==='done'?'저장됨 ✓ (data/video_trim)':'저장됨 ✓'}
    if(s==='done'&&(advance||$('cAdv').checked)&&cur===c)nav(1)}
  catch(e){$('saved').className='err';$('saved').textContent=e.message}}
function queueSave(b,delay=400){Object.assign(pendingBody,b);const c=cur;clearTimeout(saveT);$('saved').className='';$('saved').textContent='저장 중…';
  saveT=setTimeout(async()=>{const body=pendingBody;pendingBody={};
    try{const u=await api('/api/clip/'+c.video,body);Object.assign(c,u);refreshItem(c);if(cur===c){syncControls();draw();$('saved').textContent='저장됨 ✓'}}
    catch(e){$('saved').className='err';$('saved').textContent=e.message}},delay)}

$('bPlay').onclick=()=>playing?pause():play();
$('bPrev').onclick=()=>{pause();seek(fi-1)};$('bNext').onclick=()=>{pause();seek(fi+1)};
document.querySelectorAll('[data-r]').forEach(b=>b.onclick=()=>{speed=+b.dataset.r;document.querySelectorAll('[data-r]').forEach(x=>x.classList.toggle('on',x===b))});
$('cOverlay').onchange=draw;$('cLoop').onchange=draw;
const auto=()=>setTrim(cur.motion_start-MARGIN,cur.trim_end);   // start only: the end is set by eye where the sign ends
$('setS').onclick=()=>setTrim(fi+1,cur.trim_end);$('setE').onclick=()=>setTrim(cur.trim_start,fi+1);
$('autoT').onclick=auto;$('resetT').onclick=()=>setTrim(1,cur.n);
const gapToggle=()=>{cur.gap_mark=cur.gap_flag?'no':'yes';queueSave({gap_mark:cur.gap_mark},0)};
$('gapT').onclick=gapToggle;$('gapA').onclick=()=>{cur.gap_mark='';queueSave({gap_mark:''},0)};
$('setMS').onclick=()=>setMotion(fi+1,cur.motion_end);$('setME').onclick=()=>setMotion(cur.motion_start,fi+1);
$('ts').onchange=()=>setTrim(+$('ts').value,cur.trim_end);$('te').onchange=()=>setTrim(cur.trim_start,+$('te').value);
document.querySelectorAll('.dec button').forEach(b=>b.onclick=()=>setStatus(b.dataset.s));
$('note').oninput=()=>{cur.note=$('note').value;queueSave({note:cur.note},700)};
// S: save as 완료 and go on. A clip already 보류/제외 keeps that decision; one already saved is not rewritten.
function saveNext(){if(cur.status==='hold'||cur.status==='excluded'||(cur.status==='done'&&!cur.pending))nav(1);else setStatus('done',true)}
function nav(d){const i=shown.indexOf(cur.video);const j=i+d;if(j>=0&&j<shown.length)open(shown[j])}
$('prevClip').onclick=()=>nav(-1);$('nextClip').onclick=()=>nav(1);

const tl=$('tl');
function tlFrame(e){const r=tl.getBoundingClientRect();return Math.max(0,Math.min(cur.n-1,Math.floor((e.clientX-r.left)/r.width*cur.n)))}
tl.onpointerdown=e=>{if(!cur)return;const r=tl.getBoundingClientRect(),cw=r.width/cur.n,x=e.clientX-r.left;
  const xs=(cur.trim_start-1)*cw,xe=cur.trim_end*cw;
  drag=Math.abs(x-xs)<8?'s':Math.abs(x-xe)<8?'e':'seek';tl.setPointerCapture(e.pointerId);pause();tlMove(e)};
function tlMove(e){if(!drag)return;const f=tlFrame(e);
  if(drag==='s'){setTrim(f+1,cur.trim_end,false);seek(cur.trim_start-1)}else if(drag==='e'){setTrim(cur.trim_start,f+1,false);seek(cur.trim_end-1)}else seek(f)}
tl.onpointermove=e=>{if(drag)tlMove(e);else if(cur){const r=tl.getBoundingClientRect(),cw=r.width/cur.n,x=e.clientX-r.left;
  tl.style.cursor=(Math.abs(x-(cur.trim_start-1)*cw)<8||Math.abs(x-cur.trim_end*cw)<8)?'ew-resize':'pointer'}};
tl.onpointerup=()=>{if(drag==='s'||drag==='e')queueSave({trim_start:cur.trim_start,trim_end:cur.trim_end});drag=null};
addEventListener('resize',drawTL);

document.addEventListener('keydown',e=>{if(e.target.matches('input')||!cur)return;const k=e.code;
  if(k==='Space'){e.preventDefault();playing?pause():play()}
  else if(k==='ArrowRight'||k==='ArrowLeft'){e.preventDefault();pause();seek(fi+(k==='ArrowRight'?1:-1)*(e.shiftKey?10:1))}
  else if(k==='KeyS'){e.preventDefault();saveNext()}
  else if(k==='ArrowDown'||k==='KeyJ'){e.preventDefault();nav(1)}else if(k==='ArrowUp'||k==='KeyK'||k==='KeyW'){e.preventDefault();nav(-1)}
  else if(k==='KeyI')setTrim(fi+1,cur.trim_end);else if(k==='KeyE'||k==='KeyO')setTrim(cur.trim_start,fi+1);else if(k==='KeyA')auto();else if(k==='KeyG')gapToggle();
  else if(k==='Digit1')setStatus('done');else if(k==='Digit2')setStatus('hold');else if(k==='Digit3')setStatus('excluded')});
init();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")
    os.chdir(ROOT)
    setup()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"EN 동작 구간 자르기: {url}   ({len(rows)}개 클립, Ctrl+C로 종료)", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
