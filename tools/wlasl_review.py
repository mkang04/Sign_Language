"""Review the WLASL clips in the browser: play them frame by frame with the keypoints drawn on top, decide
use / hold / exclude, and set the start and end frame (e.g. when the sign is repeated twice).

Decisions are saved to data/wlasl_meta.csv as you make them. The "적용" button then writes them to
data/video and data/keypoint; a cut clip gets its keypoints extracted again with tools/extract_all.py
(same MediaPipe settings as everyone else).

usage (from anywhere; paths are resolved from the project root):
    .venv\\Scripts\\python.exe tools\\wlasl_review.py                 # opens http://127.0.0.1:8765
    .venv\\Scripts\\python.exe tools\\wlasl_review.py --port 8800 --no-browser
    Stop with Ctrl+C. Keep data/wlasl_meta.csv closed in Excel while the tool runs (it rewrites the file).

files:
    data/wlasl_meta.csv                           one row per clip; this tool owns these columns:
        status                ok (사용) / review (보류: stays in data/video) / excluded (제외: removed from data/video)
        note                  free text
        trim_start, trim_end  1-based frames of the source clip to keep (inclusive)
        applied               "status|start|end" last written to data/video; a row is pending while it differs
    data/wlasl_source/en_<word>/<video>.mp4       the clip as first prepared, never modified (cuts start from here)
    data/wlasl_source/kp/en_<word>/<video>.json   keypoints of the source clip (for the overlay)
    data/video/en_<word>/<video>.mp4              what training uses (written by 적용)
    data/keypoint/en_<word>/<video>.json
"""
import argparse
import csv
import json
import os
import shutil
import sys
import threading
import webbrowser
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import extract_all as ea  # noqa: E402  (MediaPipe with the team's fixed Holistic settings)

META = "data/wlasl_meta.csv"
SRC = "data/wlasl_source"
SRC_KP = f"{SRC}/kp"
OLD_EXCLUDED = "data/wlasl_excluded"   # where an earlier step parked excluded clips; migrated into SRC
VIEW_H = 360                           # frames are served at this height
STATUSES = ("ok", "review", "excluded")

lock = threading.RLock()               # CSV rows, applying, extract_all.KP_ROOT
decode_lock = threading.Lock()
rows, fields, info, by_name = [], [], {}, {}
frame_cache, thumb_cache, kp_cache = OrderedDict(), {}, {}


def src_video(r): return f"{SRC}/en_{r['word']}/{r['video']}.mp4"
def src_kp(r): return f"{SRC_KP}/en_{r['word']}/{r['video']}.json"
def dst_video(r): return f"data/video/en_{r['word']}/{r['video']}.mp4"
def dst_kp(r): return f"data/keypoint/en_{r['word']}/{r['video']}.json"
def sig(r): return f"{r['status']}|{r['trim_start']}|{r['trim_end']}"


def save_meta():
    tmp = META + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, META)


def extract_to(video, kp_root):
    """extract_all.extract() writes to <KP_ROOT>/<folder of video>/<name>.json; point it elsewhere for a moment."""
    with lock:
        old, ea.KP_ROOT = ea.KP_ROOT, kp_root
        try:
            ea.extract(video, make_video=False, verbose=False)
        finally:
            ea.KP_ROOT = old


def copy_kp(src, dst, video):
    d = json.load(open(src, encoding="utf-8"))
    d["video"] = video
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(d, open(dst, "w", encoding="utf-8"))


def setup():
    """Make sure every row has a source clip + source keypoints and the tool's columns. Safe to run again."""
    global rows, fields
    rows = list(csv.DictReader(open(META, encoding="utf-8-sig")))
    fields = list(rows[0].keys())
    for c in ("trim_start", "trim_end", "applied"):
        if c not in fields:
            fields.append(c)
    for r in rows:
        name, sv, sk = r["video"], src_video(r), src_kp(r)
        if not os.path.exists(sv) and r.get("applied", "").startswith("excluded|") and r["status"] == "excluded":
            continue   # excluded and its source deleted on purpose: keep the CSV row as a record, hide it here
        fresh = not os.path.exists(sv)
        if fresh:
            cand = [dst_video(r), f"{OLD_EXCLUDED}/{name}.mp4"]
            src = next((c for c in cand if os.path.exists(c)), None)
            if src is None:
                raise SystemExit(f"no video found for {name} (looked in {cand})")
            os.makedirs(os.path.dirname(sv), exist_ok=True)
            shutil.copyfile(src, sv)
        if not os.path.exists(sk):
            # data/video still holds the untouched clip on the first run, so its keypoints are the source's
            if fresh and r.get("status") != "excluded" and os.path.exists(dst_kp(r)):
                copy_kp(dst_kp(r), sk, sv)
            else:
                print(f"extracting keypoints of {sv}", flush=True)
                extract_to(sv, SRC_KP)
        kp = json.load(open(sk, encoding="utf-8"))
        n = len(kp["frames"])
        info[name] = {"n": n, "fps": kp["fps"], "w": kp["width"], "h": kp["height"], "dominant": kp["dominant_hand"]}
        if not r.get("trim_start"):
            r["trim_start"], r["trim_end"] = "1", str(n)
        if not r.get("applied"):
            r["applied"] = sig(r)   # first run: data/video already matches the current status
        by_name[name] = r
    save_meta()


def clip_json(r):
    return {**r, **info[r["video"]], "trim_start": int(r["trim_start"]), "trim_end": int(r["trim_end"]),
            "pending": sig(r) != r["applied"]}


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
        cap = cv2.VideoCapture(src_video(by_name[name]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, info[name]["n"] // 2)
        ok, img = cap.read()
        if not ok:
            return b""
        h, w = img.shape[:2]
        img = cv2.resize(img, (int(w * 108 / h), 108), interpolation=cv2.INTER_AREA)
        thumb_cache[name] = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    return thumb_cache[name]


def kp_compact(name):
    """Source keypoints, only what the overlay draws: pose 0-24 [x, y, vis], hands [x, y]."""
    if name not in kp_cache:
        d = json.load(open(src_kp(by_name[name]), encoding="utf-8"))
        xy = lambda pts: [[round(p[0], 1), round(p[1], 1)] for p in pts] if pts else None
        kp_cache[name] = [{"p": [[round(p[0], 1), round(p[1], 1), p[3]] for p in f["pose"][:25]] if f["pose"] else None,
                           "l": xy(f["left_hand"]), "r": xy(f["right_hand"])} for f in d["frames"]]
    return kp_cache[name]


def update(name, body):
    r, n = by_name[name], info[name]["n"]
    if "status" in body:
        if body["status"] not in STATUSES:
            raise ValueError("bad status")
        r["status"] = body["status"]
    if "note" in body:
        r["note"] = str(body["note"])[:500].replace("\r", " ").replace("\n", " ")
    if "trim_start" in body or "trim_end" in body:
        s, e = int(body.get("trim_start", r["trim_start"])), int(body.get("trim_end", r["trim_end"]))
        if not 1 <= s < e <= n:
            raise ValueError(f"구간은 1 ≤ 시작 < 끝 ≤ {n} 이어야 해요")
        r["trim_start"], r["trim_end"] = str(s), str(e)
    save_meta()
    return clip_json(r)


def cut(src, s, e, dst):
    cap = cv2.VideoCapture(src)
    fps, w, h = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    vw = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    i = 0
    while i < e:
        ok, img = cap.read()
        if not ok:
            break
        if i >= s - 1:
            vw.write(img)
        i += 1
    vw.release()


def apply_all():
    log = []
    for r in rows:
        if sig(r) == r["applied"]:
            continue
        name, n = r["video"], info[r["video"]]["n"]
        s, e = int(r["trim_start"]), int(r["trim_end"])
        dv, dk = dst_video(r), dst_kp(r)
        if r["status"] == "excluded":
            for p in (dv, dk):
                if os.path.exists(p):
                    os.remove(p)
            log.append(f"{name}: 제외 → data/video, data/keypoint에서 삭제")
        elif s == 1 and e == n:
            os.makedirs(os.path.dirname(dv), exist_ok=True)
            shutil.copyfile(src_video(r), dv)
            copy_kp(src_kp(r), dk, dv)
            log.append(f"{name}: 전체 {n}프레임 사용")
        else:
            cut(src_video(r), s, e, dv)
            if os.path.exists(dk):
                os.remove(dk)
            ea.extract(dv, make_video=False, verbose=False)
            log.append(f"{name}: {s}–{e} 프레임({e - s + 1}개)으로 잘라서 키포인트 다시 추출")
        r["applied"] = sig(r)
        save_meta()
        print(log[-1], flush=True)
    return log or ["적용할 변경이 없어요"]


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
            return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
        if parts == ["api", "clips"]:
            with lock:
                return self.js([clip_json(r) for r in by_name.values()])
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
                if parts == ["api", "apply"]:
                    log = apply_all()
                    return self.js({"log": log, "clips": [clip_json(r) for r in by_name.values()]})
                if len(parts) == 3 and parts[:2] == ["api", "clip"] and parts[2] in by_name:
                    return self.js(update(parts[2], body))
            self.js({"error": "not found"}, 404)
        except PermissionError:
            self.js({"error": "data/wlasl_meta.csv가 다른 프로그램(Excel 등)에서 열려 있어서 저장하지 못했어요. 닫고 다시 해 주세요."}, 409)
        except ValueError as e:
            self.js({"error": str(e)}, 400)


PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WLASL 클립 검토</title>
<style>
:root{--bg:#f4f4f2;--fg:#1a1a1a;--mute:#6b6b6b;--card:#fff;--line:#deded9;--ok:#15803d;--rev:#b45309;--ex:#b91c1c;--acc:#1d4ed8;--sel:#e6edfb;--track:#e4e4e0;--keep:#bcd0f7}
@media(prefers-color-scheme:dark){:root{--bg:#121212;--fg:#ececec;--mute:#9a9a9a;--card:#1d1d1d;--line:#333;--ok:#4ade80;--rev:#fbbf24;--ex:#f87171;--acc:#93b4ff;--sel:#1d2840;--track:#2a2a2a;--keep:#2d4373}}
*{box-sizing:border-box}html,body{height:100%;margin:0}[hidden]{display:none!important}
body{font:14px/1.45 system-ui,"Malgun Gothic",sans-serif;background:var(--bg);color:var(--fg);display:grid;grid-template-rows:auto 1fr}
button,input{font:inherit;color:inherit}
button{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:4px 10px;cursor:pointer;white-space:nowrap}
button:hover:not(:disabled){border-color:var(--mute)}button.on{background:var(--fg);color:var(--bg);border-color:var(--fg)}button:disabled{opacity:.45;cursor:default}
input{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:4px 8px}
.top{display:flex;align-items:center;gap:16px;padding:10px 16px;border-bottom:1px solid var(--line);background:var(--card)}
.top h1{font-size:16px;margin:0}#counts{color:var(--mute);font-size:13px}
#applyBox{margin-left:auto;display:flex;gap:10px;align-items:center}#pendTxt{font-size:13px;color:var(--acc)}
#applyBtn{background:var(--acc);border-color:var(--acc);color:#fff}
@media(prefers-color-scheme:dark){#applyBtn{color:#111}}
.layout{display:grid;grid-template-columns:340px 1fr;min-height:0}
aside{border-right:1px solid var(--line);display:flex;flex-direction:column;min-height:0;background:var(--card)}
.tabs{display:flex;flex-wrap:wrap;gap:4px;padding:10px;border-bottom:1px solid var(--line)}
#list{overflow:auto;flex:1}
.item{display:flex;gap:10px;padding:7px 10px;border-bottom:1px solid var(--line);cursor:pointer;align-items:center}
.item:hover{background:var(--bg)}.item.sel{background:var(--sel)}
.item img{width:96px;height:58px;object-fit:cover;border-radius:4px;background:#000;flex:none}
.nm{font-family:ui-monospace,Consolas,monospace;font-size:12.5px}.sub{color:var(--mute);font-size:12px}
.badge{display:inline-block;font-size:11px;line-height:16px;padding:0 6px;border-radius:999px;border:1px solid currentColor;margin:2px 4px 0 0}
.s-ok{color:var(--ok)}.s-review{color:var(--rev)}.s-excluded{color:var(--ex)}.b-trim{color:var(--acc)}.b-pend{color:var(--mute);border-style:dashed}
main{overflow:auto;padding:14px 20px 30px;min-width:0}
.ehead{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.ehead h2{font:600 17px ui-monospace,Consolas,monospace;margin:0}
.ehead .nav{margin-left:auto;display:flex;gap:6px}
.meta{color:var(--mute);font-size:13px;margin:4px 0 10px}.meta a{color:var(--acc)}
.stage{position:relative;background:#000;border-radius:8px;display:flex;justify-content:center;min-height:200px}
#cv{max-width:100%;max-height:58vh;display:block}
#loading{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:#ddd;background:rgba(0,0,0,.6)}
#tl{width:100%;height:64px;display:block;margin-top:10px;cursor:pointer;touch-action:none}
.legend{font-size:12px;color:var(--mute);margin-top:2px}.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 10px;vertical-align:-1px}
.row{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:10px}
.row .grp{display:flex;gap:4px;align-items:center}.sep{width:1px;height:22px;background:var(--line);margin:0 6px}
#fno{font-family:ui-monospace,Consolas,monospace;min-width:90px;text-align:center}
.row input[type=number]{width:72px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px;margin-top:12px}
.panel h3{font-size:13px;margin:0 0 6px;color:var(--mute);font-weight:600}
.dec button{padding:7px 16px;font-weight:600}
.dec button[data-s=ok].on{background:var(--ok);border-color:var(--ok);color:#fff}
.dec button[data-s=review].on{background:var(--rev);border-color:var(--rev);color:#fff}
.dec button[data-s=excluded].on{background:var(--ex);border-color:var(--ex);color:#fff}
@media(prefers-color-scheme:dark){.dec button.on{color:#111!important}}
#note{flex:1;min-width:240px}#saved{font-size:12px;color:var(--mute);min-width:70px}#saved.err{color:var(--ex)}
.help{font-size:12px;color:var(--mute);margin-top:14px;line-height:1.8}
kbd{font:11px ui-monospace,Consolas,monospace;border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 5px;background:var(--card)}
dialog{border:1px solid var(--line);border-radius:10px;background:var(--card);color:var(--fg);max-width:640px;width:90vw}
dialog pre{white-space:pre-wrap;font:12.5px/1.6 ui-monospace,Consolas,monospace;max-height:50vh;overflow:auto}
</style></head><body>
<div class="top"><h1>WLASL 클립 검토</h1><span id="counts"></span>
  <span id="applyBox"><span id="pendTxt"></span><button id="applyBtn">data/video에 적용</button></span></div>
<div class="layout">
<aside><div class="tabs" id="tabs"></div><div id="list"></div></aside>
<main>
  <div class="ehead"><h2 id="eName"></h2><span id="eBadges"></span>
    <span class="nav"><button id="prevClip" title="이전 클립 (↑ 또는 K)">↑ 이전</button><button id="nextClip" title="다음 클립 (↓ 또는 J)">다음 ↓</button></span></div>
  <p class="meta" id="eMeta"></p>
  <div class="stage"><canvas id="cv" width="640" height="360"></canvas><div id="loading">불러오는 중…</div></div>
  <canvas id="tl"></canvas>
  <div class="legend">타임라인: <i style="background:rgb(60,140,255)"></i>왼손 감지<i style="background:rgb(255,60,60)"></i>오른손 감지<i style="background:var(--keep)"></i>사용할 구간 · 파란 손잡이를 끌어서 구간 조절, 나머지를 클릭하면 그 프레임으로 이동</div>
  <div class="row">
    <span class="grp"><button id="bPrev" title="이전 프레임 (←)">◀</button><button id="bPlay" title="재생/정지 (Space)">▶ 재생</button><button id="bNext" title="다음 프레임 (→)">▶</button></span>
    <span id="fno"></span><span class="sep"></span>
    <span class="grp">속도 <button data-r="0.25">0.25×</button><button data-r="0.5">0.5×</button><button data-r="1" class="on">1×</button></span><span class="sep"></span>
    <label><input type="checkbox" id="cOverlay" checked> 키포인트 표시</label>
    <label><input type="checkbox" id="cLoop" checked> 사용할 구간만 반복</label>
  </div>
  <div class="panel"><h3>구간 (원본 클립 기준 프레임 번호)</h3>
    <div class="row" style="margin-top:0">시작 <input type="number" id="ts" min="1"> 끝 <input type="number" id="te" min="1">
      <button id="setS" title="I">지금 프레임을 시작으로 <kbd>I</kbd></button><button id="setE" title="O">지금 프레임을 끝으로 <kbd>O</kbd></button>
      <button id="resetT">전체 구간으로</button><span id="trimInfo" class="sub"></span></div></div>
  <div class="panel"><h3>이 클립을</h3>
    <div class="row dec" style="margin-top:0"><button data-s="ok">사용 <kbd>1</kbd></button><button data-s="review">보류 <kbd>2</kbd></button><button data-s="excluded">제외 <kbd>3</kbd></button>
      <input id="note" placeholder="메모 (이유 등)"><span id="saved"></span></div></div>
  <p class="help">
    <kbd>Space</kbd> 재생/정지 · <kbd>←</kbd><kbd>→</kbd> 한 프레임 (<kbd>Shift</kbd>+ 10프레임) · <kbd>I</kbd>/<kbd>O</kbd> 시작/끝 지정 ·
    <kbd>1</kbd><kbd>2</kbd><kbd>3</kbd> 사용/보류/제외 · <kbd>↑</kbd><kbd>↓</kbd> 이전/다음 클립<br>
    결정은 바로 data/wlasl_meta.csv에 저장돼요. 학습 데이터(data/video, data/keypoint)에는 오른쪽 위 <b>적용</b>을 눌러야 반영돼요.
    보류는 data/video에 남아 있고, 제외는 삭제돼요(원본은 data/wlasl_source에 그대로 있어서 언제든 되돌릴 수 있어요).</p>
</main></div>
<dialog id="dlg"><h3 id="dlgT"></h3><pre id="dlgB"></pre><form method="dialog" style="text-align:right"><button>닫기</button></form></dialog>
<script>
const $=id=>document.getElementById(id);
const ST={ok:'사용',review:'보류',excluded:'제외'};
const WORDS=['hello','no','yes','what','you'];
const HP=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[0,9],[9,10],[10,11],[11,12],[0,13],[13,14],[14,15],[15,16],[0,17],[17,18],[18,19],[19,20]];
const PP=[[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[0,1],[1,2],[2,3],[0,4],[4,5],[5,6],[9,10]];
let clips=[],tab='review',shown=[],cur=null,imgs=[],kp=null,fi=0,playing=false,speed=1,acc=0,last=0,tok=0,saveT=null,drag=null;

async function api(url,body){const r=await fetch(url,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);return j}
const trimmed=c=>c.trim_start!==1||c.trim_end!==c.n;
function inTab(c,t){return t==='all'||(t==='review'?c.status!=='ok':c.word===t)}

async function init(){clips=await api('/api/clips');setTab(location.hash.slice(1)||'review');}
function setTab(t){tab=t;shown=clips.filter(c=>inTab(c,t)).map(c=>c.video);location.hash=t;renderTabs();renderList();
  if(!cur||!shown.includes(cur.video)){if(shown.length)open(shown[0]);}}
function renderTabs(){const n=t=>clips.filter(c=>inTab(c,t)).length;
  $('tabs').innerHTML=[['review','검토 필요'],...WORDS.map(w=>[w,w]),['all','전체']].map(([t,l])=>`<button data-t="${t}" class="${t===tab?'on':''}">${l} ${n(t)}</button>`).join('');
  $('tabs').querySelectorAll('button').forEach(b=>b.onclick=()=>setTab(b.dataset.t));
  const k=s=>clips.filter(c=>c.status===s).length,p=clips.filter(c=>c.pending).length;
  $('counts').textContent=`사용 ${k('ok')} · 보류 ${k('review')} · 제외 ${k('excluded')} · 구간 수정 ${clips.filter(trimmed).length}`;
  $('pendTxt').textContent=p?`적용 대기 ${p}개`:'모두 적용됨';$('applyBtn').disabled=!p;}
function badges(c){return `<span class="badge s-${c.status}">${ST[c.status]}</span>`+(trimmed(c)?`<span class="badge b-trim">${c.trim_start}–${c.trim_end}</span>`:'')+(c.pending?'<span class="badge b-pend">적용 대기</span>':'')}
function renderList(){$('list').innerHTML=shown.map(v=>{const c=clips.find(x=>x.video===v);
  return `<div class="item${cur&&cur.video===v?' sel':''}" data-v="${v}"><img loading="lazy" src="/thumb/${v}.jpg"><div><div class="nm">${v.replace('wlasl_','')}</div><div class="sub">${c.source} · ${c.n}f</div><div>${badges(c)}</div></div></div>`}).join('');
  $('list').querySelectorAll('.item').forEach(e=>e.onclick=()=>open(e.dataset.v));}
function refreshItem(c){const e=$('list').querySelector(`[data-v="${c.video}"]`);if(e)e.lastElementChild.lastElementChild.innerHTML=badges(c);
  if(cur&&cur.video===c.video)$('eBadges').innerHTML=badges(c);renderTabs();}

async function open(v){const my=++tok;pause();cur=clips.find(c=>c.video===v);imgs=[];kp=null;
  document.querySelectorAll('.item').forEach(e=>e.classList.toggle('sel',e.dataset.v===v));
  const s=$('list').querySelector(`[data-v="${v}"]`);if(s)s.scrollIntoView({block:'nearest'});
  $('eName').textContent=v;$('eBadges').innerHTML=badges(cur);
  $('eMeta').innerHTML=`${cur.word.toUpperCase()} · ${cur.source} · <a href="${cur.url}" target="_blank" rel="noopener">원본 링크</a> · ${cur.w}×${cur.h} · ${(+cur.fps).toFixed(2)}fps · ${cur.n}프레임 · 우세손 ${cur.dominant} · WLASL signer ${cur.signer_id}, split ${cur.wlasl_split}`+(cur.word==='what'?` · 동작 변형 ${cur.variation_id}`:'');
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
  const out=fi<cur.trim_start-1||fi>cur.trim_end-1;
  if(out){g.fillStyle='rgba(0,0,0,.55)';g.fillRect(0,0,cv.width,cv.height)}
  g.font='bold 14px system-ui,sans-serif';const lab=`frame ${fi+1}/${cur.n}`+(out?'  · 잘라낼 구간':'');
  g.fillStyle='rgba(0,0,0,.6)';g.fillRect(6,6,g.measureText(lab).width+14,24);g.fillStyle=out?'#fbbf24':'#fff';g.fillText(lab,13,23)}
function css(v){return getComputedStyle(document.documentElement).getPropertyValue(v).trim()}
function drawTL(){const c=$('tl'),d=devicePixelRatio||1,W=c.clientWidth,H=64;if(c.width!==W*d){c.width=W*d;c.height=H*d}
  const g=c.getContext('2d');g.setTransform(d,0,0,d,0,0);g.clearRect(0,0,W,H);if(!cur)return;const n=cur.n,cw=W/n;
  g.fillStyle=css('--track');g.fillRect(0,0,W,H);
  if(kp)kp.forEach((f,i)=>{if(f.l){g.fillStyle='rgb(60,140,255)';g.fillRect(i*cw,2,Math.max(cw,1),9)}if(f.r){g.fillStyle='rgb(255,60,60)';g.fillRect(i*cw,13,Math.max(cw,1),9)}});
  const x0=(cur.trim_start-1)*cw,x1=cur.trim_end*cw;g.fillStyle=css('--keep');g.fillRect(x0,26,x1-x0,36);
  g.fillStyle=css('--acc');for(const x of[x0,x1]){g.fillRect(x-3,24,6,40)}
  if(n<=150){g.fillStyle=css('--mute');for(let i=0;i<n;i++)if((i+1)%10===0)g.fillRect((i+.5)*cw,56,1,6)}
  const px=(fi+.5)*cw;g.fillStyle=css('--fg');g.fillRect(px-1,0,2,H)}

function play(){playing=true;$('bPlay').textContent='⏸ 정지';last=performance.now();acc=0}
function pause(){playing=false;$('bPlay').textContent='▶ 재생'}
function bounds(){return $('cLoop').checked?[cur.trim_start-1,cur.trim_end-1]:[0,cur.n-1]}
function seek(i){fi=Math.max(0,Math.min(cur.n-1,i));draw()}
function tick(t){if(playing&&imgs.length){acc+=(t-last)/1000*cur.fps*speed;let moved=false;const[lo,hi]=bounds();
    while(acc>=1){acc-=1;fi++;if(fi>hi||fi<lo)fi=lo;moved=true}if(moved)draw()}last=t;requestAnimationFrame(tick)}
requestAnimationFrame(tick);

function syncControls(){$('ts').value=cur.trim_start;$('te').value=cur.trim_end;$('ts').max=$('te').max=cur.n;
  $('trimInfo').textContent=`${cur.trim_end-cur.trim_start+1}프레임 사용`+(trimmed(cur)?` (원본 ${cur.n}프레임)`:' (전체)');
  document.querySelectorAll('.dec button').forEach(b=>b.classList.toggle('on',b.dataset.s===cur.status))}
function setTrim(s,e,save=true){s=Math.round(s);e=Math.round(e);s=Math.max(1,Math.min(s,cur.n-1));e=Math.max(s+1,Math.min(e,cur.n));
  cur.trim_start=s;cur.trim_end=e;syncControls();draw();if(save)queueSave({trim_start:s,trim_end:e})}
function setStatus(s){cur.status=s;syncControls();queueSave({status:s},0)}
let pendingBody={};
function queueSave(b,delay=400){Object.assign(pendingBody,b);const c=cur;clearTimeout(saveT);$('saved').className='';$('saved').textContent='저장 중…';
  saveT=setTimeout(async()=>{const body=pendingBody;pendingBody={};
    try{const u=await api('/api/clip/'+c.video,body);Object.assign(c,u);refreshItem(c);if(cur===c){$('saved').textContent='저장됨 ✓'}}
    catch(e){$('saved').className='err';$('saved').textContent=e.message}},delay)}

$('bPlay').onclick=()=>playing?pause():play();
$('bPrev').onclick=()=>{pause();seek(fi-1)};$('bNext').onclick=()=>{pause();seek(fi+1)};
document.querySelectorAll('[data-r]').forEach(b=>b.onclick=()=>{speed=+b.dataset.r;document.querySelectorAll('[data-r]').forEach(x=>x.classList.toggle('on',x===b))});
$('cOverlay').onchange=draw;$('cLoop').onchange=draw;
$('setS').onclick=()=>setTrim(fi+1,cur.trim_end);$('setE').onclick=()=>setTrim(cur.trim_start,fi+1);
$('resetT').onclick=()=>setTrim(1,cur.n);
$('ts').onchange=()=>setTrim(+$('ts').value,cur.trim_end);$('te').onchange=()=>setTrim(cur.trim_start,+$('te').value);
document.querySelectorAll('.dec button').forEach(b=>b.onclick=()=>setStatus(b.dataset.s));
$('note').oninput=()=>{cur.note=$('note').value;queueSave({note:cur.note},700)};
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
  else if(k==='ArrowDown'||k==='KeyJ'){e.preventDefault();nav(1)}else if(k==='ArrowUp'||k==='KeyK'){e.preventDefault();nav(-1)}
  else if(k==='KeyI')setTrim(fi+1,cur.trim_end);else if(k==='KeyO')setTrim(cur.trim_start,fi+1);
  else if(k==='Digit1')setStatus('ok');else if(k==='Digit2')setStatus('review');else if(k==='Digit3')setStatus('excluded')});

$('applyBtn').onclick=async()=>{const p=clips.filter(c=>c.pending);
  const ex=p.filter(c=>c.status==='excluded').length,cut=p.filter(c=>c.status!=='excluded'&&trimmed(c)).length,full=p.length-ex-cut;
  if(!confirm(`적용할 변경 ${p.length}개\n- 제외(data/video, data/keypoint에서 삭제): ${ex}개\n- 구간 잘라서 키포인트 다시 추출: ${cut}개\n- 전체 구간으로 되돌리기/복원: ${full}개\n\n진행할까요?`))return;
  const b=$('applyBtn');b.disabled=true;b.textContent='적용 중… (키포인트 추출은 클립당 수 초)';
  try{const r=await api('/api/apply',{});r.clips.forEach(u=>Object.assign(clips.find(c=>c.video===u.video),u));renderList();renderTabs();if(cur)$('eBadges').innerHTML=badges(cur);
    $('dlgT').textContent='적용 결과';$('dlgB').textContent=r.log.join('\n')}
  catch(e){$('dlgT').textContent='오류';$('dlgB').textContent=e.message}
  b.textContent='data/video에 적용';renderTabs();$('dlg').showModal()};
init();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")   # Korean / "–" in logs must never break a request on a cp949 console
    os.chdir(ROOT)
    setup()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"WLASL 검토 도구: {url}   (Ctrl+C로 종료)", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
