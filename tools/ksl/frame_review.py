"""브라우저에서 확인용 영상(기본: render_face_review.py 결과)을 한 프레임씩 넘겨 보고, 이상한 프레임에 표시를 남긴다.

ASL trim_review.py처럼 서버가 영상을 프레임별 JPEG로 풀어서 보내므로, 코덱(mp4v / H.264)과 상관없이 정확히 한
프레임씩 볼 수 있다. 영상과 키포인트는 바꾸지 않는다.

사용법 (어디서 실행해도 됨; 경로는 프로젝트 루트 기준):
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py                      # http://127.0.0.1:8767 열림
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py --root output/check/face_anchor_review
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py --port 8800 --no-browser
    Ctrl+C로 종료.

키:  ← →  1프레임 (Shift: 10프레임)   Space  재생 / 멈춤   Home End  처음 / 끝
     ↑ ↓  이전 / 다음 영상             M  이 프레임 표시 (메모와 함께) / 표시 지우기
영상 속 "frame N" 글자는 원본 키포인트 프레임 번호이고, 화면 아래 "영상 프레임"은 이 영상의 프레임 번호다.
표시는 <root>/frame_marks.csv 에 바로 저장된다: video, frame (영상 프레임, 0부터), seconds, note, time.
"""
import argparse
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

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = ROOT / "output/check/face_anchor_review_all"
MARK_FIELDS = ["video", "frame", "seconds", "note", "time"]
CACHE_VIDEOS = 6                 # decoded videos kept in memory

lock = threading.Lock()
cache = OrderedDict()            # video -> {"fps", "w", "h", "frames": [jpeg bytes]}
state = {"root": DEFAULT_ROOT}


def videos(root):
    """Review videos under root (relative, '/'), comparison videos first, then each word folder."""
    found = [p.relative_to(root).as_posix() for p in root.rglob("*.mp4")]
    return sorted(found, key=lambda v: (v.count("/"), v))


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
    frames, w, h = [], 0, 0
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            h, w = img.shape[:2]
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if ok:
                frames.append(jpg.tobytes())
    finally:
        cap.release()
    if not frames:
        raise OSError(f"프레임이 없습니다: {path}")
    return {"fps": fps, "w": w, "h": h, "frames": frames}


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
                return self.js({"root": str(state["root"]), "videos": videos(state["root"])})
            if url.path == "/api/info":
                d = video_data(q["v"])
                marks = [r for r in read_marks() if r["video"] == q["v"]]
                return self.js({"n": len(d["frames"]), "fps": d["fps"], "w": d["w"], "h": d["h"], "marks": marks})
            if url.path == "/frame":
                d = video_data(q["v"])
                i = int(q["i"])
                if 0 <= i < len(d["frames"]):
                    return self.send(200, d["frames"][i], "image/jpeg", cache_ok=True)
        except (KeyError, ValueError, FileNotFoundError):
            pass
        except OSError as e:
            return self.js({"error": str(e)}, 500)
        self.send(404, b"not found", "text/plain")

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if urlparse(self.path).path == "/api/mark" and resolve(state["root"], body["video"]):
                fps = video_data(body["video"])["fps"]
                return self.js(set_mark(body["video"], int(body["frame"]), str(body.get("note", "")), fps,
                                        bool(body.get("remove"))))
            self.js({"error": "not found"}, 404)
        except PermissionError:
            self.js({"error": "frame_marks.csv가 다른 프로그램(Excel 등)에서 열려 있어요. 닫고 다시 해 주세요."}, 409)
        except (KeyError, ValueError, TypeError) as e:
            self.js({"error": str(e)}, 400)


PAGE = r"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>프레임 단위 확인</title>
<style>
body{margin:0;font-family:"Malgun Gothic",system-ui,sans-serif;background:#16141d;color:#e8e4f0;display:flex;height:100vh}
#side{width:270px;overflow:auto;border-right:1px solid #2c2838;padding:8px;font-size:13px;flex:none}
#side .dir{color:#9a93ad;margin:10px 4px 4px;font-weight:700}
#side a{display:block;padding:4px 8px;border-radius:6px;color:#d8d2e6;text-decoration:none;cursor:pointer}
#side a.on{background:#3b3550;color:#fff}#side a .m{color:#ffb22c;float:right}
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
 <div id="bar"><b id="title">영상을 고르세요</b><span id="err"></span></div>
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
  <input id="note" placeholder="메모 (예: 오른손 엄지 튐)" onkeydown="if(event.key==='Enter'){event.preventDefault();mark();this.blur()}">
  <button onclick="mark()">M 이 프레임 표시</button><button onclick="unmark()">표시 지우기</button>
 </div>
 <div id="marks"></div>
 <div class="help">← → 1프레임 (Shift 10) · Space 재생 · Home/End · ↑ ↓ 영상 이동 · M 표시 · 영상 속 "frame N" = 원본 키포인트 프레임 · 표시는 frame_marks.csv에 저장</div>
</div>
<script>
let list=[],cur=null,n=0,fps=30,fi=0,timer=null,imgs=[],marks=[],counts={};
const $=id=>document.getElementById(id);
async function init(){
  const r=await (await fetch('/api/videos')).json();list=r.videos;
  let html='',dir=null;
  for(const v of list){const d=v.includes('/')?v.slice(0,v.lastIndexOf('/')):'비교 영상';
    if(d!==dir){html+=`<div class="dir">${d}</div>`;dir=d}
    html+=`<a data-v="${v}" onclick="open_('${v}')">${v.split('/').pop()}<span class="m"></span></a>`}
  $('side').innerHTML=html||'<p>영상이 없습니다: '+r.root+'</p>';
  if(list.length)open_(list[0]);
}
async function open_(v){
  pause();cur=v;$('err').textContent='';$('title').textContent=v+' (불러오는 중...)';
  document.querySelectorAll('#side a').forEach(a=>a.classList.toggle('on',a.dataset.v===v));
  const res=await fetch('/api/info?v='+encodeURIComponent(v));const d=await res.json();
  if(d.error||!res.ok){$('err').textContent=d.error||'열 수 없음';return}
  if(cur!==v)return;
  n=d.n;fps=d.fps;marks=d.marks;$('slider').max=n-1;$('title').textContent=`${v}  (${d.w}×${d.h}, ${fps.toFixed(1)} fps, ${n}프레임)`;
  imgs=[];for(let i=0;i<n;i++){const im=new Image();im.src=`/frame?v=${encodeURIComponent(v)}&i=${i}`;imgs.push(im)}  // preload
  seek(0);showMarks();
}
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
function nav(d){const i=list.indexOf(cur)+d;if(i>=0&&i<list.length)open_(list[i])}
document.addEventListener('keydown',e=>{
  if(e.target.tagName==='INPUT'&&e.target.type!=='range')return;const k=e.code;
  if(k==='Space'){e.preventDefault();toggle()}
  else if(k==='ArrowRight'||k==='ArrowLeft'){e.preventDefault();step((k==='ArrowRight'?1:-1)*(e.shiftKey?10:1))}
  else if(k==='ArrowDown'){e.preventDefault();nav(1)}else if(k==='ArrowUp'){e.preventDefault();nav(-1)}
  else if(k==='Home'){e.preventDefault();step(-n)}else if(k==='End'){e.preventDefault();step(n)}
  else if(k==='KeyM'){e.preventDefault();pause();$('note').focus()}});
init();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description="확인용 영상을 프레임 단위로 보기")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="영상 폴더 (기본: output/check/face_anchor_review_all)")
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")
    root = a.root if a.root.is_absolute() else ROOT / a.root
    if not root.is_dir():
        raise SystemExit(f"폴더가 없습니다: {root} (먼저 tools/ksl/render_face_review.py 실행)")
    state["root"] = root.resolve()
    os.chdir(ROOT)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"프레임 단위 확인: {url}   ({len(videos(state['root']))}개 영상, {state['root']})  Ctrl+C로 종료", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
