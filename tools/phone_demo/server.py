"""폰 시연용 서버 (C 방식): 폰 브라우저가 MediaPipe JS로 뽑은 좌표만 받아 SignPipeline으로 판정하고 결과를 돌려준다.

    폰 브라우저 (static/)                          이 서버
    카메라 -> MediaPipe Holistic JS -> 좌표 ── WebSocket /ws ──> SignPipeline.process_keypoints -> 결과 ──> 폰 화면

실행 (프로젝트 루트에서):
    .venv\\Scripts\\python.exe -m tools.phone_demo.server              # http://localhost:8000 (PC 브라우저로 바로 시험)
    .venv\\Scripts\\python.exe -m tools.phone_demo.server --port 8080
폰에서 쓰려면 HTTPS 주소가 필요하다 (폰 브라우저는 HTTPS에서만 카메라를 켠다). tools/phone_demo/README.md 참고.
PC 관전 화면: http://localhost:8000/view (보기 전용, 서버 PC에서만 열림. 폰 연결을 끊지 않는다)

규칙
    - 파이프라인 호출은 전용 스레드 하나에서 순서대로 실행한다 (tools/pipeline/README.md).
    - 프레임이 밀리면 가장 최근 프레임만 처리한다. 버튼 명령은 받은 순서대로, 프레임보다 먼저 처리한다.
    - 시연용이라 한 번에 폰 한 대만 연결한다. 새 연결이 오면 이전 연결을 닫는다.
    - 영상은 받지 않는다. 좌표만 오고, 안내 영상(data/kr_temp)만 폰으로 보낸다.

폰이 보내는 메시지 (JSON)
    {"type": "frame", "t": 초, "w": 폭px, "h": 높이px,
     "pose": [[x, y, z, visibility] x 33] | null,       좌표는 픽셀, 좌우 반전하지 않은 화면 기준
     "lh": [[x, y, z] x 21] | null, "rh": ... | null,   사람의 왼손 / 오른손
     "face": {"61": [x, y, z], "152": [...], "291": [...]} | null}   얼굴 기준점에 쓰는 점만 (face_anchors.py)
    {"type": "command", "name": "reset" | "start_guide" | "start_ksl" | "guide_finished" | "skip_guide" | "replay_guide",
     "word": "hello" ...}
서버가 보내는 메시지: {"type": "result", ...파이프라인 snapshot..., "guide": {"url", "available"}, "segmenter": {...}}
                      {"type": "status", "message": ...}, {"type": "error", "message": ...}
"""
import argparse
import asyncio
import concurrent.futures
import contextlib
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from tools.face_anchors import mediapipe_anchors  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
FACE_POINTS = (61, 152, 291)            # mediapipe_anchors가 쓰는 얼굴 점: 입꼬리 오른쪽, 턱, 입꼬리 왼쪽
COMMANDS = ("reset", "start_guide", "start_ksl", "guide_finished", "skip_guide", "replay_guide")
SEND_EVERY = 0.15                       # 바뀐 것이 없을 때 결과를 보내는 최소 간격 (초)
IDLE_TICK = 0.2                         # 프레임이 안 와도 카운트다운이 흐르도록 tick하는 간격 (초)


# ---------------------------------------------------------------- 메시지 -> keypoints.py 형식
def _points(value, n, dims):
    """[[x, y, z(, v)] x n] -> keypoints.py 점 목록 [[x, y, z, visibility]] 또는 None (형식이 틀리면 None)."""
    if not isinstance(value, list) or len(value) != n:
        return None
    out = []
    for p in value:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            return None
        try:
            x, y = float(p[0]), float(p[1])
            z = float(p[2]) if len(p) > 2 and p[2] is not None else 0.0
            v = float(p[3]) if dims == 4 and len(p) > 3 and p[3] is not None else 1.0
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(a) for a in (x, y, z, v)):
            return None
        out.append([x, y, z, v])
    return out


def to_keypoints(msg):
    """폰 frame 메시지 -> (keypoints.py 프레임 dict, 폭, 높이). 얼굴은 기준점만 계산하고 원본 face는 넣지 않는다."""
    w, h = int(msg.get("w") or 0), int(msg.get("h") or 0)
    pose = _points(msg.get("pose"), 33, 4)
    face = None
    raw_face = msg.get("face")
    if isinstance(raw_face, dict):
        face = [None] * 468
        for i in FACE_POINTS:
            pts = _points([raw_face.get(str(i))], 1, 3) if raw_face.get(str(i)) is not None else None
            face[i] = pts[0] if pts else None
    kp = {"pose": pose, "left_hand": _points(msg.get("lh"), 21, 3), "right_hand": _points(msg.get("rh"), 21, 3),
          "face": None}
    kp["face_anchors"] = mediapipe_anchors(pose, face)
    return kp, w, h


def jsonable(value):
    """numpy 숫자 / NaN이 섞인 snapshot을 JSON으로 보낼 수 있게 바꾼다 (NaN, inf -> None)."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class Clock:
    """폰의 프레임 시각을 서버 monotonic 시계에 맞추고, 파이프라인에 넘기는 시간이 거꾸로 가지 않게 한다."""

    def __init__(self):
        self.offset, self.last = None, None

    def frame(self, t):
        now = time.monotonic()
        if isinstance(t, (int, float)) and math.isfinite(t):
            if self.offset is None:
                self.offset = now - t
            now = t + self.offset
        return self._keep(now)

    def now(self):
        return self._keep(time.monotonic())

    def _keep(self, now):
        if self.last is not None and now < self.last:
            now = self.last
        self.last = now
        return now


# ---------------------------------------------------------------- 파이프라인 세션 (작업 스레드 전용)
class Session:
    """SignPipeline 하나를 감싼다. 모든 메서드는 작업 스레드에서만 부른다."""

    def __init__(self, pipeline):
        self.p, self.clock = pipeline, Clock()

    def warm_up(self):
        """첫 시도에서 모델 로딩으로 몇 초 멈추지 않도록 ASL·KSL 인식기를 미리 불러온다.
        SignPipeline에 공개 로딩 함수가 없어 내부 _model을 부른다 (불러온 모델은 파이프라인이 그대로 재사용)."""
        if hasattr(self.p, "_model"):
            self.p._model("asl")
            self.p._model("ksl")

    def command(self, name, word=None):
        if name not in COMMANDS:
            raise ValueError(f"알 수 없는 명령입니다: {name}")
        if name == "reset":
            self.clock = Clock()
            return self.p.reset()
        if name in ("start_guide", "start_ksl") and not word:
            raise ValueError("단어가 필요합니다.")
        if name == "start_guide":
            return self.p.start_guide(word)
        if name == "start_ksl":
            return self.p.start_ksl(word, now=self.clock.now())
        if name == "replay_guide":
            return self.p.replay_guide()
        return getattr(self.p, name)(now=self.clock.now())          # guide_finished / skip_guide

    def frame(self, msg):
        kp, w, h = to_keypoints(msg)
        return self.p.process_keypoints(kp, now=self.clock.frame(msg.get("t")), width=w, height=h)

    def tick(self):
        return self.p.tick(now=self.clock.now())

    def view(self, snapshot):
        """snapshot -> 폰으로 보낼 결과. 로컬 파일 경로 대신 안내 영상 URL, 구간 자르기 상태를 붙인다."""
        out = jsonable(snapshot)
        guide = snapshot.get("guide")
        target = snapshot.get("target")
        out["guide"] = None if guide is None else {
            "available": bool(guide.get("available")),
            "url": f"/guide/{target['label']}" if guide.get("available") and target else None}
        seg = getattr(self.p, "_seg", None)                          # 시연 화면용 읽기 전용 (노란 선, 녹화 중)
        line = seg.line_y() if seg is not None else None
        out["segmenter"] = None if seg is None else {
            "line_y": None if line is None else float(line), "recording": bool(seg.recording()),
            "waiting": bool(seg.waiting()), "still": float(getattr(seg, "still", 0.0))}
        feedback = out.get("feedback")
        if isinstance(feedback, dict):                               # 앱과 같은 한국어 안내 문구
            from tools.ksl.sign_feedback import message_ko
            for issue in feedback.get("issues") or []:
                try:
                    issue["text"] = message_ko(issue)
                except (KeyError, TypeError):
                    issue["text"] = str(issue.get("code"))
        out["type"] = "result"
        return out


# ---------------------------------------------------------------- PC 관전 화면
LOCAL_HOSTS = ("127.0.0.1", "::1", "localhost", "testclient")      # testclient = fastapi TestClient
PROXY_HEADERS = ("cf-connecting-ip", "x-forwarded-for", "forwarded")


def is_local(conn):
    """PC 본인 접속인지. 터널(cloudflared, ngrok)도 서버에는 127.0.0.1로 들어오므로 프록시 헤더가 있으면 외부로 본다."""
    host = conn.client.host if conn.client else ""
    return host in LOCAL_HOSTS and not any(h in conn.headers for h in PROXY_HEADERS)


class Viewer:
    """관전 화면 하나. 느려도 폰 처리를 막지 않도록 보낼 메시지를 큐에 넣고, 가득 차면 오래된 것부터 버린다."""

    def __init__(self, size=60):
        self.queue = asyncio.Queue(maxsize=size)

    def push(self, msg):
        while self.queue.full():
            self.queue.get_nowait()
        self.queue.put_nowait(msg)


# ---------------------------------------------------------------- 서버
def create_app(make_pipeline=None):
    """make_pipeline: SignPipeline을 만드는 함수 (테스트에서 바꿔 끼운다). 기본: form_check=True (앱과 같음)."""
    if make_pipeline is None:
        def make_pipeline():
            from tools.pipeline import SignPipeline
            return SignPipeline(form_check=True)

    worker = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="pipeline")
    state = {"session": None, "socket": None, "warm": False, "viewers": set(), "last": None}

    def broadcast(msg):
        for viewer in list(state["viewers"]):
            viewer.push(msg)

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        yield
        if state["session"] is not None:
            worker.submit(state["session"].p.close).result()
        worker.shutdown(wait=False)

    app = FastAPI(title="Sign Practice phone demo", lifespan=lifespan)

    async def run(fn, *args):
        return await asyncio.get_running_loop().run_in_executor(worker, fn, *args)

    def get_session():
        if state["session"] is None:
            state["session"] = Session(make_pipeline())
        return state["session"]

    def get_warm_session():
        session = get_session()
        if not state["warm"]:
            session.warm_up()
            state["warm"] = True
        return session

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/guide/{word}")
    async def guide(word: str):
        # 파이프라인의 안내 설정에 있는 단어만 (임의 경로 접근 방지)
        session = await run(get_session)
        info = session.p.guides.get(word)
        path = (ROOT / info["video"]).resolve() if info and info.get("video") else None
        if path is None or not path.is_file():
            raise HTTPException(404, "안내 영상이 없습니다.")
        return FileResponse(path, media_type="video/mp4")

    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        await socket.accept()
        old, state["socket"] = state["socket"], socket
        if old is not None:                                   # 한 번에 폰 한 대
            try:
                await old.close(code=4000, reason="다른 기기가 연결했어요.")
            except Exception:
                pass
        broadcast({"type": "phone", "connected": True})
        await socket.send_json({"type": "status", "message": "모델을 불러오는 중이에요..."})
        session = await run(get_warm_session)
        latest = {"frame": None}
        commands = asyncio.Queue()
        wake = asyncio.Event()
        sent = {"key": None, "at": 0.0}

        async def send(snapshot, force=False):
            view = await run(session.view, snapshot)
            key = (view["state"], view["event"], view["message"], round(view.get("remaining_seconds") or 0, 1),
                   json.dumps(view["segmenter"], sort_keys=True))
            now = time.monotonic()
            if force or view["event"] or (key != sent["key"] and now - sent["at"] >= SEND_EVERY):
                sent["key"], sent["at"] = key, now
                state["last"] = view
                broadcast(view)
                await socket.send_json(view)

        async def receive():
            while True:
                msg = await socket.receive_json()
                if msg.get("type") == "frame":
                    latest["frame"] = msg                     # 밀리면 이전 프레임은 버린다
                    broadcast(msg)                            # 관전 화면에 골격 그리기용 (서버가 받은 좌표 그대로)
                elif msg.get("type") == "command":
                    await commands.put(msg)
                wake.set()

        async def process():
            await send(await run(session.command, "reset"), force=True)
            while True:
                try:
                    await asyncio.wait_for(wake.wait(), IDLE_TICK)
                except asyncio.TimeoutError:
                    pass
                wake.clear()
                try:
                    while not commands.empty():
                        msg = commands.get_nowait()
                        await send(await run(session.command, msg.get("name"), msg.get("word")), force=True)
                    frame, latest["frame"] = latest["frame"], None
                    await send(await run(session.frame, frame) if frame else await run(session.tick))
                except (ValueError, RuntimeError) as e:       # 잘못된 명령·상태: 연결은 유지하고 알려 준다
                    broadcast({"type": "error", "message": str(e)})
                    await socket.send_json({"type": "error", "message": str(e)})

        tasks = [asyncio.create_task(receive()), asyncio.create_task(process())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
            for t in done:
                if t.exception() and not isinstance(t.exception(), WebSocketDisconnect):
                    raise t.exception()
        except WebSocketDisconnect:
            pass
        finally:
            for t in tasks:
                t.cancel()
            if state["socket"] is socket:
                state["socket"] = None
                broadcast({"type": "phone", "connected": False})

    @app.get("/view")
    async def view_page(request: Request):
        if not is_local(request):
            raise HTTPException(403, "관전 화면은 서버 PC에서만 열 수 있어요 (http://localhost:8000/view).")
        return FileResponse(STATIC / "view.html", headers={"Cache-Control": "no-store"})

    @app.websocket("/ws/view")
    async def ws_view(socket: WebSocket):
        """보기 전용. 폰 연결을 끊지 않고, 명령도 받지 않는다."""
        if not is_local(socket):
            await socket.close(code=4003)
            return
        await socket.accept()
        viewer = Viewer()
        viewer.push({"type": "phone", "connected": state["socket"] is not None})
        if state["last"] is not None:
            viewer.push(state["last"])
        state["viewers"].add(viewer)

        async def pump():
            while True:
                await socket.send_json(await viewer.queue.get())

        async def drain():                                    # 끊김 감지용 (보낸 내용은 무시)
            while True:
                await socket.receive_text()

        tasks = [asyncio.create_task(pump()), asyncio.create_task(drain())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                t.cancel()
            state["viewers"].discard(viewer)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def main():
    import uvicorn
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="0.0.0.0", help="0.0.0.0 = 같은 와이파이의 다른 기기에서도 접속 가능")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--ssl-keyfile", help="자체 서명 인증서로 HTTPS를 직접 열 때 (README 참고)")
    ap.add_argument("--ssl-certfile")
    args = ap.parse_args()
    uvicorn.run(create_app(), host=args.host, port=args.port,
                ssl_keyfile=args.ssl_keyfile, ssl_certfile=args.ssl_certfile, ws_max_size=1 << 20)


if __name__ == "__main__":
    main()
