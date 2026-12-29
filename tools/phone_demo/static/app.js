// 폰 시연 페이지: 카메라 -> MediaPipe Holistic (폰에서) -> 좌표만 WebSocket으로 서버에 -> 결과 표시.
// 서버로 보내는 좌표는 좌우 반전하지 않은 원본 기준이다 (화면만 거울처럼 보여 준다).
"use strict";

const HOLISTIC_CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/holistic@0.5.1675471629";
const params = new URLSearchParams(location.search);
// 학습 데이터는 model_complexity=2로 뽑았지만 폰에서는 무겁다. 기본 1, 성능이 되면 ?mc=2
const MODEL_COMPLEXITY = [0, 1, 2].includes(Number(params.get("mc"))) ? Number(params.get("mc")) : 1;
const MAX_FPS = Number(params.get("fps")) || 15;      // 구간 자르기는 12fps에서도 검증됨
const FACE_POINTS = [61, 152, 291];                    // 서버의 얼굴 기준점 계산에 필요한 점만
// MediaPipe pose 33점의 좌우 짝 (좌우 바꾸기용)
const POSE_PAIRS = [[1, 4], [2, 5], [3, 6], [7, 8], [9, 10], [11, 12], [13, 14], [15, 16], [17, 18], [19, 20],
  [21, 22], [23, 24], [25, 26], [27, 28], [29, 30], [31, 32]];
const $ = id => document.getElementById(id);
const els = {
  start: $("start"), startBtn: $("startBtn"), startError: $("startError"), app: $("app"), cam: $("cam"),
  conn: $("conn"), line: $("line"), countdown: $("countdown"), notice: $("notice"),
};
let ws = null, retry = 0, kicked = false;
let swap = localStorage.getItem("swapHands") === "1";
let lastSent = 0;
let line = null;
let desktop = false;
// ------------------------------------------------------------------ 서버 연결
function connect() {
  const url = (location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws";
  ws = new WebSocket(url);
  setConn("Connecting…", "");
  ws.onopen = () => { retry = 0; setConn("Connected", "ok"); };
  ws.onmessage = (e) => onServer(JSON.parse(e.data));
  ws.onclose = (e) => {
    if (e.code === 4000) { kicked = true; setConn("Another device connected. Reload to reconnect.", "bad"); return; }
    setConn("Disconnected. Reconnecting…", "bad");
    if (!kicked) setTimeout(connect, Math.min(5000, 500 * 2 ** retry++));
  };
}
function setConn(text, cls) {
  els.conn.textContent = text;
  els.conn.style.setProperty("--dot", cls === "bad" ? "var(--rec)" : "var(--muted)");
  desktop = false;
  showOverlay({});
}

function showOverlay(msg) {
  if (msg.text) els.conn.textContent = msg.text;
  if (msg.color) els.conn.style.setProperty("--dot", msg.color);
  els.cam.parentElement.classList.toggle("recording", !!msg.recording);
  els.countdown.hidden = msg.countdown == null;
  els.countdown.textContent = msg.countdown ?? "";
  els.notice.hidden = !msg.notice;
  if (msg.notice) {
    els.notice.firstElementChild.textContent = msg.notice[0];
    els.notice.lastElementChild.textContent = msg.notice[1];
  }
  line = msg.line;
  positionLine();
}

function positionLine() {
  const video = els.cam;
  const height = video.clientHeight;
  const scaled = Math.max(height, video.clientWidth * video.videoHeight / video.videoWidth);
  const y = height / 2 + (line - 0.5) * scaled;
  els.line.hidden = line == null || !(y > 0 && y < height);
  if (!els.line.hidden) els.line.style.top = y + "px";
}
window.addEventListener("resize", positionLine);
els.cam.addEventListener("resize", positionLine);

function onServer(msg) {
  if (msg.type === "camera") {
    desktop = true;
    showOverlay(msg);
  } else if (msg.type === "error" || msg.type === "status") {
    els.conn.textContent = msg.type === "status" ? "Getting ready…" : "Recognition error. Try again.";
  } else if (msg.type === "result" && !desktop && !msg.desktop) {
    if (msg.event === "guide_requested") ws.send(JSON.stringify({type: "command", name: "skip_guide"}));
    const seg = msg.segmenter;
    const prompts = {
      asl: "Sign in ASL", guide: "Get ready", preparing: "Get ready",
      ksl: "Sign in KSL", success: "Correct!", closed: "Session ended",
    };
    showOverlay({
      text: seg?.recording ? "Watching…" : seg?.waiting ? "Lower your hands, then go again" : prompts[msg.state],
      recording: seg?.recording,
      countdown: msg.state === "preparing" ? Math.ceil(msg.remaining_seconds) : null,
      line: seg?.line_y == null ? null : seg.line_y / els.cam.videoHeight,
    });
  }
}

function px(lms, w, h, withVis) {
  if (!lms || !lms.length) return null;
  return lms.map((p) => withVis
    ? [round(p.x * w, 1), round(p.y * h, 1), round(p.z, 4), round(p.visibility ?? 1, 3)]
    : [round(p.x * w, 1), round(p.y * h, 1), round(p.z, 4)]);
}
function round(v, d) { const k = 10 ** d; return Math.round(v * k) / k; }

function toMessage(r, w, h) {
  let pose = px(r.poseLandmarks, w, h, true);
  let lh = px(r.leftHandLandmarks, w, h, false), rh = px(r.rightHandLandmarks, w, h, false);
  let face = null;
  if (r.faceLandmarks && r.faceLandmarks.length >= 468) {
    face = {};
    for (const i of FACE_POINTS) { const p = r.faceLandmarks[i]; face[i] = [round(p.x * w, 1), round(p.y * h, 1), round(p.z, 4)]; }
  }
  if (swap) {                                          // 카메라가 이미 거울 영상을 줄 때: 원본 방향으로 되돌린다
    const flip = (pts) => pts && pts.map((p) => [w - p[0], ...p.slice(1)]);
    pose = flip(pose);
    if (pose) for (const [a, b] of POSE_PAIRS) [pose[a], pose[b]] = [pose[b], pose[a]];
    [lh, rh] = [flip(rh), flip(lh)];
    if (face) face = { 61: [w - face[291][0], ...face[291].slice(1)], 152: [w - face[152][0], ...face[152].slice(1)], 291: [w - face[61][0], ...face[61].slice(1)] };
  }
  return { type: "frame", t: performance.now() / 1000, w, h, pose, lh, rh, face };
}

async function start() {
  els.startBtn.disabled = true;
  els.startBtn.textContent = "Getting ready…";
  try {
    if (!window.isSecureContext) throw new Error("Open the HTTPS link to use your camera.");
    if (typeof Holistic === "undefined") throw new Error("Could not load MediaPipe. Check your connection.");
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false, video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } } });
    els.cam.srcObject = stream;
    els.start.hidden = true;
    els.app.hidden = false;
    await els.cam.play();

    const holistic = new Holistic({ locateFile: (f) => `${HOLISTIC_CDN}/${f}` });
    // tools/keypoints.py HOLISTIC_SETTINGS와 같게 (model_complexity만 폰 성능에 맞춤)
    holistic.setOptions({ modelComplexity: MODEL_COMPLEXITY, smoothLandmarks: true, enableSegmentation: false,
      refineFaceLandmarks: false, minDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
    holistic.onResults(onResults);
    await holistic.initialize();

    connect();
    loop(holistic);
  } catch (err) {
    els.cam.srcObject?.getTracks().forEach(track => track.stop());
    els.app.hidden = true;
    els.start.hidden = false;
    els.startError.hidden = false;
    els.startError.textContent = err.name === "NotAllowedError" ? "Allow camera access and try again."
      : !window.isSecureContext || typeof Holistic === "undefined" ? err.message
      : "Could not start the camera. Check your camera settings and try again.";
    els.startBtn.disabled = false;
    els.startBtn.textContent = "Try again";
  }
}

async function loop(holistic) {
  let busy = false;
  const step = async () => {
    const now = performance.now();
    if (!busy && els.cam.readyState >= 2 && now - lastSent >= 1000 / MAX_FPS) {
      busy = true;
      lastSent = now;
      try { await holistic.send({ image: els.cam }); } catch (e) { console.error(e); }
      busy = false;
    }
    requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function onResults(r) {
  const w = els.cam.videoWidth, h = els.cam.videoHeight;
  if (!w || !h) return;
  const msg = toMessage(r, w, h);
  // 네트워크가 밀리면 쌓지 않고 건너뛴다 (서버도 최신 프레임만 처리)
  if (ws && ws.readyState === WebSocket.OPEN && ws.bufferedAmount < 64 * 1024) ws.send(JSON.stringify(msg));
}

els.startBtn.addEventListener("click", start);
start();
