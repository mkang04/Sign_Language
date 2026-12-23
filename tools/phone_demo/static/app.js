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
const HAND_LINKS = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11],
  [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];
const ARM_LINKS = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16]];
const STAGES = { asl: "1 · 영어 수어", guide: "2 · 안내 영상", preparing: "3 · 준비", ksl: "4 · 한국수어", success: "완료", closed: "종료" };

const $ = (id) => document.getElementById(id);
const els = {
  start: $("start"), startBtn: $("startBtn"), startError: $("startError"), app: $("app"), cam: $("cam"),
  overlay: $("overlay"), conn: $("conn"), stage: $("stage"), fps: $("fps"), rec: $("recBadge"),
  countdown: $("countdown"), target: $("target"), message: $("message"), prediction: $("prediction"),
  issues: $("issues"), wordPanel: $("wordPanel"), guidePanel: $("guidePanel"), guide: $("guide"),
  skipBtn: $("skipBtn"), replayBtn: $("replayBtn"), resetBtn: $("resetBtn"), swapBtn: $("swapBtn"),
};
const ctx = els.overlay.getContext("2d");

let ws = null, retry = 0, kicked = false;
let swap = localStorage.getItem("swapHands") === "1";
let last = null;            // 마지막 서버 결과
let lastSent = 0, frames = 0, fpsAt = performance.now();
let latestLandmarks = null;

// ------------------------------------------------------------------ 서버 연결
function connect() {
  const url = (location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws";
  ws = new WebSocket(url);
  setConn("연결 중", "");
  ws.onopen = () => { retry = 0; setConn("연결됨", "ok"); };
  ws.onmessage = (e) => onServer(JSON.parse(e.data));
  ws.onclose = (e) => {
    if (e.code === 4000) { kicked = true; setConn("다른 기기가 연결됨", "bad"); showMessage("다른 기기가 서버에 연결해서 이 화면은 멈췄어요. 새로고침하면 다시 연결돼요.", "bad"); return; }
    setConn("끊김 · 다시 연결 중", "bad");
    if (!kicked) setTimeout(connect, Math.min(5000, 500 * 2 ** retry++));
  };
}
function setConn(text, cls) { els.conn.textContent = text; els.conn.className = "pill " + cls; }
function send(obj) { if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj)); }
function command(name, word) { send({ type: "command", name, word }); }

// ------------------------------------------------------------------ 서버 결과 표시
function onServer(msg) {
  if (msg.type === "status") { showMessage(msg.message, ""); return; }
  if (msg.type === "error") { els.prediction.textContent = "⚠ " + msg.message; return; }
  if (msg.type !== "result") return;
  const prev = last;
  last = msg;
  els.stage.textContent = STAGES[msg.state] || msg.state;
  els.target.textContent = msg.target ? `${msg.target.korean}` : "";

  const tone = msg.state === "success" ? "ok" : ["unrecognized", "mismatched", "form_mismatch"].includes(msg.event) ? "bad" : "";
  if (msg.event || !prev || prev.message !== msg.message) showMessage(msg.message, tone);

  // 마지막 인식 결과 (ASL은 모델 확률, KSL은 거리 비율: 서로 다른 점수)
  const p = msg.prediction;
  if (p && msg.event) {
    const name = p.label ? (p.label + (p.recognized ? "" : " (인정 안 됨)")) : "인식 불가";
    const score = p.language === "asl" ? `확신도 ${fmt(p.confidence)}` : (p.ratio != null ? `거리 비율 ${fmt(p.ratio)}` : "");
    els.prediction.textContent = `${p.language.toUpperCase()} → ${name} ${score}${p.reason ? " · " + p.reason : ""}`;
  } else if (!p && msg.event) {
    els.prediction.textContent = "";
  }
  els.issues.innerHTML = "";
  if (msg.feedback && msg.feedback.issues && !msg.feedback.passed) {
    for (const i of msg.feedback.issues.filter((x) => x.blocking)) {
      const li = document.createElement("li");
      li.textContent = issueText(i);
      els.issues.appendChild(li);
    }
  }

  els.wordPanel.hidden = msg.state !== "asl";
  els.guidePanel.hidden = msg.state !== "guide";
  els.replayBtn.hidden = !["ksl", "success"].includes(msg.state);
  if (msg.event === "guide_requested") playGuide(msg.guide);

  const remaining = msg.remaining_seconds || 0;
  els.countdown.hidden = !(msg.state === "preparing" && remaining > 0);
  els.countdown.textContent = Math.ceil(remaining);
  els.rec.hidden = !(msg.segmenter && msg.segmenter.recording);
}
function fmt(v) { return v == null ? "-" : Number(v).toFixed(2); }
function showMessage(text, tone) {
  els.message.textContent = text || "";
  els.message.parentElement.className = "card message " + (tone || "");
}
function issueText(i) { return i.text || i.code; }      // 문구는 서버가 sign_feedback.message_ko로 붙여 준다

function playGuide(guide) {
  els.skipBtn.textContent = guide && guide.available ? "영상 건너뛰기" : "영상 없음 · 건너뛰기";
  if (!guide || !guide.available || !guide.url) { els.guide.removeAttribute("src"); return; }
  els.guide.src = guide.url + "?t=" + Date.now();      // 같은 영상도 처음부터
  els.guide.currentTime = 0;
  els.guide.play().catch(() => { /* 자동 재생이 막히면 사용자가 재생 버튼을 누른다 */ });
}

// ------------------------------------------------------------------ 버튼
els.wordPanel.addEventListener("click", (e) => {
  const b = e.target.closest(".word");
  if (b) command("start_guide", b.dataset.word);
});
els.guide.addEventListener("ended", () => { if (last && last.state === "guide") command("guide_finished"); });
els.skipBtn.addEventListener("click", () => command("skip_guide"));
els.replayBtn.addEventListener("click", () => command("replay_guide"));
els.resetBtn.addEventListener("click", () => command("reset"));
els.swapBtn.addEventListener("click", () => {
  swap = !swap;
  localStorage.setItem("swapHands", swap ? "1" : "0");
  els.swapBtn.textContent = swap ? "좌우 바꾸기 (켜짐)" : "좌우 바꾸기";
});
els.swapBtn.textContent = swap ? "좌우 바꾸기 (켜짐)" : "좌우 바꾸기";

// ------------------------------------------------------------------ 좌표 -> 서버 메시지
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

// ------------------------------------------------------------------ 화면에 관절과 노란 선 그리기
function draw(msg) {
  const c = els.overlay, w = msg.w, h = msg.h;
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  ctx.clearRect(0, 0, w, h);
  // 노란 선: 손이 이 선 위로 올라가면 녹화 시작 (서버의 구간 자르기 기준)
  const seg = last && last.segmenter;
  if (seg && seg.line_y != null && last && ["asl", "ksl"].includes(last.state)) {
    ctx.strokeStyle = seg.recording ? "#E11D48" : "#FFB22C";
    ctx.lineWidth = Math.max(3, w / 200);
    ctx.setLineDash([w / 40, w / 60]);
    ctx.beginPath(); ctx.moveTo(0, seg.line_y); ctx.lineTo(w, seg.line_y); ctx.stroke();
    ctx.setLineDash([]);
  }
  // 그리는 좌표는 화면 그대로(좌우 바꾸기 전) 써야 영상과 겹친다
  const r = latestLandmarks;
  if (!r) return;
  const P = (lm) => [lm.x * w, lm.y * h];
  const lw = Math.max(2, w / 300);
  if (r.poseLandmarks) line(r.poseLandmarks, ARM_LINKS, "rgba(255,255,255,.8)", lw, P);
  // swap이 켜져 있으면 서버 기준 왼손 = 화면의 rightHandLandmarks
  const left = swap ? r.rightHandLandmarks : r.leftHandLandmarks, right = swap ? r.leftHandLandmarks : r.rightHandLandmarks;
  if (left) line(left, HAND_LINKS, "#2563EB", lw, P);
  if (right) line(right, HAND_LINKS, "#E11D48", lw, P);
}
function line(lms, links, color, width, P) {
  ctx.strokeStyle = color; ctx.lineWidth = width;
  ctx.beginPath();
  for (const [a, b] of links) { const [x1, y1] = P(lms[a]), [x2, y2] = P(lms[b]); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); }
  ctx.stroke();
}

// ------------------------------------------------------------------ 카메라 + MediaPipe
async function start() {
  els.startBtn.disabled = true;
  els.startBtn.textContent = "준비 중...";
  try {
    if (!window.isSecureContext) throw new Error("카메라는 HTTPS 주소(또는 PC의 localhost)에서만 켜져요. README의 HTTPS 방법을 확인하세요.");
    if (typeof Holistic === "undefined") throw new Error("MediaPipe를 불러오지 못했어요. 인터넷 연결을 확인하세요.");
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false, video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } } });
    els.cam.srcObject = stream;
    await els.cam.play();

    const holistic = new Holistic({ locateFile: (f) => `${HOLISTIC_CDN}/${f}` });
    // tools/keypoints.py HOLISTIC_SETTINGS와 같게 (model_complexity만 폰 성능에 맞춤)
    holistic.setOptions({ modelComplexity: MODEL_COMPLEXITY, smoothLandmarks: true, enableSegmentation: false,
      refineFaceLandmarks: false, minDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
    holistic.onResults(onResults);
    await holistic.initialize();

    els.start.hidden = true;
    els.app.hidden = false;
    connect();
    loop(holistic);
  } catch (err) {
    els.startError.hidden = false;
    els.startError.textContent = err.message || String(err);
    els.startBtn.disabled = false;
    els.startBtn.textContent = "다시 시도";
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
  latestLandmarks = r;
  const msg = toMessage(r, w, h);
  // 네트워크가 밀리면 쌓지 않고 건너뛴다 (서버도 최신 프레임만 처리)
  if (ws && ws.readyState === WebSocket.OPEN && ws.bufferedAmount < 64 * 1024) send(msg);
  draw(msg);
  frames++;
  const now = performance.now();
  if (now - fpsAt >= 1000) { els.fps.textContent = `${Math.round(frames * 1000 / (now - fpsAt))} fps`; frames = 0; fpsAt = now; }
}

els.startBtn.addEventListener("click", start);
