// PC 관전 화면: 서버가 폰에서 받은 좌표(frame)와 판정 결과(result)를 받아 보여 준다. 보기 전용 (명령을 보내지 않음).
// 받는 좌표는 서버 기준(반전하지 않은 원본, 좌우 바꾸기 적용 후)이라, 여기 색이 곧 서버가 보는 왼손/오른손이다.
"use strict";

const HAND_LINKS = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11],
  [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];
const BODY_LINKS = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24]];
const STATES = ["asl", "guide", "preparing", "ksl", "success"];
const EVENTS = {
  reset: ["처음으로", ""], guide_requested: ["단어 선택", ""], prepare_started: ["준비 시작", ""],
  ksl_started: ["한국수어 시작", ""], unrecognized: ["인식 안 됨", "bad"], mismatched: ["다른 단어", "bad"],
  form_mismatch: ["자세 다름", "bad"], matched: ["성공", "ok"],
};

const $ = (id) => document.getElementById(id);
const canvas = $("overlay"), ctx = canvas.getContext("2d");
let last = null, frame = null, frameAt = 0, frames = 0, fpsAt = performance.now(), retry = 0, guideKey = null;

// ------------------------------------------------------------------ 연결
function connect() {
  const ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws/view");
  ws.onmessage = (e) => onMessage(JSON.parse(e.data));
  ws.onopen = () => { retry = 0; };
  ws.onclose = (e) => {
    setPhone(false, e.code === 4003 ? "서버 PC에서만 볼 수 있어요" : "서버 연결 끊김 · 다시 연결 중");
    if (e.code !== 4003) setTimeout(connect, Math.min(5000, 500 * 2 ** retry++));
  };
}

function onMessage(msg) {
  if (msg.type === "frame") { frame = msg; frameAt = performance.now(); frames++; return; }
  if (msg.type === "phone") { setPhone(msg.connected); log(msg.connected ? "폰 연결됨" : "폰 연결 끊김", msg.connected ? "ok" : "bad"); return; }
  if (msg.type === "error") { log("⚠ " + msg.message, "bad"); return; }
  if (msg.type === "result") showResult(msg);
}

function setPhone(on, text) {
  $("phone").textContent = text || (on ? "폰 연결됨" : "폰 연결 안 됨");
  $("phone").className = "pill " + (on ? "ok" : "bad");
}

// ------------------------------------------------------------------ 결과
function showResult(r) {
  last = r;
  const i = STATES.indexOf(r.state);
  document.querySelectorAll("#steps li").forEach((li, k) => {
    li.className = k === i ? "now" : (i >= 0 && k < i ? "done" : "");
  });
  $("target").textContent = r.target ? `${r.target.korean} (${r.target.label})` : "";
  $("message").textContent = r.message || "";
  const tone = r.state === "success" ? "ok" : ["unrecognized", "mismatched", "form_mismatch"].includes(r.event) ? "bad" : "";
  $("messageCard").className = "card message " + tone;

  $("issues").innerHTML = "";
  const issues = (r.feedback && !r.feedback.passed && r.feedback.issues) || [];
  for (const it of issues.filter((x) => x.blocking)) {
    const li = document.createElement("li");
    li.textContent = it.text || it.code;
    $("issues").appendChild(li);
  }

  if (r.event && r.prediction) showPrediction(r.prediction);
  else if (r.event === "reset") showPrediction(null);

  const remaining = r.remaining_seconds || 0;
  $("countdown").hidden = !(r.state === "preparing" && remaining > 0);
  $("countdown").textContent = Math.ceil(remaining);
  $("recBadge").hidden = !(r.segmenter && r.segmenter.recording);

  showGuide(r);
  if (r.event && EVENTS[r.event]) {
    const [text, cls] = EVENTS[r.event];
    const extra = r.event === "guide_requested" && r.target ? ` · ${r.target.korean}` : "";
    log(text + extra, cls);
  }
}

function showPrediction(p) {
  const el = $("prediction"), bar = $("bar"), note = $("scoreNote");
  if (!p) { el.className = "prediction muted"; el.textContent = "아직 없음"; bar.hidden = true; note.textContent = ""; return; }
  const lang = p.language === "asl" ? "ASL" : "KSL";
  el.className = "prediction";
  el.innerHTML = "";
  const tag = document.createElement("span"); tag.className = "lang"; tag.textContent = lang;
  const name = document.createElement("span");
  name.textContent = p.label || "인식 불가";
  if (!p.recognized) name.className = "no";
  el.append(tag, name);
  if (!p.recognized) el.append(" (인정 안 됨)");
  if (p.language === "asl" && p.confidence != null) {
    bar.hidden = false;
    bar.className = "bar " + (p.recognized ? "ok" : "bad");
    bar.firstElementChild.style.width = `${Math.round(p.confidence * 100)}%`;
    note.textContent = `모델 확신도 ${(p.confidence * 100).toFixed(0)}% (0.4 이상이면 인정)`;
  } else {
    bar.hidden = true;
    note.textContent = p.ratio != null ? `DTW 거리 비율 ${Number(p.ratio).toFixed(2)} (작을수록 정답 템플릿과 가까움)` : "";
  }
  if (p.reason) note.textContent += ` · ${p.reason}`;
}

function showGuide(r) {
  const panel = $("guidePanel"), video = $("guide");
  const on = r.state === "guide" && r.guide && r.guide.available && r.guide.url;
  panel.hidden = !on;
  if (!on) { if (!video.paused) video.pause(); guideKey = null; return; }
  // 새로 선택됐거나(다시 보기 포함), 관전 화면을 안내 도중에 열었을 때 처음부터 재생
  if (r.event === "guide_requested" || guideKey !== r.guide.url) {
    guideKey = r.guide.url;
    video.src = r.guide.url + "?t=" + Date.now();
    video.play().catch(() => {});
  }
}

function log(text, cls) {
  const li = document.createElement("li");
  const t = document.createElement("time");
  t.textContent = new Date().toLocaleTimeString("ko-KR", { hour12: false });
  const s = document.createElement("span");
  s.textContent = text;
  if (cls) s.className = cls;
  li.append(t, s);
  $("log").prepend(li);
  while ($("log").children.length > 50) $("log").lastChild.remove();
}

// ------------------------------------------------------------------ 골격 그리기
function draw() {
  requestAnimationFrame(draw);
  const dpr = window.devicePixelRatio || 1;
  const cw = Math.round(canvas.clientWidth * dpr), ch = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
  ctx.clearRect(0, 0, cw, ch);

  const now = performance.now();
  if (now - fpsAt >= 1000) { $("fps").textContent = `${Math.round(frames * 1000 / (now - fpsAt))} fps`; frames = 0; fpsAt = now; }
  const fresh = frame && now - frameAt < 2000;
  $("waiting").hidden = !!fresh;
  if (!fresh) return;

  // 폰 화면(세로일 수 있음)을 가운데에 비율 유지해서 맞춘다
  const s = Math.min(cw / frame.w, ch / frame.h), ox = (cw - frame.w * s) / 2, oy = (ch - frame.h * s) / 2;
  const P = (p) => [ox + p[0] * s, oy + p[1] * s];
  ctx.fillStyle = "#1F1C2B";
  ctx.fillRect(ox, oy, frame.w * s, frame.h * s);

  const seg = last && last.segmenter;
  if (seg && seg.line_y != null && last && ["asl", "ksl"].includes(last.state)) {
    const y = oy + seg.line_y * s;
    ctx.strokeStyle = seg.recording ? "#E11D48" : "#FFB22C";
    ctx.lineWidth = 4 * dpr;
    ctx.setLineDash([18 * dpr, 12 * dpr]);
    ctx.beginPath(); ctx.moveTo(ox, y); ctx.lineTo(ox + frame.w * s, y); ctx.stroke();
    ctx.setLineDash([]);
  }
  const lw = 3 * dpr;
  if (frame.pose) {
    lines(frame.pose, BODY_LINKS, "rgba(255,255,255,.75)", lw, P);
    dots([frame.pose[0]], "rgba(255,255,255,.9)", 6 * dpr, P);
  }
  if (frame.face) dots(Object.values(frame.face), "rgba(255,255,255,.6)", 3 * dpr, P);
  if (frame.lh) { lines(frame.lh, HAND_LINKS, "#3B82F6", lw, P); dots(frame.lh, "#93C5FD", 2.5 * dpr, P); }
  if (frame.rh) { lines(frame.rh, HAND_LINKS, "#F43F5E", lw, P); dots(frame.rh, "#FDA4AF", 2.5 * dpr, P); }
}
function lines(pts, links, color, width, P) {
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineCap = "round";
  ctx.beginPath();
  for (const [a, b] of links) {
    if (!pts[a] || !pts[b] || pts[a][3] < 0.3 || pts[b][3] < 0.3) continue;   // 안 보이는 관절(visibility 낮음)은 생략
    const [x1, y1] = P(pts[a]), [x2, y2] = P(pts[b]);
    ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
  }
  ctx.stroke();
}
function dots(pts, color, r, P) {
  ctx.fillStyle = color;
  for (const p of pts) { if (!p) continue; const [x, y] = P(p); ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill(); }
}

connect();
requestAnimationFrame(draw);
