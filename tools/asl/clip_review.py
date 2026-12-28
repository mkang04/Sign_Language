"""브라우저에서 ASL(영어) 클립을 검토한다. 한 화면에서 위쪽 단추로 두 단계를 오간다.
(예전 wlasl_review.py = 1단계, trim_review.py + review_hand.py = 2단계)

    1단계 WLASL 고르기    WLASL 클립을 사용 / 보류 / 제외하고, 쓸 구간을 정한다 (예: 수어가 두 번 반복될 때).
                          결정은 바로 data/wlasl_meta.csv에 저장되고, "적용"을 눌러야 data/video, data/keypoint에 반영된다.
    2단계 구간 자르기     data/video의 모든 영어 클립(ASL Citizen + WLASL)에서 수어 구간만 남긴다.
                          완료를 누르면 잘라낸 사본이 따로 저장된다. data/video, data/keypoint는 바꾸지 않는다.
                          실제로 수어하는 손(왼손 / 오른손 / 양손)도 여기서 확인한다.

사용법 (어디서 실행해도 됨; 경로는 프로젝트 루트 기준):
    .venv\\Scripts\\python.exe tools\\asl\\clip_review.py                    # http://127.0.0.1:8765 열림
    .venv\\Scripts\\python.exe tools\\asl\\clip_review.py --port 8800 --no-browser
    Ctrl+C로 종료. 실행 중에는 아래 두 CSV를 Excel에서 닫아둘 것 (도구가 파일을 다시 씀).

1단계 "적용"이 2단계에 주는 영향:
    클립의 내용이 바뀌면 (구간을 바꿈 / 되돌림 / 제외) 2단계에서 정한 구간은 옛 영상 기준이라 맞지 않는다. 그래서 그 클립의
    잘라낸 사본을 지우고, 구간을 처음 상태로 되돌리고, 완료였으면 미검토로 바꾼다 (메모, 보류, 제외는 그대로 둔다).
    제외한 클립은 2단계 목록에서 빠진다. 사용 <-> 보류처럼 내용이 그대로인 변경은 2단계에 영향이 없다.

1단계 파일:
    data/wlasl_meta.csv                           클립당 한 줄; 이 도구가 관리하는 열:
        status                ok (사용) / review (보류: data/video에 남음) / excluded (제외: data/video에서 삭제)
        note                  자유 메모
        trim_start, trim_end  남길 원본 클립 프레임 (1부터, 끝 포함)
        applied               data/video에 마지막으로 반영된 "status|start|end"; 이 값과 다르면 미적용 상태
    data/wlasl_source/en_<word>/<video>.mp4       처음 준비한 클립 그대로, 절대 수정하지 않음 (자르기는 여기서 시작)
    data/wlasl_source/kp/en_<word>/<video>.json   원본 클립의 키포인트 (오버레이용)
    data/video/en_<word>/<video>.mp4              적용 결과. 잘라낸 클립의 키포인트는 extract_all.py로 다시 추출한다
    data/keypoint/en_<word>/<video>.json          (다른 팀원과 같은 MediaPipe 설정)

2단계 파일:
    data/video/en_<word>/<video>.mp4      ->   data/video_trim/en_<word>/<video>.mp4
    data/keypoint/en_<word>/<video>.json  ->   data/keypoint_trim/en_<word>/<video>.json
    잘라낸 키포인트는 원본 JSON의 start..end 프레임을 그대로 가져온 것이라 (다시 추출하지 않음) 값이 팀 추출 결과와
    정확히 같다; "frame"은 0부터 다시 번호를 매기고, "trim"에 원본과 범위를 기록한다.

    자르기 규칙: 시작 = 동작 시작 MARGIN (5) 프레임 전; 끝 = 손을 내리기 전, 수어가 끝나는 정확한 지점
    (손을 내리는 동작은 모든 단어가 같아서 제외한다). "동작" 범위는 MediaPipe가 손을 찾은 첫 프레임 .. 마지막
    프레임이다; A는 시작 = 동작 시작 - MARGIN, E는 끝 = 현재 재생 위치로 정한다.
    화면 안에 손을 그냥 두고 있어도 감지된 것으로 치므로, 동작 표시는 눈으로 확인할 것.

    data/trim_meta.csv (클립당 한 줄, 작업하는 대로 저장):
        word, video, n, motion_start, motion_end, trim_start, trim_end (1부터, 끝 포함),
        status   todo (미검토) / done (완료: 잘라낸 사본 저장됨) / hold (보류) / excluded (제외: 사본 없음, 기존 사본 삭제)
        note, saved (trim 폴더에 마지막으로 저장된 "done|start|end")
        hand_gaps   남긴 구간 안에서 같은 손의 두 감지 사이에 손이 사라진 프레임,
                    예: "R 33-35, 40 | L 51" (원본 기준 1부터). 남긴 프레임의 GAP_MIN_SHARE 이상에서 보인 손만
                    검사하므로, 쉬고 있는 손이 깜빡이는 것은 세지 않는다. 변경할 때마다 갱신된다.
        gap_frames, max_gap   끊긴 프레임 합계 / 가장 긴 끊김
        gap_mark    "" = 자동 검사 결과를 따름, "yes" / "no" = 검토자가 직접 지정 (G 키)
        gap_mark가 yes이거나, gap_mark가 비어 있고 gap_frames > 0이면 "손 끊김 있음"으로 본다.

    output/hand_review.csv (수어하는 손을 직접 확인한 클립만, 누르는 즉시 저장):
        word (en_<단어>), video, signer, split, auto_dominant, motion_left, motion_right,
        review   left / right / both (두 손이 똑같이 수어함) / unclear (불분명, 불량 영상)
        extract_all.py는 dominant_hand를 "MediaPipe가 더 많은 프레임에서 감지한 손"으로 정하기 때문에 틀릴 수 있다.
        답은 MediaPipe 라벨이다: 파랑 = left_hand, 빨강 = right_hand (화면 방향과 상관없음).
        motion_left / right = 손목이 움직인 거리 / 어깨너비 (수어하는 손이 보통 훨씬 많이 움직인다).
        "손 확인 필요" = 아직 확인하지 않은 클립 중 자동 판정이 left이거나, 같은 수어자의 다른 클립과 손이 다른 것.
        학습 데이터에는 tools/preprocess.py를 다시 실행해야 반영된다.
"""
import argparse
import csv
import glob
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
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "tools", "asl"), os.path.join(ROOT, "tools")]
import extract_all as ea  # noqa: E402  (MediaPipe with the team's fixed Holistic settings)
from keypoints import dominant_hand  # noqa: E402

SRC = "data/wlasl_source"
SRC_KP = f"{SRC}/kp"
OLD_EXCLUDED = "data/wlasl_excluded"   # where an earlier step parked excluded clips; migrated into SRC
TRIM_FIELDS = ["word", "video", "n", "motion_start", "motion_end", "trim_start", "trim_end", "status", "note", "saved",
               "hand_gaps", "gap_frames", "max_gap", "gap_mark"]
HAND_REVIEW = "output/hand_review.csv"
HAND_FIELDS = ["word", "video", "signer", "split", "auto_dominant", "motion_left", "motion_right", "review"]
HANDS = ("left", "right", "both", "unclear")
MARGIN = 5
GAP_MIN_SHARE = 0.2           # a hand must be seen in >= 20% of the kept frames to be checked for dropouts
VIEW_H = 360                  # frames are served at this height

lock = threading.RLock()               # CSV rows, applying, extract_all.KP_ROOT
decode_lock = threading.Lock()         # reading clips for the page / replacing files in data/video


def data_video(r): return f"data/video/en_{r['word']}/{r['video']}.mp4"
def data_kp(r): return f"data/keypoint/en_{r['word']}/{r['video']}.json"
def trim_video(r): return f"data/video_trim/en_{r['word']}/{r['video']}.mp4"
def trim_kp(r): return f"data/keypoint_trim/en_{r['word']}/{r['video']}.json"


def remove_files(*paths):
    for p in paths:
        if os.path.exists(p):
            os.remove(p)


def cut_video(src, s, e, dst, codecs):
    """Frames s..e (1-based, inclusive) of src -> dst. codecs: the first one that opens is used. Returns frames written."""
    cap = cv2.VideoCapture(src)
    fps, w, h = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst[:-4] + ".tmp.mp4"
    for cc in codecs:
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


class Clips:
    """One step: its CSV, its clips and what the page needs to show them."""
    meta = statuses = fields = None

    def __init__(self):
        self.rows, self.by_name, self.info = [], {}, {}      # rows: whole CSV; by_name: the clips shown
        self.frame_cache, self.thumb_cache, self.kp_cache = OrderedDict(), {}, {}

    def save(self):
        tmp = self.meta + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=self.fields)
            w.writeheader()
            w.writerows(self.rows)
        os.replace(tmp, self.meta)

    def clips_json(self):
        return [self.clip_json(r) for r in self.rows if r["video"] in self.by_name]

    def rev(self, r):
        """Changes when the clip's file does, so the browser does not show cached frames of the old one."""
        return os.stat(self.src_video(r)).st_mtime_ns // 1_000_000

    def forget(self, name):
        with decode_lock:
            for cache in (self.frame_cache, self.thumb_cache, self.kp_cache):
                cache.pop(name, None)

    def frames(self, name):
        with decode_lock:
            if name in self.frame_cache:
                self.frame_cache.move_to_end(name)
                return self.frame_cache[name]
            cap, out = cv2.VideoCapture(self.src_video(self.by_name[name])), []
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                h, w = img.shape[:2]
                s = VIEW_H / h
                img = cv2.resize(img, (round(w * s / 2) * 2, VIEW_H),
                                 interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
                out.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
            cap.release()
            self.frame_cache[name] = out
            while len(self.frame_cache) > 12:
                self.frame_cache.popitem(last=False)
            return out

    def thumb(self, name):
        with decode_lock:
            if name not in self.thumb_cache:
                r = self.by_name[name]
                cap = cv2.VideoCapture(self.src_video(r))
                cap.set(cv2.CAP_PROP_POS_FRAMES, self.thumb_frame(r))
                ok, img = cap.read()
                cap.release()
                if not ok:
                    return b""
                h, w = img.shape[:2]
                img = cv2.resize(img, (int(w * 108 / h), 108), interpolation=cv2.INTER_AREA)
                self.thumb_cache[name] = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            return self.thumb_cache[name]

    def kp_compact(self, name):
        """Keypoints for the overlay only: pose 0-24 [x, y, vis], hands [x, y]."""
        if name not in self.kp_cache:
            d = json.load(open(self.src_kp(self.by_name[name]), encoding="utf-8"))
            xy = lambda pts: [[round(p[0], 1), round(p[1], 1)] for p in pts] if pts else None  # noqa: E731
            self.kp_cache[name] = [{"p": [[round(p[0], 1), round(p[1], 1), p[3]] for p in f["pose"][:25]] if f["pose"] else None,
                                    "l": xy(f["left_hand"]), "r": xy(f["right_hand"])} for f in d["frames"]]
        return self.kp_cache[name]

    def edit(self, r, n, body):
        """The part of an update both steps share: status check, note, kept range."""
        if "status" in body and body["status"] not in self.statuses:
            raise ValueError("bad status")
        if "note" in body:
            r["note"] = str(body["note"])[:500].replace("\r", " ").replace("\n", " ")
        if "trim_start" in body or "trim_end" in body:
            s, e = int(body.get("trim_start", r["trim_start"])), int(body.get("trim_end", r["trim_end"]))
            if not 1 <= s < e <= n:
                raise ValueError(f"구간은 1 ≤ 시작 < 끝 ≤ {n} 이어야 해요")
            r["trim_start"], r["trim_end"] = str(s), str(e)


# ---------------------------------------------------------------- step 1: which WLASL clips are used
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
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(d, f)


class Wlasl(Clips):
    meta = "data/wlasl_meta.csv"
    statuses = ("ok", "review", "excluded")

    @staticmethod
    def src_video(r): return f"{SRC}/en_{r['word']}/{r['video']}.mp4"

    @staticmethod
    def src_kp(r): return f"{SRC_KP}/en_{r['word']}/{r['video']}.json"

    @staticmethod
    def sig(r): return f"{r['status']}|{r['trim_start']}|{r['trim_end']}"

    @staticmethod
    def content(sig):
        """What data/video holds for a signature: nothing, or the frame range. 사용 and 보류 hold the same."""
        status, _, rng = sig.partition("|")
        return "" if status == "excluded" else rng

    def thumb_frame(self, r): return self.info[r["video"]]["n"] // 2

    def setup(self):
        """Make sure every row has a source clip + source keypoints and the tool's columns. Safe to run again."""
        if not os.path.exists(self.meta):
            print(f"note: no {self.meta}, step 1 (WLASL) is empty")
            return
        with open(self.meta, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            self.rows, self.fields = list(reader), list(reader.fieldnames or [])
        self.fields += [c for c in ("trim_start", "trim_end", "applied") if c not in self.fields]
        for r in self.rows:
            name, sv, sk = r["video"], self.src_video(r), self.src_kp(r)
            if not os.path.exists(sv) and (r.get("applied") or "").startswith("excluded|") and r["status"] == "excluded":
                continue   # excluded and its source deleted on purpose: keep the CSV row as a record, hide it here
            fresh = not os.path.exists(sv)
            if fresh:
                cand = [data_video(r), f"{OLD_EXCLUDED}/{name}.mp4"]
                src = next((c for c in cand if os.path.exists(c)), None)
                if src is None:
                    print(f"note: no video found for {name} (looked in {cand}); its CSV row is kept, the clip is not shown")
                    continue
                os.makedirs(os.path.dirname(sv), exist_ok=True)
                shutil.copyfile(src, sv)
            if not os.path.exists(sk):
                # data/video still holds the untouched clip on the first run, so its keypoints are the source's
                if fresh and r.get("status") != "excluded" and os.path.exists(data_kp(r)):
                    copy_kp(data_kp(r), sk, sv)
                else:
                    print(f"extracting keypoints of {sv}", flush=True)
                    extract_to(sv, SRC_KP)
            kp = json.load(open(sk, encoding="utf-8"))
            n = len(kp["frames"])
            self.info[name] = {"n": n, "fps": kp["fps"], "w": kp["width"], "h": kp["height"], "dominant": kp["dominant_hand"]}
            if not r.get("trim_start"):
                r["trim_start"], r["trim_end"] = "1", str(n)
            if not r.get("applied"):
                r["applied"] = self.sig(r)   # first run: data/video already matches the current status
            self.by_name[name] = r
        self.save()

    def clip_json(self, r):
        return {**r, **self.info[r["video"]], "trim_start": int(r["trim_start"]), "trim_end": int(r["trim_end"]),
                "pending": self.sig(r) != r["applied"], "rev": self.rev(r),
                "changes": self.content(self.sig(r)) != self.content(r["applied"])}

    def update(self, name, body):
        r = self.by_name[name]
        self.edit(r, self.info[name]["n"], body)
        r["status"] = body.get("status", r["status"])
        self.save()
        return self.clip_json(r)

    def apply_all(self, on_change):
        """Bring data/video and data/keypoint in line with the decisions. on_change(row): that clip's files changed."""
        log = []
        for r in self.by_name.values():
            if self.sig(r) == r["applied"]:
                continue
            name, n = r["video"], self.info[r["video"]]["n"]
            s, e = int(r["trim_start"]), int(r["trim_end"])
            dv, dk = data_video(r), data_kp(r)
            there = os.path.exists(dv) and os.path.exists(dk)
            changed = self.content(self.sig(r)) != self.content(r["applied"]) or there == (r["status"] == "excluded")
            if not changed:
                log.append(f"{name}: 상태만 바뀜 (영상은 그대로)")
            elif r["status"] == "excluded":
                with decode_lock:
                    remove_files(dv, dk)
                log.append(f"{name}: 제외 → data/video, data/keypoint에서 삭제")
            elif s == 1 and e == n:
                with decode_lock:
                    os.makedirs(os.path.dirname(dv), exist_ok=True)
                    shutil.copyfile(self.src_video(r), dv)
                copy_kp(self.src_kp(r), dk, dv)
                log.append(f"{name}: 전체 {n}프레임 사용")
            else:
                with decode_lock:
                    cut_video(self.src_video(r), s, e, dv, ("mp4v",))
                    remove_files(dk)
                ea.extract(dv, make_video=False, verbose=False)
                log.append(f"{name}: {s}–{e} 프레임({e - s + 1}개)으로 잘라서 키포인트 다시 추출")
            if changed:                      # before "applied" is saved: if this fails, the clip is applied again
                redo = on_change(r)
                log[-1] += " · 2단계에서 다시 잘라야 함" if redo else ""
            r["applied"] = self.sig(r)
            self.save()
            print(log[-1], flush=True)
        return log or ["적용할 변경이 없어요"]


# ---------------------------------------------------------------- step 2: the sign interval of every English clip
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


def wrist_motion(frames):
    """(left, right): wrist path length / shoulder width, over frames where the hand is detected in consecutive
    frames. The signing hand normally moves much more than the resting one."""
    d = [np.linalg.norm(np.array(f["pose"][11][:2]) - np.array(f["pose"][12][:2])) for f in frames if f["pose"]]
    shoulders, out = float(np.median(d)) if d else 0.0, []
    for part in ("left_hand", "right_hand"):
        wrist = [np.array(f[part][0][:2]) if f[part] else None for f in frames]
        total = sum(float(np.linalg.norm(b - a)) for a, b in zip(wrist, wrist[1:]) if a is not None and b is not None)
        out.append(round(total / shoulders, 2) if shoulders else 0.0)
    return out


def has_gaps(r):
    return r.get("gap_mark") == "yes" or (not r.get("gap_mark") and int(r.get("gap_frames") or 0) > 0)


class Trim(Clips):
    meta = "data/trim_meta.csv"
    fields = TRIM_FIELDS
    statuses = ("todo", "done", "hold", "excluded")
    src_video, src_kp = staticmethod(data_video), staticmethod(data_kp)

    @staticmethod
    def sig(r): return f"done|{r['trim_start']}|{r['trim_end']}" if r["status"] == "done" else r["status"]

    def thumb_frame(self, r): return (int(r["motion_start"]) + int(r["motion_end"])) // 2

    def setup(self):
        """Load data/trim_meta.csv and add a row for every English clip not in it yet. Safe to run again."""
        old = {}
        if os.path.exists(self.meta):
            with open(self.meta, encoding="utf-8-sig", newline="") as f:
                old = {(r["word"], r["video"]): r for r in csv.DictReader(f)}
        self.splits, self.reviews = ea.load_splits(), {}
        if os.path.exists(HAND_REVIEW):
            with open(HAND_REVIEW, encoding="utf-8-sig", newline="") as f:
                self.reviews = {r["video"]: r for r in csv.DictReader(f)}
        seen = set()
        for v in sorted(glob.glob("data/video/en_*/*.mp4")):
            key = os.path.basename(os.path.dirname(v))[3:], os.path.splitext(os.path.basename(v))[0]
            seen.add(key)
            self.add(*key, old.get(key))
        gone = [k for k in old if k not in seen]
        if gone:
            print(f"note: {len(gone)} rows in {self.meta} have no video in data/video any more (kept out of the list): {gone[:5]}")
        self.save()

    def add(self, word, name, r=None):
        """Show one clip of data/video, with its CSV row or a new one."""
        path = data_kp({"word": word, "video": name})
        if not os.path.exists(path):
            print(f"note: no keypoints for {name}, the clip is not shown: run tools/asl/extract_all.py")
            if r:
                self.rows.append(r)
            return None
        kp = json.load(open(path, encoding="utf-8"))
        if r is None:
            n = len(kp["frames"])
            ms, me = motion_range(kp["frames"])
            r = {"word": word, "video": name, "n": str(n), "motion_start": str(ms), "motion_end": str(me),
                 "trim_start": "1", "trim_end": str(n), "status": "todo", "note": "", "saved": "todo"}
        for c in TRIM_FIELDS:
            r.setdefault(c, "")
        split, signer = self.splits.get(name + ".mp4", ("", ""))
        self.info[name] = {"split": split, "signer": signer, "dataset": "WLASL" if name.startswith("wlasl_") else "ASL Citizen",
                           "motion": wrist_motion(kp["frames"]), "fps": kp["fps"], "w": kp["width"], "h": kp["height"],
                           "dominant": kp["dominant_hand"],
                           "present": {"L": [f["left_hand"] is not None for f in kp["frames"]],
                                       "R": [f["right_hand"] is not None for f in kp["frames"]]}}
        self.refresh_gaps(r)
        self.rows.append(r)
        self.by_name[name] = r
        return r

    def source_changed(self, changed):
        """Step 1 replaced or removed this clip in data/video: the range set here counted frames of the old one.
        Drops the cut copy and starts the clip over; the note and a 보류 / 제외 decision stay. True: it was 완료."""
        name = changed["video"]
        old = self.by_name.pop(name, None)
        self.rows = [r for r in self.rows if r["video"] != name]
        self.forget(name)
        remove_files(trim_video(changed), trim_kp(changed))
        if os.path.exists(data_video(changed)):
            r = self.add(changed["word"], name)
            if r and old:
                r["note"] = old["note"]
                if old["status"] != "done":
                    r["status"] = r["saved"] = old["status"]
            self.rows.sort(key=data_video)
        self.save()
        return bool(old and old["status"] == "done" and name in self.by_name)

    def refresh_gaps(self, r):
        """Recompute the gap columns of a row for its current kept range."""
        pres, s, e = self.info[r["video"]]["present"], int(r["trim_start"]), int(r["trim_end"])
        g = {h: hand_gaps(pres[h], s, e) for h in ("R", "L")}
        fmt = lambda runs: ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs)  # noqa: E731
        r["hand_gaps"] = " | ".join(f"{h} {fmt(v)}" for h, v in g.items() if v)
        lens = [b - a + 1 for v in g.values() for a, b in v]
        r["gap_frames"], r["max_gap"] = str(sum(lens)), str(max(lens, default=0))
        return g

    def clip_json(self, r):
        out = {**r, **{k: v for k, v in self.info[r["video"]].items() if k != "present"}}
        out["hand"] = self.reviews.get(r["video"], {}).get("review", "")
        out["gaps"] = self.refresh_gaps(r)
        out["gap_flag"] = has_gaps(r)
        for c in ("n", "motion_start", "motion_end", "trim_start", "trim_end"):
            out[c] = int(r[c])
        out["pending"] = r["status"] == "done" and self.sig(r) != r["saved"]
        out["rev"] = self.rev(r)
        return out

    def review_hand(self, r, hand):
        """Record which hand signs ("": forget the answer, the automatic guess counts again)."""
        name, info = r["video"], self.info[r["video"]]
        new = {k: v for k, v in self.reviews.items() if k != name}
        if hand:
            new[name] = {"word": f"en_{r['word']}", "video": name, "signer": info["signer"], "split": info["split"],
                         "auto_dominant": info["dominant"], "motion_left": info["motion"][0],
                         "motion_right": info["motion"][1], "review": hand}
        os.makedirs(os.path.dirname(HAND_REVIEW), exist_ok=True)
        tmp = HAND_REVIEW + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=HAND_FIELDS)
            w.writeheader()
            w.writerows(sorted(new.values(), key=lambda x: (x["word"], x["video"])))
        os.replace(tmp, HAND_REVIEW)
        self.reviews = new

    def write_trim(self, r):
        """Write the cut clip + the sliced keypoints for a clip marked done."""
        s, e = int(r["trim_start"]), int(r["trim_end"])
        d = json.load(open(data_kp(r), encoding="utf-8"))
        frames = [{**f, "frame": i} for i, f in enumerate(d["frames"][s - 1:e])]
        # H.264 first (plays in VS Code / browsers), mp4v as fallback
        n = cut_video(data_video(r), s, e, trim_video(r), ("avc1", "mp4v"))
        if n != len(frames):
            raise RuntimeError(f"{r['video']}: wrote {n} video frames but {len(frames)} keypoint frames")
        os.makedirs(os.path.dirname(trim_kp(r)), exist_ok=True)
        kp = {"video": trim_video(r), "width": d["width"], "height": d["height"], "fps": d["fps"],
              "dominant_hand": dominant_hand(frames), "frames": frames,
              "trim": {"source_video": data_video(r), "source_keypoint": data_kp(r), "start": s, "end": e,
                       "source_frames": len(d["frames"])}}
        with open(trim_kp(r), "w", encoding="utf-8") as f:
            json.dump(kp, f)

    def update(self, name, body):
        r = self.by_name[name]
        n = int(r["n"])
        self.edit(r, n, body)
        if "motion_start" in body or "motion_end" in body:     # the reviewer corrected the motion markers by eye
            s, e = int(body.get("motion_start", r["motion_start"])), int(body.get("motion_end", r["motion_end"]))
            if not 1 <= s <= e <= n:
                raise ValueError(f"동작 구간은 1 ≤ 시작 ≤ 끝 ≤ {n} 이어야 해요")
            r["motion_start"], r["motion_end"] = str(s), str(e)
        if "gap_mark" in body:
            if body["gap_mark"] not in ("", "yes", "no"):
                raise ValueError("bad gap_mark")
            r["gap_mark"] = body["gap_mark"]
        if "hand" in body:
            if body["hand"] not in ("", *HANDS):
                raise ValueError("bad hand")
            self.review_hand(r, body["hand"])
        self.refresh_gaps(r)
        if "status" in body:
            r["status"] = body["status"]
            if r["status"] == "done":
                self.write_trim(r)
            elif r["status"] == "excluded" or r["saved"].startswith("done"):
                remove_files(trim_video(r), trim_kp(r))        # only a clip currently marked done has a trimmed copy
            r["saved"] = self.sig(r)
            print(f"{r['video']}: {r['status']}" + (f" {r['trim_start']}-{r['trim_end']} -> {trim_video(r)}"
                                                     if r["status"] == "done" else ""), flush=True)
        self.save()
        return self.clip_json(r)


STEPS = {"wlasl": Wlasl(), "trim": Trim()}


def apply_wlasl():
    wlasl, trim = STEPS["wlasl"], STEPS["trim"]
    for path in (wlasl.meta, trim.meta):     # open in Excel: say so before any clip is changed
        if os.path.exists(path):
            open(path, "r+").close()
    log = wlasl.apply_all(trim.source_changed)
    return {"log": log, **{k: s.clips_json() for k, s in STEPS.items()}}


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

    def parts(self):
        """Path parts, and the step + clip name when they name an existing clip: /<what>/<step>/<clip>[/<frame>]"""
        parts = unquote(self.path.split("?")[0]).strip("/").removeprefix("api/").split("/")
        step = STEPS.get(parts[1]) if len(parts) > 2 else None
        name = parts[2].removesuffix(".jpg") if step else None
        return parts, step if step and name in step.by_name else None, name

    def do_GET(self):
        parts, step, name = self.parts()
        if parts == [""]:
            return self.send(200, PAGE.replace("__MARGIN__", str(MARGIN)).encode(), "text/html; charset=utf-8")
        if parts == ["clips"]:
            with lock:
                return self.js({k: s.clips_json() for k, s in STEPS.items()})
        if step and parts[0] == "kp":
            return self.js(step.kp_compact(name))
        if step and parts[0] == "thumb":
            return self.send(200, step.thumb(name), "image/jpeg", cache=True)
        if step and parts[0] == "frame" and len(parts) == 4 and parts[3].removesuffix(".jpg").isdigit():
            fr, i = step.frames(name), int(parts[3].removesuffix(".jpg"))
            if i < len(fr):
                return self.send(200, fr[i], "image/jpeg", cache=True)
        self.send(404, b"not found", "text/plain")

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            with lock:
                parts, step, name = self.parts()
                if parts == ["apply"]:
                    return self.js(apply_wlasl())
                if step and parts[0] == "clip":
                    return self.js(step.update(name, body))
            self.js({"error": "not found"}, 404)
        except PermissionError as e:
            path = e.filename2 or e.filename or "파일"
            self.js({"error": f"{path}이(가) 다른 프로그램(Excel, 영상 플레이어 등)에서 열려 있어서 저장하지 못했어요. 닫고 다시 해 주세요."}, 409)
        except (ValueError, RuntimeError) as e:
            self.js({"error": str(e)}, 400)


PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ASL 클립 검토</title>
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
.top h1{font-size:16px;margin:0}
body[data-mode=trim] .w,body[data-mode=wlasl] .t{display:none!important}
.steps{display:flex;gap:4px}.steps button{font-weight:600;padding:5px 12px}
#applyBox{margin-left:auto;display:flex;gap:10px;align-items:center}#pendTxt{font-size:13px;color:var(--acc)}
#applyBtn{background:var(--acc);border-color:var(--acc);color:#fff}@media(prefers-color-scheme:dark){#applyBtn{color:#111}}
dialog{border:1px solid var(--line);border-radius:10px;background:var(--card);color:var(--fg);max-width:640px;width:90vw}
dialog pre{white-space:pre-wrap;font:12.5px/1.6 ui-monospace,Consolas,monospace;max-height:50vh;overflow:auto}
.empty{padding:16px;color:var(--mute)}
.hand button.on{background:var(--fg);color:var(--bg)}.hand i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px}#counts{color:var(--mute);font-size:13px}#where{margin-left:auto;color:var(--mute);font-size:12px}
.layout{display:grid;grid-template-columns:340px 1fr;min-height:0}
aside{border-right:1px solid var(--line);display:flex;flex-direction:column;min-height:0;background:var(--card)}
.tabs{display:flex;flex-wrap:wrap;gap:4px;padding:10px;border-bottom:1px solid var(--line)}
#list{overflow:auto;flex:1}
.item{display:flex;gap:10px;padding:7px 10px;border-bottom:1px solid var(--line);cursor:pointer;align-items:center}
.item:hover{background:var(--bg)}.item.sel{background:var(--sel)}
.item img{width:96px;height:58px;object-fit:cover;border-radius:4px;background:#000;flex:none}
.nm{font-family:ui-monospace,Consolas,monospace;font-size:12.5px;word-break:break-all}.sub{color:var(--mute);font-size:12px}
.badge{display:inline-block;font-size:11px;line-height:16px;padding:0 6px;border-radius:999px;border:1px solid currentColor;margin:2px 4px 0 0}
.s-todo{color:var(--mute)}.s-done,.s-ok{color:var(--ok)}.s-hold,.s-review{color:var(--rev)}.s-excluded{color:var(--ex)}.b-trim{color:var(--acc)}.b-gap{color:var(--rev);background:color-mix(in srgb,var(--rev) 12%,transparent)}.b-pend{color:var(--ex);border-style:dashed}[data-mode=wlasl] .b-pend{color:var(--mute)}
main{overflow:auto;padding:14px 20px 30px;min-width:0}
.ehead{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.ehead h2{font:600 17px ui-monospace,Consolas,monospace;margin:0}
.ehead .nav{margin-left:auto;display:flex;gap:6px}
.meta{color:var(--mute);font-size:13px;margin:4px 0 10px}.meta a{color:var(--acc)}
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
.dec button:is([data-s=done],[data-s=ok]).on{background:var(--ok);border-color:var(--ok);color:#fff}
.dec button:is([data-s=hold],[data-s=review]).on{background:var(--rev);border-color:var(--rev);color:#fff}
.dec button[data-s=excluded].on{background:var(--ex);border-color:var(--ex);color:#fff}
@media(prefers-color-scheme:dark){.dec button.on{color:#111!important}}
#note{flex:1;min-width:240px}#saved{font-size:12px;color:var(--mute);min-width:70px}#saved.err{color:var(--ex)}
.help{font-size:12px;color:var(--mute);margin-top:14px;line-height:1.8}
kbd{font:11px ui-monospace,Consolas,monospace;border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 5px;background:var(--card)}
</style></head><body data-mode="trim">
<div class="top"><h1>ASL 클립 검토</h1><span class="steps" id="steps"><button data-m="wlasl">1. WLASL 고르기</button><button data-m="trim">2. 구간 자르기</button></span><span id="counts"></span>
  <span id="applyBox" class="w"><span id="pendTxt"></span><button id="applyBtn">data/video에 적용</button></span><span id="where" class="t">원본은 그대로 · 완료한 클립만 data/video_trim, data/keypoint_trim에 저장</span></div>
<div class="layout">
<aside><div class="tabs" id="tabs"></div><div id="list"></div></aside>
<main>
  <div class="ehead"><h2 id="eName"></h2><span id="eBadges"></span>
    <span class="nav"><button id="prevClip" title="이전 클립 (W 또는 ↑)">↑ 이전 <kbd>W</kbd></button><button id="nextClip" title="저장하지 않고 다음 클립 (↓)">다음 ↓</button></span></div>
  <p class="meta" id="eMeta"></p>
  <div class="stage"><canvas id="cv" width="640" height="360"></canvas><div id="loading">불러오는 중…</div></div>
  <canvas id="tl"></canvas>
  <div class="legend">타임라인: <i style="background:rgb(60,140,255)"></i>왼손 감지<i style="background:rgb(255,60,60)"></i>오른손 감지<span class="t"><i style="background:#facc15"></i>손 끊김<i style="background:var(--mot)"></i>동작 구간(손 감지 처음~끝)</span><i style="background:var(--keep)"></i>남길 구간 · 파란 손잡이를 끌어서 조절, 나머지를 클릭하면 그 프레임으로 이동</div>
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
      <button id="autoT" class="t">시작 = 동작 시작 −__MARGIN__ <kbd>A</kbd></button><button id="resetT">전체 구간</button><span id="trimInfo" class="sub w"></span></div>
    <div class="margins t"><div class="mg" id="mgS"></div><div class="mg" id="mgE"></div><div class="mg" id="mgN"></div></div>
    <div class="row sub t" style="margin-top:6px">동작 구간 = 손이 처음 감지된 프레임 ~ 마지막으로 감지된 프레임 (<span id="motTxt"></span>).
      손을 내린 채 화면에 보이면 그때도 감지되니 영상을 보고 판단해 주세요.
      <button id="setMS" title="지금 프레임을 동작 시작으로">동작 시작 = 지금</button><button id="setME" title="지금 프레임을 동작 끝으로">동작 끝 = 지금</button></div>
    <div class="row t" style="margin-top:6px"><span id="gapTxt"></span>
      <button id="gapT">손 끊김 표시/해제 <kbd>G</kbd></button><button id="gapA" title="수동 지정을 지우고 자동 판정을 따름">자동 판정으로</button></div></div>
  <div class="panel t"><h3>수어하는 손</h3>
    <div class="row hand" style="margin-top:0"><button data-h="left"><i style="background:rgb(60,140,255)"></i>왼손 (파랑) <kbd>B</kbd></button><button data-h="right"><i style="background:rgb(255,60,60)"></i>오른손 (빨강) <kbd>R</kbd></button><button data-h="both">양손 <kbd>T</kbd></button><button data-h="unclear">불분명 <kbd>U</kbd></button>
      <button data-h="" title="직접 확인한 답을 지우고 자동 판정을 따름">자동 판정으로</button></div>
    <div class="row sub" style="margin-top:6px" id="handTxt"></div></div>
  <div class="panel"><h3>이 클립을</h3>
    <div class="row dec" style="margin-top:0"><button data-s="ok" class="w">사용 <kbd>1</kbd></button><button data-s="review" class="w">보류 <kbd>2</kbd></button><button data-s="done" class="t">완료 · 저장 <kbd>1</kbd> <kbd>S</kbd></button><button data-s="hold" class="t">보류 <kbd>2</kbd></button><button data-s="excluded">제외 <kbd>3</kbd></button>
      <label class="t"><input type="checkbox" id="cAdv" checked> 완료하면 다음 클립으로</label>
      <input id="note" placeholder="메모 (이유 등)"><span id="saved"></span></div></div>
  <p class="help">
    <kbd>Space</kbd> 재생/정지 · <kbd>←</kbd><kbd>→</kbd> 한 프레임 (<kbd>Shift</kbd>+ 10프레임) · <kbd>I</kbd> 시작 · <kbd>E</kbd>(또는 <kbd>O</kbd>) 끝 = 재생바 위치 · <kbd>W</kbd>/<kbd>↑</kbd> 이전 클립 · <kbd>↓</kbd> 다음 클립<br>
    <span class="w"><kbd>1</kbd> 사용 <kbd>2</kbd> 보류 <kbd>3</kbd> 제외. 결정은 바로 data/wlasl_meta.csv에 저장돼요. data/video, data/keypoint에는 오른쪽 위 <b>적용</b>을 눌러야 반영돼요.
    보류는 data/video에 남아 있고, 제외는 삭제돼요 (원본은 data/wlasl_source에 그대로 있어서 되돌릴 수 있어요).
    적용으로 영상이 바뀐 클립은 "2. 구간 자르기"에서 다시 잘라야 해요.</span>
    <span class="t"><kbd>1</kbd> 완료(저장) <kbd>2</kbd> 보류 <kbd>3</kbd> 제외 · <kbd>S</kbd> 완료로 저장하고 다음 클립 (보류·제외는 그대로 두고 넘어감) · <kbd>A</kbd> 시작을 동작 시작 −__MARGIN__으로 · <kbd>G</kbd> 손 끊김 표시/해제 · <kbd>B</kbd> 왼손 <kbd>R</kbd> 오른손 <kbd>T</kbd> 양손 <kbd>U</kbd> 불분명<br>
    수어하는 손은 output/hand_review.csv에 바로 저장되고, "손 확인 필요" 탭에서는 답하면 다음 클립으로 넘어가요. 학습 데이터에는 preprocess.py를 다시 실행해야 반영돼요.<br>
    <b>완료</b>를 누르면 그 순간 잘라낸 영상과 키포인트가 따로 저장돼요. 완료한 뒤 구간을 바꾸면 "다시 저장 필요"가 붙으니 다시 <kbd>1</kbd>을 눌러 주세요.
    제외하면 따로 저장한 사본만 지워져요. 이 단계에서는 data/video, data/keypoint 원본이 바뀌지 않아요.</span></p>
</main></div>
<dialog id="dlg"><h3 id="dlgT"></h3><pre id="dlgB"></pre><form method="dialog" style="text-align:right"><button>닫기</button></form></dialog>
<script>
const $=id=>document.getElementById(id);const MARGIN=__MARGIN__;
const ST={todo:'미검토',done:'완료',hold:'보류',excluded:'제외',ok:'사용',review:'보류'};
const WORDS=['hello','no','what','yes','you'];
const HP=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[0,9],[9,10],[10,11],[11,12],[0,13],[13,14],[14,15],[15,16],[0,17],[17,18],[18,19],[19,20]];
const PP=[[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[0,1],[1,2],[2,3],[0,4],[4,5],[5,6],[9,10]];
// Each step keeps its own clips, tab and open clip; clips / tab / shown / cur are those of the step on screen.
const steps={wlasl:{clips:[],tab:'review',video:null},trim:{clips:[],tab:'todo',video:null}};
let mode='trim',clips=[],tab='todo',shown=[],cur=null,imgs=[],kp=null,fi=0,playing=false,speed=1,acc=0,last=0,tok=0,saveT=null,drag=null,pend=null;   // pend: the edit not sent yet {mode, clip, body}

async function api(url,body){const r=await fetch(url,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);return j}
const trimmed=c=>c.trim_start!==1||c.trim_end!==c.n;
const HAND={left:'왼손',right:'오른손',both:'양손',unclear:'불분명'};
// Clips of the same signer by signing hand: the reviewed answer, else the automatic guess.
function signerHands(c){const n={left:0,right:0};if(c.signer)for(const x of steps.trim.clips)if(x.signer===c.signer&&(x.hand||x.dominant) in n)n[x.hand||x.dominant]++;return n}
function needHand(c){if(c.hand||c.status==='excluded')return false;if(c.dominant==='left')return true;const n=signerHands(c);return n.left>0&&n.right<=n.left}
function inTab(c,t){return t==='all'||(mode==='wlasl'?(t==='review'?c.status!=='ok':c.word===t):t==='todo'?c.status==='todo'||c.status==='hold'||c.pending:t==='gap'?c.gap_flag:t==='hand'?needHand(c):c.word===t)}

async function init(){const all=await api('/api/clips');for(const m in steps)steps[m].clips=all[m];
  const[m,t]=location.hash.slice(1).split('/');if(steps[m]&&t)steps[m].tab=t;
  setMode(steps[m]?m:all.wlasl.some(c=>c.pending||c.status==='review')?'wlasl':'trim')}
function setMode(m){flush();tok++;pause();if(cur)steps[mode].video=cur.video;mode=m;document.body.dataset.mode=m;const s=steps[m];
  clips=s.clips;cur=null;imgs=[];kp=null;document.querySelectorAll('#steps button').forEach(b=>b.classList.toggle('on',b.dataset.m===m));
  if(!clips.some(c=>inTab(c,s.tab)))s.tab='all';                      // nothing left to do there: show every clip
  setTab(s.tab,s.video);
  if(!cur){for(const i of['eName','eBadges','eMeta','fno'])$(i).textContent='';$('loading').hidden=false;$('loading').textContent='클립이 없어요';drawTL()}}
function setTab(t,video){tab=steps[mode].tab=t;shown=clips.filter(c=>inTab(c,t)).map(c=>c.video);location.hash=mode+'/'+t;renderTabs();renderList();
  if(!cur||!shown.includes(cur.video)){if(shown.length)open(shown.includes(video)?video:shown[0]);}}
function renderTabs(){const n=t=>clips.filter(c=>inTab(c,t)).length,d=w=>clips.filter(c=>c.word===w&&c.status!=='todo').length;
  $('tabs').innerHTML=(mode==='wlasl'?[['review','검토 필요',n('review')],...WORDS.map(w=>[w,w,n(w)]),['all','전체',clips.length]]:[['todo','남은 것',n('todo')],...WORDS.map(w=>[w,w,`${d(w)}/${n(w)}`]),['gap','손 끊김',n('gap')],['hand','손 확인 필요',n('hand')],['all','전체',clips.length]]).map(([t,l,k])=>`<button data-t="${t}" class="${t===tab?'on':''}">${l} ${k}</button>`).join('');
  $('tabs').querySelectorAll('button').forEach(b=>b.onclick=()=>setTab(b.dataset.t));
  const k=s=>clips.filter(c=>c.status===s).length;
  if(mode==='wlasl'){const p=clips.filter(c=>c.pending).length;
    $('counts').textContent=`사용 ${k('ok')} · 보류 ${k('review')} · 제외 ${k('excluded')} · 구간 수정 ${clips.filter(trimmed).length}`;
    $('pendTxt').textContent=p?`적용 대기 ${p}개`:'모두 적용됨';$('applyBtn').disabled=!p}
  else $('counts').textContent=`완료 ${k('done')} · 보류 ${k('hold')} · 제외 ${k('excluded')} · 미검토 ${k('todo')} / 전체 ${clips.length}`;}
function badges(c){return `<span class="badge s-${c.status}">${ST[c.status]}</span>`+(trimmed(c)?`<span class="badge b-trim">${c.trim_start}–${c.trim_end}</span>`:'')+(c.gap_flag?`<span class="badge b-gap">손 끊김${+c.gap_frames?' '+c.gap_frames+'f':''}${c.gap_mark?' (직접)':''}</span>`:'')+(mode==='trim'&&needHand(c)?'<span class="badge b-gap">손 확인 필요</span>':'')+(c.pending?`<span class="badge b-pend">${mode==='wlasl'?'적용 대기':'다시 저장 필요'}</span>`:'')}
function renderList(){$('list').innerHTML=shown.map(v=>{const c=clips.find(x=>x.video===v);
  return `<div class="item${cur&&cur.video===v?' sel':''}" data-v="${v}"><img loading="lazy" src="/thumb/${mode}/${v}.jpg?${c.rev}"><div><div class="nm">${v}</div><div class="sub">${c.word} · ${mode==='wlasl'?c.source:c.dataset} · ${c.n}f</div><div>${badges(c)}</div></div></div>`}).join('')||'<p class="empty">해당하는 클립이 없어요</p>';
  $('list').querySelectorAll('.item').forEach(e=>e.onclick=()=>open(e.dataset.v));}
function refreshItem(c){for(const x of mode==='trim'&&c.signer?clips.filter(x=>x.signer===c.signer):[c]){   // a hand answer can change the signer's other clips
    const e=$('list').querySelector(`[data-v="${x.video}"]`);if(e)e.lastElementChild.lastElementChild.innerHTML=badges(x)}
  if(cur&&cur.video===c.video)$('eBadges').innerHTML=badges(c);renderTabs();}

async function open(v){flush();const my=++tok;pause();cur=clips.find(c=>c.video===v);imgs=[];kp=null;
  document.querySelectorAll('.item').forEach(e=>e.classList.toggle('sel',e.dataset.v===v));
  const s=$('list').querySelector(`[data-v="${v}"]`);if(s)s.scrollIntoView({block:'nearest'});
  $('eName').textContent=v;$('eBadges').innerHTML=badges(cur);
  if(mode==='wlasl')$('eMeta').innerHTML=`${cur.word.toUpperCase()} · ${cur.source} · <a href="${cur.url}" target="_blank" rel="noopener">원본 링크</a> · ${cur.w}×${cur.h} · ${(+cur.fps).toFixed(2)}fps · ${cur.n}프레임 · 우세손 ${cur.dominant} · WLASL signer ${cur.signer_id}, split ${cur.wlasl_split}`+(cur.word==='what'?` · 동작 변형 ${cur.variation_id}`:'');
  else $('eMeta').textContent=`${cur.word.toUpperCase()} · ${cur.dataset} · ${cur.split||'-'} · signer ${cur.signer||'-'} · ${cur.w}×${cur.h} · ${(+cur.fps).toFixed(2)}fps · ${cur.n}프레임`;
  $('note').value=cur.note||'';$('saved').textContent='';$('saved').className='';syncControls();
  $('loading').hidden=false;$('loading').textContent='불러오는 중…';
  const k=await api(`/api/kp/${mode}/${v}`);if(my!==tok)return;kp=k;
  let done=0;const list=new Array(cur.n);
  await Promise.all([...Array(cur.n).keys()].map(i=>new Promise(res=>{const im=new Image();im.onload=im.onerror=()=>{done++;if(my===tok)$('loading').textContent=`불러오는 중… ${done}/${cur.n}`;res()};im.src=`/frame/${mode}/${v}/${i}.jpg?${cur.rev}`;list[i]=im})));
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
  const out=fi<cur.trim_start-1||fi>cur.trim_end-1,trim=mode==='trim',inMot=trim&&fi>=cur.motion_start-1&&fi<=cur.motion_end-1;
  if(out){g.fillStyle='rgba(0,0,0,.55)';g.fillRect(0,0,cv.width,cv.height)}
  g.font='bold 14px system-ui,sans-serif';const lab=`frame ${fi+1}/${cur.n}`+(out?'  · 잘라낼 구간':inMot?'  · 동작 구간':trim?'  · 여유':'');
  g.fillStyle='rgba(0,0,0,.6)';g.fillRect(6,6,g.measureText(lab).width+14,24);g.fillStyle=out?'#fbbf24':inMot?'#4ade80':'#fff';g.fillText(lab,13,23)}
function css(v){return getComputedStyle(document.documentElement).getPropertyValue(v).trim()}
function drawTL(){const c=$('tl'),d=devicePixelRatio||1,W=c.clientWidth,H=72;if(c.width!==W*d){c.width=W*d;c.height=H*d}
  const g=c.getContext('2d');g.setTransform(d,0,0,d,0,0);g.clearRect(0,0,W,H);if(!cur)return;const n=cur.n,cw=W/n;
  g.fillStyle=css('--track');g.fillRect(0,0,W,H);
  if(kp)kp.forEach((f,i)=>{if(f.l){g.fillStyle='rgb(60,140,255)';g.fillRect(i*cw,2,Math.max(cw,1),8)}if(f.r){g.fillStyle='rgb(255,60,60)';g.fillRect(i*cw,12,Math.max(cw,1),8)}});
  if(cur.gaps){g.fillStyle='#facc15';for(const[h,y]of[['L',2],['R',12]])for(const[a,b]of cur.gaps[h]||[])g.fillRect((a-1)*cw,y,(b-a+1)*cw,8)}
  const mot=mode==='trim'?[(cur.motion_start-1)*cw,cur.motion_end*cw]:[];if(mot.length){g.fillStyle=css('--mot');g.fillRect(mot[0],22,mot[1]-mot[0],5)}
  const x0=(cur.trim_start-1)*cw,x1=cur.trim_end*cw;g.fillStyle=css('--keep');g.fillRect(x0,30,x1-x0,36);
  g.strokeStyle=css('--mot');g.setLineDash([3,3]);g.lineWidth=1;for(const x of mot){g.beginPath();g.moveTo(x,22);g.lineTo(x,66);g.stroke()}g.setLineDash([]);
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
  document.querySelectorAll('.dec button').forEach(b=>b.classList.toggle('on',b.dataset.s===cur.status));
  if(mode==='wlasl'){$('trimInfo').textContent=`${cur.trim_end-cur.trim_start+1}프레임 사용`+(trimmed(cur)?` (원본 ${cur.n}프레임)`:' (전체)');return}
  mgBox($('mgS'),'앞 여유 (시작 → 동작 시작)',cur.motion_start-cur.trim_start,`남길 시작 ${cur.trim_start} · 동작 시작 ${cur.motion_start}`);
  {const d=cur.trim_end-cur.motion_end;$('mgE').className='mg';   // end is cut where the sign ends (before the hands drop): no target margin
   $('mgE').innerHTML=`<span class="sub">끝 위치 (손 감지 마지막 대비)</span><b>${d===0?'같음':d<0?(-d)+'프레임 앞':d+'프레임 뒤'}</b><span class="sub">남길 끝 ${cur.trim_end} · 손 감지 마지막 ${cur.motion_end}</span>`}
  const k=cur.trim_end-cur.trim_start+1;$('mgN').className='mg';$('mgN').innerHTML=`<span class="sub">남는 길이</span><b>${k}프레임</b><span class="sub">원본 ${cur.n}프레임 · ${(k/cur.fps).toFixed(2)}초</span>`;
  $('motTxt').textContent=`${cur.motion_start}~${cur.motion_end}프레임`;
  document.querySelectorAll('.hand button').forEach(b=>b.classList.toggle('on',b.dataset.h!==''&&b.dataset.h===cur.hand));
  {const n=signerHands(cur);$('handTxt').textContent=`${cur.hand?'직접 확인함: '+HAND[cur.hand]:'아직 확인 안 함'} · 자동 판정 ${HAND[cur.dominant]} · 손목이 움직인 거리(어깨너비 배수) 왼손 ${cur.motion[0]} / 오른손 ${cur.motion[1]}`+(cur.signer?` · 이 수어자의 클립: 왼손 ${n.left}개, 오른손 ${n.right}개`:'')}
  const gs=cur.gaps?['R','L'].filter(h=>cur.gaps[h]&&cur.gaps[h].length).map(h=>`${h==='R'?'오른손':'왼손'} ${cur.gaps[h].map(([a,b])=>a===b?a:a+'–'+b).join(', ')}`):[];
  $('gapTxt').innerHTML=(cur.gap_flag?'<span class="badge b-gap">손 끊김</span> ':'<span class="sub">손 끊김 없음</span> ')
    +`<span class="sub">${gs.length?'남길 구간 안 끊긴 프레임: '+gs.join(' · ')+` (총 ${cur.gap_frames}f, 최장 ${cur.max_gap}f)`:'자동 판정: 끊김 없음'}${cur.gap_mark?` · 직접 ${cur.gap_mark==='yes'?'표시':'해제'}함`:''}</span>`}
function setTrim(s,e,save=true){s=Math.round(s);e=Math.round(e);s=Math.max(1,Math.min(s,cur.n-1));e=Math.max(s+1,Math.min(e,cur.n));
  cur.trim_start=s;cur.trim_end=e;if(mode==='trim'&&cur.status==='done')cur.pending=cur.saved!==`done|${s}|${e}`;syncControls();draw();refreshItem(cur);if(save)queueSave({trim_start:s,trim_end:e})}
function setMotion(s,e){cur.motion_start=Math.max(1,Math.min(s,e));cur.motion_end=Math.min(cur.n,Math.max(s,e));syncControls();draw();queueSave({motion_start:cur.motion_start,motion_end:cur.motion_end},0)}
const said=(t,err)=>{$('saved').className=err?'err':'';$('saved').textContent=t};
async function send({mode:m,clip:c,body},ok='저장됨 ✓'){
  try{const u=await api(`/api/clip/${m}/${c.video}`,body);Object.assign(c,u);if(pend&&pend.clip===c)Object.assign(c,pend.body);   // edited again meanwhile
    if(m===mode)refreshItem(c);if(cur===c){syncControls();draw();said(ok)}return true}
  catch(e){if(cur===c)said(e.message,true);else alert(`${c.video}: 저장하지 못했어요\n${e.message}`);return false}}
function flush(){clearTimeout(saveT);const p=pend;pend=null;return p?send(p):Promise.resolve(true)}   // before another clip or step is shown
function queueSave(b,delay=400){pend=pend||{mode,clip:cur,body:{}};Object.assign(pend.body,b);clearTimeout(saveT);said('저장 중…');saveT=setTimeout(flush,delay)}
async function setStatus(s,advance=false){clearTimeout(saveT);const c=cur,body={...(pend?pend.body:{}),status:s,trim_start:c.trim_start,trim_end:c.trim_end};pend=null;
  said(s==='done'?'자르는 중…':'저장 중…');
  if(await send({mode,clip:c,body},s==='done'?'저장됨 ✓ (data/video_trim)':'저장됨 ✓')&&s==='done'&&(advance||$('cAdv').checked)&&cur===c)nav(1)}

$('bPlay').onclick=()=>playing?pause():play();
$('bPrev').onclick=()=>{pause();seek(fi-1)};$('bNext').onclick=()=>{pause();seek(fi+1)};
document.querySelectorAll('[data-r]').forEach(b=>b.onclick=()=>{speed=+b.dataset.r;document.querySelectorAll('[data-r]').forEach(x=>x.classList.toggle('on',x===b))});
$('cOverlay').onchange=draw;$('cLoop').onchange=draw;
const auto=()=>setTrim(cur.motion_start-MARGIN,cur.trim_end);   // start only: the end is set by eye where the sign ends
$('setS').onclick=()=>setTrim(fi+1,cur.trim_end);$('setE').onclick=()=>setTrim(cur.trim_start,fi+1);
$('autoT').onclick=auto;$('resetT').onclick=()=>setTrim(1,cur.n);
const gapToggle=()=>{cur.gap_mark=cur.gap_flag?'no':'yes';queueSave({gap_mark:cur.gap_mark},0)};
$('gapT').onclick=gapToggle;$('gapA').onclick=()=>{cur.gap_mark='';queueSave({gap_mark:''},0)};
const setHand=h=>{cur.hand=h;queueSave({hand:h},0);if(h&&tab==='hand')nav(1)};
document.querySelectorAll('.hand button').forEach(b=>b.onclick=()=>setHand(b.dataset.h));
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
  else if(k==='KeyS'&&mode==='trim'){e.preventDefault();saveNext()}
  else if(k==='ArrowDown'||k==='KeyJ'){e.preventDefault();nav(1)}else if(k==='ArrowUp'||k==='KeyK'||k==='KeyW'){e.preventDefault();nav(-1)}
  else if(k==='KeyI')setTrim(fi+1,cur.trim_end);else if(k==='KeyE'||k==='KeyO')setTrim(cur.trim_start,fi+1);else if(k==='KeyA'&&mode==='trim')auto();else if(k==='KeyG'&&mode==='trim')gapToggle();
  else if(mode==='trim'&&!e.ctrlKey&&!e.metaKey&&{KeyB:1,KeyR:1,KeyT:1,KeyU:1}[k])setHand({KeyB:'left',KeyR:'right',KeyT:'both',KeyU:'unclear'}[k]);
  else if(k==='Digit1')setStatus(mode==='wlasl'?'ok':'done');else if(k==='Digit2')setStatus(mode==='wlasl'?'review':'hold');else if(k==='Digit3')setStatus('excluded')});

document.querySelectorAll('#steps button').forEach(b=>b.onclick=()=>{if(b.dataset.m!==mode)setMode(b.dataset.m);b.blur()});
$('applyBtn').onclick=async()=>{if(!await flush())return;const p=clips.filter(c=>c.pending),ch=p.filter(c=>c.changes);
  const ex=ch.filter(c=>c.status==='excluded').length,cut=ch.filter(c=>c.status!=='excluded'&&trimmed(c)).length;
  const done=ch.filter(c=>steps.trim.clips.some(t=>t.video===c.video&&t.status==='done')).length;
  if(!confirm(`적용할 변경 ${p.length}개\n- 제외(data/video, data/keypoint에서 삭제): ${ex}개\n- 구간 잘라서 키포인트 다시 추출: ${cut}개\n- 전체 구간으로 되돌리기/복원: ${ch.length-ex-cut}개\n- 상태만 바꾸기: ${p.length-ch.length}개`
    +(done?`\n\n이 중 ${done}개는 2단계에서 이미 완료한 클립이에요. 영상이 바뀌므로 잘라 둔 사본(data/video_trim, data/keypoint_trim)을 지우고, 제외하지 않은 것은 미검토로 되돌려요.`:'')+'\n\n진행할까요?'))return;
  const b=$('applyBtn');b.disabled=true;b.textContent='적용 중… (키포인트 추출은 클립당 수 초)';
  try{const r=await api('/api/apply',{});$('dlgT').textContent='적용 결과';$('dlgB').textContent=r.log.join('\n')}
  catch(e){$('dlgT').textContent='오류';$('dlgB').textContent=e.message}
  try{const all=await api('/api/clips');for(const m in steps)steps[m].clips=all[m];setMode(mode)}   // also after an error: some clips may be applied
  catch(e){$('dlgB').textContent+='\n'+e.message}
  b.textContent='data/video에 적용';$('dlg').showModal()};
init().catch(e=>{$('loading').textContent='불러오지 못했어요: '+e.message});
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")   # Korean / "–" in logs must never break a request on a cp949 console
    os.chdir(ROOT)
    for step in STEPS.values():
        step.setup()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"ASL 클립 검토: {url}   (WLASL {len(STEPS['wlasl'].by_name)}개, 구간 자르기 {len(STEPS['trim'].by_name)}개, Ctrl+C로 종료)", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
