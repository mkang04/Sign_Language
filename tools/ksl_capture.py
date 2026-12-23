"""Record Korean sign (KSL) example videos from a webcam, sorted by word and class, with live MediaPipe keypoints.

Folders (made at start for every word):
    data/example/<word>/<class>/<word>_<class>_<YYYYmmdd_HHMMSS>.mp4
    classes:
        normal           정답
        shape            손모양 변경     정답과 손모양이 다름
        reshape          손 방향 변경    정답의 손목 앵글과 다름
        height_low       손위치 낮춤     원래 있어야 할 높이보다 낮음
        height_high      손위치 높임     원래 있어야 할 높이보다 높음
        direction        이동 방향 반전  정답과 반대 방향으로 손이 이동함
        amplitude_big    이동 범위 확대  동작을 과장되게 함
        amplitude_small  이동 범위 축소  동작을 소심하게 함
    data/example/capture_log.csv    one row per take: file, word, class, frames, seconds, real fps, ...

The saved video must be UNMIRRORED, as keypoints.py expects (the person's right hand = MediaPipe "right_hand").
Most USB / laptop webcams send it like that; some cameras (e.g. a phone app) send a mirrored image instead.
"좌우 보정" (m key, or click it in the 카메라 card) flips every frame of such a camera back right after it is read,
so the saved video, the live keypoints and the review all use the unmirrored frame. It is remembered per camera
name in data/camera_settings.json (default off). Check: raise your RIGHT hand -> the red "R" label must be
on it; if it shows "L", press m. f only changes how the window shows the picture (mirror view or not): it does
not change the saved video or the R / L labels. Every camera frame is written, independent of the slower
MediaPipe display.

usage:
    .venv\\Scripts\\python.exe tools\\ksl_capture.py                       # words hello no what yes you, first camera with a picture
    .venv\\Scripts\\python.exe tools\\ksl_capture.py --cam 1               # a given camera number (see --list) or a URL
    .venv\\Scripts\\python.exe tools\\ksl_capture.py --words you thanks    # your own word list
    .venv\\Scripts\\python.exe tools\\ksl_capture.py --list               # cameras found: number, name, picture yes/no
    .venv\\Scripts\\python.exe tools\\ksl_capture.py --signer 19 --name 홍길동   # signer ID (+ name) for the takes recorded now
    .venv\\Scripts\\python.exe tools\\ksl_capture.py --name 홍길동                # known name -> its ID; new name -> next free ID (19, 20, ...)
    .venv\\Scripts\\python.exe tools\\ksl_capture.py --signer 19                  # ID only (the name saved for it before is shown)
        The ID goes into the file names: <word>_<class>_REAL19_<date>_<time>.mp4 (add_reference.py then names the
        reference ..._REAL19_F; the NIA data has REAL01-18). The name never goes into file names or git: it is kept
        only on this PC, in data/example/signers.json (ID -> name) and the signer / name columns of capture_log.csv.
    .venv\\Scripts\\python.exe tools\\ksl_capture.py --unmirror          # force 좌우 보정 on (--no-unmirror: off) instead of the saved setting
    Words already in data/example are always listed too.

camera:
    At start every connected camera is tried (any USB / laptop webcam, Iriun, DroidCam, ...). Without --cam the
    first one with a live picture is used: a virtual camera whose app is not connected (Iriun without the phone)
    sends a black or frozen image and is skipped. The "카메라" card lists them: click one (or press c) to switch,
    "다시 찾기" looks again after plugging in a camera or starting the phone app. Not while recording.

mouse:
    click a word chip / a class row to select it; click a recorded take to review it (plays in a loop with its
    keypoints, yellow frame); "■ 라이브" or Esc goes back to the camera; "삭제" twice (within 3 s) deletes a take
    and its log row; ◀ ▶ or the mouse wheel pages through the takes
keys:
    ← → (or A D)  word          ↑ ↓ (or W S) / 1-8  class          Space  start / stop recording
    f  mirror view on/off       m  좌우 보정 on/off (saved video)       c  next camera      Esc  close the review, else quit      q  quit
    p  next signer (수어자 card: live = the next takes, while reviewing a take = renames that take to the signer)

The selected sign's reference skeleton is displayed at 70% opacity, fitted to its active upper-body motion.
Resting arms outside that view may be cropped; the guide's placement stays fixed throughout playback.
Match its first pose while idle. Space starts recording; after a 0.4 s preparation delay,
the FULL guide starts at 0.5x,
including preparation and return to rest. The guide holds its last pose when finished.
Press Space again to save. A .capture.json sidecar records the motion frame range for evaluation.
The guide is display-only; the saved video includes preparation and return to rest.
"""
from bisect import bisect_right
import csv
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "tools"), os.path.join(ROOT, "tools", "asl")]   # live_demo / make_en_overlay UI
from live_demo import (C, CARD_PAD, FS, GAP, PAD, S, Text, bgr, draw_camera_card,  # noqa: E402
                       no_picture_warning, pill)
from ksl import evaluate_wrist as evaluation  # noqa: E402
from cameras import (camera_key, default_camera, find_cameras, load_cam_settings,  # noqa: E402
                     print_cameras, save_cam_settings)

OUT = "data/example"
LOG = f"{OUT}/capture_log.csv"
SIGNERS = f"{OUT}/signers.json"   # {"REAL19": "name"}: local only (data/ is not in git)
FIRST_OWN_SIGNER = 19             # NIA signers are REAL01-18
WORDS = ["hello", "no", "what", "yes", "you",          # models/en_v1/class_map.json order
         "name"]                                        # 이름 (bonus dialogue; guide cut out of 이름 무엇)
CLASS_INFO = {                    # folder: (short label for the list, what to perform)
    "normal": ("정답", "정답 동작"),
    "shape": ("손모양 변경", "정답과 손모양이 다름"),
    "reshape": ("손 방향 변경", "정답의 손목 앵글과 다름"),
    "height_low": ("손위치 낮춤", "원래 있어야 할 높이보다 낮음"),
    "height_high": ("손위치 높임", "원래 있어야 할 높이보다 높음"),
    "direction": ("이동 방향 반전", "정답과 반대 방향으로 손이 이동함"),
    "amplitude_big": ("이동 범위 확대", "동작을 과장되게 함"),
    "amplitude_small": ("이동 범위 축소", "동작을 소심하게 함"),
}
CLASSES = list(CLASS_INFO)
PANEL_W = 420
MIN_H = 1144              # the panel needs this height; smaller camera images are padded below
PAGE = 6                  # takes listed per page
FS_BODY, FS_CAPTION = FS["body"], FS["caption"]
KEY_LEFT, KEY_UP, KEY_RIGHT, KEY_DOWN = 2424832, 2490368, 2555904, 2621440   # cv2.waitKeyEx on Windows
LOG_FIELDS = ["file", "word", "class", "frames", "seconds", "real_fps", "written_fps", "width", "height", "time",
              "signer", "name"]


# Guides for words with no NIA recording of their own: a labelled morpheme cut out of a phrase recording, the same cut
# as the recognizer's templates (recognize_dtw.PART_WORDS). word: (phrase recording, hand, morpheme index, pad frames)
PART_GUIDES = {"name": (evaluation.ROOT / "output/keypoints/kr_what_name/NIA_SL_SEN0337_REAL01_F.json", "right", 0, 3)}


def has_guide(word):
    return word in evaluation.SIGN_PROFILES or word in PART_GUIDES


class ReferenceGuide:
    SPEED = 0.5
    OPACITY = 0.70
    START_DELAY = 0.4

    def __init__(self, word):
        part = None
        if word in evaluation.SIGN_PROFILES:
            path, hand = evaluation.SIGN_PROFILES[word]
        else:
            path, hand, *part = PART_GUIDES[word]
        record = evaluation.read_record(path)
        if part:
            # 이름: from the resting start of 이름 무엇 to the end of 이름 (stops before 무엇, then holds that pose)
            bounds = evaluation.annotated_morpheme_range(record, *part)
            start, end, frames = evaluation.frames_in_range(record, (self.lift_start(record, hand, bounds[0]),
                                                                     bounds[1]))
        else:
            bounds = evaluation.annotated_reference_range(record)
            start, end, frames = evaluation.frames_in_range(record, None)
        self.frames = list(frames)
        self.indices = [frame["frame"] for frame in self.frames]
        fps = record.get("fps")
        if fps is None:
            source = Path(record["source"])
            annotation = Path(ROOT) / "data/morpheme" / Path(*source.parts[2:]).with_name(
                f"{source.name}_morpheme.json")
            duration = json.loads(annotation.read_text(encoding="utf-8-sig"))["metaData"]["duration"]
            fps = (max(frame["frame"] for frame in record["frames"]) + 1) / duration
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid reference FPS: {path}")
        self.fps = fps
        self.start, self.end = start, end
        self.duration = self.START_DELAY + (end - start) / fps / self.SPEED
        self.reference = path.relative_to(evaluation.ROOT).as_posix()
        motion_start, motion_end = bounds or (start, end)
        self.motion_range = (motion_start, motion_end)
        self.motion_seconds = (self.START_DELAY + (motion_start - start) / fps / self.SPEED,
                               self.START_DELAY + (motion_end - start) / fps / self.SPEED)
        self.hands = tuple(evaluation.WRISTS) if hand == "both" else (hand,)
        self.joints = {0, 11, 12} | {joint for h in self.hands for joint in
                                    ((13, 15) if h == "left" else (14, 16))}
        # Keep framing stable when evaluation ends change; playback still includes preparation and return.
        display_start, display_end = (bounds if part else
                                      evaluation.annotated_reference_range(record, use_overrides=False) or (start, end))
        points = [point for frame in self.frames if display_start <= frame["frame"] <= display_end
                  for joint, point in self.points(frame).items()
                  if joint in self.joints or (isinstance(joint, tuple) and joint[0] in self.hands)]
        if not points:
            raise ValueError(f"No visible reference points: {path}")
        self.low = tuple(min(p[axis] for p in points) for axis in (0, 1))
        self.high = tuple(max(p[axis] for p in points) for axis in (0, 1))
        if word == "you":
            shoulders = [(evaluation.pose_point(f, 11), evaluation.pose_point(f, 12))
                         for f in self.frames if display_start <= f["frame"] <= display_end]
            bottoms = [(a[1] + b[1]) / 2 + 1.2 * math.dist(a, b)
                       for a, b in shoulders if a is not None and b is not None]
            if bottoms:
                # Display crop only: keep the recorded coordinates and evaluation interval intact.
                self.high = (self.high[0], min(self.high[1], median(bottoms)))

    LEAD_FRAMES = 15                 # a cut-out guide starts this many frames before the hand starts to rise

    @classmethod
    def lift_start(cls, record, hand, limit):
        """First frame to play for a cut-out guide: LEAD_FRAMES before the guide hand's wrist first rises (0.05
        shoulder widths above where it rests in the clip's first frame), so the long still start of the phrase
        recording is skipped. Never after `limit` (the morpheme start); the clip's first frame if it cannot tell."""
        ordered = sorted(record["frames"], key=lambda frame: frame["frame"])
        first = ordered[0]["frame"]
        rest = ordered[0]
        joint = evaluation.WRISTS[hand]
        a, b, w = (evaluation.pose_point(rest, i) for i in (11, 12, joint))
        if a is None or b is None or w is None:
            return first
        width = math.dist(a[:2], b[:2]) or 1.0
        for frame in ordered:
            p = evaluation.pose_point(frame, joint)
            if frame["frame"] >= limit or (p is not None and (w[1] - p[1]) / width > 0.05):
                return max(first, min(frame["frame"], limit) - cls.LEAD_FRAMES)
        return first

    def points(self, frame):
        points = {}
        for joint in evaluation.UPPER_BODY:
            point = evaluation.pose_point(frame, joint)
            if point is not None:
                points[joint] = point
        for hand in evaluation.WRISTS:
            for joint, point in enumerate(frame.get(f"{hand}_hand") or []):
                if point is not None and len(point) >= 2 and all(map(math.isfinite, point[:2])):
                    points[hand, joint] = point[:2]
        return points

    def frame_at(self, elapsed):
        position = self.start + max(0, elapsed - self.START_DELAY) * self.SPEED * self.fps
        index = max(0, bisect_right(self.indices, position) - 1)
        return self.frames[min(index, len(self.frames) - 1)]

    def draw(self, view, elapsed):
        h, w = view.shape[:2]
        # Keep placement fixed for the whole reference; following live shoulders would hide position errors.
        scale = min(w * 0.85 / max(self.high[0] - self.low[0], 1),
                    h * 0.85 / max(self.high[1] - self.low[1], 1))
        origin = ((w - scale * (self.low[0] + self.high[0])) / 2,
                  (h - scale * (self.low[1] + self.high[1])) / 2)
        pixels = {joint: (round(p[0] * scale + origin[0]), round(p[1] * scale + origin[1]))
                  for joint, p in self.points(self.frame_at(elapsed)).items()}
        layer = view.copy()
        edges = list(evaluation.UPPER_BODY_EDGES) + [
            ((hand, a), (hand, b)) for hand in evaluation.WRISTS for a, b in evaluation.HAND_EDGES]
        for a, b in edges:
            if a in pixels and b in pixels:
                cv2.line(layer, pixels[a], pixels[b], (60, 255, 120), 3, cv2.LINE_AA)
        for point in pixels.values():
            cv2.circle(layer, point, 3, (60, 255, 120), -1, cv2.LINE_AA)
        bottom = max(0, min(h, math.ceil(self.high[1] * scale + origin[1]) + 1))
        layer[bottom:] = view[bottom:]
        cv2.addWeighted(layer, self.OPACITY, view, 1 - self.OPACITY, 0, dst=view)


class Camera:
    """Reads the camera in a thread: keeps the newest frame for the display and, while recording, writes
    every frame to the video file."""

    def __init__(self, src, width, height, unmirror=False):
        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) else cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open camera {src!r} (try --list)")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.frame, self.n, self.ok = None, 0, True
        self.times = deque(maxlen=60)                      # camera frame times -> measured fps
        self.writer, self.rec = None, None
        self.unmirror = unmirror                           # 좌우 보정: flip a mirrored camera image back (see top)
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.ok:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            if self.unmirror:
                f = cv2.flip(f, 1)
            t = time.time()
            with self.lock:
                self.frame, self.n = f, self.n + 1
                self.times.append(t)
                if self.writer is not None:
                    guide = self.rec.get("guide")
                    if guide and guide["motion_seconds"][0] <= t - self.rec["t0"] <= guide["motion_seconds"][1]:
                        if not guide["attempt_range"]:
                            guide["attempt_range"] = [self.rec["frames"], self.rec["frames"]]
                        else:
                            guide["attempt_range"][1] = self.rec["frames"]
                    self.writer.write(f)
                    self.rec["frames"] += 1
                    self.rec["t1"] = t

    def fps(self):
        with self.lock:
            t = list(self.times)
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 0.0

    def read(self, last_n, timeout=2.0):
        """Newest frame. If the camera sends nothing for `timeout` s (unplugged, phone app closed), a black frame
        is returned instead so the window stays responsive and another camera can be picked."""
        t0 = time.time()
        while self.ok:
            with self.lock:
                if self.n != last_n and self.frame is not None:
                    return self.frame, self.n
                if time.time() - t0 > timeout:
                    h, w = self.frame.shape[:2] if self.frame is not None else (720, 1280)
                    return np.zeros((h, w, 3), np.uint8), last_n
            time.sleep(0.002)

    def start(self, path, guide=None):
        with self.lock:
            h, w = self.frame.shape[:2]
        fps = round(self.fps()) or 30
        os.makedirs(os.path.dirname(path), exist_ok=True)
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"cannot write {path}")
        with self.lock:
            self.rec = {"path": path, "frames": 0, "t0": time.time(), "t1": time.time(), "fps": fps, "w": w, "h": h}
            if guide is not None:
                self.rec["guide"] = dict(reference=guide.reference, speed=guide.SPEED,
                                         start_delay=guide.START_DELAY,
                                         reference_range=guide.motion_range,
                                         motion_seconds=guide.motion_seconds, attempt_range=[])
            self.writer = writer

    def stop(self):
        with self.lock:
            writer, rec, self.writer = self.writer, self.rec, None
        writer.release()
        return rec

    @property
    def recording(self):
        return self.writer is not None

    def close(self):
        if self.recording:
            self.stop()
        self.ok = False
        self.cap.release()


def take_time(path):
    """'<word>_<class>[_REAL19]_<YYYYmmdd>_<HHMMSS>.mp4' -> 'YYYYmmdd_HHMMSS' (the signer ID does not change the order)."""
    return "_".join(Path(path).stem.split("_")[-2:])


def list_takes(word, cls):
    """Videos of one word / class, newest first (the file name ends with the recording time)."""
    d = f"{OUT}/{word}/{cls}"
    if not os.path.isdir(d):
        return []
    return sorted((f"{d}/{f}" for f in os.listdir(d) if f.endswith(".mp4")), key=take_time, reverse=True)


def count_videos(word, cls):
    return len(list_takes(word, cls))


def read_log():
    """capture_log.csv -> {file (relative to data/example): row}."""
    if not os.path.exists(LOG):
        return {}
    return {r["file"]: r for r in csv.DictReader(open(LOG, encoding="utf-8-sig"))}


def rel(path):
    return os.path.relpath(path, OUT).replace(os.sep, "/")


def load_signers():
    """data/example/signers.json -> {"REAL19": "name"} ({} if missing)."""
    try:
        return json.loads(Path(SIGNERS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def resolve_signer(signer=None, name=None, signers=None):
    """(ID or None, name or None) from --signer / --name -> (ID, name, signers to save or None).
    ID only: the saved name. Name only: its saved ID, or the next free ID from 19. Both: saved as a pair, unless the
    ID already belongs to another name or the name to another ID (SystemExit, so takes are not mislabelled)."""
    from ksl.add_reference import signer_id
    signers = dict(signers or {})
    signer = signer_id(signer) if signer is not None else None
    name = " ".join(name.split()) if name else None
    if name and any(ch in name for ch in '\\/:*?"<>|,'):
        raise SystemExit(f"이름에 쓸 수 없는 문자가 있습니다: {name}")
    owner = next((k for k, v in signers.items() if v == name), None) if name else None
    if signer is None and name is None:
        return None, None, None
    if signer is None:
        if owner:
            return owner, name, None
        used = [int(k[4:]) for k in signers if k[4:].isdigit()]
        signer = f"REAL{max([FIRST_OWN_SIGNER - 1] + used) + 1:02d}"
    if name is None:
        return signer, signers.get(signer), None
    if signers.get(signer) not in (None, name):
        raise SystemExit(f"{signer}는 이미 '{signers[signer]}'(으)로 저장돼 있습니다. 번호나 이름을 확인하세요.")
    if owner not in (None, signer):
        raise SystemExit(f"'{name}'은(는) 이미 {owner}로 저장돼 있습니다. --name만 주면 그 번호를 씁니다.")
    if signers.get(signer) == name:
        return signer, name, None
    signers[signer] = name
    return signer, name, signers


def save_signers(signers):
    os.makedirs(OUT, exist_ok=True)
    Path(SIGNERS).write_text(json.dumps(signers, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def take_signer(path):
    """'no_normal_REAL19_20261223_142534.mp4' -> 'REAL19', no ID -> None."""
    return next((p for p in Path(path).stem.split("_")[:-2] if p.startswith("REAL") and p[4:].isdigit()), None)


def known_signers(signers):
    """IDs to offer: those in signers.json and those already in take names under data/example, in number order."""
    ids = set(signers)
    if os.path.isdir(OUT):
        for root, _, files in os.walk(OUT):
            ids.update(filter(None, (take_signer(f) for f in files if f.endswith(".mp4"))))
    return sorted(ids, key=lambda k: int(k[4:]))


def next_signer(ids):
    return f"REAL{max([FIRST_OWN_SIGNER - 1] + [int(k[4:]) for k in ids]) + 1:02d}"


def write_log(rows):
    with open(LOG, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def retag_take(path, signer, name=None):
    """Give a recorded take another signer ID (None: no ID) by renaming it (and its .capture.json sidecar) to
    <word>_<class>[_REALnn]_<date>_<time>.mp4 and fixing its capture_log.csv row. Returns the new path.
    The video must not be open (close a Review first: Windows cannot rename an open file)."""
    old = Path(path)
    word, cls = old.parent.parent.name, old.parent.name
    new = old.with_name(f"{word}_{cls}{'_' + signer if signer else ''}_{take_time(old)}.mp4")
    if new == old:
        return path
    if new.exists():
        raise FileExistsError(f"이미 있는 파일입니다: {new}")
    old.rename(new)
    side = old.with_suffix(".capture.json")
    if side.exists():
        side.rename(new.with_suffix(".capture.json"))
    log = read_log()
    row = log.pop(rel(str(old)), None)
    if row is not None:
        row.update(file=rel(str(new)), signer=signer or "", name=name or "")
        log[row["file"]] = row
        write_log(log.values())
    return str(new).replace(os.sep, "/")


def append_log(rec, word, cls, signer=None, name=None):
    """Log a finished take. A take with fewer than 2 frames (Space pressed twice by accident) is deleted: None."""
    if rec["frames"] < 2:
        os.remove(rec["path"])
        return None
    if rec.get("guide"):
        metadata = dict(rec["guide"], complete=rec["t1"] - rec["t0"] >= rec["guide"]["motion_seconds"][1])
        Path(rec["path"]).with_suffix(".capture.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    secs = max(rec["t1"] - rec["t0"], 1e-6)
    row = {"file": rel(rec["path"]), "word": word, "class": cls,
           "frames": rec["frames"], "seconds": round(secs, 2), "real_fps": round(rec["frames"] / secs, 2),
           "written_fps": rec["fps"], "width": rec["w"], "height": rec["h"], "time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "signer": signer or "", "name": name or ""}
    if os.path.exists(LOG):                                  # a log from before the signer / name columns: rewrite it
        with open(LOG, encoding="utf-8-sig") as f:
            header = next(csv.reader(f), [])
        if header != LOG_FIELDS:
            write_log(list(read_log().values()))
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS, restval="")
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def delete_take(path):
    """Delete one video and its row in capture_log.csv."""
    os.remove(path)
    Path(path).with_suffix(".capture.json").unlink(missing_ok=True)
    log = read_log()
    if log.pop(rel(path), None) is not None:
        write_log(log.values())


class Review:
    """Plays one recorded take in a loop at its real speed, with keypoints from its own Extractor
    (frames are skipped when MediaPipe is slower than the video)."""

    def __init__(self, path, extractor_cls):
        self.path, self.Extractor = path, extractor_cls
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.n = max(int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
        self.ex, self.i, self.img, self.t0 = extractor_cls(), -1, None, time.time()

    def frame(self):
        target = int((time.time() - self.t0) * self.fps) % self.n
        if target < self.i:                              # looped: start over with fresh tracking
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.i = -1
            self.ex.close()
            self.ex = self.Extractor()
        while self.i < target:
            ok, img = self.cap.read()
            if not ok:
                self.n = max(self.i + 1, 1)
                break
            self.i, self.img = self.i + 1, img
        return self.img, self.ex.process(self.img)

    def close(self):
        self.cap.release()
        self.ex.close()


def draw_view(img, kp, mirror, recording, rec_secs, review=None, guide=None):
    from make_en_overlay import COL_LEFT, COL_POSE, COL_RIGHT, HAND_PAIRS, POSE_PAIRS, draw_part
    view = img.copy()
    draw_part(view, kp["pose"], POSE_PAIRS, COL_POSE, 1, 0, 0, thick=2, dots=False)
    draw_part(view, kp["left_hand"], HAND_PAIRS, COL_LEFT, 1, 0, 0, thick=2)
    draw_part(view, kp["right_hand"], HAND_PAIRS, COL_RIGHT, 1, 0, 0, thick=2)
    if guide is not None and review is None:
        guide.draw(view, rec_secs if recording else 0)
    if mirror:
        view = cv2.flip(view, 1)
    h, w = view.shape[:2]
    for part, name, col in (("left_hand", "L", COL_LEFT), ("right_hand", "R", COL_RIGHT)):
        if kp[part]:                                   # the person's own left / right hand
            x, y = kp[part][0][:2]
            cx, cy = int(w - x if mirror else x), int(y) + 3 * S
            cv2.circle(view, (cx, cy), 14, col, -1, cv2.LINE_AA)
            cv2.putText(view, name, (cx - 7, cy + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    if recording:
        cv2.rectangle(view, (0, 0), (w - 1, h - 1), bgr("rec"), 12)
        pill(view, 3 * S, 3 * S, f"REC {rec_secs:4.1f}s", bgr("rec"))
    elif review is not None:
        cv2.rectangle(view, (0, 0), (w - 1, h - 1), bgr("warn"), 6)
        pill(view, 3 * S, 3 * S, f"REVIEW {os.path.basename(review.path)[:-4]}  {review.i + 1}/{review.n}", bgr("warn"))
    if review is None:
        if guide is None:
            label = "NO REFERENCE GUIDE"
        elif not recording:
            label = f"GUIDE {guide.SPEED:g}x / 70% - match first pose, Space to start"
        elif rec_secs < guide.START_DELAY:
            label = f"GET READY - guide starts in {guide.START_DELAY - rec_secs:.1f}s"
        elif rec_secs >= guide.duration:
            label = "GUIDE DONE - Space to save"
        elif rec_secs < guide.motion_seconds[0]:
            label = f"GET READY - motion in {guide.motion_seconds[0] - rec_secs:.1f}s"
        elif rec_secs > guide.motion_seconds[1]:
            label = "MOTION DONE - return to rest, Space to save"
        else:
            label = f"GUIDE {guide.SPEED:g}x / 70%  {rec_secs:.1f}/{guide.duration:.1f}s"
        pill(view, 3 * S, h - 4 * S, label, bgr("track"))
    return view


def draw_signer_card(t, y, x0, x1, st, hits):
    """수어자 card: one chip per known ID (number only, the name is in the caption). Returns the card's bottom."""
    ix0, ix1 = x0 + CARD_PAD, x1 - CARD_PAD
    rec, review = st["recording"], st["review"]
    cap_h, body_h = t.height("caption"), t.height("body")
    current = take_signer(review.path) if review else st.get("signer")
    names = st.get("signers", {})
    chips = [("미지정", None)] + [(str(int(k[4:])), k) for k in st.get("signer_ids", [])] + [("+ 새 번호", "new")]
    font, chip_h = t.font(FS["body"]), body_h + S
    rows, row, rx = [], [], ix0
    for label, value in chips:
        cw = int(t.d.textlength(label, font=font)) + 3 * S
        if row and rx + cw > ix1:
            rows.append(row)
            row, rx = [], ix0
        row.append((label, value, rx, cw))
        rx += cw + S
    rows.append(row)
    h = 2 * CARD_PAD + cap_h + S + len(rows) * (chip_h + S) - S
    t.box(x0, y, x1, y + h, outline="warn" if review else None)
    who = f"{current} · {names[current]}" if current and names.get(current) else current or "미지정"
    where = "리뷰 중인 영상 바꾸기" if review else "다음 촬영"
    t.text(ix0, y + CARD_PAD, f"수어자  ({where} · p)", "caption", "muted")
    t.text(ix1, y + CARD_PAD, who, "caption", "warn" if review else "fg", bold=True, anchor="ra")
    yy = y + CARD_PAD + cap_h + S
    for row in rows:
        for label, value, cx, cw in row:
            sel = value == current and value != "new"
            t.box(cx, yy, cx + cw, yy + chip_h, fill="rec" if sel and rec else "track" if sel else None,
                  outline=None if sel else "line", r=chip_h // 2)
            t.text(cx + cw // 2, yy + chip_h // 2, label, "body", "fg" if sel else "muted", bold=sel, anchor="mm")
            hits.append((cx, yy, cx + cw, yy + chip_h, "signer", value))
        yy += chip_h + S
    return y + h


def draw_panel(h, text, st):
    """Draws the panel and fills st["hits"] with clickable boxes: (x0, y0, x1, y1, action, value)."""
    t = text.canvas(PANEL_W, h)
    hits = st["hits"] = []
    x0, x1 = PAD, PANEL_W - PAD
    ix0, ix1 = x0 + CARD_PAD, x1 - CARD_PAD
    y = PAD
    rec, review = st["recording"], st["review"]
    cap_h, body_h = t.height("caption"), t.height("body")
    word, cls = st["words"][st["wi"]], CLASSES[st["ci"]]

    # status
    sh = 2 * CARD_PAD + t.height("title", True) + S // 2 + cap_h
    t.box(x0, y, x1, y + sh, outline="rec" if rec else "warn" if review else None)
    t.d.ellipse((ix0, y + CARD_PAD + 6, ix0 + 10, y + CARD_PAD + 16), fill=C["rec" if rec else "warn" if review else "muted"])
    t.text(ix0 + 18, y + CARD_PAD, "촬영 중" if rec else "리뷰 중" if review else "대기 중", "title", bold=True)
    t.text(ix1, y + CARD_PAD + 2, f"카메라 {st['cam_fps']:.0f} fps · 화면 {st['fps']:.0f} fps", "caption", "muted",
           anchor="ra")
    hint = ("Space를 다시 누르면 저장" if rec else "Space를 누르면 리뷰를 닫고 촬영 시작" if review
            else "Space를 누르면 촬영 시작")
    t.text(ix0, y + CARD_PAD + t.height("title", True) + S // 2, hint, "caption", "muted")
    y += sh + GAP

    # signer: chips (미지정, 19, 20, ..., + 새 번호). Live: for the next takes. Review: re-tags the reviewed take.
    y = draw_signer_card(t, y, x0, x1, st, hits) + GAP

    # camera: shared with live_demo.py (chips, 다시 찾기, 좌우 보정)
    y = draw_camera_card(t, y, x0, x1, st, hits) + GAP

    # word: chips that wrap
    font = t.font(FS_BODY)
    chip_h = body_h + S
    rows, row, rx = [], [], ix0
    for i, w in enumerate(st["words"]):
        cw = int(t.d.textlength(w, font=font)) + 3 * S
        if row and rx + cw > ix1:
            rows.append(row)
            row, rx = [], ix0
        row.append((i, w, rx, cw))
        rx += cw + S
    rows.append(row)
    wh = 2 * CARD_PAD + cap_h + S + len(rows) * (chip_h + S) - S
    t.box(x0, y, x1, y + wh)
    t.text(ix0, y + CARD_PAD, "단어  (클릭 또는 ← →)", "caption", "muted")
    yy = y + CARD_PAD + cap_h + S
    for row in rows:
        for i, w, cx, cw in row:
            sel = i == st["wi"]
            t.box(cx, yy, cx + cw, yy + chip_h, fill="rec" if sel and rec else "track" if sel else None,
                  outline=None if sel else "line", r=chip_h // 2)
            t.text(cx + cw // 2, yy + chip_h // 2, w, "body", "fg" if sel else "muted", bold=sel, anchor="mm")
            hits.append((cx, yy, cx + cw, yy + chip_h, "word", i))
        yy += chip_h + S
    y += wh + GAP

    # class
    lh = body_h + S
    desc_h = S + t.height("body", True)
    ch = 2 * CARD_PAD + cap_h + S + lh * len(CLASSES) + desc_h
    t.box(x0, y, x1, y + ch)
    t.text(ix0, y + CARD_PAD, f"클래스  (클릭 또는 ↑ ↓ / 1-8)   {word}", "caption", "muted")
    yy = y + CARD_PAD + cap_h + S
    for i, c in enumerate(CLASSES):
        sel = i == st["ci"]
        if sel:
            t.box(ix0 - S, yy - 2, ix1 + S, yy + lh - 6, fill="rec" if rec else "track", r=6)
        t.text(ix0, yy, f"{i + 1}  {c}", "body", "fg" if sel else "muted", bold=sel)
        t.text(ix0 + 150, yy + 1, CLASS_INFO[c][0], "caption", "fg" if sel else "muted")
        t.text(ix1, yy, f"{st['counts'][word][c]}개", "caption", "fg" if sel else "muted", anchor="ra")
        hits.append((ix0 - S, yy - 2, ix1 + S, yy + lh - 6, "class", i))
        yy += lh
    t.text(ix0, yy + S // 2, f"→ {CLASS_INFO[cls][1]}", "body", "warn" if not rec else "rec", bold=True)
    y += ch + GAP

    # takes of this word / class
    takes = list_takes(word, cls)
    pages = max(1, -(-len(takes) // PAGE))
    st["page"] = min(st["page"], pages - 1)
    shown = takes[st["page"] * PAGE:(st["page"] + 1) * PAGE]
    th = 2 * CARD_PAD + cap_h + S + lh * PAGE + cap_h + S
    t.box(x0, y, x1, y + th)
    hits.append((x0, y, x1, y + th, "takes", None))      # mouse-wheel area (checked last)
    t.text(ix0, y + CARD_PAD, f"촬영한 영상  {word}/{cls}  {len(takes)}개" + ("" if review else "   (클릭해서 리뷰)"),
           "caption", "muted")
    if review:
        bw = int(t.d.textlength("■ 라이브", font=t.font(FS_CAPTION))) + 2 * S
        t.box(ix1 - bw, y + CARD_PAD - 3, ix1, y + CARD_PAD + cap_h + 1, fill="warn", r=6)
        t.text(ix1 - bw // 2, y + CARD_PAD + cap_h // 2 - 1, "■ 라이브", "caption", "bg", bold=True, anchor="mm")
        hits.insert(0, (ix1 - bw, y + CARD_PAD - 3, ix1, y + CARD_PAD + cap_h + 1, "live", None))
    yy = y + CARD_PAD + cap_h + S
    if not takes:
        t.text(ix0, yy, "아직 없어요. Space로 촬영해 보세요.", "caption", "muted")
    log = st["log"]
    for path in shown:
        name = os.path.basename(path)[:-4]
        stamp = name[-15:]                               # YYYYmmdd_HHMMSS
        label = f"{stamp[4:6]}/{stamp[6:8]} {stamp[9:11]}:{stamp[11:13]}:{stamp[13:15]}" if len(stamp) == 15 else name
        tag = next((p for p in name.split("_") if p.startswith("REAL") and p[4:].isdigit()), None)
        label += f"  {tag}" if tag else ""                # the signer of this take (ksl_capture --signer / --name)
        r = log.get(rel(path))
        info = f"{float(r['seconds']):.1f}s · {r['frames']}f" if r else ""
        playing = review is not None and review.path == path
        if playing:
            t.box(ix0 - S, yy - 2, ix1 + S, yy + lh - 6, fill="track", outline="warn", r=6)
        t.text(ix0, yy, ("▶ " if playing else "") + label, "body", "fg" if playing else "fg", bold=playing)
        confirm = st["confirm"] and st["confirm"][0] == path and st["confirm"][1] > time.time()
        dl = "삭제?" if confirm else "삭제"
        dw = int(t.d.textlength(dl, font=t.font(FS_CAPTION))) + 2 * S
        t.box(ix1 - dw, yy, ix1, yy + lh - 8, fill="rec" if confirm else None, outline=None if confirm else "line", r=6)
        t.text(ix1 - dw // 2, yy + (lh - 8) // 2, dl, "caption", "fg" if confirm else "muted", anchor="mm")
        t.text(ix1 - dw - S, yy + 2, info, "caption", "muted", anchor="ra")
        hits.insert(0, (ix1 - dw, yy, ix1, yy + lh - 8, "delete", path))
        hits.insert(1, (ix0 - S, yy - 2, ix1 - dw - 2, yy + lh - 6, "play", path))
        yy += lh
    py = y + CARD_PAD + cap_h + S + lh * PAGE
    if pages > 1:
        t.text((x0 + x1) // 2, py + cap_h // 2, f"◀   {st['page'] + 1} / {pages}   ▶", "caption", "muted", anchor="mm")
        hits.insert(0, (x0, py - 4, (x0 + x1) // 2 - 30, py + cap_h + 4, "page", -1))
        hits.insert(0, ((x0 + x1) // 2 + 30, py - 4, x1, py + cap_h + 4, "page", 1))
    y += th + GAP

    t.text(x0, max(y, h - PAD - cap_h), "f 반전  m 좌우 보정  c 카메라  p 수어자  Esc 리뷰 닫기  q 끝", "caption", "muted")
    return t.bgr()


def dpi_aware():
    """Use real screen pixels on Windows (no blurry 125%/150% scaling); call before the window is made."""
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


class AspectLock:
    """Keep the window's own frame at the picture's aspect ratio while the user drags its edges (Windows only).
    WINDOW_KEEPRATIO alone only letterboxes the picture inside a freely sized window. This hooks the Win32
    WM_SIZING message and corrects the rectangle being dragged, so there are no empty bars. Does nothing elsewhere."""
    WM_SIZING = 0x0214
    LEFT, RIGHT, TOP, TOPLEFT, TOPRIGHT, BOTTOM, BOTTOMLEFT, BOTTOMRIGHT = range(1, 9)

    def __init__(self, win):
        self.ratio, self.proc, self.old = None, None, None      # ratio = width / height of the picture
        try:
            import ctypes
            from ctypes import wintypes
            u = ctypes.windll.user32
        except (ImportError, AttributeError, OSError):
            return
        hwnd = u.FindWindowW(None, win)
        if not hwnd:
            return
        LRESULT = ctypes.c_ssize_t
        WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
        u.SetWindowLongPtrW.restype = ctypes.c_void_p
        u.SetWindowLongPtrW.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_void_p)
        u.CallWindowProcW.restype = LRESULT
        u.CallWindowProcW.argtypes = (ctypes.c_void_p, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

        def proc(h, msg, wp, lp):
            if msg == self.WM_SIZING and self.ratio:
                self._fix(u, h, wp, ctypes.cast(lp, ctypes.POINTER(wintypes.RECT)).contents)
                return 1
            return u.CallWindowProcW(self.old, h, msg, wp, lp)

        self.proc = WNDPROC(proc)                               # kept on self so it is not garbage collected
        self.old = u.SetWindowLongPtrW(hwnd, -4, ctypes.cast(self.proc, ctypes.c_void_p))   # GWLP_WNDPROC

    def _fix(self, u, hwnd, edge, r):
        """Adjust the dragged window rect r so its client area (the picture) keeps self.ratio."""
        from ctypes import byref, wintypes
        win, client = wintypes.RECT(), wintypes.RECT()
        u.GetWindowRect(hwnd, byref(win))
        u.GetClientRect(hwnd, byref(client))
        fw = (win.right - win.left) - client.right               # frame (borders, title bar) around the picture
        fh = (win.bottom - win.top) - client.bottom
        cw, ch = max(1, r.right - r.left - fw), max(1, r.bottom - r.top - fh)
        if edge in (self.TOP, self.BOTTOM):                      # height dragged: width follows
            r.right = r.left + fw + round(ch * self.ratio)
            return
        ch = round(cw / self.ratio)                              # width or a corner dragged: height follows
        if edge in (self.TOPLEFT, self.TOPRIGHT):
            r.top = r.bottom - fh - ch
        else:
            r.bottom = r.top + fh + ch


def fit_to_window(win, frame):
    """Scale the composite to the window's inner size ourselves, smoothly (INTER_AREA when shrinking).
    Left to OpenCV/Windows, a shrunken window drops pixel rows and columns, which breaks thin text strokes.
    Returns (picture to show, x scale, y scale); mouse positions on the picture / scale = composite position."""
    try:
        _, _, w, h = cv2.getWindowImageRect(win)
    except cv2.error:
        return frame, 1.0, 1.0
    fh, fw = frame.shape[:2]
    if w <= 0 or h <= 0 or (w, h) == (fw, fh):
        return frame, 1.0, 1.0
    shown = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA if w < fw else cv2.INTER_LINEAR)
    return shown, w / fw, h / fh


def fit_window(win, w, h):
    """Shrink the window (same picture, scaled) so a w x h image fits the screen above the taskbar."""
    try:
        import ctypes
        from ctypes import wintypes
        u = ctypes.windll.user32
        r = wintypes.RECT()
        u.SystemParametersInfoW(0x30, 0, ctypes.byref(r), 0)       # SPI_GETWORKAREA
        border = u.GetSystemMetrics(32) + u.GetSystemMetrics(92)    # SM_CXFRAME + SM_CXPADDEDBORDER
        fw, fh = 2 * border, u.GetSystemMetrics(4) + 2 * border     # + SM_CYCAPTION
        s = min(1.0, (r.right - r.left - fw) / w, (r.bottom - r.top - fh) / h)
        cv2.resizeWindow(win, int(w * s), int(h * s))
        cv2.moveWindow(win, r.left, r.top)
    except Exception:
        cv2.resizeWindow(win, w, h)


def main(args):
    size = (1280, 720)
    print("카메라 찾는 중...")
    cams = find_cameras(*size)
    if "--list" in args:
        return print_cameras(cams)
    print_cameras(cams)
    if "--cam" in args:                                  # chosen by hand: a number or a URL (phone camera app)
        src = args[args.index("--cam") + 1]
        src = int(src) if src.isdigit() else src
    else:                                                # first camera with a real picture (any webcam, not only Iriun)
        src = default_camera(cams)
        if src is None:
            raise SystemExit("연결된 카메라가 없습니다. 웹캠을 연결하거나 --cam <번호|URL> 로 지정하세요.")
    words = WORDS
    if "--words" in args:
        i = args.index("--words") + 1
        words = []
        while i < len(args) and not args[i].startswith("--"):
            words.append(args[i])
            i += 1
    def value(flag, example):
        i = args.index(flag) + 1
        if i >= len(args) or args[i].startswith("--"):
            raise SystemExit(f"{flag} 뒤에 값을 주세요 (예: {flag} {example})")
        return args[i]
    os.chdir(ROOT)
    signers = load_signers()
    signer, name, save = resolve_signer(value("--signer", "19") if "--signer" in args else None,
                                        value("--name", "홍길동") if "--name" in args else None, signers)
    if save is not None:
        signers = save
        save_signers(signers)
    if signer:
        print(f"수어자 {signer}{' (' + name + ')' if name else ''}: 번호를 파일 이름에 붙여 저장합니다 (이름은 이 PC에만)")
    if os.path.isdir(OUT):                          # words recorded before stay selectable
        words = words + sorted(d for d in os.listdir(OUT) if os.path.isdir(f"{OUT}/{d}") and d not in words)
    for w in words:
        for c in CLASSES:
            os.makedirs(f"{OUT}/{w}/{c}", exist_ok=True)

    guides = {}
    for word in words:
        if not has_guide(word):
            continue
        try:
            guides[word] = ReferenceGuide(word)
        except (OSError, ValueError, KeyError) as exc:
            print(f"No reference guide for {word}: {exc}")

    from keypoints import Extractor
    forced = True if "--unmirror" in args else False if "--no-unmirror" in args else None
    cam_settings = load_cam_settings()

    def unmirror_for(src_, cams_):
        """--unmirror / --no-unmirror if given, else this camera's saved setting (default off)."""
        if forced is not None:
            return forced
        return bool(cam_settings.get(camera_key(src_, cams_), {}).get("unmirror", False))

    cam = Camera(src, *size, unmirror=unmirror_for(src, cams))
    print(f"camera {src}  좌우 보정 {'on' if cam.unmirror else 'off'}")
    text = Text()
    st = {"words": words, "wi": 0, "ci": 0, "mirror": True, "recording": False, "fps": 0.0, "cam_fps": 0.0,
          "counts": {w: {c: count_videos(w, c) for c in CLASSES} for w in words}, "log": read_log(),
          "page": 0, "review": None, "confirm": None, "hits": [], "view_w": 0,
          "cams": cams, "cam_src": src, "switch": None, "unmirror": cam.unmirror,
          "signer": signer, "name": name, "signers": signers,
          "signer_ids": sorted(set(known_signers(signers)) | ({signer} if signer else set()), key=lambda k: int(k[4:]))}
    times, n, events = deque(maxlen=30), -1, []
    win = "KSL capture (q: quit)"
    dpi_aware()
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)   # resizable, so it can fit the screen
    aspect = AspectLock(win)                                         # resizing keeps the picture's ratio
    shown = None                                                     # composite size the window was fitted to
    cv2.setMouseCallback(win, lambda ev, x, y, flags, _: events.append((ev, x, y, flags))
                         if ev in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEWHEEL) else None)
    print(f"saving to {os.path.abspath(OUT)}")

    def close_review():
        if st["review"]:
            st["review"].close()
            st["review"] = None

    def select(wi=None, ci=None):
        close_review()
        if wi is not None:
            st["wi"] = wi % len(words)
        if ci is not None:
            st["ci"] = ci % len(CLASSES)
        st["page"], st["confirm"] = 0, None

    def refresh(word, cls):
        st["counts"][word][cls] = count_videos(word, cls)
        st["log"] = read_log()

    def click(x, y, wheel=0):
        x -= st["view_w"]
        for x0, y0, x1, y1, action, value in st["hits"]:
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                continue
            if wheel:
                if action == "takes":
                    st["page"] = max(0, st["page"] - wheel)
                    return
                continue
            if cam.recording:
                return                                   # nothing is clickable while recording
            if action == "signer":
                choose_signer(value)
            elif action == "unmirror":
                toggle_unmirror()
            elif action == "camera":
                st["switch"] = value                     # done in the main loop (camera is reopened there)
            elif action == "word":
                select(wi=value)
            elif action == "class":
                select(ci=value)
            elif action == "page":
                st["page"] = max(0, st["page"] + value)
            elif action == "live":
                close_review()
            elif action == "play":
                close_review()
                st["review"], st["confirm"] = Review(value, Extractor), None
            elif action == "delete":
                if st["confirm"] and st["confirm"][0] == value and st["confirm"][1] > time.time():
                    if st["review"] and st["review"].path == value:
                        close_review()
                    delete_take(value)
                    refresh(words[st["wi"]], CLASSES[st["ci"]])
                    st["confirm"] = None
                    print(f"deleted {value}")
                else:
                    st["confirm"] = (value, time.time() + 3)   # click again within 3 s to delete
            return

    def choose_signer(value):
        """value: an ID, None (미지정) or "new" (the next free ID). Live: used for the next takes.
        Review: the reviewed take is renamed to that ID (the review keeps playing it)."""
        if value == "new":
            value = next_signer(st["signer_ids"])
            st["signers"].setdefault(value, "")
            save_signers(st["signers"])
            st["signer_ids"] = sorted(set(st["signer_ids"]) | {value}, key=lambda k: int(k[4:]))
            print(f"새 수어자 번호 {value} (이름은 --signer {int(value[4:])} --name 이름 으로 붙일 수 있어요)")
        name_ = st["signers"].get(value) or None if value else None
        if st["review"]:
            path = st["review"].path
            close_review()                               # Windows cannot rename an open video
            try:
                new = retag_take(path, value, name_)
            except OSError as exc:
                print(f"수어자를 바꾸지 못했습니다: {exc}")
                new = path
            st["review"] = Review(new, Extractor)
            refresh(words[st["wi"]], CLASSES[st["ci"]])
            if new != path:
                print(f"{os.path.basename(path)} -> {os.path.basename(new)}")
        else:
            st["signer"], st["name"] = value, name_
            print(f"다음 촬영 수어자: {value or '미지정'}{' (' + name_ + ')' if name_ else ''}")

    def toggle_unmirror():
        """좌우 보정 on/off for the current camera, remembered under its name. Takes effect on the next frame."""
        cam.unmirror = st["unmirror"] = not cam.unmirror
        cam_settings[camera_key(st["cam_src"], st["cams"])] = {"unmirror": cam.unmirror}
        save_cam_settings(cam_settings)
        print(f"좌우 보정 {'on' if cam.unmirror else 'off'} for {camera_key(st['cam_src'], st['cams'])}")

    def switch_camera(target):
        """Reopen the camera: target = an index from st["cams"] or "rescan" (look for cameras again, e.g. after
        plugging one in or starting the phone app). Falls back to the previous camera if the new one fails."""
        nonlocal cam
        old = st["cam_src"]
        cam.close()                                      # DirectShow cannot open the same camera twice
        if target == "rescan":
            st["cams"] = find_cameras(*size)
            print_cameras(st["cams"])
            known = [c["index"] for c in st["cams"]]
            target = old if old in known or not isinstance(old, int) else default_camera(st["cams"])
        for src_ in dict.fromkeys(x for x in (target, old) if x is not None):
            try:
                cam = Camera(src_, *size, unmirror=unmirror_for(src_, st["cams"]))
                st["cam_src"], st["unmirror"] = src_, cam.unmirror
                print(f"camera {src_}  좌우 보정 {'on' if cam.unmirror else 'off'}")
                return
            except SystemExit as exc:
                print(exc)
        raise SystemExit("카메라를 열 수 없습니다.")

    with Extractor() as ex:
        while True:
            if st["switch"] is not None and not cam.recording:
                target, st["switch"] = st["switch"], None
                if target != st["cam_src"]:
                    close_review()
                    switch_camera(target)
                    n = -1
            if st["review"]:
                img, kp = st["review"].frame()
            else:
                img, n = cam.read(n)
                kp = ex.process(img)
            times.append(time.time())
            st["fps"] = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 0
            st["cam_fps"], st["recording"] = cam.fps(), cam.recording
            secs = time.time() - cam.rec["t0"] if cam.recording else 0
            view = draw_view(img, kp, st["mirror"], st["recording"], secs, st["review"],
                             guides.get(words[st["wi"]]))
            no_picture_warning(view, st, bool(st["review"]) or cam.recording)
            if view.shape[0] < MIN_H:
                view = cv2.copyMakeBorder(view, 0, MIN_H - view.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=bgr("bg"))
            st["view_w"] = view.shape[1]
            frame = np.hstack([view, draw_panel(view.shape[0], text, st)])
            if frame.shape[:2] != shown:                 # first frame, or the camera size changed
                shown = frame.shape[:2]
                aspect.ratio = shown[1] / shown[0]
                fit_window(win, shown[1], shown[0])
            picture, sx, sy = fit_to_window(win, frame)        # smooth scaling, so small windows keep crisp text
            cv2.imshow(win, picture)

            k = cv2.waitKeyEx(1)
            while events:
                ev, x, y, flags = events.pop(0)
                click(round(x / sx), round(y / sy), (1 if flags > 0 else -1) if ev == cv2.EVENT_MOUSEWHEEL else 0)
            if k == 27 and st["review"]:
                close_review()
                continue
            if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            word, cls = words[st["wi"]], CLASSES[st["ci"]]
            if k == ord(" "):
                if not cam.recording:
                    close_review()
                    n = -1                               # back to the live image right away
                    tag = f"_{st['signer']}" if st["signer"] else ""
                    cam.start(f"{OUT}/{word}/{cls}/{word}_{cls}{tag}_{time.strftime('%Y%m%d_%H%M%S')}.mp4",
                              guides.get(word))
                    print(f"REC  {word}/{cls}")
                else:
                    r = append_log(cam.stop(), word, cls, st["signer"], st["name"])
                    if r is None:
                        print("too short, not saved")
                    else:
                        refresh(word, cls)
                        st["page"] = 0
                        print(f"saved {r['file']}  {r['seconds']}s {r['frames']} frames ({r['real_fps']} fps)")
            elif k == ord("f"):
                st["mirror"] = not st["mirror"]
            elif k == ord("m") and not cam.recording:
                toggle_unmirror()
            elif k == ord("c") and not cam.recording and any(c["ok"] for c in st["cams"]):
                order = [c["index"] for c in st["cams"] if c["ok"]]
                cur = order.index(st["cam_src"]) if st["cam_src"] in order else -1
                st["switch"] = order[(cur + 1) % len(order)]
            elif cam.recording:
                continue                                 # word / class / signer are fixed while recording
            elif k == ord("p"):
                options = [None] + st["signer_ids"]
                cur = take_signer(st["review"].path) if st["review"] else st["signer"]
                choose_signer(options[(options.index(cur) + 1) % len(options)] if cur in options else None)
            elif k in (KEY_LEFT, ord("a")):
                select(wi=st["wi"] - 1)
            elif k in (KEY_RIGHT, ord("d")):
                select(wi=st["wi"] + 1)
            elif k in (KEY_UP, ord("w")):
                select(ci=st["ci"] - 1)
            elif k in (KEY_DOWN, ord("s")):
                select(ci=st["ci"] + 1)
            elif ord("1") <= k <= ord(str(len(CLASSES))):
                select(ci=k - ord("1"))
    if cam.recording:                                    # window closed mid-take: keep what was recorded
        r = append_log(cam.stop(), words[st["wi"]], CLASSES[st["ci"]], st["signer"], st["name"])
        if r:
            print(f"saved {r['file']} (window closed while recording)")
    close_review()
    cam.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main(sys.argv[1:])
    # Everything is saved and released at this point. A camera that did not answer the probe (find_cameras) may
    # still block in a background thread for ~20 s and would hold the process open, so exit right away.
    sys.stdout.flush()
    os._exit(0)
