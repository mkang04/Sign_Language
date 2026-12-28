"""DTW 최근접 단어 인식 (학습 없음): 촬영한 수어를 KSL 정답 25개(5단어 x 수어자 5명)와 DTW로 비교해 가장 가까운 단어.

정답 템플릿: output/keypoints/kr_<word>/*.json (prepare_reference.py 결과, OpenPose -> MediaPipe 순서),
             동작 구간은 evaluate_wrist.annotated_reference_range (data/morpheme + evaluation_ranges.json).
             + tools/ksl/references/kr_<word>/*.json (우리 촬영, add_reference.py). 아니는 이것만 쓴다 (양손 버전).
촬영 영상:  keypoints.py 형식 (MediaPipe). 반전되지 않은 영상이어야 한다 (사람의 오른손 = right_hand).

처리 (정답과 촬영에 똑같이):
    1. 정규화   원점 = 어깨 중심, 단위 = 어깨 너비 (둘 다 구간 전체의 중앙값)
    2. 특징     손마다: 손목 위치 (pose 15/16), 검지 끝 위치, 손가락 관절 각도 10개 (좌우 반전 / 크기와 무관),
               손 방향 (손목 -> 중지 뿌리), 엄지 MCP -> 끝의 손바닥 축 대비 부호 있는 상대 방향
    3. 쉬는 손   손목이 어깨에서 REST_Y(어깨 너비) 아래보다 낮거나 손이 안 보이면 "쉬는 손"으로 본다.
               (정답 영상은 전신이라 내린 손도 찍히고, 웹캠은 화면 밖이라 안 찍힘 -> 둘 다 같은 "쉬는 손")
               양쪽 다 쉬면 거리 0, 한쪽만 쉬면 MISSING. 짧은 검출 공백은 보간
    4. 시간     구간을 L개로 고르게 다시 뽑은 뒤 (전체 속도 맞춤), 밴드 제약 DTW로 부분적인 속도 차이를 맞춘다
    5. 판정     단어마다 가장 가까운 정답과의 DTW 거리 (1-NN). 가장 가까운 단어 = 인식 결과
               "인식 불가": ratio > MAX_RATIO 이거나 2등 단어와의 차이(margin)가 MIN_MARGIN 미만 (임시값, --check로 조정)
               ratio = 거리 / 그 단어의 기준 거리 (정답끼리 서로 다른 수어자 사이 DTW 거리의 중앙값).
               단어마다 거리 크기가 달라서 (양손 hello는 크고, 한 손 yes는 작음) 거리 대신 ratio로 자른다.
촬영 영상은 live_demo.Segmenter(손이 노란 선 위로 올라간 구간)로 수어 구간을 잘라낸다 (--trimmed면 전체 사용).

준비·마무리 거절: 각 원본 동작 구간(use_overrides=False)의 시작 전/종료 후를 거절용 템플릿으로 읽는다.
    후보 단어보다 이 앞뒤 구간에 더 가깝거나 동률이면 recognized=False, reason=background_closer.
    평가 구간을 좁히며 제외한 정상 동작 부분과, 원본 구간 밖으로 넓힌 부분은 거절 자료에 넣지 않는다. 앞뒤 자료는 순수 정지가 아닌
    준비·복귀 동작도 포함하며, 모든 비수어를 대표하지 않는다. --check와 별도로 check_background.py로 검증.

단어별 가중치 (tools/ksl/dtw_weights.json, 없으면 기본값 DEFAULT_WEIGHTS):
    프레임 거리 = 손마다 (pos x 손목 위치 차이 + tip x 검지 끝 차이 + shape x 손가락 각도 차이
                         + dir x 손 방향 차이 + thumb x 엄지 상대 방향 차이)
    단어 X의 정답과 비교할 때는 단어 X의 가중치를 쓴다. 0이면 그 특징은 무시.
    단어의 기준 거리(ratio의 분모)도 같은 가중치로 다시 계산하므로 ratio 기준값은 그대로 쓸 수 있다.
    주의: 한 단어의 가중치를 전부 올리면 그 단어와의 거리가 커져서 1등이 되기 어려워진다 (낮추면 반대).
    live_demo.py의 KSL 모드에서 클릭으로 바꾸면 이 파일에 바로 저장된다 (팀이 같이 쓰도록 git에 포함).

사용법:
    .venv\\Scripts\\python.exe tools\\ksl\\recognize_dtw.py video.mp4 [more.mp4 | keypoint.json ...] [--trimmed] [--unmirror]
    .venv\\Scripts\\python.exe tools\\ksl\\recognize_dtw.py --check
        # (1) 정답끼리 수어자 한 명씩 빼고 맞히기 (leave-one-signer-out)
        # (2) output/example_evaluate/keypoint/<word>/<class>/*.json (evaluate_examples.py 결과)를 전부 인식

코드에서:
    from recognize_dtw import DTWRecognizer
    rec = DTWRecognizer()
    rec.predict_keypoints(kp)   # -> {"id", "label", "distance", "ratio", "margin", "recognized",
                                #     "distances", "nearest", "segment"}
"""
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "tools"), str(ROOT / "tools" / "asl")]
import evaluate_wrist as ew  # noqa: E402

WORDS = ("hello", "no", "what", "yes", "you")           # 표현 ID 0..4 (models/en_v1/class_map.json과 같음)
BONUS_WORDS = ("what_name",)
# Words learnt after the bonus stage. Their references are a part of another phrase's recordings:
# word -> (phrase folder, index of the labelled morpheme in it, frames added on both sides of the label).
# name = 이름, the first morpheme of 이름 무엇 (SEN0337); its labels are short (0.2-0.5 s), so 3 frames are added.
PART_WORDS = {"name": ("what_name", 0, 3)}
KSL_WORDS = WORDS + BONUS_WORDS + tuple(PART_WORDS)     # 표현 ID = 이 순서 (what_name 5, name 6)
REF_ROOT = ROOT / "output" / "keypoints"
# Our own reference recordings (add_reference.py; in git): kr_<word>/*.json with "range" and "source".
# OWN_ONLY_WORDS use only these as sign templates: the NIA 아니 is a one-handed variant, the app teaches the
# two-handed one (answer video). The NIA recordings still give the before / after background templates.
OWN_REF_ROOT = Path(__file__).resolve().parent / "references"
OWN_ONLY_WORDS = ("no",)
# Raw files remain for inspection; exclude these unreliable takes from sign AND background banks (DTW and CNN).
# Reviewed frame by frame in frame_review.py (R key = keypoints wrong; you 09, 10, 12 = not used, 2026-12-24).
# A what_name take is also left out of the 이름 (name) cut-outs.
_EXCLUDED_NIA = {                    # word: (sequence, signers)
    'hello': ('SEN0354', (1, 2, 5, 8, 9, 14, 16, 17, 18)),
    'no': ('SEN1045', (2, 18)),
    'what_name': ('SEN0337', (7, 13)),
    'yes': ('WORD1174', (2, 3, 4, 5, 7, 8, 10, 11, 13, 14, 16, 18)),
    'you': ('SEN0021', (3, 7, 9, 10, 12)),
}
_EXCLUDED_OWN = {                    # word: <date>_<time>_<signer>
    'name': ('20261223_152011_REAL22', '20261223_152019_REAL22', '20261223_154004_REAL23',
             '20261223_154010_REAL23', '20261223_154029_REAL23'),
    'no': ('20261223_152422_REAL21', '20261223_152433_REAL21'),
    'what': ('20261223_151253_REAL22',),
    'yes': ('20261223_152759_REAL21', '20261223_152814_REAL21'),
}
EXCLUDED_REFERENCES = frozenset(
    [(word, f'NIA_SL_{seq}_REAL{n:02d}_F') for word, (seq, signers) in _EXCLUDED_NIA.items() for n in signers]
    + [(word, f'OWN_{word}_{take}_F') for word, takes in _EXCLUDED_OWN.items() for take in takes])
EXAMPLE_ROOT = ROOT / "output" / "example_evaluate" / "keypoint"

L = 32              # 다시 뽑는 프레임 수
BAND = 8            # DTW 밴드 (프레임): 한쪽이 다른 쪽보다 최대 BAND 프레임 앞서거나 늦을 수 있음
MAX_GAP = 5         # 이 길이(원래 프레임) 이하의 손 검출 공백은 보간
W_POS, W_TIP, W_SHAPE, W_DIR = 1.0, 1.0, 1.0, 0.5
FEATURES = ("pos", "tip", "shape", "dir", "thumb")
FEATURE_NAMES = {"pos": "손목 위치", "tip": "검지 끝 위치", "shape": "손가락 모양", "dir": "손 방향",
                 "thumb": "엄지 방향"}
DEFAULT_WEIGHTS = {"pos": W_POS, "tip": W_TIP, "shape": W_SHAPE, "dir": W_DIR, "thumb": 0.5}
WEIGHT_RANGE = (0.0, 5.0)
WEIGHTS_FILE = HERE / "dtw_weights.json"
REST_Y = 1.0        # 어깨 중심에서 어깨 너비의 이 배수보다 아래 = 쉬는 손 (live_demo 노란 선은 0.9)
# 왼손잡이: 왼손만 움직인 동작은 좌우 반전해서 (오른손) 정답과 비교한다. 템플릿은 그대로라 기준 거리도 그대로.
# 한쪽 손이 보이는 비율(손목, 쉬는 손 제외)로 판단: 왼손 >= LEFT_ONLY_MIN, 오른손 < RIGHT_ONLY_MAX.
# 임시값 (2026-12-11): 반전한 정답 녹화의 한 손 단어는 모두 반전, 원래 녹화는 하나도 반전되지 않음.
LEFT_ONLY_MIN = 0.5
RIGHT_ONLY_MAX = 0.2
MIRROR_POSE_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)] + [(i, i + 1) for i in range(11, 33, 2)]  # MediaPipe pose
MISSING = 1.0       # 한쪽만 손이 보일 때 그 손의 거리
MAX_RATIO = 2.5     # 임시값: 촬영 예제의 normal 중 맞힌 것은 모두 2.5 이하 (2026-12-09, 한 사람 데이터)
MIN_MARGIN = 0.05   # 임시값: (2등 거리 - 1등 거리) / 2등 거리
# 손을 들어 올리는 것 자체가 수어인 단어: 후보가 이 단어면 "before"(손 올리기) 거절 템플릿은 쓰지 않는다.
# 당신 = 손을 들어 앞을 가리킴. NIA 당신의 라벨 구간은 가리킨 채 멈춘 부분뿐이고 (손목 이동 거의 0), 올리는 이동은
# before 구간에 있다. 그래서 정상적인 당신이 당신·아니·맞다의 before보다 가깝지 못해 준비 동작으로 거절됐다.
# 2026-12-16 확인: 촬영 당신 21/25 -> 23/25, 앱과 같은 구간 자르기로 정상 2/4 -> 4/4.
# NIA 준비·마무리 48개 중 단어로 통과한 것 0개 그대로, 다른 단어가 잘못 통과한 수도 그대로 (11).
RAISE_SIGN_WORDS = ("you",)
WRIST = {"left": 15, "right": 16}


# ---------------------------------------------------------------- features
def _finite(p):
    return p is not None and len(p) >= 2 and all(map(math.isfinite, p[:2]))


def _angles(hand):
    out = []
    for a, b, c in ew.FINGER_JOINTS:
        if not all(_finite(hand[i]) for i in (a, b, c)):
            return None
        u = np.subtract(hand[a][:2], hand[b][:2])
        v = np.subtract(hand[c][:2], hand[b][:2])
        if not np.any(u) or not np.any(v):
            return None
        out.append(math.atan2(abs(u[0] * v[1] - u[1] * v[0]), float(u @ v)))
    return out


def _thumb_direction(hand):
    """[cos(angle), sin(angle)] of thumb MCP(2)->tip(4) relative to wrist(0)->middle MCP(9).

    Preserves the signed side and avoids the -pi/pi discontinuity. This is 2D, not a palm normal.
    """
    if not hand or len(hand) < 21 or not all(_finite(hand[i]) for i in (0, 2, 4, 9)):
        return None
    axis = np.subtract(hand[9][:2], hand[0][:2])
    thumb = np.subtract(hand[4][:2], hand[2][:2])
    axis_length, thumb_length = float(np.linalg.norm(axis)), float(np.linalg.norm(thumb))
    if min(axis_length, thumb_length) < 1e-6:
        return None
    axis, thumb = axis / axis_length, thumb / thumb_length
    return np.array([axis @ thumb, axis[0] * thumb[1] - axis[1] * thumb[0]])


def _interp(rows, max_gap):
    """rows: list of 1-D arrays or None -> (n, d) array with NaN rows where still missing.
    Gaps of <= max_gap frames between two present frames are interpolated linearly."""
    n = len(rows)
    d = next((len(r) for r in rows if r is not None), 0)
    a = np.full((n, d), np.nan)
    have = [i for i, r in enumerate(rows) if r is not None]
    for i in have:
        a[i] = rows[i]
    for i0, i1 in zip(have, have[1:]):
        if 1 < i1 - i0 <= max_gap + 1:
            for i in range(i0 + 1, i1):
                w = (i - i0) / (i1 - i0)
                a[i] = (1 - w) * a[i0] + w * a[i1]
    return a


def sequence(record, bounds=None):
    """Record -> per-hand pos/tip/shape/dir/thumb arrays (L, d); NaN/None = missing."""
    start, end, frames = ew.frames_in_range(record, bounds)
    frames = list(frames)
    shoulders = [(ew.pose_point(f, 11), ew.pose_point(f, 12)) for f in frames]
    shoulders = [(l, r) for l, r in shoulders if l is not None and r is not None and math.dist(l, r) >= 1]
    if not shoulders:
        raise ValueError("no shoulders in the clip")
    center = np.median([[(l[0] + r[0]) / 2, (l[1] + r[1]) / 2] for l, r in shoulders], 0)
    scale = float(np.median([math.dist(l, r) for l, r in shoulders]))

    out = {}
    for hand in ("left", "right"):
        pos, tip, shape, direction, thumb = [], [], [], [], []
        for f in frames:
            lm = f.get(f"{hand}_hand") or None
            if lm and len(lm) < 21:
                lm = None
            p = ew.pose_point(f, WRIST[hand])
            if p is None and lm and _finite(lm[0]):
                p = lm[0][:2]
            p = None if p is None else (np.asarray(p[:2], float) - center) / scale
            if p is not None and p[1] > REST_Y:               # 쉬는 손
                p, lm = None, None
            pos.append(p)
            tip.append((np.asarray(lm[8][:2], float) - center) / scale if lm and _finite(lm[8]) else None)
            a = _angles(lm) if lm else None
            shape.append(None if a is None else np.asarray(a))
            dv = None
            if a is not None:
                v = np.subtract(lm[9][:2], lm[0][:2])
                norm = float(np.hypot(*v))
                dv = v / norm if norm > 0 else None
            direction.append(dv)
            thumb.append(_thumb_direction(lm))
        seq = {}
        for name, rows in (("pos", pos), ("tip", tip), ("shape", shape), ("dir", direction), ("thumb", thumb)):
            if all(r is None for r in rows):
                seq[name] = None
                continue
            seq[name] = _resample(_interp(rows, MAX_GAP))
        out[hand] = seq
    from hello_sweep import check_frames
    out['hello_sweep'] = check_frames(frames, ew.pose_point)
    return out


def mirror_record(record):
    """좌우 반전한 사본: x -> width - x, 왼손 <-> 오른손, pose의 좌우 관절과 face_anchors의 _left/_right를 맞바꾼다.
    width가 없으면 0 기준 (x가 음수가 돼도 sequence는 어깨 기준으로 정규화하므로 같은 결과)."""
    width = float(record.get("width") or 0)
    out = copy.deepcopy(record)

    def flip(points):
        return [p if p is None or len(p) < 2 else [width - p[0], *p[1:]] for p in points] if points else points

    for f in out["frames"]:
        for key in ("pose", "face", "left_hand", "right_hand"):
            if f.get(key):
                f[key] = flip(f[key])
        f["left_hand"], f["right_hand"] = f.get("right_hand"), f.get("left_hand")
        pose = f.get("pose")
        if pose:
            for a, b in MIRROR_POSE_PAIRS:
                if b < len(pose):
                    pose[a], pose[b] = pose[b], pose[a]
        anchors = f.get("face_anchors")
        if anchors:
            flipped = {k: flip([v])[0] for k, v in anchors.items()}
            f["face_anchors"] = {(k.replace("_left", "_right") if k.endswith("_left") else
                                  k.replace("_right", "_left") if k.endswith("_right") else k): v
                                 for k, v in flipped.items()}
    return out


def _seen(seq, hand):
    pos = seq[hand]["pos"]
    return 0.0 if pos is None else float(np.mean(~np.isnan(pos[:, 0])))


def left_only(seq):
    """True = 왼손만 썼다 (오른손은 거의 안 보이거나 쉬는 위치)."""
    return _seen(seq, "left") >= LEFT_ONLY_MIN and _seen(seq, "right") < RIGHT_ONLY_MAX


def canonical(record, bounds=None):
    """(seq, mirrored): 왼손만 쓴 동작이면 반전한 기록의 sequence. 정답 템플릿은 모두 오른손 기준이다."""
    seq = sequence(record, bounds)
    if left_only(seq):
        return sequence(mirror_record(record), bounds), True
    return seq, False


def _resample(a):
    """(n, d) -> (L, d) by nearest-neighbour-safe linear interpolation; a sample is NaN if either neighbour is."""
    n = len(a)
    x = np.linspace(0, n - 1, L)
    lo, hi = np.floor(x).astype(int), np.ceil(x).astype(int)
    w = (x - lo)[:, None]
    return (1 - w) * a[lo] + w * a[hi]


# ---------------------------------------------------------------- distance
def _part(a, b, fn, missing):
    """(L, d) x (L, d) -> (L, L) distance; NaN rows: one-sided missing -> `missing`, both missing -> 0."""
    if a is None and b is None:
        return np.zeros((L, L))
    if a is None or b is None:
        return np.full((L, L), missing)
    d = fn(a[:, None, :], b[None, :, :])
    na, nb = np.isnan(a[:, 0])[:, None], np.isnan(b[:, 0])[None, :]
    d = np.where(na & nb, 0.0, np.where(na | nb, missing, d))
    return d


def frame_costs(s, t, weights=None):
    """(L, L) weighted feature distance; thumb uses signed-angle unit-vector chord distance / 2."""
    w = DEFAULT_WEIGHTS if weights is None else weights
    cost = np.zeros((L, L))
    for hand in ("left", "right"):
        if w["pos"]:
            cost += w["pos"] * _part(s[hand]["pos"], t[hand]["pos"],
                                     lambda a, b: np.linalg.norm(a - b, axis=-1), MISSING)
        if w["tip"]:
            cost += w["tip"] * _part(s[hand]["tip"], t[hand]["tip"],
                                     lambda a, b: np.linalg.norm(a - b, axis=-1), MISSING / 2)
        if w["shape"]:
            cost += w["shape"] * _part(s[hand]["shape"], t[hand]["shape"],
                                       lambda a, b: np.abs(a - b).mean(-1) / (math.pi / 2), MISSING / 2)
        if w["dir"]:
            cost += w["dir"] * _part(s[hand]["dir"], t[hand]["dir"],
                                     lambda a, b: np.linalg.norm(a - b, axis=-1) / 2, MISSING / 2)
        if w.get("thumb", 0):
            cost += w["thumb"] * _part(s[hand].get("thumb"), t[hand].get("thumb"),
                                       lambda a, b: np.linalg.norm(a - b, axis=-1) / 2, MISSING / 2)
    return cost


# ---------------------------------------------------------------- per-word weights
def load_weights(path=WEIGHTS_FILE):
    """{word: {feature: weight}} from the JSON file; missing words / features get DEFAULT_WEIGHTS.
    path None (or no file) = DEFAULT_WEIGHTS for every word."""
    data = {}
    if path is not None and Path(path).is_file():
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError(f"단어별 가중치 형식이 잘못됐습니다: {path}")
    weights = {}
    for word in KSL_WORDS:
        entry = data.get(word, {})
        weights[word] = {}
        for f in FEATURES:
            v = entry.get(f, DEFAULT_WEIGHTS[f]) if isinstance(entry, dict) else DEFAULT_WEIGHTS[f]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not WEIGHT_RANGE[0] <= v <= WEIGHT_RANGE[1]:
                raise ValueError(f"{path}: {word}.{f} = {v!r} (허용 범위 {WEIGHT_RANGE[0]}~{WEIGHT_RANGE[1]})")
            weights[word][f] = float(v)
        if not any(weights[word].values()):
            raise ValueError(f"{path}: {word}의 가중치가 모두 0입니다")
    return weights


def save_weights(weights, path=WEIGHTS_FILE):
    data = {word: {f: round(weights.get(word, DEFAULT_WEIGHTS).get(f, DEFAULT_WEIGHTS[f]), 3)
                   for f in FEATURES} for word in KSL_WORDS}
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def dtw(cost, band=BAND):
    """Mean cost along the cheapest monotone path inside |i - j| <= band."""
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    steps = np.zeros((n + 1, m + 1))
    acc[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(m, i + band) + 1):
            k = min(((i - 1, j - 1), (i - 1, j), (i, j - 1)), key=lambda ij: acc[ij])
            acc[i, j] = acc[k] + cost[i - 1, j - 1]
            steps[i, j] = steps[k] + 1
    return float(acc[n, m] / steps[n, m])


# ---------------------------------------------------------------- segmentation of raw recordings
def segment(record):
    """live_demo.Segmenter over the frames (the live pipeline offline): longest segment, as an inclusive frame range.
    Falls back to first..last frame with a hand."""
    from live_demo import Segmenter
    fps = record.get("fps") or 30
    seg = Segmenter()
    frames = sorted(record["frames"], key=lambda f: f["frame"])
    found = []
    for i, f in enumerate(frames):
        kp = {"pose": f.get("pose"), "left_hand": f.get("left_hand"), "right_hand": f.get("right_hand")}
        kp["_i"] = i
        out = seg.push(i / fps, kp)
        if out:
            found.append(out)
    out = seg.flush()
    if out:
        found.append(out)
    if found:
        best = max(found, key=lambda s: len(s["frames"]))
        return frames[best["frames"][0]["_i"]]["frame"], frames[best["frames"][-1]["_i"]]["frame"]
    has = [f["frame"] for f in frames if f.get("left_hand") or f.get("right_hand")]
    if len(has) < 2:
        return None
    return has[0], has[-1]


# ---------------------------------------------------------------- recognizer
def _part_templates(word, part=None):
    """References of a PART_WORDS word: its labelled morpheme cut out of each phrase recording."""
    phrase, index, pad = part or PART_WORDS[word]
    paths = sorted((REF_ROOT / f"kr_{phrase}").glob("*.json"))
    if not paths:
        raise ValueError(f"Reference missing for {word}: kr_{phrase}; run tools/ksl/prepare_reference.py")
    out = []
    for path in paths:
        # The two rejected SEN0337 takes have faults only in the name segment.
        if (phrase, path.stem) in EXCLUDED_REFERENCES and (phrase, index) != ("what_name", 1):
            continue
        record = ew.read_record(path)
        bounds = ew.annotated_morpheme_range(record, index, pad)
        out.append({"word": word, "name": path.stem, "phase": "sign", "range": list(bounds),
                    "seq": sequence(record, bounds)})
    return out


def _own_templates(word):
    out = []
    for path in sorted((OWN_REF_ROOT / f"kr_{word}").glob("*.json")):
        if (word, path.stem) in EXCLUDED_REFERENCES:
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        out.append({"word": word, "name": path.stem, "phase": "sign", "range": list(record["range"]),
                    "source": record.get("source"), "seq": sequence(record, tuple(record["range"]))})
    if word in OWN_ONLY_WORDS and not out:
        raise ValueError(f"Own reference missing for {word}: {OWN_REF_ROOT / f'kr_{word}'} (add_reference.py)")
    return out


def load_templates(words=WORDS, *, background=False):
    templates = []
    for word in words:
        if word in PART_WORDS:
            if not background:                 # the phrase's own backgrounds already cover before / after
                templates += _part_templates(word) + _own_templates(word)   # NIA cut-outs + our own (add_reference)
            continue
        if not background:
            templates += _own_templates(word)
        paths = sorted((REF_ROOT / f"kr_{word}").glob("*.json"))
        if word in OWN_ONLY_WORDS and not background:
            continue
        if word in BONUS_WORDS and not paths:
            raise ValueError(f"Bonus reference missing: kr_{word}; run tools/ksl/prepare_reference.py")
        for path in paths:
            if (word,path.stem) in EXCLUDED_REFERENCES:
                continue
            record = ew.read_record(path)
            bounds = ew.annotated_reference_range(record, use_overrides=not background)
            if bounds is None and background and word in BONUS_WORDS:
                continue  # Unlabelled phrase fragments cannot be treated as background.
            if bounds is None:
                raise SystemExit(f"정답 동작 구간이 없습니다 (data/morpheme 필요): {path}")
            if background:
                first, last, _ = ew.frames_in_range(record, None)
                reviewed = ew.annotated_reference_range(record)      # widened past the label: sign, not background
                bounds = (min(bounds[0], reviewed[0]), max(bounds[1], reviewed[1]))
                ranges = [('before', (first, bounds[0] - 1)), ('after', (bounds[1] + 1, last))]
            else:
                ranges = [('sign', bounds)]
            for phase, interval in ranges:
                if interval[1] <= interval[0]:
                    continue
                templates.append({"word": word, "name": path.stem, "phase": phase,
                                  "range": list(interval), "seq": sequence(record, interval)})
    if not templates and background:
        return []
    if not templates:
        raise SystemExit(f"정답 키포인트가 없습니다. 먼저 실행: .venv\\Scripts\\python.exe tools\\ksl\\prepare_reference.py")
    return templates


class DTWRecognizer:
    def __init__(self, templates=None, max_ratio=MAX_RATIO, min_margin=MIN_MARGIN, weights=None,
                 weights_file=WEIGHTS_FILE, background_templates=None, words=WORDS):
        """weights: {word: {feature: w}}; None = read weights_file (DEFAULT_WEIGHTS if it does not exist).
        set_weight / reset_weights save to weights_file (None = keep in memory only).
        Default reference loading also loads original pre/post motion backgrounds. Custom templates
        have no backgrounds unless explicitly supplied; background_templates=[] disables rejection.
        """
        self.words = tuple(words)
        if not self.words or set(self.words) - set(KSL_WORDS):
            raise ValueError(f"Unknown KSL words: {self.words}")
        if background_templates is None:
            background_templates = load_templates(self.words, background=True) if templates is None else []
        self.templates = load_templates(self.words) if templates is None else templates
        self.background_templates = background_templates
        self.max_ratio, self.min_margin = max_ratio, min_margin
        self.weights_file = weights_file
        self._phrase_order = None
        self.weights = (load_weights(weights_file) if weights is None
                        else {w: {**DEFAULT_WEIGHTS, **v} for w, v in weights.items()})
        self.spread = {}                                 # 단어별 기준 거리: 정답끼리 DTW 거리의 중앙값
        for word in self.words:
            self._update_spread(word)

    def _update_spread(self, word):
        ts = [t for t in self.templates if t["word"] == word]
        ds = [dtw(frame_costs(a["seq"], b["seq"], self.weights[word])) for i, a in enumerate(ts) for b in ts[i + 1:]]
        if ds:
            self.spread[word] = float(np.median(ds))

    def set_weight(self, word, feature, value):
        """Change one weight (clipped to WEIGHT_RANGE), recompute that word's 기준 거리, save. Returns the new value.
        A change that would make every weight of the word 0 is refused (the old value stays)."""
        value = round(min(WEIGHT_RANGE[1], max(WEIGHT_RANGE[0], float(value))), 3)
        if not any(v for f, v in self.weights[word].items() if f != feature) and value == 0:
            return self.weights[word][feature]
        self.weights[word][feature] = value
        self._update_spread(word)
        self._save()
        return value

    def reset_weights(self, word=None):
        """Back to DEFAULT_WEIGHTS for one word (or every word), then save."""
        for w in (self.words if word is None else (word,)):
            self.weights[w] = dict(DEFAULT_WEIGHTS)
            self._update_spread(w)
        self._save()

    def _save(self):
        if self.weights_file is not None:
            save_weights(self.weights, self.weights_file)

    def predict_sequence(self, seq, exclude=None):
        nearest = {}
        for t in self.templates:
            if exclude and exclude(t):
                continue
            d = dtw(frame_costs(t["seq"], seq, self.weights[t["word"]]))
            if t["word"] not in nearest or d < nearest[t["word"]][0]:
                nearest[t["word"]] = (d, t["name"])
        ranked = sorted(nearest, key=lambda w: nearest[w][0])
        if not ranked:
            return self._none("no reference templates after exclusion")
        best, d1 = ranked[0], nearest[ranked[0]][0]
        d2 = nearest[ranked[1]][0] if len(ranked) > 1 else math.inf
        margin = (d2 - d1) / d2 if d2 > 0 else 0.0
        ratio = d1 / self.spread[best] if self.spread.get(best) else math.inf
        background_distance, background_nearest = math.inf, None
        for template in self.background_templates:
            if exclude and exclude(template):
                continue
            if best in RAISE_SIGN_WORDS and template["phase"] == "before":
                continue
            # Compare both alternatives using the candidate word's weights, not the background source word's.
            distance = dtw(frame_costs(template["seq"], seq, self.weights[best]))
            if distance < background_distance:
                background_distance = distance
                background_nearest = {"name": template["name"], "phase": template["phase"],
                                      "range": template["range"]}
        background_closer = background_nearest is not None and background_distance <= d1
        result = {"id": KSL_WORDS.index(best), "label": best, "distance": round(d1, 4), "ratio": round(ratio, 3),
                "margin": round(margin, 4),
                "recognized": bool(ratio <= self.max_ratio and margin >= self.min_margin and not background_closer),
                "reason": "background_closer" if background_closer else None,
                "background_distance": round(background_distance, 4) if background_nearest else None,
                "background_nearest": background_nearest,
                "distances": {w: round(nearest[w][0], 4) for w in ranked},
                "nearest": {w: nearest[w][1] for w in ranked}}
        if best == 'hello':
            sweep = seq.get('hello_sweep', {'passed': False, 'reason': 'hello_sweep_unavailable'})
            result['required_motion'] = sweep
            if not sweep['passed']:
                result['recognized'] = False
                if result['reason'] is None:
                    result['reason'] = sweep['reason']
        if best == 'what_name':
            if self._phrase_order is None:
                from phrase_order import PhraseOrder
                self._phrase_order = PhraseOrder(self.templates,sys.modules[__name__])
            order = self._phrase_order.check(seq,self.weights[best],exclude)
            result['order'] = order
            if not order['passed']:
                result['recognized'] = False
                if result['reason'] is None:
                    result['reason'] = order['reason']
        return result

    def predict_keypoints(self, record, trimmed=False, exclude=None):
        bounds = None if trimmed else segment(record)
        if not trimmed and bounds is None:
            return self._none("no hand detected")
        try:
            seq, mirrored = canonical(record, bounds)
        except ValueError as e:
            return self._none(str(e))
        return self.predict_sequence(seq, exclude) | {"segment": list(bounds) if bounds else None, "mirrored": mirrored}

    def predict_file(self, path, trimmed=False, unmirror=False):
        path = Path(path)
        if path.suffix.lower() == ".json":
            record = ew.read_record(path)
        else:
            from evaluate_examples import extract
            record = extract(path, unmirror)
        return self.predict_keypoints(record, trimmed) | {"file": str(path)}

    @staticmethod
    def _none(reason):
        return {"id": None, "label": None, "distance": None, "ratio": None, "margin": 0.0, "recognized": False,
                "distances": {}, "nearest": {}, "segment": None, "reason": reason, "mirrored": False}


# ---------------------------------------------------------------- check
def _confusion(rows):
    m = np.zeros((len(WORDS), len(WORDS)), int)
    for truth, r in rows:
        if r["label"]:
            m[WORDS.index(truth), WORDS.index(r["label"])] += 1
    print("          " + " ".join(f"{w:>6s}" for w in WORDS) + "   (행 = 정답, 열 = 인식)")
    for w, row in zip(WORDS, m):
        print(f"  {w:7s} " + " ".join(f"{v:6d}" for v in row))


def _report(title, rows):
    ok = [r["label"] == truth for truth, r in rows]
    acc = sum(ok) / len(ok)
    acc_rec = [o for o, (_, r) in zip(ok, rows) if r["recognized"]]
    print(f"\n{title}: {sum(ok)}/{len(ok)} = {acc:.1%}  "
          f"(인식 불가 {len(rows) - len(acc_rec)}개, 나머지 중 정답 {sum(acc_rec)}/{len(acc_rec)})")
    _confusion(rows)
    return ok


def check(example_root=EXAMPLE_ROOT):
    sys.stdout.reconfigure(errors="replace")
    rec = DTWRecognizer()
    signer = lambda name: name.split("_")[-2]           # NIA_SL_SEN0354_REAL01_F -> REAL01

    rows = []
    for t in rec.templates:
        r = rec.predict_sequence(t["seq"], exclude=lambda u, s=signer(t["name"]): signer(u["name"]) == s)
        rows.append((t["word"], r))
    _report("(1) 정답끼리, 수어자 한 명씩 빼고", rows)
    for (truth, r), t in zip(rows, rec.templates):
        if r["label"] != truth:
            print(f"   틀림 {t['name']} {truth} -> {r['label']}  {r['distances']}")

    files = sorted(p for p in example_root.glob("*/*/*.json") if p.parts[-3] in WORDS)
    if not files:
        print(f"\n촬영 예제 키포인트가 없습니다: {example_root} (evaluate_examples.py를 먼저 실행)")
        return
    rows, by_class = [], {}
    for p in files:
        word, cls = p.parts[-3], p.parts[-2]
        r = rec.predict_keypoints(ew.read_record(p), exclude=lambda u, s=p.stem: u.get("source") == s)  # not itself
        rows.append((word, r))
        by_class.setdefault(cls, []).append(r["label"] == word)
        if r["label"] != word:
            print(f"   틀림 {word}/{cls}/{p.stem} -> {r['label']}  seg {r['segment']}  {r['distances']}")
    _report(f"(2) 촬영 예제 {len(files)}개 (오류 유형 포함, 단어만 맞으면 정답)", rows)
    print("  오류 유형별 정답률: " + ", ".join(f"{c} {sum(v)}/{len(v)}" for c, v in sorted(by_class.items())))
    d_ok = [r["ratio"] for (w, r) in rows if r["label"] == w]
    d_bad = [r["ratio"] for (w, r) in rows if r["label"] and r["label"] != w]
    m_ok = [r["margin"] for (w, r) in rows if r["label"] == w]
    m_bad = [r["margin"] for (w, r) in rows if r["label"] and r["label"] != w]
    print(f"  ratio 중앙값: 맞음 {np.median(d_ok):.3f}" + (f" / 틀림 {np.median(d_bad):.3f}" if d_bad else "")
          + f"   margin 중앙값: 맞음 {np.median(m_ok):.3f}" + (f" / 틀림 {np.median(m_bad):.3f}" if m_bad else ""))


def main(args):
    if "--check" in args:
        return check()
    paths = [a for a in args if not a.startswith("--")]
    if not paths:
        sys.exit(__doc__)
    sys.stdout.reconfigure(errors="replace")
    rec = DTWRecognizer()
    for p in paths:
        r = rec.predict_file(p, "--trimmed" in args, "--unmirror" in args)
        shown = r["label"] if r["recognized"] else f"인식 불가 (가장 가까운 단어 {r['label']})"
        print(f"{Path(p).name}: {shown}  거리 {r['distance']} (ratio {r['ratio']})  margin {r['margin']}  구간 {r['segment']}")
        print("   단어별 거리: " + ", ".join(f"{w} {d:.3f}" for w, d in r["distances"].items()))


if __name__ == "__main__":
    main(sys.argv[1:])
