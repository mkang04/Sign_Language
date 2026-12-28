"""한국수어 따라 하기 피드백: 시도가 목표 단어의 정답과 어디가 다른지 찾는다.

recognize_dtw와 같은 특징(sequence: 어깨 중심 / 어깨너비 단위)으로 시도와 목표 단어의 가장 가까운 정답
템플릿을 DTW 경로로 맞춘 뒤, 손마다 비교한다. 위쪽 항목이 먼저 표시된다.

    hand_missing  정답에서 쓰는 손이 경로의 MISS_MAX 이상 안 보임 (내린 손 포함)        -> 손을 올려 보이게
    both_hands    hand_missing인데 정답이 양손 수어 (아니, 안녕하세요)                    -> 양손으로 하기
    extra_hand    정답에서 쉬는 손이 경로의 EXTRA_MAX 이상 올라와 있음 (한 손 수어)       -> 그 손은 내리기
    too_low       손목 높이 차이 평균 dy >= LOW_DY  (dy: 시도 - 정답, 아래쪽 양수)         -> 높이기
    too_high      dy <= HIGH_DY                                                             -> 낮추기
    too_small     움직임 크기 비율 log((시도 범위 + c) / (정답 범위 + c)) <= SMALL_LOG      -> 크게
    too_big       같은 값 >= BIG_LOG                                                        -> 작게
    sweep_short   안녕하세요: 손끝이 팔 근처에 있지만 손목 쪽으로 덜 움직임 (hello_sweep.py)   -> 손목 쪽으로 더 쓸기
    sweep_far     안녕하세요: 손과 팔은 보이는데 손끝이 팔에서 멂                             -> 팔 가까이 대고 쓸기
    hand_shape    손가락 관절 10개 중 가장 많이 다른 관절의 평균 각도 차이 >= SHAPE_DEG      -> 손 모양
                  (범위 = 경로 위 손목 위치의 가로세로 폭 대각선, c = SIZE_PAD 어깨너비)

얼굴 네모 단어 (FACE_BOX_WORDS, 지금은 yes = 맞다): 손 위치를 too_low / too_high 대신 얼굴 네모로 판정한다.
    네모      가로 = 양쪽 귀 사이, 세로 = 코 ~ 턱 (face_anchors, 구간 전체의 중앙값: 손이 얼굴을 가린 프레임 대비)
    out_of_box  그 수어에 쓰는 손의 검지 끝(손 점 8번)이 네모 안에 들어온 프레임이 BOX_MIN_FRAMES 미만 -> 얼굴 앞으로
    맞다는 검지 끝이 턱에 닿고 손목은 턱 아래에 있다 (정답 5명 모두 검지 끝은 매 프레임, 손목은 0프레임).
    손 점 아무거나로 하면 손을 코 위로 올려도 손가락 마디가 걸쳐서 통과해 버린다.
    코·턱·귀가 안 잡혀 네모를 못 만들면 원래 높이 검사(too_low / too_high)를 쓴다.

hand_shape는 참고용(blocking=False): 웹캠과 정답 영상의 손가락 검출 차이가 커서 정답 영상도 자주 걸린다.
안내용 too_high / too_big (blocking=False, form_tips): 아니·무엇을 높은 곳에서, 무엇을 너무 크게 하면 정답으로 세면서
고칠 점만 알려 준다. 낮은 동작은 가슴 범위 검사가 이미 불합격으로 알려 주므로 따로 없다.
sweep_short / sweep_far도 안내용(blocking=False): 흐린 영상에서는 제대로 쓸어도 놓칠 때가 있다. 손과 팔이 적게 보이면
아예 판단하지 않고, 왼손으로 오른팔을 쓸어도 인정한다.
가슴 범위 단어(hello/no/what/you)는 턱~어깨 중앙 아래 0.65 어깨너비 사이에
사용하는 손 각각의 손목이 2프레임 이상 들어와야 한다(좌우 제한 없음).
구간 중앙값으로 범위를 만들고 기존 높이 차이 검사를 대체한다. 턱/어깨 누락 시 기존 높이 검사 유지.
나머지가 하나라도 있으면 passed=False. 손 방향·이동 경로 길이는 같은 이유로 쓰지 않는다.

임계값은 임시값: 2026-12-10, output/example_evaluate의 한 사람 예제 123개(ksl_capture.py 촬영)로 정했다.
정답(normal) 영상 19개는 이 검사로 떨어지지 않고, 높이·크기 오류 영상은 대부분 해당 항목이 잡힌다.

    from sign_feedback import check
    check(DTWRecognizer(), record, "what")   # -> {"passed", "issues": [{"code", "hand", "value", "blocking"}],
                                             #     "template", "box"}  또는 None (어깨가 안 보여 비교 불가)
                                             # box = 얼굴 네모 [x0, y0, x1, y1] px (얼굴 네모 단어가 아니면 None)
"""
import math

import numpy as np

try:
    from . import recognize_dtw as rd
except ImportError:
    import recognize_dtw as rd
from face_anchors import mediapipe_anchors      # recognize_dtw puts tools/ on sys.path
from hello_sweep import sweep_hint

MISS_MAX = 0.3
EXTRA_MAX = 0.5
LOW_DY, HIGH_DY = 0.3, -0.28
SMALL_LOG, BIG_LOG = -0.3, 1.5
SIZE_PAD = 0.1
SHAPE_DEG = 60.0
USED_MIN = 0.5          # 정답 템플릿에서 이 비율 이상 보이는 손 = 그 수어에 쓰는 손
FACE_BOX_WORDS = ("yes",)      # 손 위치를 얼굴 네모(코~턱 x 양쪽 귀)로 판정하는 단어
CHEST_BAND_WORDS = ("hello", "no", "what", "you", "what_name")
# 크기 검사(too_small / too_big)를 하지 않는 단어: 크기 = 구간 전체 손목 범위라 노란 선에서 손을 올리는 이동이
# 대부분이고, 작게 흔드는 아니·안녕하세요는 수어 자체의 크기를 거의 반영하지 못한다. 2026-12-11 우리 예제로 확인:
# 아니 정상 3개 중 1개가 too_small, 일부러 작게 한 3개 중 2개는 통과 (안녕하세요도 비슷). 무엇은 정상 5/5 통과,
# 작게 3/3 검출이라 그대로 둔다. 정답 중앙값과 비교해도 나아지지 않았다.
SIZE_FREE_WORDS = ("hello", "no")
CHEST_DEPTH = 0.65             # 어깨 중앙 아래, 전체 어깨너비 단위; 좌우 제한 없음
# 안내용 기준 (불합격 아님). 2026-12-28, 다른 사람의 정답과 비교하고 초당 10장으로도 줄여서 확인:
# 높이 = 쓰는 손들의 dy 평균. 높게 한 영상 -0.39 이하, 정상 -0.31 이상 (한 손만 보면 정상 아니도 -0.39까지 나온다).
# 크기 = 크게 한 무엇 0.84 이상, 정상 0.55 이하. 틀린 영상이 종류마다 3~4개뿐이라 임시값이다.
TIP_HIGH_WORDS, TIP_HIGH_DY = ("no", "what"), -0.35
TIP_BIG_WORDS, TIP_BIG_LOG = ("what",), 0.7
BOX_MIN_FRAMES = 2              # 이 프레임 수 이상 손이 네모 안에 있어야 OK (한 프레임짜리 검출 튐은 무시)
BOX_ANCHORS = ("nose", "chin", "ear_left", "ear_right")
INDEX_TIP = 8                   # 손 21점 중 검지 끝 (MediaPipe와 OpenPose 번호가 같다)
ORDER = ("hand_missing", "both_hands", "extra_hand", "out_of_box", "out_of_chest", "too_low", "too_high", "too_small", "too_big",
         "sweep_short", "sweep_far", "hand_shape")
HANDS = ("left", "right")
KO_HAND = {"left": "왼손", "right": "오른손"}


def dtw_path(cost, band=rd.BAND):
    """recognize_dtw.dtw와 같은 밴드 DTW의 최소 비용 경로 [(템플릿 i, 시도 j), ...]."""
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0
    back = {}
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(m, i + band) + 1):
            k = min(((i - 1, j - 1), (i - 1, j), (i, j - 1)), key=lambda ij: acc[ij])
            acc[i, j] = acc[k] + cost[i - 1, j - 1]
            back[i, j] = k
    path, ij = [], (n, m)
    while ij != (0, 0):
        path.append((ij[0] - 1, ij[1] - 1))
        ij = back[ij]
    return path[::-1]


def _rows(seq, hand, key, width):
    a = seq[hand][key]
    return np.full((rd.L, width), np.nan) if a is None else a


def measure(template, attempt, weights=None):
    """손마다 {"used", "miss", "extra", "dy", "size", "shape"} (비교할 점이 부족한 값은 생략)."""
    path = dtw_path(rd.frame_costs(template, attempt, weights))
    out = {}
    for hand in HANDS:
        sp, tp = _rows(template, hand, "pos", 2), _rows(attempt, hand, "pos", 2)
        ss, ts = _rows(template, hand, "shape", 10), _rows(attempt, hand, "shape", 10)
        s_on, t_on = ~np.isnan(sp[:, 0]), ~np.isnan(tp[:, 0])
        m = {"used": bool(s_on.mean() >= USED_MIN),
             "miss": sum(s_on[i] and not t_on[j] for i, j in path) / len(path),
             "extra": sum(t_on[j] and not s_on[i] for i, j in path) / len(path)}
        both = [(i, j) for i, j in path if s_on[i] and t_on[j]]
        if len(both) >= 3:
            s, t = sp[[i for i, _ in both]], tp[[j for _, j in both]]
            m["dy"] = float((t[:, 1] - s[:, 1]).mean())
            span = lambda a: float(np.linalg.norm(a.max(0) - a.min(0)))
            m["size"] = math.log((span(t) + SIZE_PAD) / (span(s) + SIZE_PAD))
        shape = [(i, j) for i, j in path if not np.isnan(ss[i, 0]) and not np.isnan(ts[j, 0])]
        if len(shape) >= 3:
            m["shape"] = float(np.degrees(np.max(np.mean([np.abs(ss[i] - ts[j]) for i, j in shape], axis=0))))
        out[hand] = m
    return out


def issues(measures):
    found = []
    for hand, m in measures.items():
        if not m["used"]:
            if m["extra"] >= EXTRA_MAX:
                found.append(("extra_hand", hand, m["extra"]))
            continue
        if m["miss"] >= MISS_MAX:
            other = measures.get("left" if hand == "right" else "right", {})
            one_up = other.get("used") and other["miss"] < MISS_MAX       # the other hand of a two-handed sign is up
            found.append(("both_hands" if one_up else "hand_missing", hand, m["miss"]))
            continue                         # the hand was mostly not there: its height / size say little
        if "dy" in m and m["dy"] >= LOW_DY:
            found.append(("too_low", hand, m["dy"]))
        elif "dy" in m and m["dy"] <= HIGH_DY:
            found.append(("too_high", hand, m["dy"]))
        if "size" in m and m["size"] <= SMALL_LOG:
            found.append(("too_small", hand, m["size"]))
        elif "size" in m and m["size"] >= BIG_LOG:
            found.append(("too_big", hand, m["size"]))
        if m.get("shape", 0) >= SHAPE_DEG:
            found.append(("hand_shape", hand, m["shape"]))
    found.sort(key=lambda x: (ORDER.index(x[0]), HANDS.index(x[1])))
    return [{"code": code, "hand": hand, "value": round(float(value), 3), "blocking": code != "hand_shape"}
            for code, hand, value in found]


def form_tips(target, measures, found):
    """정답으로 세지만 알려 줄 점 (blocking=False). 같은 항목이 이미 found에 있으면 다시 넣지 않는다."""
    used = {hand: m for hand, m in measures.items() if m["used"]}
    if not used or not all("dy" in m for m in used.values()):
        return []
    have, tips = {i["code"] for i in found}, []
    if target in TIP_HIGH_WORDS and "too_high" not in have and np.mean([m["dy"] for m in used.values()]) <= TIP_HIGH_DY:
        tips += [("too_high", hand, m["dy"]) for hand, m in used.items()]
    if target in TIP_BIG_WORDS and "too_big" not in have:
        tips += [("too_big", hand, m["size"]) for hand, m in used.items() if m["size"] >= TIP_BIG_LOG]
    return [{"code": code, "hand": hand, "value": round(float(value), 3), "blocking": False} for code, hand, value in tips]


def _anchors(frame):
    """face_anchors가 없는 예전 기록은 MediaPipe pose/face에서 다시 만든다."""
    anchors = frame.get("face_anchors")
    if anchors is None and frame.get("pose") and frame.get("face"):
        anchors = mediapipe_anchors(frame["pose"], frame["face"])
    return anchors or {}


def face_box(record):
    """얼굴 네모 [x0, y0, x1, y1] (px): 가로 = 양쪽 귀 사이, 세로 = 코 ~ 턱. 점이 하나라도 없으면 None."""
    found = {name: [] for name in BOX_ANCHORS}
    for frame in record["frames"]:
        anchors = _anchors(frame)
        for name in BOX_ANCHORS:
            if anchors.get(name):
                found[name].append(anchors[name][:2])
    if not all(found.values()):
        return None
    mid = {name: np.median(np.array(points, float), axis=0) for name, points in found.items()}
    x0, x1 = sorted((mid["ear_left"][0], mid["ear_right"][0]))      # 좌우 반전된 영상이어도 같은 네모
    y0, y1 = sorted((mid["nose"][1], mid["chin"][1]))
    return [round(float(v), 1) for v in (x0, y0, x1, y1)]


def chest_band(record):
    """턱 ~ 어깨 중앙 + 0.65 어깨너비의 세로 범위(px); 누락 시 기존 높이 검사 사용."""
    bounds = []
    for frame in record["frames"]:
        chin = _anchors(frame).get("chin")
        left, right = rd.ew.pose_point(frame, 11), rd.ew.pose_point(frame, 12)
        if chin is None or left is None or right is None:
            continue
        width = math.dist(left, right)
        low = (left[1] + right[1]) / 2 + CHEST_DEPTH * width
        if width >= 1 and math.isfinite(chin[1]) and math.isfinite(low) and chin[1] < low:
            bounds.append((chin[1], low))
    return np.median(bounds, axis=0).tolist() if bounds else None


def frames_in_box(record, box, hand, point_index=INDEX_TIP):
    """손(left/right)의 검지 끝이 네모 안에 들어온 프레임 수."""
    x0, y0, x1, y1 = box
    count = 0
    for frame in record["frames"]:
        points = frame.get(f"{hand}_hand") or []
        tip = points[point_index] if len(points) > point_index else None
        count += bool(tip and x0 <= tip[0] <= x1 and y0 <= tip[1] <= y1)
    return count


def box_issues(found, measures, record, box, point_index=INDEX_TIP, code="out_of_box"):
    """얼굴 네모 단어: 높이 항목(too_low / too_high)을 네모 판정(out_of_box)으로 바꾼다."""
    found = [i for i in found if i["code"] not in ("too_low", "too_high")]
    missing = {i["hand"] for i in found if i["code"] == "hand_missing"}
    for hand, m in measures.items():
        if m["used"] and hand not in missing:
            inside = frames_in_box(record, box, hand, point_index)
            if inside < BOX_MIN_FRAMES:
                found.append({"code": code, "hand": hand, "value": float(inside), "blocking": True})
    return sorted(found, key=lambda i: (ORDER.index(i["code"]), HANDS.index(i["hand"])))


def check(recognizer, record, target):
    """record: keypoints.py 형식의 동작 구간 (반전되지 않은 영상, 사람의 오른손 = right_hand).
    target의 정답 템플릿 중 DTW로 가장 가까운 것과 비교한다. 어깨가 없어 비교할 수 없으면 None.
    왼손만 쓴 동작은 반전해서 검사하고 (인식기와 같은 기준), 결과의 손과 네모는 사용자 기준으로 되돌린다."""
    try:
        seq = rd.sequence(record)
    except ValueError:
        return None
    if rd.left_only(seq):
        result = check(recognizer, rd.mirror_record(record), target)
        if result is not None:
            width = float(record.get("width") or 0)
            for issue in result["issues"]:
                issue["hand"] = "left" if issue["hand"] == "right" else "right"
            result["issues"].sort(key=lambda i: (ORDER.index(i["code"]), HANDS.index(i["hand"])))
            if result["box"] is not None:
                x0, y0, x1, y1 = result["box"]
                result["box"] = [round(width - x1, 1), y0, round(width - x0, 1), y1]
            result["mirrored"] = True
        return result
    templates = [t for t in recognizer.templates if t["word"] == target]
    if not templates:
        raise ValueError(f"정답 템플릿이 없는 단어입니다: {target}")
    weights = recognizer.weights[target]
    best = min(templates, key=lambda t: rd.dtw(rd.frame_costs(t["seq"], seq, weights)))
    measures = measure(best["seq"], seq, weights)
    found = issues(measures)
    if target in SIZE_FREE_WORDS:
        found = [i for i in found if i["code"] not in ("too_small", "too_big")]
    box = face_box(record) if target in FACE_BOX_WORDS else None
    if box is not None:
        found = box_issues(found, measures, record, box)
    band = chest_band(record) if target in CHEST_BAND_WORDS else None
    if band is not None:
        found = box_issues(found, measures, record, [-math.inf, band[0], math.inf, band[1]],
                           point_index=0, code="out_of_chest")
    sweep = sweep_hint(record["frames"], rd.ew.pose_point) if target == "hello" else None
    if sweep is not None:
        code, hand, progress = sweep
        found.append({"code": code, "hand": hand, "value": round(progress, 3), "blocking": False})
    found += form_tips(target, measures, found)
    found.sort(key=lambda i: (ORDER.index(i["code"]), HANDS.index(i["hand"])))
    return {"passed": not any(i["blocking"] for i in found), "issues": found,
            "template": best["name"], "box": box, "chest_band": band, "mirrored": False}


def message_ko(issue):
    """기본 한국어 안내 한 줄."""
    hand = KO_HAND[issue["hand"]]
    other = KO_HAND["left" if issue["hand"] == "right" else "right"]
    arm = "왼팔" if issue["hand"] == "right" else "오른팔"
    return {
        "hand_missing": f"{hand}이 화면에 보이도록 올려 주세요.",
        "both_hands": f"이 수어는 양손으로 해요. {hand}도 {other}처럼 올려 주세요.",
        "extra_hand": f"이 수어는 {other}만 써요. {hand}은 내려 주세요.",
        "out_of_box": f"{hand}을 얼굴 앞, 코와 턱 사이로 가져와 주세요.",
        "out_of_chest": f"{hand}의 손목을 턱 아래부터 가슴 부근 범위로 가져와 주세요.",
        "too_low": f"{hand}을 조금 더 높여 주세요.",
        "too_high": f"{hand}을 조금 더 낮춰 주세요.",
        "too_small": "동작을 조금 더 크게 해 주세요.",
        "too_big": "동작을 조금 더 작게 해 주세요.",
        "sweep_short": f"{hand}으로 {arm}을 손목 쪽으로 더 쓸어 주세요.",
        "sweep_far": f"{hand}을 {arm} 가까이 대고 손목 쪽으로 쓸어 주세요.",
        "hand_shape": f"{hand} 모양을 영상과 맞춰 주세요.",
    }[issue["code"]]
