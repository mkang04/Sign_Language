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
    sweep_short   안녕하세요: 손목이 팔 근처에 있지만 손목 쪽으로 덜 움직임 (sign_rules.py)   -> 손목 쪽으로 더 쓸기
    sweep_far     안녕하세요: 손과 팔은 보이는데 손목이 팔에서 멂                             -> 팔 가까이 대고 쓸기
    no_wave       무엇: 검지 끝이 좌우로 WAVE_PASS번 미만 움직임 (왕복 한 번 = 2번, sign_rules.py)  -> 좌우로 흔들기
    few_waves     무엇: WAVE_FULL번 미만 (한 번만 왕복)                                      -> 두 번 왕복하기
    index_folded  아니: 양손을 합쳐 검지를 편 프레임이 INDEX_OPEN_SHARE 미만 (엄지만 폄)     -> 검지도 펴기
    thumb_inward  아니: 엄지 끝이 손목보다 몸 안쪽에 있음 (sign_rules.py)                    -> 엄지를 바깥쪽으로 돌리기
    hand_shape    손가락 관절 10개 중 가장 많이 다른 관절의 평균 각도 차이 >= SHAPE_DEG      -> 손 모양
                  (범위 = 경로 위 손목 위치의 가로세로 폭 대각선, c = SIZE_PAD 어깨너비)

얼굴 네모 단어 (FACE_BOX_WORDS, 지금은 yes = 맞다): 손 위치를 too_low / too_high 대신 얼굴 네모로 판정한다.
    네모      가로 = 양쪽 귀 사이, 세로 = 코 ~ 턱 (face_anchors, 구간 전체의 중앙값: 손이 얼굴을 가린 프레임 대비)
    out_of_box  그 수어에 쓰는 손의 검지 끝(손 점 8번)이 네모 안에 들어온 프레임이 BOX_MIN_FRAMES 미만 -> 얼굴 앞으로
    맞다는 검지 끝이 턱에 닿고 손목은 턱 아래에 있다 (정답 5명 모두 검지 끝은 매 프레임, 손목은 0프레임).
    손 점 아무거나로 하면 손을 코 위로 올려도 손가락 마디가 걸쳐서 통과해 버린다.
    코·턱·귀가 안 잡혀 네모를 못 만들면 원래 높이 검사(too_low / too_high)를 쓴다.

가슴 네모 단어 (CHEST_BOX_WORDS, 지금은 name = 이름): 높이 대신 왼쪽 가슴 앞의 네모로 판정한다.
    네모      어깨 중앙에서 수어자의 왼쪽으로 0.05 ~ 0.65, 어깨선 위 0.10 ~ 아래 0.65 어깨너비 (CHEST_BOX, 구간 중앙값)
    out_of_chest_box  엄지 끝과 검지 끝이 둘 다 네모 안에 있는 프레임이, 그 손이 보인 프레임의 CHEST_BOX_SHARE 미만
    엄지와 검지만 편 손을 왼쪽 어깨 위로 들어도 모델이 이름으로 답해서 넣었다 (2026-12-30). 손을 올리다 네모를 지나가기만
    해도 2~3프레임은 들어오므로, 얼굴 네모와 달리 프레임 수가 아니라 비율로 본다.
    우리 촬영 이름 12개(4명)를 실시간 구간 자르기로 자르면 초당 7.5~30장에서 안에 있는 비율이 0.67 이상, 이름으로 잘못
    인식된 기록 6개는 0.27 이하였다. 왼손으로 하면 오른쪽 가슴이 기준이다. 어깨가 안 보이면 원래 높이 검사를 쓴다.

live_demo는 정답과 자세를 비교하지 않고 단어만 인식하므로 check() 대신 answer_rule()을 부른다. 단어마다 꼭 지켜야 하는 조건
(이름: 가슴 네모, 무엇: 흔들기, 아니: 검지 펴기와 엄지 방향)만 check()와 같은 기준으로 보고, 못 지켰으면 모델이 그 단어로 답해도 인식 불가다.
나머지 항목은 인식 결과를 바꾸지 않고, 모델이 답한 단어로 check()한 결과를 한 줄로 보여 주기만 한다 (form_line).

hand_shape는 참고용(blocking=False): 웹캠과 정답 영상의 손가락 검출 차이가 커서 정답 영상도 자주 걸린다.
안내용 too_high / too_big (blocking=False, form_tips): 아니·무엇을 높은 곳에서, 무엇을 너무 크게 하면 정답으로 세면서
고칠 점만 알려 준다. 낮은 동작은 가슴 범위 검사가 이미 불합격으로 알려 주므로 따로 없다.
sweep_short / sweep_far도 안내용(blocking=False): 흐린 영상에서는 제대로 쓸어도 놓칠 때가 있다. 손과 팔이 적게 보이면
아예 판단하지 않고, 왼손으로 오른팔을 쓸어도 인정한다.
no_wave는 불합격(손을 멈춘 채로도 모델이 무엇으로 답한다), few_waves는 안내용(blocking=False)이다. 초당 WAVE_MIN_FPS장보다
느리게 찍힌 동작은 흔들어도 셀 수 없으므로 둘 다 판단하지 않는다. 무엇의 too_small은 손목 대신 검지 끝의 범위로 본다: 손목은
거의 그대로 두고 손가락만 흔들기도 한다.
가슴 범위 단어(hello/no/what/you)는 턱~어깨 중앙 아래 0.65 어깨너비 사이에
사용하는 손 각각의 손목이 2프레임 이상 들어와야 한다(좌우 제한 없음).
구간 중앙값으로 범위를 만들고 기존 높이 차이 검사를 대체한다. 턱/어깨 누락 시 기존 높이 검사 유지.
나머지가 하나라도 있으면 passed=False. 손 방향·이동 경로 길이는 같은 이유로 쓰지 않는다.

임계값은 임시값: 2026-12-10, output/example_evaluate의 한 사람 예제 123개(live_demo.py 촬영 화면)로 정했다.
정답(normal) 영상 19개는 이 검사로 떨어지지 않고, 높이·크기 오류 영상은 대부분 해당 항목이 잡힌다.

    from sign_feedback import check
    check(DTWRecognizer(), record, "what")   # -> {"passed", "issues": [{"code", "hand", "value", "blocking"}],
                                             #     "template", "box"}  또는 None (어깨가 안 보여 비교 불가)
                                             # box = 얼굴 / 가슴 네모 [x0, y0, x1, y1] px (네모 단어가 아니면 None)
"""
import math

import numpy as np

try:
    from . import recognize_dtw as rd
except ImportError:
    import recognize_dtw as rd
from face_anchors import mediapipe_anchors      # recognize_dtw puts tools/ on sys.path
if __package__:
    from .sign_rules import WAVE_FULL, WAVE_MIN_FPS, WAVE_PASS, WAVE_WORDS, no_thumb_offsets, sweep_hint, wave_span
else:
    from sign_rules import WAVE_FULL, WAVE_MIN_FPS, WAVE_PASS, WAVE_WORDS, no_thumb_offsets, sweep_hint, wave_span

MISS_MAX = 0.3
EXTRA_MAX = 0.5
LOW_DY, HIGH_DY = 0.3, -0.28
SMALL_LOG, BIG_LOG = -0.3, 1.5
SIZE_PAD = 0.1
SHAPE_DEG = 60.0
USED_MIN = 0.5          # 정답 템플릿에서 이 비율 이상 보이는 손 = 그 수어에 쓰는 손
FACE_BOX_WORDS = ("yes",)      # 손 위치를 얼굴 네모(코~턱 x 양쪽 귀)로 판정하는 단어
CHEST_BAND_WORDS = ("hello", "no", "what", "you", "what_name")
CHEST_BOX_WORDS = ("name",)    # 손 위치를 왼쪽 가슴 네모로 판정하는 단어
CHEST_BOX = (0.05, -0.10, 0.65, 0.65)      # x0, y0, x1, y1: 어깨 중앙 기준, 어깨너비 단위 (x = 수어자의 왼쪽, y = 아래쪽)
CHEST_BOX_SHARE = 0.5          # 손이 보인 프레임 중 네모 안에 있어야 하는 비율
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
# 무엇의 too_small 기준 (검지 끝의 범위). 2026-12-30, 초당 10장: 정상 17개 -0.33 이상, 일부러 작게 한 3개 -0.54 이하.
# 손목의 범위로는 정상 -0.63 이상, 작게 -0.44 이상이라 구분되지 않았다.
WAVE_SMALL_LOG = -0.4
# 아니는 엄지와 검지를 둘 다 편다. 검지를 편 프레임 = 두 마디가 모두 INDEX_OPEN_DEG 이상으로 곧거나, 손목~손끝이
# 손목~가운데 마디의 INDEX_OPEN_REACH배보다 멂. 손을 돌리다 검지가 카메라를 향하면 편 손도 접힌 것처럼 보이므로 한쪽만
# 맞아도 편 것으로 치고, 양손을 합친 비율로 판정한다 (한 손씩 보면 제대로 한 동작도 걸린다). 2026-12-30: 검지를 접고 한
# 18개는 0.43 이하, 편 12개는 0.64 이상, 정답 녹화 15개를 실시간처럼 초당 7.5~15장으로 자르면 0.56 이상이었다.
# 예전 기록 중 검지가 카메라를 오래 향한 것 하나가 0.47이라 기준을 0.45로 했다. 임시값이다.
INDEX_OPEN_WORDS = ("no",)
INDEX_OPEN_DEG, INDEX_OPEN_REACH, INDEX_OPEN_SHARE = 140, 1.15, 0.45
INDEX_MIN_SEEN = 8              # 양손을 합쳐 손이 이보다 적게 잡히면 판단하지 않는다 (통과)
BOX_MIN_FRAMES = 2              # 이 프레임 수 이상 손이 네모 안에 있어야 OK (한 프레임짜리 검출 튐은 무시)
BOX_ANCHORS = ("nose", "chin", "ear_left", "ear_right")
THUMB_TIP, INDEX_TIP = 4, 8     # 손 21점 중 엄지 끝, 검지 끝 (MediaPipe와 OpenPose 번호가 같다)
ORDER = ("hand_missing", "both_hands", "extra_hand", "out_of_box", "yes_fingers", "out_of_chest_box", "out_of_chest",
         "too_low", "too_high", "no_wave", "wave_fingers", "too_small", "too_big", "sweep_short", "sweep_far", "few_waves",
         "index_folded", "thumb_inward", "hand_shape")
HANDS = ("left", "right")
KO_HAND = {"left": "왼손", "right": "오른손"}


def _rows(seq, hand, key, width):
    a = seq[hand][key]
    return np.full((rd.L, width), np.nan) if a is None else a


def _size(s, t):
    """움직인 범위의 비율 log((시도 + c) / (정답 + c))."""
    span = lambda a: float(np.linalg.norm(a.max(0) - a.min(0)))      # noqa: E731
    return math.log((span(t) + SIZE_PAD) / (span(s) + SIZE_PAD))


def measure(template, attempt, weights=None):
    """손마다 {"used", "miss", "extra", "dy", "size", "tip_size", "shape"} (비교할 점이 부족한 값은 생략)."""
    _, path = rd.dtw(rd.frame_costs(template, attempt, weights), return_path=True)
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
            m["size"] = _size(s, t)
        s, t = _rows(template, hand, "tip", 2), _rows(attempt, hand, "tip", 2)
        both = [(i, j) for i, j in path if not np.isnan(s[i, 0]) and not np.isnan(t[j, 0])]
        if len(both) >= 3:
            m["tip_size"] = _size(s[[i for i, _ in both]], t[[j for _, j in both]])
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


def wave_check(frames, hand):
    moves, span = wave_span(frames, rd.ew.pose_point, hand)
    if moves is None or moves < WAVE_PASS:
        return moves, None
    valid = wrong = 0
    for i in span:
        points = frames[i][f"{hand}_hand"]
        angles = rd._angles(points) if len(points) >= 21 else None
        if angles is None:
            continue
        valid += 1
        # shortcut: 2D 관절 각도 임시 기준, 실제 촬영에서 정상 손 모양이 거절되면 재보정
        index = min(angles[2:4]) >= math.radians(140)
        folded = all(min(angles[j:j + 2]) <= math.radians(130) for j in (4, 6, 8))
        wrong += not (index and folded)
    return moves, wrong / valid if valid >= 3 else None


def wave_issues(found, measures, record):
    """흔드는 단어: 검지를 좌우로 흔들지 않았으면 no_wave(불합격), 한 번만 왕복했으면 few_waves(안내)를 더한다.
    안 보인 손(hand_missing)과 너무 느리게 찍힌 동작은 세지 않는다. too_small은 검지 끝의 범위로 다시 판정하고, 흔들지
    않았으면 같은 말이라 뺀다."""
    slow = (record.get("fps") or 30) < WAVE_MIN_FPS
    missing = {i["hand"] for i in found if i["code"] == "hand_missing"}
    found = [i for i in found if i["code"] != "too_small"]
    for hand, m in measures.items():
        if not m["used"] or hand in missing:
            continue
        moves, wrong = (None, None) if slow else wave_check(record["frames"], hand)
        size, add = m.get("tip_size", m.get("size", 0.)), []
        if moves is not None and moves < WAVE_PASS:
            add.append(("no_wave", moves, True))
        elif wrong is not None and wrong > .5:
            add.append(("wave_fingers", wrong, True))
        else:
            if size <= WAVE_SMALL_LOG:
                add.append(("too_small", size, True))
            if moves is not None and moves < WAVE_FULL:
                add.append(("few_waves", moves, False))
        found += [{"code": code, "hand": hand, "value": round(float(v), 3), "blocking": b} for code, v, b in add]
    return found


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


def chest_box(record):
    """왼쪽 가슴 네모 [x0, y0, x1, y1] (px): CHEST_BOX를 어깨 위치와 너비에 맞춘 것. 어깨가 안 보이면 None.
    왼쪽 어깨가 있는 쪽을 수어자의 왼쪽으로 보므로 좌우 반전된 영상이어도 같은 자리다."""
    found = []
    for frame in record["frames"]:
        left, right = rd.ew.pose_point(frame, 11), rd.ew.pose_point(frame, 12)
        if left is not None and right is not None and math.dist(left[:2], right[:2]) >= 1:
            found.append((*left[:2], *right[:2]))
    if not found:
        return None
    lx, ly, rx, ry = np.median(np.array(found, float), axis=0)
    width, side = math.dist((lx, ly), (rx, ry)), 1 if lx > rx else -1
    x0, x1 = sorted((lx + rx) / 2 + side * width * x for x in CHEST_BOX[::2])
    y0, y1 = ((ly + ry) / 2 + width * y for y in CHEST_BOX[1::2])
    return [round(float(v), 1) for v in (x0, y0, x1, y1)]


def share_in_box(record, box, hand):
    """손(left/right)이 보인 프레임 중 엄지 끝과 검지 끝이 둘 다 네모 안에 있는 비율."""
    x0, y0, x1, y1 = box
    seen = inside = 0
    for frame in record["frames"]:
        points = frame.get(f"{hand}_hand") or []
        tips = [points[i] if len(points) > i else None for i in (THUMB_TIP, INDEX_TIP)]
        seen += bool(points)
        inside += all(p and x0 <= p[0] <= x1 and y0 <= p[1] <= y1 for p in tips)
    return inside / seen if seen else 0.0


def _flip_box(record, box):
    """반전한 기록에서 만든 네모를 원래 화면으로 되돌린다."""
    width = float(record.get("width") or 0)
    return [round(width - box[2], 1), box[1], round(width - box[0], 1), box[3]]


def guide_box(frames, line=None):
    """카메라 화면에 그릴 가슴 네모 (px): 최근 프레임들의 어깨 기준. 어깨가 안 보이면 None.
    마지막 프레임에서 왼손만 선(line, y px) 위로 올렸으면 판정과 같이 오른쪽 가슴에 둔다."""
    def raised(hand):
        points = frames[-1].get(f"{hand}_hand") if frames else None
        return bool(points) and (line is None or points[0][1] < line)

    record = {"frames": [{"pose": f.get("pose")} for f in frames]}
    if not raised("left") or raised("right"):
        return chest_box(record)
    box = chest_box(rd.mirror_record(record))
    return None if box is None else _flip_box(record, box)


def chest_place(record):
    """모델이 CHEST_BOX_WORDS로 답한 동작의 위치 -> {"box", "share", "passed"}, 어깨가 안 보이면 None.
    answer_rule()용. 앱은 check()가 같은 네모와 비율로 판정한다."""
    try:
        mirrored = rd.left_only(rd.sequence(record))
    except ValueError:
        return None
    signed = rd.mirror_record(record) if mirrored else record
    box = chest_box(signed)
    if box is None:
        return None
    share = share_in_box(signed, box, "right")
    return {"box": _flip_box(record, box) if mirrored else box, "share": share, "passed": share >= CHEST_BOX_SHARE}


def wave_count(record):
    """모델이 WAVE_WORDS로 답한 동작에서 검지를 흔든 횟수 -> {"moves", "passed"} (왕복 한 번 = 2번). 어깨나 손이 안 보이면
    None, 초당 WAVE_MIN_FPS장보다 느려서 셀 수 없으면 moves = None이고 통과시킨다 (check()와 같음)."""
    if (record.get("fps") or 30) < WAVE_MIN_FPS:
        return {"moves": None, "passed": True}
    try:
        order = ("left", "right") if rd.left_only(rd.sequence(record)) else ("right", "left")
    except ValueError:
        return None
    for hand in order:                   # the other hand: 왼손으로 했는데 오른팔도 화면에 잡혀 left_only가 아닐 때
        moves, wrong = wave_check(record["frames"], hand)
        if moves is not None:
            return {"moves": moves, "passed": moves >= WAVE_PASS and (wrong is None or wrong <= .5),
                    "wrong_fingers": wrong}
    return None


def inward_thumbs(record):
    offsets = no_thumb_offsets(record["frames"], rd.ew.pose_point)
    return {hand: value for hand, value in offsets.items() if value < 0}


def index_open(record):
    """검지를 편 프레임의 비율 (양손 합쳐서) -> {"share", "passed", "hand"}, hand = 덜 편 손. 손이 적게 보였으면 None."""
    seen = {hand: [] for hand in HANDS}
    for frame in record["frames"]:
        for hand in HANDS:
            points = frame.get(f"{hand}_hand") or []
            angles = rd._angles(points) if len(points) >= 21 else None
            if angles is None:
                continue
            straight = min(angles[2:4]) >= math.radians(INDEX_OPEN_DEG)
            wrist, middle, tip = points[0], points[INDEX_TIP - 2], points[INDEX_TIP]
            far = rd._finite(wrist) and math.dist(wrist[:2], tip[:2]) > INDEX_OPEN_REACH * math.dist(wrist[:2], middle[:2])
            seen[hand].append(straight or far)
    both = seen["left"] + seen["right"]
    if len(both) < INDEX_MIN_SEEN:
        return None
    share = sum(both) / len(both)
    return {"share": share, "passed": share >= INDEX_OPEN_SHARE,
            "hand": min((hand for hand in HANDS if seen[hand]), key=lambda hand: sum(seen[hand]) / len(seen[hand]))}


def answer_rule(record, word):
    """모델이 word로 답한 동작이 그 단어의 조건을 지켰는지 -> {"passed", "note", ...}. 조건이 없는 단어거나 잴 수 없으면 None.
    note = 화면에 보일 짧은 설명, warn = True면 통과했어도 보여 준다. live_demo는 이 함수만 부르므로, 새 단어의 조건은 여기와 check()에 같이 넣는다."""
    if word in INDEX_OPEN_WORDS and (index := index_open(record)) is not None and not index["passed"]:
        return index | {"note": "엄지와 함께 검지도 펴 주세요"}
    if word == "no" and inward_thumbs(record):
        return {"passed": False, "note": "엄지를 몸 바깥쪽으로 돌려 주세요"}
    if word in CHEST_BOX_WORDS and (place := chest_place(record)) is not None:
        return place | {"note": f"네모 안 {place['share']:.0%}"}
    if word in WAVE_WORDS and (wave := wave_count(record)) is not None:
        if wave["moves"] is None:
            return wave | {"note": f"느려서 흔들기 확인 못 함 (초당 {record['fps']:.1f}장)", "warn": True}
        if wave["wrong_fingers"] is not None and wave["wrong_fingers"] > .5:
            return wave | {"note": "검지만 펴고 나머지 세 손가락을 접어 주세요"}
        if wave["moves"] >= WAVE_PASS and wave["wrong_fingers"] is None:
            return wave | {"note": "손가락 모양 확인 불가", "warn": True}
        return wave | {"note": f"흔들기 왕복 {wave['moves'] / 2:g}번"}
    return None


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
    """네모 단어: 높이 항목(too_low / too_high)을 네모 판정(code)으로 바꾼다. value = 네모 안 프레임 수 (가슴 네모는 비율)."""
    share = code == "out_of_chest_box"
    found = [i for i in found if i["code"] not in ("too_low", "too_high")]
    missing = {i["hand"] for i in found if i["code"] == "hand_missing"}
    for hand, m in measures.items():
        if m["used"] and hand not in missing:
            inside = share_in_box(record, box, hand) if share else frames_in_box(record, box, hand, point_index)
            if inside < (CHEST_BOX_SHARE if share else BOX_MIN_FRAMES):
                found.append({"code": code, "hand": hand, "value": round(float(inside), 3), "blocking": True})
    return sorted(found, key=lambda i: (ORDER.index(i["code"]), HANDS.index(i["hand"])))


def yes_fingers(record, hand, box):
    angles = {base: [] for base in (5, 9, 13, 17)}
    for frame in record["frames"]:
        points = frame.get(f"{hand}_hand") or []
        if box is not None:
            if len(points) <= INDEX_TIP or not points[INDEX_TIP]:
                continue
            x, y = points[INDEX_TIP][:2]
            if not (box[0] <= x <= box[2] and box[1] <= y <= box[3]):
                continue
        for base, samples in angles.items():
            first = rd.joint_angle(points, base, base + 1, base + 2)
            second = rd.joint_angle(points, base + 1, base + 2, base + 3)
            if first is not None and second is not None:
                samples.append(math.degrees(min(first, second)))
    # shortcut: 2D 각도 기준은 정면 촬영에서 오판이 늘면 실제 영상으로 재보정
    for base in (5, 17):
        samples = angles[base]
        if len(samples) < 2 or np.median(samples) < 140:
            return False
    for base in (9, 13):
        samples = angles[base]
        if len(samples) >= 3 and sum(angle <= 120 for angle in samples) > len(samples) / 2:
            return False
    return True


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
            for issue in result["issues"]:
                issue["hand"] = "left" if issue["hand"] == "right" else "right"
            result["issues"].sort(key=lambda i: (ORDER.index(i["code"]), HANDS.index(i["hand"])))
            if result["box"] is not None:
                result["box"] = _flip_box(record, result["box"])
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
    if target == "yes":
        for hand, m in measures.items():
            if m["used"] and not any(i["blocking"] and i["hand"] == hand for i in found):
                if not yes_fingers(record, hand, box):
                    found.append({"code": "yes_fingers", "hand": hand, "value": 0, "blocking": True})
    if target in CHEST_BOX_WORDS and (box := chest_box(record)) is not None:
        found = box_issues(found, measures, record, box, code="out_of_chest_box")
    band = chest_band(record) if target in CHEST_BAND_WORDS else None
    if band is not None:
        found = box_issues(found, measures, record, [-math.inf, band[0], math.inf, band[1]],
                           point_index=0, code="out_of_chest")
    sweep = sweep_hint(record["frames"], rd.ew.pose_point) if target == "hello" else None
    if sweep is not None:
        code, hand, progress = sweep
        found.append({"code": code, "hand": hand, "value": round(progress, 3), "blocking": False})
    if target in WAVE_WORDS:
        found = wave_issues(found, measures, record)
    if target in INDEX_OPEN_WORDS and (index := index_open(record)) is not None and not index["passed"]:
        found.append({"code": "index_folded", "hand": index["hand"], "value": round(index["share"], 3), "blocking": True})
    if target == "no":
        for hand, offset in inward_thumbs(record).items():
            found.append({"code": "thumb_inward", "hand": hand, "value": round(offset, 3), "blocking": True})
    found += form_tips(target, measures, found)
    found.sort(key=lambda i: (ORDER.index(i["code"]), HANDS.index(i["hand"])))
    return {"passed": not any(i["blocking"] for i in found), "issues": found,
            "template": best["name"], "box": box, "chest_band": band, "mirrored": False}


def message_ko(issue):
    """기본 한국어 안내 한 줄."""
    hand = KO_HAND[issue["hand"]]
    other = KO_HAND["left" if issue["hand"] == "right" else "right"]
    arm, side = ("왼팔", "왼쪽") if issue["hand"] == "right" else ("오른팔", "오른쪽")
    return {
        "hand_missing": f"{hand}이 화면에 보이도록 올려 주세요.",
        "both_hands": f"이 수어는 양손으로 해요. {hand}도 {other}처럼 올려 주세요.",
        "extra_hand": f"이 수어는 {other}만 써요. {hand}은 내려 주세요.",
        "out_of_box": f"{hand}을 얼굴 앞, 코와 턱 사이로 가져와 주세요.",
        "yes_fingers": "엄지를 제외한 네 손가락을 펴 주세요.",
        "out_of_chest_box": f"{hand}의 엄지와 검지를 {side} 가슴 앞에 두고 해 주세요.",
        "out_of_chest": f"{hand}의 손목을 턱 아래부터 가슴 부근 범위로 가져와 주세요.",
        "too_low": f"{hand}을 조금 더 높여 주세요.",
        "too_high": f"{hand}을 조금 더 낮춰 주세요.",
        "too_small": "동작을 조금 더 크게 해 주세요.",
        "too_big": "동작을 조금 더 작게 해 주세요.",
        "sweep_short": f"{hand}으로 {arm}을 손목 쪽으로 더 쓸어 주세요.",
        "sweep_far": f"{hand}을 {arm} 가까이 대고 손목 쪽으로 쓸어 주세요.",
        "no_wave": f"{hand} 검지를 좌우로 흔들어 주세요.",
        "wave_fingers": f"{hand} 검지만 펴고 중지, 약지, 새끼손가락은 접어 주세요.",
        "few_waves": f"{hand} 검지를 좌우로 두 번 왕복해 주세요.",
        "index_folded": "엄지와 함께 검지도 펴 주세요.",
        "thumb_inward": f"{hand} 엄지가 몸 바깥쪽을 향하도록 손을 돌려 주세요.",
        "hand_shape": f"{hand} 모양을 영상과 맞춰 주세요.",
    }[issue["code"]]


def short_ko(issue):
    """message_ko를 몇 글자로 줄인 것 (live_demo의 한 줄 표시용)."""
    hand, side = KO_HAND[issue["hand"]], "왼쪽" if issue["hand"] == "right" else "오른쪽"
    return {
        "hand_missing": f"{hand} 보이게", "both_hands": "양손으로", "extra_hand": f"{hand} 내리기",
        "out_of_box": "손을 얼굴 앞으로", "out_of_chest_box": f"손을 {side} 가슴 앞으로",
        "yes_fingers": "엄지 빼고 네 손가락 펴기",
        "out_of_chest": "손목을 가슴 높이로", "too_low": "더 높게", "too_high": "더 낮게",
        "no_wave": "검지 흔들기", "wave_fingers": "검지만 펴기", "too_small": "더 크게", "too_big": "더 작게",
        "sweep_short": "팔을 더 길게 쓸기", "sweep_far": "팔 가까이 대고 쓸기", "few_waves": "두 번 왕복하기",
        "index_folded": "검지도 펴기", "thumb_inward": "엄지를 바깥으로", "hand_shape": "손 모양",
    }[issue["code"]]


def form_line(result):
    """check()의 결과 한 줄 -> (통과했는지, "불합격 · 손을 얼굴 앞으로 외 1개" / "통과 · 안내: 두 번 왕복하기" / "통과").
    앱과 같이 가장 중요한 것 하나만 쓰고, 통과했을 때 hand_shape(참고용)는 말하지 않는다."""
    if not result["passed"]:
        found = list(dict.fromkeys(short_ko(i) for i in result["issues"] if i["blocking"]))      # 양손이 같으면 한 번만
        return False, f"불합격 · {found[0]}" + (f" 외 {len(found) - 1}개" if found[1:] else "")
    tips = [short_ko(i) for i in result["issues"] if i["code"] != "hand_shape"]
    return True, f"통과 · 안내: {tips[0]}" if tips else "통과"
