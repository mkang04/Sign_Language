"""한국수어 따라 하기 피드백: 시도가 목표 단어의 정답과 어디가 다른지 찾는다.

recognize_dtw와 같은 특징(sequence: 어깨 중심 / 어깨너비 단위)으로 시도와 목표 단어의 가장 가까운 정답
템플릿을 DTW 경로로 맞춘 뒤, 손마다 비교한다. 위쪽 항목이 먼저 표시된다.

    hand_missing  정답에서 쓰는 손이 경로의 MISS_MAX 이상 안 보임 (내린 손 포함)        -> 손을 올려 보이게
    extra_hand    정답에서 쉬는 손이 경로의 EXTRA_MAX 이상 올라와 있음 (한 손 수어)       -> 그 손은 내리기
    too_low       손목 높이 차이 평균 dy >= LOW_DY  (dy: 시도 - 정답, 아래쪽 양수)         -> 높이기
    too_high      dy <= HIGH_DY                                                             -> 낮추기
    too_small     움직임 크기 비율 log((시도 범위 + c) / (정답 범위 + c)) <= SMALL_LOG      -> 크게
    too_big       같은 값 >= BIG_LOG                                                        -> 작게
    hand_shape    손가락 관절 10개 중 가장 많이 다른 관절의 평균 각도 차이 >= SHAPE_DEG      -> 손 모양
                  (범위 = 경로 위 손목 위치의 가로세로 폭 대각선, c = SIZE_PAD 어깨너비)

hand_shape는 참고용(blocking=False): 웹캠과 정답 영상의 손가락 검출 차이가 커서 정답 영상도 자주 걸린다.
나머지가 하나라도 있으면 passed=False. 손 방향·이동 경로 길이는 같은 이유로 쓰지 않는다.

임계값은 임시값: 2026-12-10, output/example_evaluate의 한 사람 예제 123개(ksl_capture.py 촬영)로 정했다.
정답(normal) 영상 19개는 이 검사로 떨어지지 않고, 높이·크기 오류 영상은 대부분 해당 항목이 잡힌다.

    from sign_feedback import check
    check(DTWRecognizer(), record, "what")   # -> {"passed", "issues": [{"code", "hand", "value", "blocking"}],
                                             #     "template"}  또는 None (어깨가 안 보여 비교 불가)
"""
import math

import numpy as np

try:
    from . import recognize_dtw as rd
except ImportError:
    import recognize_dtw as rd

MISS_MAX = 0.3
EXTRA_MAX = 0.5
LOW_DY, HIGH_DY = 0.3, -0.28
SMALL_LOG, BIG_LOG = -0.3, 1.5
SIZE_PAD = 0.1
SHAPE_DEG = 60.0
USED_MIN = 0.5          # 정답 템플릿에서 이 비율 이상 보이는 손 = 그 수어에 쓰는 손
ORDER = ("hand_missing", "extra_hand", "too_low", "too_high", "too_small", "too_big", "hand_shape")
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
            found.append(("hand_missing", hand, m["miss"]))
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


def check(recognizer, record, target):
    """record: keypoints.py 형식의 동작 구간 (반전되지 않은 영상, 사람의 오른손 = right_hand).
    target의 정답 템플릿 중 DTW로 가장 가까운 것과 비교한다. 어깨가 없어 비교할 수 없으면 None."""
    try:
        seq = rd.sequence(record)
    except ValueError:
        return None
    templates = [t for t in recognizer.templates if t["word"] == target]
    if not templates:
        raise ValueError(f"정답 템플릿이 없는 단어입니다: {target}")
    weights = recognizer.weights[target]
    best = min(templates, key=lambda t: rd.dtw(rd.frame_costs(t["seq"], seq, weights)))
    found = issues(measure(best["seq"], seq, weights))
    return {"passed": not any(i["blocking"] for i in found), "issues": found, "template": best["name"]}


def message_ko(issue):
    """기본 한국어 안내 한 줄."""
    hand = KO_HAND[issue["hand"]]
    other = KO_HAND["left" if issue["hand"] == "right" else "right"]
    return {
        "hand_missing": f"{hand}이 화면에 보이도록 올려 주세요.",
        "extra_hand": f"이 수어는 {other}만 써요. {hand}은 내려 주세요.",
        "too_low": f"{hand}을 조금 더 높여 주세요.",
        "too_high": f"{hand}을 조금 더 낮춰 주세요.",
        "too_small": "동작을 조금 더 크게 해 주세요.",
        "too_big": "동작을 조금 더 작게 해 주세요.",
        "hand_shape": f"{hand} 모양을 영상과 맞춰 주세요.",
    }[issue["code"]]
