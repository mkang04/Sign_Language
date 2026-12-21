"""Compare five reference signers; write exploratory ranges, not pass thresholds.

Run: .venv/Scripts/python.exe tools/experiments/analyze_signer_variation.py
"""

from itertools import combinations
import json
from pathlib import Path
from statistics import mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.ksl import evaluate_wrist as ev  # noqa: E402


METRICS = ("position_error", "movement_error", "shape_error", "dtw_error")
WORDS_KO = {"what": "무엇", "hello": "안녕하세요", "yes": "예", "you": "당신", "no": "아니"}
HANDS_KO = {"left": "왼손", "right": "오른손"}
METRICS_KO = {"position_error": "손목 위치 오차", "movement_error": "손목 움직임 오차",
              "shape_error": "손가락 모양 각도 오차(도)", "dtw_error": "시간 차이를 허용한 손목 위치 오차(DTW)"}
NOTES_KO = """
## 표 읽는 방법

- 모든 오차는 작을수록 기준 수어자끼리 비슷하다는 뜻입니다. 합격선은 아닙니다.
- 손목 위치·DTW 오차의 단위는 어깨너비입니다. 0.2는 어깨너비의 약 20%에 해당합니다.
- 움직임 오차는 진행률 한 단계당 손목 이동 벡터의 차이이며, 단위는 어깨너비입니다. 실제 초당 속도는 아닙니다.
- 손가락 모양 오차는 화면상의 2차원 손가락 관절 각도 차이의 평균이며, 단위는 도입니다. 손바닥 방향 전체를 평가하지는 않습니다.
- 중앙값은 비교값을 작은 순서로 놓았을 때 가운데 값입니다.
- 95백분위수는 비교값 분포의 95% 지점을 보간한 값입니다. 95% 정확도나 확정 합격선을 뜻하지 않습니다.
- 비교 가능 쌍은 수어자 두 명을 짝지은 10가지 조합 중 검출 조건을 충족한 수입니다.
- 한 명 제외 검증은 네 명 사이의 최대 오차와, 제외한 한 명이 나머지 네 명과 보이는 최대 오차를 비교합니다. 3/5는 다섯 번 중 세 번 범위 안이었다는 뜻이며 인식 정확도가 아닙니다. 최대 오차를 만드는 두 사람이 제외될 때 범위를 벗어나기 쉬운 구조이므로, 이 비율만으로 일반화 성능을 판단하면 안 됩니다.

## 해석 시 주의점

수어자별 영상이 하나씩인 소규모 자료입니다. 검출 오류·촬영 각도·실제 표현 차이가 함께 반영될 수 있습니다. 정상 동작의 차이를 참고하는 자료이며, 잘못된 동작을 구분하는 기준으로 검증되지는 않았습니다.

## 참고 사항
검출률 기준을 65%로 낮추면 기존에 제외된 안녕하세요 - REAL01 의 왼손도 비교 가능해집니다.
| 항목 | 검출률 75% 기준 | 검출률 65% 기준 |
|---|---:|---:|
| 비교 가능한 쌍 | 6쌍 | **10쌍** |
| 손 모양 오차 중앙값 | 27.08° | **27.08°** |
| 95백분위수 | 32.55° | **32.20°** |
| 최대 오차 | 32.99° | **32.99°** |
"""


def percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def summarize(rows, signers):
    result = {}
    for metric in METRICS:
        valid = [row for row in rows if row["status"] == "ok" and metric in row]
        values = [row[metric] for row in valid]
        if not values:
            result[metric] = {"pairs": 0}
            continue
        checks = []
        for signer in signers:
            train = [row[metric] for row in valid if signer not in row["signers"]]
            held = [row[metric] for row in valid if signer in row["signers"]]
            checks.append({"held_out": signer, "training_pairs": len(train),
                           "held_out_pairs": len(held),
                           "training_max": max(train) if train else None,
                           "held_out_max": max(held) if held else None,
                           "within_training_max": max(held) <= max(train) if train and held else None})
        result[metric] = {"pairs": len(values), "min": min(values), "median": median(values),
                          "mean": mean(values), "p95": percentile(values, .95), "max": max(values),
                          "leave_one_out": checks}
    return result


def main():
    assert percentile([0, 10], .95) == 9.5
    assert percentile([3], .95) == 3
    fixture = [{"signers": pair, "status": "ok", "position_error": value}
               for pair, value in [(["a", "b"], 1), (["a", "c"], 2), (["b", "c"], 3)]]
    check = summarize(fixture, ["a", "b", "c"])["position_error"]
    assert check["max"] == 3 and check["leave_one_out"][0]["within_training_max"] is True
    assert check["leave_one_out"][2]["within_training_max"] is False
    output = {"method": {
        "normalization": "Per-frame shoulder midpoint origin and shoulder width scale",
        "time": "Reviewed inclusive intervals resampled to 30 equally spaced progress points",
        "dtw": "Additional wrist-only distance; movement and shape use progress alignment",
        "coverage_minimum": ev.MIN_COVERAGE,
        "units": {"position_error": "shoulder widths", "movement_error": "shoulder widths per progress step",
                  "shape_error": "degrees (unsigned 2D finger joint angles)", "dtw_error": "shoulder widths"},
        "limits": "Five signers, one sequence each; exploratory normal variation, not validated acceptance thresholds."
    }, "signs": {}}
    lines = ["# 기준 수어자 5명의 동작 차이", "", "정상 기준 데이터 사이의 차이를 살펴본 결과입니다. 실제 합격 기준은 변경하지 않았습니다.", "",
             "수정한 평가 구간을 사용하고, 어깨 중심·어깨너비로 위치와 크기를 맞춘 뒤 동작 진행률을 30단계로 맞췄습니다. 손목은 시간 차이를 허용한 비교(DTW)도 별도로 계산했습니다.", "",
             "| 수어 | 평가 손 | 비교 항목 | 비교 가능 쌍 / 전체 10쌍 | 중앙값 | 95백분위수 | 최댓값 | 한 명 제외 검증: 범위 내 / 확인 가능 인원 |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for word, (reference, hand) in ev.SIGN_PROFILES.items():
        paths = sorted(reference.parent.glob("*_REAL*_F.json"))
        if len(paths) != 5:
            raise ValueError(f"Expected five signers for {word}, found {len(paths)}")
        records = {path.stem: ev.read_record(path) for path in paths}
        bounds = {name: ev.annotated_reference_range(record) for name, record in records.items()}
        if any(value is None for value in bounds.values()):
            raise ValueError(f"Missing reviewed interval for {word}")
        hands = tuple(ev.WRISTS) if hand == "both" else (hand,)
        rows = {h: [] for h in hands}
        for first, second in combinations(records, 2):
            compared = ev.compare(records[first], records[second], hands,
                                  bounds[first], bounds[second], dtw=True)
            for h, result in compared.items():
                rows[h].append({"signers": [first, second], **result})
        summaries = {h: summarize(values, list(records)) for h, values in rows.items()}
        output["signs"][word] = {"ranges": bounds, "summary": summaries, "pairs": rows}
        for h, metrics in summaries.items():
            for metric, stats in metrics.items():
                checks = [check["within_training_max"] for check in stats.get("leave_one_out", [])
                          if check["within_training_max"] is not None]
                numbers = [f'{stats[key]:.4f}' if key in stats else '평가 불가' for key in ("median", "p95", "max")]
                lines.append(f'| {WORDS_KO[word]} | {HANDS_KO[h]} | {METRICS_KO[metric]} | {stats["pairs"]} | '
                             + ' | '.join(numbers) + f' | {sum(checks)}/{len(checks)} |')
    lines.append(NOTES_KO)
    out = ev.ROOT / "output/check/signer_variation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (out / "summary.md").write_text('\n'.join(lines) + '\n', encoding="utf-8")
    print(out)
    print('\n'.join(lines[6:]))


if __name__ == "__main__":
    main()
