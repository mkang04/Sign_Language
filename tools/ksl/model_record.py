"""What each trained KSL model added and changed, written next to the models.

models/ksl_<number>_<name>/CHANGES.md   one model against the one before it: data, settings, scores, your own notes.
                                        Written once after training and never overwritten, so it can be edited.
models/KSL_MODELS.md                    every model in one table. Written again after every training.

Both come from the metrics.json that training saves (cnn_baseline.py calls record() by itself).
    .venv\\Scripts\\python.exe -m tools.ksl.model_record        # write what is missing, refresh the table
"""
import json
import re
from collections import Counter
from pathlib import Path

MODELS = Path(__file__).resolve().parents[2] / "models"
INDEX = "KSL_MODELS.md"
RECORD = "CHANGES.md"
THRESHOLD, NONE = 0.5, "none"
ARCHS = {"cnn": "CNN", "cnn_vel": "CNN + 빠르기", "cnn_gru": "CNN + GRU", "cnn_gru_vel": "CNN + GRU + 빠르기"}
AUGMENTATIONS = {None: "없음", "both": "속도 + 잡음", "speed": "속도", "noise": "잡음", "position": "위치",
                 "gap": "손 놓침", "timing": "한 손 늦음"}
SETTINGS = {"arch": ("방법", lambda m: ARCHS.get(m.get("arch", "cnn"), m.get("arch"))),
            "labels": ("답할 수 있는 것", lambda m: ", ".join(m["labels"])),
            "epochs": ("에폭", lambda m: m["epochs"]), "seed": ("시드", lambda m: m["seed"]),
            "augmentation": ("증강", lambda m: AUGMENTATIONS.get(m.get("augmentation"), m.get("augmentation"))),
            "nia_only": ("NIA 자료만", lambda m: "예" if m.get("nia_only") else "아니요")}
LISTED = 30                                              # file names written out per kind of data


def load_all(root=None):
    """[(number, folder, metrics)] of the trained models, oldest first."""
    found = []
    for path in Path(root or MODELS).glob("ksl_*/metrics.json"):
        if m := re.match(r"ksl_(\d+)_", path.parent.name):
            found.append((int(m[1]), path.parent, json.loads(path.read_text(encoding="utf-8"))))
    return sorted(found, key=lambda f: (f[0], f[1].name))


def base_of(model, models):
    """The model to compare with: the newest earlier one trained the same way, else with the same answers, else the one
    before it. None for the first."""
    number, _, m = model
    earlier = [x for x in models if x[0] < number]
    same = [x for x in earlier if x[2]["labels"] == m["labels"]]
    alike = [x for x in same if x[2].get("arch", "cnn") == m.get("arch", "cnn")]
    return (alike or same or earlier or [None])[-1]


def kind(sample):
    """What a training clip is, for the tables: its word, an added class, or "none"."""
    return sample.get("class") or sample["label"]


def kind_label(k, words):
    return k if k in words else "수어 아님 (기준 영상의 준비·마무리 동작)" if k == NONE else f"수어 아님: {k}"


def scores(m):
    """{kind: (right, all)}: a word is right when it is the answer, a non-sign when no word is answered (threshold
    0.5). Models before number 3 saved no score: counted without the threshold."""
    out = {}
    for p in m["predictions"]:
        score = p.get("score", max(p["probs"].values()) if p.get("probs") else 1)
        answered = p["prediction"] != NONE and score >= THRESHOLD
        right = not answered if p["target"] == NONE else answered and p["prediction"] == p["target"]
        k = p.get("class") or p["target"]
        a, b = out.get(k, (0, 0))
        out[k] = a + right, b + 1
    return out


def words_of(m):
    return [w for w in m["labels"] if w != NONE]


def word_total(m):
    s = scores(m)
    return tuple(sum(s.get(w, (0, 0))[i] for w in words_of(m)) for i in (0, 1))


def share(pair):
    return f"{pair[0]} / {pair[1]} ({pair[0] / pair[1]:.1%})" if pair and pair[1] else "-"


def data_changes(m, base):
    """{kind: (names added, names removed, names whose range changed)}, only kinds with a change."""
    sets = []
    for x in (m, base):
        d = {}
        for s in x["samples"]:
            d.setdefault(kind(s), Counter())[(s["name"], tuple(s["range"]))] += 1
        sets.append(d)
    out = {}
    for k in dict.fromkeys([*sets[0], *sets[1]]):
        new, old = (d.get(k, Counter()) for d in sets)
        plus, minus = sorted((new - old).elements()), sorted((old - new).elements())
        moved = {n for n, _ in plus} & {n for n, _ in minus}
        plus, minus = ([n for n, _ in x if n not in moved] for x in (plus, minus))
        if plus or minus or moved:
            out[k] = plus, minus, sorted(moved)
    return out


def setting_changes(m, base):
    return [f"{label}: {get(base)} → {get(m)}" for label, get in SETTINGS.values() if get(m) != get(base)]


def summary(m, base):
    """The changes in one line."""
    if base is None:
        return "첫 학습 모델"
    parts = setting_changes(m, base[2])
    for k, (plus, minus, moved) in data_changes(m, base[2]).items():
        what = [f"+{len(plus)}"] * bool(plus) + [f"-{len(minus)}"] * bool(minus) + [f"구간 변경 {len(moved)}"] * bool(moved)
        parts.append(f"{'수어 아님(준비·마무리)' if k == NONE else k} {', '.join(what)}")
    return "; ".join(parts) or "바뀐 것 없음"


def title(number, folder):
    return f"{number}번 {re.sub(r'^ksl_[0-9]+_', '', folder.name)}"


def record_text(model, base):
    number, folder, m = model
    words = words_of(m)
    lines = [f"# {title(number, folder)}", "",
             f"- 학습한 때: {m.get('trained_at', '기록 없음')}",
             f"- 메모: {m.get('note') or '없음'}",
             f"- 비교한 모델: {title(*base[:2]) if base else '없음 (첫 학습 모델)'}",
             f"- 방법: {SETTINGS['arch'][1](m)}, 에폭 {m['epochs']}, 시드 {m['seed']}, 증강 {SETTINGS['augmentation'][1](m)}", ""]
    if base:
        old = base[2]
        lines += [f"## {title(*base[:2])}에서 달라진 것", ""]
        settings, data = setting_changes(m, old), data_changes(m, old)
        lines += [f"- {s}" for s in settings]
        for k, (plus, minus, moved) in data.items():
            for names, verb in ((plus, "추가"), (minus, "제외"), (moved, "구간 변경")):
                if names:
                    lines.append(f"- {kind_label(k, words)} {len(names)}개 {verb}")
        if not settings and not data:
            lines.append("- 바뀐 것 없음")
        for cls, x in (m.get("extra") or {}).items():
            lines.append(f"- `{cls}` 구성: 사진 {x['photos']}장, 영상 {x['videos']}개, 수어자 {', '.join(x['signers'])}")
        if m.get("skipped"):
            lines.append(f"- 손이 안 보여서 못 쓴 파일 {len(m['skipped'])}개: {', '.join(m['skipped'])}")
        lines.append("")
    now, before = scores(m), scores(base[2]) if base else {}
    count = Counter(map(kind, m["samples"]))
    rows = [("**단어 전체**", sum(count[w] for w in words), word_total(m), word_total(base[2]) if base else None)]
    rows += [(kind_label(k, words), count[k], now.get(k), before.get(k))
             for k in [*words, *(k for k in dict.fromkeys([*now, *count]) if k not in words)]]
    lines += ["## 자료와 점수", "",
              "단어는 맞힌 수, 수어 아님은 단어로 답하지 않고 걸러 낸 수입니다. 그 사람의 자료를 모두 빼고 학습한 모델로 채점했습니다.", "",
              "| | 학습 자료 | 이번 | 비교한 모델 |", "|---|---|---|---|"]
    lines += [f"| {label} | {n}개 | {share(a)} | {share(b)} |" for label, n, a, b in rows]
    lines += ["", "- 시드만 바꿔도 단어 점수가 4개쯤 달라진 적이 있습니다. 그 정도 차이는 우연일 수 있습니다."]
    if any("score" not in p and "probs" not in p for x in [m, *([base[2]] if base else [])] for p in x["predictions"]):
        lines.append("- 2번은 점수 기록이 없어서, 0.5 기준을 적용하지 않은 값입니다.")
    if any(len(x["signers"]) == 1 for x in (m.get("extra") or {}).values()):
        lines.append("- 한 사람만 찍은 클래스는 그 자료를 하나도 배우지 않은 모델로 채점됩니다. 그래서 점수가 낮게 나와도 "
                     "실제 모델(모든 자료로 학습)은 걸러 낼 수 있습니다. 웹캠으로 확인하세요.")
    lines += ["", "## 웹캠으로 써 본 결과", "", "(직접 적어 주세요)", ""]
    names = [(k, sorted({s["name"] for s in m["samples"] if kind(s) == k})) for k in (m.get("extra") or {})]
    if base:
        names += [(k, plus) for k, (plus, _, _) in data_changes(m, base[2]).items() if k in words and plus]
    if names:
        lines += ["## 추가한 파일", ""]
        for k, found in names:
            more = f" 외 {len(found) - LISTED}개" if len(found) > LISTED else ""
            lines += [f"**{k}**", "", *(f"- {n}" for n in found[:LISTED]), *([f"-{more}"] if more else []), ""]
    return "\n".join(lines).rstrip() + "\n"


def index_text(models):
    lines = ["# KSL 모델 기록", "",
             "학습할 때마다 자동으로 다시 쓰는 표입니다. 여기에 적은 글은 지워지니, 메모는 각 모델의 `CHANGES.md`에 적어 주세요.",
             "1번은 학습하지 않는 DTW라서 없습니다.", "",
             "| 번호 | 학습한 때 | 비교한 모델 | 달라진 것 | 단어 | 수어 아님 (준비·마무리) | 추가한 수어 아님 | 메모 |",
             "|---|---|---|---|---|---|---|---|"]
    cell = lambda s: str(s).replace("|", "/").replace("\n", " ")  # noqa: E731
    for model in models:
        number, folder, m = model
        base, s = base_of(model, models), scores(m)
        extra = "<br>".join(f"{cell(k)} {share(s.get(k))}" for k in (m.get("extra") or {})) or "-"
        lines.append(f"| [{title(number, folder)}]({folder.name}/{RECORD}) | {m.get('trained_at', '-')} | "
                     f"{f'{base[0]}번' if base else '-'} | {cell(summary(m, base))} | {share(word_total(m))} | "
                     f"{share(s.get(NONE))} | {extra} | {cell(m.get('note') or '-')} |")
    lines += ["", "- 단어: 맞힌 수. 수어 아님: 단어로 답하지 않고 걸러 낸 수. 처음 보는 사람 기준으로 채점했습니다.",
              "- 2번의 단어 점수는 0.5 기준을 적용하지 않은 값이라 조금 높습니다. 수어 아님을 배우지 않은 모델(2번, 4번)은 "
              "그 점수가 없습니다. 다섯 모델을 같은 조건으로 비교한 표는 "
              "[docs/MODEL_COMPARISON.md](../docs/MODEL_COMPARISON.md)에 있습니다."]
    return "\n".join(lines) + "\n"


def record(root=None):
    """Write the CHANGES.md of every model that has none yet, and the table. Returns the files written."""
    root, written = Path(root or MODELS), []
    models = load_all(root)
    for model in models:
        path = model[1] / RECORD
        if not path.exists():
            path.write_text(record_text(model, base_of(model, models)), encoding="utf-8")
            written.append(path)
    (root / INDEX).write_text(index_text(models), encoding="utf-8")
    return [*written, root / INDEX]


if __name__ == "__main__":
    for path in record():
        print(path.relative_to(MODELS.parent))
