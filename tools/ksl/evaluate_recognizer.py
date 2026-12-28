"""KSL 인식기 정확도: 수어자(촬영 회차) 한 명씩 정답에서 빼고, 그 사람의 정답 영상을 맞히는지 센다.

ASL의 "처음 보는 수어자 65/66"과 같은 방식이다. 인식기는 학습이 없고 정답 영상과 비교만 하므로,
시험할 영상이 정답에 남아 있으면 자기 자신과 비교하게 되어 점수가 부풀려진다. 그래서:
    - AI-Hub 정답은 수어자(REAL01 ~ REAL18)별로 묶는다.
    - 직접 찍은 정답(references/kr_<word>/OWN_*.json)은 같은 사람이 연달아 찍은 영상끼리 묶는다.
      source(원본 영상 이름 <word>_<class>_<YYYYmmdd>_<HHMMSS>)의 시각이 SESSION_GAP_MIN분 넘게 벌어지면
      다른 회차로 본다. references/signers.json 이 있으면 그 이름이 우선이다 (같은 사람의 여러 회차를 한 명으로).
          {"20261214_154": "미현", "20261214_152": "민아"}   # source 날짜_시각의 앞부분 -> 이름 (가장 긴 것이 이김)
    - 한 묶음을 뺄 때는 단어별 기준 거리(ratio의 분모)와 준비·마무리 거절 자료도 그 묶음 없이 다시 계산한다.
정답 판정은 앱과 같다: "인식됨"이면서 단어가 맞아야 정답. 인식 불가는 틀린 것으로 센다.

사용법 (AI-Hub 정답 키포인트 output/keypoints/kr_* 가 있는 PC에서):
    .venv\\Scripts\\python.exe tools\\ksl\\evaluate_recognizer.py
    .venv\\Scripts\\python.exe tools\\ksl\\evaluate_recognizer.py --examples
        # 추가로: output/example_evaluate/keypoint/<word>/normal/*.json 중 정답으로 쓰지 않은 영상도 인식
        # (이 영상을 찍은 사람의 다른 영상이 정답에 있을 수 있어서, 처음 보는 사람 기준보다 후하게 나온다)
결과: 화면 + output/ksl_eval/loso.csv (영상 한 줄씩)
"""
import argparse
import csv
import json
import sys
import time
import numpy as np
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import recognize_dtw as R  # noqa: E402

OUT = R.ROOT / "output" / "ksl_eval"
SIGNERS_FILE = R.OWN_REF_ROOT / "signers.json"
SESSION_GAP_MIN = 10


def _source_time(source):
    """'hello_normal_20261214_154038' -> datetime, 없거나 형식이 다르면 None."""
    try:
        return datetime.strptime("_".join(str(source).split("_")[-2:]), "%Y%m%d_%H%M%S")
    except ValueError:
        return None


def own_sessions(templates, gap_min=SESSION_GAP_MIN, names=None):
    """직접 찍은 정답 이름 -> 묶음 이름. names(signers.json)에 맞는 것은 그 이름, 나머지는 시각으로 회차를 나눈다."""
    names = names or {}
    out, timed = {}, []
    for t in templates:
        stamp = "_".join(str(t.get("source", "")).split("_")[-2:])
        hit = max((k for k in names if stamp.startswith(k)), key=len, default=None)
        if hit is not None:
            out[t["name"]] = f"OWN:{names[hit]}"
        else:
            timed.append((_source_time(t.get("source")), t["name"]))
    timed.sort(key=lambda x: (x[0] is None, x[0] or datetime.min))
    session, prev = 0, None
    for when, name in timed:
        if when is None:
            out[name] = f"OWN:{name}"                    # 시각을 모르면 혼자 한 묶음
            continue
        if prev is not None and (when - prev).total_seconds() > gap_min * 60:
            session += 1
        prev = when
        out[name] = f"OWN:{when:%m%d}-{session + 1}"
    return out


def signer_of(template, own):
    """NIA_SL_..._REAL01_F -> 'REAL01', 수어자 번호를 붙인 직접 촬영(OWN_..._REAL19_F) -> 'REAL19',
    번호 없는 직접 촬영 -> own_sessions 결과."""
    if template["name"].startswith("OWN_") and template["name"].split("_")[-2].startswith("REAL"):
        return template["name"].split("_")[-2]
    if template["name"] in own:
        return own[template["name"]]
    return template["name"].split("_")[-2]


def folds(templates, background, weights, words, signer):
    """평가할 수어자의 정답과 준비·마무리 예시를 모두 제외하고 기준 거리를 다시 계산한다."""
    for group in sorted({signer(t) for t in templates + background}):
        rec = R.DTWRecognizer(templates=[t for t in templates if signer(t) != group],
                              background_templates=[b for b in background if signer(b) != group],
                              weights=weights, weights_file=None, words=words)
        yield group, rec


def leave_one_out(templates, background, weights, words, signer):
    rows = []
    for group, rec in folds(templates, background, weights, words, signer):
        for t in (t for t in templates if signer(t) == group):
            rows.append((t, group, rec.predict_sequence(t["seq"])))
    return rows


def _ok(truth, r):
    return bool(r["recognized"] and r["label"] == truth)


def report(rows, words):
    ok = [_ok(t["word"], r) for t, _, r in rows]
    candidates = sum(t["word"] == r["label"] for t, _, r in rows)
    print(f"Top-1: {candidates}/{len(rows)} = {candidates / len(rows):.1%}")
    print(f"\n전체: {sum(ok)}/{len(ok)} = {sum(ok) / len(ok):.1%}  (인식됨 + 단어 맞음만 정답)")
    print("단어별: " + " · ".join(f"{w} {sum(o for (t, _, _), o in zip(rows, ok) if t['word'] == w)}"
                                f"/{sum(1 for t, _, _ in rows if t['word'] == w)}" for w in words))
    groups = sorted({g for _, g, _ in rows})
    print("묶음별: " + " · ".join(f"{g} {sum(o for (_, gg, _), o in zip(rows, ok) if gg == g)}"
                                f"/{sum(1 for _, gg, _ in rows if gg == g)}" for g in groups))
    cols = list(words) + ["인식불가"]
    print("\n          " + " ".join(f"{c:>8s}" for c in cols) + "   (행 = 정답, 열 = 결과)")
    for w in words:
        cnt = {c: 0 for c in cols}
        for t, _, r in rows:
            if t["word"] == w:
                cnt[r["label"] if r["recognized"] and r["label"] in cnt else "인식불가"] += 1
        print(f"  {w:7s} " + " ".join(f"{cnt[c]:8d}" for c in cols))
    for (t, g, r), o in zip(rows, ok):
        if not o:
            why = r["label"] if r["recognized"] else f"인식 불가({r.get('reason') or 'ratio/margin'}, 가장 가까움 {r['label']})"
            print(f"   틀림 [{g}] {t['name']}  {t['word']} -> {why}  ratio {r['ratio']} margin {r['margin']}")
    return ok


def save(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["group", "name", "word", "result", "recognized", "correct", "ratio", "margin", "reason"])
        for t, g, r in rows:
            w.writerow([g, t["name"], t["word"], r["label"], r["recognized"], _ok(t["word"], r),
                        r["ratio"], r["margin"], r.get("reason")])
    print(f"\n저장: {path}")


def examples(templates, words):
    """정답으로 쓰지 않은 촬영 예제 normal 영상 인식 (전체 정답 사용)."""
    used = {t.get("source") for t in templates}
    files = sorted(p for w in words for p in (R.EXAMPLE_ROOT / w / "normal").glob("*.json") if p.stem not in used)
    if not files:
        print(f"\n정답으로 쓰지 않은 normal 예제가 없습니다: {R.EXAMPLE_ROOT}")
        return
    rec = R.DTWRecognizer(words=words)
    ok = []
    for p in files:
        truth = p.parts[-3]
        r = rec.predict_keypoints(R.ew.read_record(p))
        ok.append(_ok(truth, r))
        if not ok[-1]:
            print(f"   틀림 {p.stem}: {truth} -> {r['label'] if r['recognized'] else '인식 불가'}")
    print(f"\n정답에 안 쓴 촬영 예제 normal: {sum(ok)}/{len(ok)} = {sum(ok) / len(ok):.1%}"
          "  (찍은 사람의 다른 영상이 정답에 있을 수 있음)")


def compare_background(rec, seq):
    bank = rec.background_templates
    try:
        rec.background_templates = []
        before = rec.predict_sequence(seq)
    finally:
        rec.background_templates = bank
    start = time.perf_counter()
    after = rec.predict_sequence(seq)
    return {'before': before, 'after': after, 'after_seconds': time.perf_counter() - start}


def check_background(templates, background, weights, words, signer):
    rows = []
    for person, fold in folds(templates, background, weights, words, signer):
        for group, samples in (('reference', templates), ('background', background)):
            for template in samples:
                if signer(template) != person:
                    continue
                rows.append({'group': group, 'truth': template['word'] if group == 'reference' else 'background',
                             'name': template['name'], 'phase': template['phase'],
                             'range': template['range'], **compare_background(fold, template['seq'])})
        print(f'{person}: held-out sign and background checks complete', flush=True)
    rec = R.DTWRecognizer(templates, background_templates=background, weights=weights, weights_file=None, words=words)
    examples = R.ROOT / 'output/example_evaluation/normal_20261208/keypoint'
    for path in sorted(examples.glob('*/normal/*.json')):
        word = path.parts[-3]
        if word not in R.WORDS:
            continue
        record = R.ew.read_record(path)
        bounds = R.ew.captured_attempt_range(record, R.ew.SIGN_PROFILES[word][0])
        rows.append({'group': 'captured_normal', 'truth': word, 'name': path.stem,
                     **compare_background(rec, R.sequence(record, bounds))})
    lines = ['# 준비·마무리 구간 거절 비교', '',
             '앞뒤 구간은 원본 동작 구간 밖만 사용합니다. 조정된 평가 구간과 원본 구간 사이의 동작은 거절 예시에 넣지 않습니다.',
             '기준 자료는 같은 수어자를 학습·거절 예시에서 모두 제외한 뒤 확인했습니다. 촬영 정상 자료는 별도 참고입니다.', '',
             '| 자료 | 개수 | 변경 전 올바른 승인 | 변경 후 올바른 승인 | 변경 전 잘못 승인 | 변경 후 잘못 승인 |',
             '|---|---:|---:|---:|---:|---:|']
    names = {'reference': '기준 동작 (수어자 제외)', 'background': '준비·마무리 (수어자 제외)',
             'captured_normal': '기존 촬영 정상 예시'}
    for group, name in names.items():
        subset = [r for r in rows if r['group'] == group]
        values = []
        for key in ('before', 'after'):
            correct = sum(r[key]['recognized'] and r[key]['label'] == r['truth'] for r in subset)
            wrong = sum(r[key]['recognized'] and r[key]['label'] != r['truth'] for r in subset)
            values.append((correct, wrong))
        lines.append(f'| {name} | {len(subset)} | {values[0][0]} | {values[1][0]} | {values[0][1]} | {values[1][1]} |')
    lines += ['', '원본 앞뒤에는 준비·복귀 동작이 섞여 있어 순수 무동작 클래스와 같지는 않습니다.',
              '이 결과는 무관한 손동작 전체의 오승인율을 보장하지 않습니다. 새로운 사람의 실제 비수어 자료로 추가 확인해야 합니다.']
    out = R.ROOT / 'output/check/background_rejection'
    out.mkdir(parents=True, exist_ok=True)
    report = {'background_templates': [{k: v for k, v in t.items() if k != 'seq'} for t in rec.background_templates],
              'rule': 'Reject if background distance <= best-word distance using the best-word feature weights.',
              'rows': rows}
    (out / 'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    (out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)


def _confusion(rows):
    m = np.zeros((len(R.WORDS), len(R.WORDS)), int)
    for truth, r in rows:
        if r["label"]:
            m[R.WORDS.index(truth), R.WORDS.index(r["label"])] += 1
    print("          " + " ".join(f"{w:>6s}" for w in R.WORDS) + "   (행 = 정답, 열 = 인식)")
    for w, row in zip(R.WORDS, m):
        print(f"  {w:7s} " + " ".join(f"{v:6d}" for v in row))


def _report(title, rows):
    ok = [r["label"] == truth for truth, r in rows]
    acc = sum(ok) / len(ok)
    acc_rec = [o for o, (_, r) in zip(ok, rows) if r["recognized"]]
    print(f"\n{title}: {sum(ok)}/{len(ok)} = {acc:.1%}  "
          f"(인식 불가 {len(rows) - len(acc_rec)}개, 나머지 중 정답 {sum(acc_rec)}/{len(acc_rec)})")
    _confusion(rows)
    return ok


def all_examples(templates, background, weights, words):
    rec = R.DTWRecognizer(templates, background_templates=background, weights=weights, weights_file=None, words=words)
    files = sorted(p for p in R.EXAMPLE_ROOT.glob("*/*/*.json") if p.parts[-3] in R.WORDS)
    if not files:
        print(f"\n촬영 예제 키포인트가 없습니다: {R.EXAMPLE_ROOT} (evaluate_examples.py를 먼저 실행)")
        return
    rows, by_class = [], {}
    for p in files:
        word, cls = p.parts[-3], p.parts[-2]
        r = rec.predict_keypoints(R.ew.read_record(p), exclude=lambda u, s=p.stem: u.get("source") == s)  # not itself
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
    print(f"  ratio 중앙값: 맞음 {np.median(d_ok) if d_ok else np.nan:.3f}" + (f" / 틀림 {np.median(d_bad):.3f}" if d_bad else "")
          + f"   margin 중앙값: 맞음 {np.median(m_ok) if m_ok else np.nan:.3f}" + (f" / 틀림 {np.median(m_bad):.3f}" if m_bad else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--background", action="store_true", help="준비·마무리 동작 거절 적용 전후 비교")
    modes.add_argument("--all-examples", action="store_true", help="모든 촬영 예제 유형도 평가")
    modes.add_argument("--examples", action="store_true", help="정답에 안 쓴 촬영 예제 normal도 인식")
    ap.add_argument("--gap", type=float, default=SESSION_GAP_MIN, help="직접 촬영 회차를 나누는 간격(분)")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    words = R.WORDS
    templates = R.load_templates(words)
    background = R.load_templates(words, background=True)
    weights = R.load_weights()
    names = json.loads(SIGNERS_FILE.read_text(encoding="utf-8")) if SIGNERS_FILE.exists() else {}
    own = own_sessions([t for t in templates if t["name"].startswith("OWN_")], args.gap, names)
    signer = lambda t: signer_of(t, own)  # noqa: E731

    print(f"정답 {len(templates)}개, 묶음: " + ", ".join(
        f"{g}({sum(1 for t in templates if signer(t) == g)})" for g in sorted({signer(t) for t in templates})))
    if args.background:
        check_background(templates, background, weights, words, signer)
        return
    rows = leave_one_out(templates, background, weights, words, signer)
    report(rows, words)
    save(rows, OUT / "loso.csv")
    if args.all_examples:
        all_examples(templates, background, weights, words)
    elif args.examples:
        examples(templates, words)


if __name__ == "__main__":
    main()
