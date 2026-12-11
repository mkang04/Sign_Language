"""원본 동작 전후를 거절 예시로 썼을 때 승인 변화를 비교합니다.

실행: .venv/Scripts/python.exe tools/ksl/check_background.py
정답/거절 예시는 수어자 한 명씩 제외하고 확인하며, 촬영 정상 예시는 별도 참고입니다.
출력: output/check/background_rejection/{results.json,summary.md}
"""

import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recognize_dtw as rd


def compare(rec, seq):
    bank = rec.background_templates
    try:
        rec.background_templates = []
        before = rec.predict_sequence(seq)
    finally:
        rec.background_templates = bank
    start = time.perf_counter()
    after = rec.predict_sequence(seq)
    return {'before': before, 'after': after, 'after_seconds': time.perf_counter() - start}


def main():
    rec = rd.DTWRecognizer()
    rows = []
    signer = lambda template: template['name'].split('_')[-2]
    for person in sorted({signer(t) for t in rec.templates}):
        train = [t for t in rec.templates if signer(t) != person]
        background = [t for t in rec.background_templates if signer(t) != person]
        fold = rd.DTWRecognizer(train, background_templates=background, weights=rec.weights, weights_file=None)
        for group, templates in (('reference', rec.templates), ('background', rec.background_templates)):
            for template in templates:
                if signer(template) != person:
                    continue
                rows.append({'group': group, 'truth': template['word'] if group == 'reference' else 'background',
                             'name': template['name'], 'phase': template['phase'],
                             'range': template['range'], **compare(fold, template['seq'])})
        print(f'{person}: held-out sign and background checks complete', flush=True)
    examples = rd.ROOT / 'output/example_evaluation/normal_20261208/keypoint'
    for path in sorted(examples.glob('*/normal/*.json')):
        word = path.parts[-3]
        if word not in rd.WORDS:
            continue
        record = rd.ew.read_record(path)
        bounds = rd.ew.captured_attempt_range(record, rd.ew.SIGN_PROFILES[word][0])
        rows.append({'group': 'captured_normal', 'truth': word, 'name': path.stem,
                     **compare(rec, rd.sequence(record, bounds))})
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
    out = rd.ROOT / 'output/check/background_rejection'
    out.mkdir(parents=True, exist_ok=True)
    report = {'background_templates': [{k: v for k, v in t.items() if k != 'seq'} for t in rec.background_templates],
              'rule': 'Reject if background distance <= best-word distance using the best-word feature weights.',
              'rows': rows}
    (out / 'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    (out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
