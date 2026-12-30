"""Run all KSL augmentation experiments without a notebook.

python tools/experiments/run_augmentation_experiments.py
Original references and production rules are never changed. Results are synthetic probes,
not measured recognition accuracy on new recordings or human-verified sign correctness.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.ksl import recognize_dtw as rd, sign_feedback as fb
from tools.experiments.augment_keypoints import augment, load_reference

NAMES = {'hello': '안녕하세요', 'no': '아니', 'what': '무엇', 'yes': '맞다',
         'you': '당신', 'what_name': '이름 무엇', 'name': '이름'}
PURPOSES = ('속도', '검출', '전체', '높이', '손모양', '구간')


def cases(word, seed):
    """Explicit sweeps plus reproducible random detection/pose probes."""
    out = []
    def add(kind, value, intent='유지', **options):
        out.append(dict(kind=kind, value=float(value), intent=intent, options=options,
                        seed=int(seed + len(out)), excluded=bool(kind=='손모양' and abs(value)>20)))
    for value in (.5, .75, 1.25, 1.5):
        add('속도', value)
    add('속도', 1, middle_speed=1.5)
    for noise in (.005, .015):
        for _ in range(2):
            add('검출', noise, dropout=0)
    for dropout in (.05, .2):
        for _ in range(2):
            add('검출', 0, dropout=dropout)
    add('전체', .75, translation=(0, 0))
    add('전체', 1.25, translation=(0, 0))
    add('전체', 1, translation=(-.4, .3))
    for angle in (-80, -40, -20, 20, 40, 80):
        add('높이', angle, '경계탐색')
    rng = np.random.default_rng(seed)
    for angle in rng.uniform(-60, 60, 2):
        add('높이', angle, '경계탐색')
    for angle in (-60, -30, 30, 60):
        add('손모양', angle, '거절탐색', fingers=(5,))
    for angle in rng.uniform(-70, 70, 2):
        add('손모양', angle, '거절탐색', fingers=(5,))
    for action in ('앞제거', '뒤제거'):
        for value in (.25, .5):
            add('구간', value, '거절탐색', action=action)
    add('구간', 0, '거절탐색', action='역순')
    if word == 'what_name':
        add('구간', 0, '거절탐색', action='이름만')
        add('구간', 0, '거절탐색', action='무엇만')
    return out


def mask_metrics(record, word):
    if word in fb.CHEST_BOX_WORDS:                       # 이름: 프레임 수가 아니라 비율로 통과
        box, total = fb.chest_box(record), len(record['frames'])
        share = fb.share_in_box(record, box, 'right') if box else None
        seen = sum(bool(f.get('right_hand')) for f in record['frames'])
        return {'종류': '왼쪽 가슴', '내부프레임': {'right': round(share * seen)} if box else {}, '전체프레임': total,
                '통과': share >= fb.CHEST_BOX_SHARE if box else None}
    hands = ('left', 'right') if word in ('hello', 'no') else ('right',)
    if word in fb.CHEST_BAND_WORDS:
        band = fb.chest_band(record)
        box = [-float('inf'), band[0], float('inf'), band[1]] if band else None
        index = 0
    elif word in fb.FACE_BOX_WORDS:
        box, index = fb.face_box(record), fb.INDEX_TIP
    else:
        return {'종류': '마스크 미적용', '내부프레임': {}, '통과': None}
    counts = {h: fb.frames_in_box(record, box, h, index) for h in hands} if box else {}
    return {'종류': '가슴' if index == 0 else '얼굴', '내부프레임': counts,
            '전체프레임': len(record['frames']),
            '통과': all(n >= fb.BOX_MIN_FRAMES for n in counts.values()) if counts else None}


def assess(model, record, word):
    prediction = model.predict_keypoints(record, trimmed=True)
    feedback = fb.check(model, record, word)
    return {'인식단어': prediction['label'], '인식통과': prediction['recognized'],
            '최종통과': bool(prediction['recognized'] and prediction['label'] == word
                             and (feedback is None or feedback['passed'])),
            '자세통과': feedback['passed'] if feedback is not None else None,
            '자세이유': feedback['issues'] if feedback else [],
            '거리비율': prediction.get('ratio'), '단어간격': prediction.get('margin'),
            '거절이유': prediction.get('reason'), '순서검사':prediction.get('order'),
            '필수동작검사':prediction.get('required_motion'), '마스크': mask_metrics(record, word)}


def transform(record, full, word, spec):
    options = dict(spec['options'])
    if options.get('action') == '무엇만':
        bounds = rd.ew.annotated_morpheme_range(full, 1, pad=0)
        result = deepcopy(record)
        result['frames'] = [f for f in result['frames'] if bounds[0] <= f['source_frame'] <= bounds[1]]
        if len(result['frames']) < 2:
            raise ValueError('무엇 구간이 2프레임 미만입니다.')
        for i, frame in enumerate(result['frames']):
            frame['frame'] = i
        return result
    return augment(record, spec['kind'], spec['value'], spec['seed'], word=word,
                   full_record=full, hands=('left', 'right') if word == 'hello' else ('right',), **options)


def summarize(report):
    rows = [r for r in report['사례'] if not r.get('excluded')]
    lines = ['# 한국수어 증강 실험 결과', '',
             '선택한 REAL 수어자를 정답·거절 템플릿에서 제외하고 다른 REAL 수어자 및 현재 등록된 추가 기준으로 비교했습니다.',
             '등록된 별도 촬영 기준의 인물 식별자는 없으므로, 이 결과를 완전한 사람 독립 검증 정확도로 해석하지 않습니다.',
             '실시간 동작 구간 검출/GUI는 제외한, 검토된 구간의 오프라인 인식·자세 결과입니다.', '',
             '## 원본 최종 통과', '', '|단어|원본 통과|', '|---|---:|']
    for word in report['설정']['words']:
        group = [b for b in report['원본'] if b['단어'] == word and not b.get('excluded')]
        lines.append(f"|{NAMES[word]}|{sum(b['최종통과'] for b in group)}/{len(group)}|")
    lines += ['', '**아니의 자료 차이:** 현재 앱은 별도 촬영한 양손 아니만 정답으로 사용합니다. 이 시험의 NIA REAL01~05는 한손 아니여서, 양손 기준의 정상 유지 시험으로 해석할 수 없습니다. 해당 원본의 거절은 증강 오류와 구분해야 합니다.']
    if 'what_name' in report['설정']['words']:
        normal=[b for b in report['원본'] if b['단어']=='what_name' and not b.get('excluded')]
        lines += ['', '## 이름 무엇 순서 검증', '',
                  f"정상 원본 최종 통과: {sum(b['최종통과'] for b in normal)}/{len(normal)}.", '',
                  '|입력|목표 문구로 승인|', '|---|---:|']
        for action in ('역순','이름만','무엇만'):
            group=[r for r in rows if r['단어']=='what_name' and r['options'].get('action')==action]
            lines.append(f"|{action}|{sum(r['최종통과'] for r in group)}/{len(group)}|")
        lines += ['', '순서는 각 단어의 검토된 구간으로 비교합니다. 별도 촬영한 자연스러운 반대 순서까지 검증한 것은 아닙니다.']
    lines += ['', '## 목적별 결과', '',
              '유지율은 원본이 통과한 단어·수어자에서만 계산했습니다. 원본 실패 사례도 상세 JSON에 포함합니다.',
              '거절 탐색의 승인은 오승인 후보이며, 변형이 의미를 바꿨는지는 사람이 확인해야 합니다.', '',
              '|목적|전체 최종 통과|원본 통과 사례의 유지율|', '|---|---:|---:|']
    for kind in PURPOSES:
        group = [r for r in rows if r['kind'] == kind]
        valid = [r for r in group if r['원본통과'] and r['intent'] == '유지']
        keep = f"{sum(r['최종통과'] for r in valid)}/{len(valid)}" if valid else '해당 없음'
        lines.append(f"|{kind}|{sum(r['최종통과'] for r in group)}/{len(group)}|{keep}|")
    lines += ['', '## 단어별 유지 시험', '', '|단어|속도|작은 잡음·누락|전체 이동·확대|', '|---|---:|---:|---:|']
    for word in report['설정']['words']:
        counts = []
        for kind in ('속도', '검출', '전체'):
            group = [r for r in rows if r['단어'] == word and r['kind'] == kind and r['원본통과']]
            counts.append(f"{sum(r['최종통과'] for r in group)}/{len(group)}" if group else '원본 통과 없음')
        lines.append('|'+NAMES[word]+'|'+'|'.join(counts)+'|')
    outside = [r for r in rows if r['kind'] == '높이' and r['마스크']['통과'] is False]
    lines += ['', '## 마스크와 거절 탐색', '',
              f"- 높이 변형 중 마스크 실패: {len(outside)}건; 그중 최종 거절: {sum(not r['최종통과'] for r in outside)}건.",
              '- 이름 단독은 왼쪽 가슴 네모로 판정합니다. 손이 보인 프레임의 절반 이상이 네모 안에 있어야 통과합니다.',
              '- 다른 단어의 마스크는 2프레임 이상 진입하면 통과합니다. 범위 밖 프레임이 많아도 통과할 수 있습니다.',
              '- 손 모양 피드백은 비차단 항목입니다. DTW 인식이 유지되면 모양을 바꿔도 최종 통과할 수 있습니다.', '',
              '|거절 탐색|승인된 후보 / 전체|', '|---|---:|']
    for kind, action in [('손모양', None), ('구간', '앞제거'), ('구간', '뒤제거'),
                         ('구간', '역순'), ('구간', '이름만'), ('구간', '무엇만')]:
        group = [r for r in rows if r['kind'] == kind and (action is None or r['options'].get('action') == action)]
        lines.append(f"|{action or kind}|{sum(r['최종통과'] for r in group)}/{len(group)}|")
    lines += ['', '## 실행 중 오류', '', f"오류 {len(report['오류'])}건. 상세 JSON의 오류 목록을 확인하세요.", '',
              '이 실험은 합격 임계값을 자동 변경하거나 증강본을 정답 템플릿에 추가하지 않습니다.',
              '작은 잡음도 실제 촬영 오류와 같다고 단정할 수 없고, 손가락 회전·구간 삭제도 모두 오답이라는 라벨은 없습니다.',
              f"손가락 20도 초과 변형 {sum(r.get('excluded',False) and r['kind']=='손모양' and abs(r['value'])>20 for r in report['사례'])}건은 생성·평가에서 제외했습니다.",
              f"품질 제외 원본에서 파생되는 {sum(r.get('exclusion_kind')=='reference_quality' for r in report['사례'])}건도 생성·평가에서 제외했습니다(위 손가락 제외와 중복 가능). 번호는 이전 전체 실험과 동일합니다.",
              f"전체 {len(report['사례'])}개 번호 중 실제 평가 {len(rows)}건입니다.",
              '20도 이하도 가능한 자세가 보장되지는 않으므로 수동 검토용입니다.',
              '검토 번호 전체와 항목별 설명은 review_numbers.md 및 review_numbers.json을 확인하세요.']
    return '\n'.join(lines) + '\n'


def review_numbers(report):
    groups = {key:[] for key in ('순서 검증 확인','정상 변형인데 실패','통과한 구간 변형',
                                '통과한 작은 손가락 변형','대부분 마스크 밖인데 통과')}
    for i,row in enumerate(report['사례']):
        if row.get('excluded') or row['단어']=='no':
            continue  # NIA 한손 아니는 현재 양손 기준의 정상 검증 자료가 아님.
        entry={'번호':i,'단어':NAMES[row['단어']],'수어자':row['수어자'],
               '변형':row['kind'],'강도':row['value'],'옵션':row['options'],
               '통과':row['최종통과'],'거절이유':row['거절이유'],'자세이유':row['자세이유']}
        if row['단어']=='what_name' and row['options'].get('action') in ('역순','이름만','무엇만'):
            groups['순서 검증 확인'].append(entry)
        if row['intent']=='유지' and row['원본통과'] and not row['최종통과']:
            groups['정상 변형인데 실패'].append(entry)
        if row['최종통과']:
            if row['kind']=='구간': groups['통과한 구간 변형'].append(entry)
            if row['kind']=='손모양': groups['통과한 작은 손가락 변형'].append(entry)
            mask=row['마스크']
            if row['kind']=='높이' and any(n/mask['전체프레임'] < .5 for n in mask.get('내부프레임',{}).values()):
                groups['대부분 마스크 밖인데 통과'].append(entry)
    lines=['# 사람이 확인할 증강 사례 번호', '',
           '번호는 review_augmentation_results.ipynb의 사례번호에 그대로 입력합니다. 중복 그룹은 한 번만 보아도 됩니다.',
           '극단적인 손가락 변형과 기준이 다른 NIA 한손 아니는 제외했습니다. 의심 사례이지 확정 오답 라벨은 아닙니다.', '']
    for title,entries in groups.items():
        lines += ['## '+title,'',f'{len(entries)}건: '+', '.join(str(e['번호']) for e in entries),'',
                  '|번호|단어|수어자|변형|강도|옵션|최종|','|---:|---|---|---|---:|---|---|']
        for e in entries:
            lines.append(f"|{e['번호']}|{e['단어']}|{e['수어자']}|{e['변형']}|{e['강도']:.3g}|{e['옵션']}|{'통과' if e['통과'] else '거절'}|")
        lines.append('')
    return groups,'\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--words', nargs='+', choices=rd.KSL_WORDS, default=list(rd.KSL_WORDS))
    parser.add_argument('--signers', nargs='+', choices=[f'REAL{i:02}' for i in range(1, 6)],
                        default=[f'REAL{i:02}' for i in range(1, 6)])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=ROOT/'output/check/augmentation_batch')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    positive_bank = rd.load_templates(rd.KSL_WORDS)
    background_bank = rd.load_templates(rd.KSL_WORDS, background=True)
    weights = rd.load_weights(rd.WEIGHTS_FILE)
    report = {'설정': {'words': args.words, 'signers': args.signers, 'seed': args.seed,
                    '가중치': weights, 'max_ratio': rd.MAX_RATIO, 'min_margin': rd.MIN_MARGIN,
                     'reference_exclusions':[list(x) for x in sorted(rd.EXCLUDED_REFERENCES)],
                     '원본해시': {}, '원본동작라벨해시': {}}, '원본': [], '사례': [], '오류': []}
    models = {}
    for word in args.words:
        vocabulary = rd.WORDS + ((word,) if word not in rd.WORDS else ())
        for signer in args.signers:
            key = (vocabulary, signer)
            if key not in models:
                positives = [t for t in positive_bank if t['word'] in vocabulary and signer not in t['name']]
                negatives = [t for t in background_bank if t['word'] in vocabulary and signer not in t['name']]
                models[key] = rd.DTWRecognizer(templates=positives, background_templates=negatives,
                                               words=vocabulary, weights=weights, weights_file=None)
            model = models[key]
            record, full, path, bounds = load_reference(word, signer)
            report['설정']['원본해시'][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
            src = Path(full['source'])
            annotation = ROOT/'data/morpheme'/Path(*src.parts[2:]).with_name(src.name+'_morpheme.json')
            report['설정']['원본동작라벨해시'][str(annotation.relative_to(ROOT))] = hashlib.sha256(annotation.read_bytes()).hexdigest()
            source_excluded=(word,path.stem) in rd.EXCLUDED_REFERENCES
            baseline = ({'excluded':True,'최종통과':None,'제외이유':'정답 품질 제외 자료'}
                        if source_excluded else assess(model, record, word))
            report['원본'].append({'단어': word, '수어자': signer, '평가구간': bounds, **baseline})
            specs = cases(word, args.seed + rd.KSL_WORDS.index(word)*10000 + int(signer[-2:])*100)
            for spec in specs:
                if source_excluded or spec.get('excluded'):
                    report['사례'].append({'단어':word,'수어자':signer,'원본통과':baseline['최종통과'],
                                           '평가구간':bounds,**spec,'excluded':True,
                                           'exclusion_kind':'reference_quality' if source_excluded else 'extreme_fingers',
                                           '제외이유':'맞다 REAL05: 정답 품질 제외 자료' if source_excluded else '손가락 20도 초과: 비현실적 변형 위험'})
                    continue
                try:
                    altered = transform(record, full, word, spec)
                    result = assess(model, altered, word)
                    report['사례'].append({'단어': word, '수어자': signer, '원본통과': baseline['최종통과'],
                                           '평가구간': bounds, **spec, **result})
                except (ValueError, IndexError) as exc:
                    report['오류'].append({'단어': word, '수어자': signer, **spec, '오류': str(exc)})
            (args.output/'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
            print(f"{word}/{signer}: baseline={baseline['최종통과']}; cases={len(report['사례'])}; errors={len(report['오류'])}", flush=True)
    (args.output/'summary.md').write_text(summarize(report), encoding='utf-8')
    groups,notes=review_numbers(report)
    (args.output/'review_numbers.md').write_text(notes,encoding='utf-8')
    (args.output/'review_numbers.json').write_text(json.dumps(groups,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Saved:', args.output, flush=True)
    if report['오류']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
