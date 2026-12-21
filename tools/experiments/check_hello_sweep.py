"""Re-evaluate hello only, preserving the full batch's case IDs and prior results."""
import argparse
import json
import sys
from pathlib import Path
from copy import deepcopy
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.ksl import recognize_dtw as rd
from tools.experiments.run_augmentation_experiments import assess, summarize, review_numbers
from tools.experiments.augmentation_review import load_case
from tools.experiments.augment_keypoints import load_reference


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=rd.ROOT/'output/check/augmentation_without_yes_REAL05/results.json')
    p.add_argument('--output',type=Path,default=rd.ROOT/'output/check/augmentation_hello_sweep')
    args=p.parse_args()
    old=json.loads(args.input.read_text(encoding='utf-8-sig'))
    report=deepcopy(old)
    report['설정']['재평가']={'단어':'hello','이전결과':str(args.input),
                            '설명':'hello만 새 인식기로 재평가; 다른 단어의 기존 결과 보존'}
    positive=rd.load_templates(rd.KSL_WORDS)
    negative=rd.load_templates(rd.KSL_WORDS,background=True)
    changes=[]
    for signer in old['설정']['signers']:
        model=rd.DTWRecognizer(templates=[t for t in positive if t['word'] in rd.WORDS and signer not in t['name']],
                              background_templates=[t for t in negative if t['word'] in rd.WORDS and signer not in t['name']],
                              words=rd.WORDS,weights=old['설정']['가중치'],weights_file=None)
        record,full,_,_=load_reference('hello',signer)
        baseline=assess(model,record,'hello')
        for row in report['원본']:
            if row['단어']=='hello' and row['수어자']==signer:
                row.update(baseline)
        for i,row in enumerate(report['사례']):
            if row['단어']!='hello' or row['수어자']!=signer or row.get('excluded'):
                continue
            # Check input hashes/ranges as well as reconstructing the exact saved case.
            _,changed,_=load_case(old,i)
            row.update(assess(model,changed,'hello'))
            row['원본통과']=baseline['최종통과']
            if row['최종통과']!=old['사례'][i]['최종통과']:
                changes.append({'번호':i,'변형':row['kind'],'옵션':row['options'],'강도':row['value'],
                                '이전':old['사례'][i]['최종통과'],'현재':row['최종통과'],
                                '필수동작검사':row['필수동작검사']})
        print(signer,'baseline',baseline['최종통과'],flush=True)
    assert not report['사례'][31]['최종통과'], '31 must be rejected'
    assert report['사례'][32]['최종통과']==old['사례'][32]['최종통과'], '32 changed'
    assert all(a==b for a,b in zip(old['사례'],report['사례']) if a['단어']!='hello')
    args.output.mkdir(parents=True,exist_ok=True)
    def save(name,value):
        (args.output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    save('results.json',report)
    save('changed_verdicts.json',changes)
    (args.output/'summary.md').write_text(summarize(report),encoding='utf-8')
    groups,notes=review_numbers(report)
    save('review_numbers.json',groups)
    (args.output/'review_numbers.md').write_text(notes,encoding='utf-8')
    lines=['# 안녕하세요 필수 훑기 검사 비교','','다른 단어는 이전 결과를 보존했습니다. 안녕하세요만 재평가했습니다.','',
           '|번호|변형|강도|이전|현재|','|---:|---|---:|---|---|']
    for c in changes:
        lines.append(f"|{c['번호']}|{c['변형']} {c['옵션']}|{c['강도']}|{c['이전']}|{c['현재']}|")
    (args.output/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Changes',json.dumps(changes,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
