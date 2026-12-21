"""Try weak stabilization on all reviewed KSL hands; originals/production stay unchanged.

Run: .venv/Scripts/python.exe tools/experiments/trial_joint_stabilization.py
Outputs: output/check/joint_stabilization/ (copies, before/after MP4s, scores).
"""
from copy import deepcopy
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.ksl import recognize_dtw as rd, render_face_review as rv
from tools.experiments.augment_keypoints import load_reference
from tools.experiments.augmentation_review import load_case
from tools.experiments.run_augmentation_experiments import assess,NAMES
from tools.ksl.phrase_order import PhraseOrder
from tools.experiments.stabilize_joints import stabilize,STRENGTH,MAX_CORRECTION,MIN_RESIDUAL

OUT=ROOT/'output/check/joint_stabilization'


def crop(record,bounds):
    return {**record,'frames':list(rd.ew.frames_in_range(record,bounds)[2])}


def template_path(template):
    word=template['word']
    if template['name'].startswith('OWN_'):
        return rd.OWN_REF_ROOT/('kr_'+word)/(template['name']+'.json')
    folder=rd.PART_WORDS[word][0] if word in rd.PART_WORDS else word
    return rd.REF_ROOT/('kr_'+folder)/(template['name']+'.json')


def corrected_bank(bank):
    out=[]
    records={}
    for t in bank:
        path=template_path(t)
        if path not in records: records[path]=rd.ew.read_record(path)
        fixed,_=stabilize(crop(records[path],t['range']))
        out.append({**t,'seq':rd.sequence(fixed)})
    return out


def comparison_video(before,after,path,hand='right'):
    """One fixed hand crop; no frame-by-frame zoom that could conceal jitter."""
    part=hand+'_hand'
    box=rv.extent(p for rec in (before,after) for f in rec['frames'] for p in f.get(part,[]) or [] if p is not None)
    width,height=480,480
    path.parent.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),before.get('fps') or 30,(width*2,height))
    if not writer.isOpened(): raise OSError(path)
    try:
        for a,b in zip(before['frames'],after['frames']):
            tiles=[]
            for frame,title in ((a,'보정 전'),(b,'약한 보정')):
                img=rv.draw_scene(frame,(width,height),box,parts=(part,))
                number=frame.get('source_frame',frame['frame'])
                tiles.append(rv.caption(img,[((8,8),f'{title} / 원본 f{number}')]))
            writer.write(np.hstack(tiles))
    finally:
        writer.release()
    cap=cv2.VideoCapture(str(path))
    ok,_=cap.read()
    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if not ok or count != len(before['frames']): raise OSError(f'Video verification failed: {path}')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    positives=rd.load_templates(rd.KSL_WORDS)
    negatives=rd.load_templates(rd.KSL_WORDS,background=True)
    fixed_positives=corrected_bank(positives)
    fixed_negatives=corrected_bank(negatives)
    weights=rd.load_weights(rd.WEIGHTS_FILE)
    models={}
    def model_pair(word,signer):
        vocabulary=rd.WORDS+((word,) if word not in rd.WORDS else ())
        key=(vocabulary,signer)
        if key not in models:
            pair=[]
            for bank,bg,fixed in ((positives,negatives,False),(fixed_positives,fixed_negatives,True)):
                refs=[t for t in bank if t['word'] in vocabulary and signer not in t['name']]
                rest=[t for t in bg if t['word'] in vocabulary and signer not in t['name']]
                model=rd.DTWRecognizer(templates=refs,background_templates=rest,words=vocabulary,weights=weights,weights_file=None)
                if fixed and word=='what_name':
                    rule=PhraseOrder(refs,rd)
                    for t in rule.templates:
                        record=rd.ew.read_record(template_path(t))
                        t['parts']=[rd.sequence(stabilize(crop(record,bounds))[0]) for bounds in t['part_ranges']]
                    model._phrase_order=rule
                pair.append(model)
            models[key]=pair
        return models[key]

    report={'mode':'offline trial only; production unchanged','originals':[],'cases':[]}
    all_changes=[]
    def compare(record,word,signer,label):
        fixed,diagnostics=stabilize(record)
        raw_model,fixed_model=model_pair(word,signer)
        raw_score=assess(raw_model,record,word)
        fixed_score=assess(fixed_model,fixed,word)
        row={'label':label,'word':word,'signer':signer,'before':raw_score,'after':fixed_score,**diagnostics}
        all_changes.extend(diagnostics['changes'])
        path=OUT/'keypoints'/(label+'.json')
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps({**fixed,'stabilization':{'strength':STRENGTH,'max_hand_fraction':MAX_CORRECTION,
                                                         'minimum_hand_fraction':MIN_RESIDUAL,'trial_only':True}},ensure_ascii=False,allow_nan=False),encoding='utf-8')
        for hand in ('right','left') if word=='hello' else ('right',):
            name=label+'_'+hand+'.mp4'
            comparison_video(record,fixed,OUT/'videos'/name,hand)
        print(label,'adjusted=',diagnostics['changed_points'],'pass=',raw_score['최종통과'],'->',fixed_score['최종통과'],flush=True)
        return row
    for word in rd.KSL_WORDS:
        for i in range(1,6):
            signer=f'REAL{i:02}'
            record,_,_,_=load_reference(word,signer)
            report['originals'].append(compare(record,word,signer,word+'_'+signer))
            (OUT/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    batch=json.loads((ROOT/'output/check/augmentation_order_review/results.json').read_text(encoding='utf-8'))
    for case in (378,658,683,743,1020):
        _,record,row=load_case(batch,case)
        report['cases'].append({'case':case,**compare(record,row['단어'],row['수어자'],'case_'+str(case))})
    changes=[r for r in report['originals'] if r['before']['최종통과'] != r['after']['최종통과']]
    report['original_verdict_changes']=[r['label'] for r in changes]
    report['total_changed_points']=len(all_changes)
    report['max_correction_pixels']=max((c['correction_pixels'] for c in all_changes),default=0)
    report['case_658_thumb_changes']=[c for row in report['originals'] if row['label']=='yes_REAL04'
                                      for c in row['changes'] if c['hand']=='right' and c['joint'] in (1,2,3,4)]
    (OUT/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    lines=['# 손 관절 약한 보정 시험','',
           '원본·정답 템플릿·실시간 앱은 변경하지 않았습니다. 보정 사본과 시험용 보정 템플릿끼리 비교했습니다.',
           '양손 21점에서 방향이 급반전한 점만 잔차의 25% 보정하고 손 크기의 6%로 최대 이동을 제한했습니다.',
           '손 크기의 8%보다 작은 잔차는 보정하지 않습니다. 이는 생체적 관절 제약이나 검출 신뢰도 추정이 아닙니다.',
           '누락·시작/끝 프레임은 유지합니다. 실제 손가락 움직임도 보정될 수 있어 영상 확인이 필요합니다.', '',
           f"평가 원본 35개, 최종 판정 변경 {len(changes)}개: {report['original_verdict_changes']}",
           f"원본 및 5개 검토 사례의 보정 좌표 {len(all_changes)}개, 최대 보정 {report['max_correction_pixels']:.2f}px.", '',
           '|자료|보정 좌표 수|보정 전|보정 후|','|---|---:|---|---|']
    for row in report['originals']+report['cases']:
        lines.append(f"|{row['label']}|{row['changed_points']}|{'통과' if row['before']['최종통과'] else '거절'}|{'통과' if row['after']['최종통과'] else '거절'}|")
    lines+=['','먼저 videos/yes_REAL04_right.mp4에서 엄지를 확인하세요. 왼쪽 보정 전 / 오른쪽 약한 보정입니다.',
            '378·683은 사용자가 거절해야 한다고 확인한 사례입니다. 이번 보정은 그 오승인을 해결하는 기능이 아닙니다.',
            '예측 결과는 새 촬영 검증이 아니며, 검출 점이 여러 프레임 계속 틀리거나 누락되면 이 보정은 복구하지 않습니다.']
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Saved:',OUT,flush=True)


if __name__=='__main__': main()
