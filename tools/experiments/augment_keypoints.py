"""Shared, non-destructive keypoint transformations for notebook and batch experiments.

All positions are source pixels. Only XY is transformed; missing points remain missing.
Arm/finger rotations preserve 2D bone lengths. Detection noise intentionally does not.
"""
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
from tools.ksl import recognize_dtw as rd

def shoulder(frame):
    a, b = (rd.ew.pose_point(frame, i) for i in (11,12))
    if a is None or b is None or math.dist(a,b) < 1:
        raise ValueError('어깨 기준이 없는 프레임입니다.')
    return (np.array(a)+b)/2, math.dist(a,b)

def move_point(p, fn):
    return None if p is None else [*map(float, fn(np.array(p[:2], float))), *p[2:]]

def all_points(frame, fn):
    for key in ('pose','pose_openpose','face_openpose','left_hand','right_hand'):
        if frame.get(key) is not None:
            frame[key] = [move_point(p, fn) for p in frame[key]]
    if frame.get('face_anchors'):
        frame['face_anchors'] = {k:move_point(p, fn) for k,p in frame['face_anchors'].items()}

def sync_body(frame):
    for mp, op in ((0,0),(11,5),(12,2),(13,6),(14,3),(15,7),(16,4)):
        if frame.get('pose_openpose') and frame.get('pose'):
            frame['pose_openpose'][op] = deepcopy(frame['pose'][mp])

def rotate(p, pivot, angle):
    c,s = math.cos(angle), math.sin(angle)
    return pivot + np.array([[c,-s],[s,c]]) @ (p-pivot)

def augment(original, kind, value, seed, *, hands=('right',), fingers=(5,),
            dropout=0.05, translation=(0.2, 0.1), action='뒤제거', middle_speed=1.,
            word=None, full_record=None):
    if kind not in ('속도', '검출', '전체', '높이', '손모양', '구간'):
        raise ValueError(f'Unknown augmentation: {kind}')
    if kind == '손모양' and abs(value) > 20:
        raise ValueError('20도를 넘는 손가락 변형은 비현실적 자세 위험으로 생성·평가에서 제외합니다.')
    if not math.isfinite(value) or not hands or set(hands) - {'left', 'right'} or set(fingers) - {1,5,9,13,17}:
        raise ValueError('Invalid augmentation parameters')
    if action not in ('앞제거', '뒤제거', '역순', '이름만'):
        raise ValueError('Invalid crop action')
    rng = np.random.default_rng(seed)
    record = deepcopy(original)
    fs = record['frames']
    fixed_center = np.median([shoulder(f)[0] for f in fs],axis=0)
    fixed_width = float(np.median([shoulder(f)[1] for f in fs]))
    if kind == '속도':
        if not .1 <= value <= 4 or not .1 <= middle_speed <= 4:
            raise ValueError('배속과 middle_speed는 0.1~4 범위로 설정하세요.')
        # Nearest-frame resampling: no interpolation through missing points.
        positions, t = [], 0.
        while t < len(fs):
            positions.append(min(round(t),len(fs)-1))
            t += value * (middle_speed if .33 < t/max(len(fs)-1,1) < .67 else 1.)
        record['frames'] = [deepcopy(fs[i]) for i in positions]
    elif kind == '구간':
        if action == '역순':
            record['frames'] = fs[::-1]
        elif action == '이름만':
            if word != 'what_name':
                raise ValueError('이름만 시험은 이름 무엇을 선택하세요.')
            bounds = rd.ew.annotated_morpheme_range(full_record, 0, pad=0)
            record['frames'] = [f for f in fs if bounds[0] <= f['source_frame'] <= bounds[1]]
        else:
            if not 0 <= value < .9:
                raise ValueError('제거 비율은 0 이상 0.9 미만입니다.')
            cut = int(len(fs)*value)
            record['frames'] = fs[cut:] if action == '앞제거' else fs[:len(fs)-cut]
    else:
        for frame in fs:
            center, width = shoulder(frame)
            if kind == '전체':
                if value <= 0:
                    raise ValueError('확대 배율은 양수입니다.')
                all_points(frame, lambda p: fixed_center+(p-fixed_center)*value+np.array(translation)*fixed_width)
                continue
            for h in hands:
                ids = (11,13,15) if h == 'left' else (12,14,16)
                points = frame.get(h+'_hand')
                if kind == '검출':
                    if value < 0 or not 0 <= dropout <= 1:
                        raise ValueError('잡음은 0 이상, dropout은 0~1입니다.')
                    if rng.random() < dropout:
                        frame[h+'_hand'] = None
                        frame['pose'][ids[2]] = None
                    elif points:
                        noise = rng.normal(0, value*width, (len(points), 2))
                        frame[h+'_hand'] = [move_point(p, lambda q, delta=delta:q+delta)
                                           for p, delta in zip(points, noise)]
                        # Pose and hand wrist estimates can differ: preserve their original offset.
                        frame['pose'][ids[2]] = move_point(frame['pose'][ids[2]], lambda q:q+noise[0])
                elif kind == '높이':
                    pivot = rd.ew.pose_point(frame,ids[0])
                    if pivot is None:
                        continue
                    pivot, angle = np.array(pivot), math.radians(value)
                    fn = lambda p:rotate(p,pivot,angle)
                    for i in ids[1:]:
                        frame['pose'][i] = move_point(frame['pose'][i],fn)
                    if points:
                        frame[h+'_hand'] = [move_point(p,fn) for p in points]
                elif kind == '손모양' and points:
                    for base in fingers:
                        pivot = points[base+1]
                        if pivot is None:
                            continue
                        for i in (base+2,base+3):
                            points[i] = move_point(points[i],lambda p:rotate(p,np.array(pivot[:2]),math.radians(value)))
            sync_body(frame)
    if len(record['frames']) < 2:
        raise ValueError('최소 2프레임이 필요합니다.')
    for i, frame in enumerate(record['frames']):
        frame['frame'] = i
    record.pop('video',None)
    return record


def load_reference(word, signer):
    """Return evaluated copy, full original, path, inclusive bounds; never write originals."""
    folder = rd.PART_WORDS[word][0] if word in rd.PART_WORDS else word
    paths = sorted((rd.REF_ROOT / ('kr_' + folder)).glob('*' + signer + '_F.json'))
    if len(paths) != 1:
        raise ValueError(f'Expected one reference for {word}/{signer}: {paths}')
    path = paths[0]
    full = rd.ew.read_record(path)
    if word in rd.PART_WORDS:
        _, index, pad = rd.PART_WORDS[word]
        bounds = rd.ew.annotated_morpheme_range(full, index, pad)
    else:
        bounds = rd.ew.annotated_reference_range(full)
    record = deepcopy(full)
    record['frames'] = list(rd.ew.frames_in_range(record, bounds)[2])
    for i, frame in enumerate(record['frames']):
        frame['source_frame'], frame['frame'] = frame['frame'], i
    src = Path(full['source'])
    annotation = rd.ROOT/'data/morpheme'/Path(*src.parts[2:]).with_name(src.name+'_morpheme.json')
    duration = json.loads(annotation.read_text(encoding='utf-8-sig'))['metaData']['duration']
    record['fps'] = full.get('fps') or (max(f['frame'] for f in full['frames'])+1)/duration
    return record, full, path, bounds
