"""Measure raw KSL hand motion and reconstructed-bone consistency, without filtering.

python tools/experiments/measure_reference_motion.py
No physical speed limits or assumed centimeter conversion are used.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.experiments.augment_keypoints import load_reference
from tools.ksl import render_face_review as rv,recognize_dtw as rd

JOINTS=['손목','엄지 CMC','엄지 MCP','엄지 IP','엄지 끝',
        '검지 MCP','검지 PIP','검지 DIP','검지 끝',
        '중지 MCP','중지 PIP','중지 DIP','중지 끝',
        '약지 MCP','약지 PIP','약지 DIP','약지 끝',
        '소지 MCP','소지 PIP','소지 DIP','소지 끝']


def array(points,n=21,d=2):
    out=np.full((n,d),np.nan)
    for i,p in enumerate(points or []):
        if i<n and p is not None and len(p)>=d and np.isfinite(p[:d]).all(): out[i]=p[:d]
    return out


def stats(values):
    v=np.asarray(values)
    v=v[np.isfinite(v)]
    return {'count':len(v),'min':float(np.min(v)),'median':float(np.median(v)),
            'max':float(np.max(v))} if len(v) else None


def rigid_residual(before,after,joint):
    if joint==0:
        return math.nan  # MCPs alone can be nearly collinear: wrist extrapolation is unstable.
    anchors=[i for i in (0,5,9,13,17) if i!=joint and np.isfinite(before[i]).all() and np.isfinite(after[i]).all()]
    if len(anchors)<3 or not np.isfinite(before[joint]).all() or not np.isfinite(after[joint]).all(): return math.nan
    a,b=before[anchors],after[anchors]
    ca,cb=a.mean(axis=0),b.mean(axis=0)
    u,_,vt=np.linalg.svd((a-ca).T@(b-cb))
    rotation=u@vt
    if np.linalg.det(rotation)<0:
        u[:,-1]*=-1
        rotation=u@vt
    predicted=(before[joint]-ca)@rotation+cb
    return float(np.linalg.norm(after[joint]-predicted))


def measure(signer):
    record,full,path,bounds=load_reference('yes',signer)
    fs=record['frames']
    xy=np.array([array(f.get('right_hand')) for f in fs])
    xyz=[]
    confidences=[]
    for f in fs:
        source=ROOT/full['source']
        raw=source/(source.name+f"_{f['source_frame']:012d}_keypoints.json")
        people=json.loads(raw.read_text(encoding='utf-8-sig'))['people']
        person=people[0] if isinstance(people,list) else people
        hand=np.array(person['hand_right_keypoints_3d'],float).reshape(21,4)
        hand[(hand[:,3]<=0)|~np.isfinite(hand).all(axis=1)|(hand[:,:3]==0).all(axis=1),:3]=np.nan
        xyz.append(hand[:,:3])
        confidences.append(np.array(person['hand_right_keypoints_2d']).reshape(21,3)[:,2].tolist())
    xyz=np.array(xyz)
    shoulder=np.median([math.dist(f['pose'][11][:2],f['pose'][12][:2]) for f in fs])
    palm2=np.linalg.norm(xy[:,9]-xy[:,0],axis=1)
    palm3=np.linalg.norm(xyz[:,9]-xyz[:,0],axis=1)
    steps2=np.linalg.norm(np.diff(xy,axis=0),axis=2)
    relative2=np.linalg.norm(np.diff(xy-xy[:,0:1],axis=0),axis=2)
    steps3=np.linalg.norm(np.diff(xyz,axis=0),axis=2)
    relative3=np.linalg.norm(np.diff(xyz-xyz[:,0:1],axis=0),axis=2)
    rigid2=np.array([[rigid_residual(a,b,j) for j in range(21)] for a,b in zip(xy,xy[1:])])
    rigid3=np.array([[rigid_residual(a,b,j) for j in range(21)] for a,b in zip(xyz,xyz[1:])])
    joints=[]
    for j in range(21):
        peak=int(np.nanargmax(relative2[:,j]))
        joints.append({'id':j,'name':JOINTS[j],'raw_step_pixels':stats(steps2[:,j]),
                       'wrist_relative_step_pixels':stats(relative2[:,j]),
                       'palm_rigid_residual_pixels':stats(rigid2[:,j]),
                       'raw_3d_step_source_units':stats(steps3[:,j]),
                       'wrist_relative_3d_step_source_units':stats(relative3[:,j]),
                       'palm_rigid_3d_residual_source_units':stats(rigid3[:,j]),
                       'peak_relative_2d_frames':[fs[peak]['source_frame'],fs[peak+1]['source_frame']],
                       'peak_relative_2d_shoulder_fraction':float(relative2[peak,j]/shoulder),
                       'peak_relative_2d_median_palm_fraction':float(relative2[peak,j]/np.nanmedian(palm2))})
    bones=[]
    for a,b in rv.ev.HAND_EDGES:
        l2=np.linalg.norm(xy[:,a]-xy[:,b],axis=1)
        l3=np.linalg.norm(xyz[:,a]-xyz[:,b],axis=1)
        valid=np.isfinite(l3[:-1])&np.isfinite(l3[1:])&(l3[:-1]>0)&(l3[1:]>0)
        ratios=np.where(valid,np.maximum(l3[:-1],l3[1:])/np.maximum(np.minimum(l3[:-1],l3[1:]),1e-12),np.nan)
        peak=int(np.nanargmax(ratios)) if np.isfinite(ratios).any() else None
        st3=stats(l3)
        bones.append({'edge':[a,b],'length_pixels':stats(l2),'length_3d_source_units':st3,
                      'max_min_3d_ratio':st3['max']/st3['min'] if st3 and st3['min']>0 else None,
                      'max_adjacent_3d_length_ratio':float(ratios[peak]) if peak is not None else None,
                      'peak_adjacent_frames':[fs[peak]['source_frame'],fs[peak+1]['source_frame']] if peak is not None else None})
    thumb_vectors=[rd._thumb_direction(f['right_hand']) for f in fs]
    direction_changes=[]
    for t,(a,b) in enumerate(zip(thumb_vectors,thumb_vectors[1:])):
        if a is not None and b is not None:
            delta=math.atan2(b[1],b[0])-math.atan2(a[1],a[0])
            degrees=abs(math.degrees(math.atan2(math.sin(delta),math.cos(delta))))
            direction_changes.append({'frames':[fs[t]['source_frame'],fs[t+1]['source_frame']],'degrees':degrees})
    return {'signer':signer,'source':str(path.relative_to(ROOT)),'range':list(bounds),'frames':len(fs),
            'fps_estimated':record['fps'],'frame_interval_ms':1000/record['fps'],
            'median_shoulder_pixels':float(shoulder),'median_palm_pixels':float(np.nanmedian(palm2)),
            'median_palm_3d_source_units':float(np.nanmedian(palm3)),
            'joints':joints,'bones':bones,'raw_2d_confidence_values':sorted(set(np.array(confidences).ravel().tolist())),
            'thumb_direction_changes_degrees':direction_changes,
            'frames_data':[{'frame':f['source_frame'],'right_hand':f['right_hand']} for f in fs]},record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--signer',choices=[f'REAL{i:02}' for i in range(1,6)],default='REAL05')
    args=parser.parse_args()
    out=ROOT/'output/check'/f'yes_{args.signer}_motion_measurement'
    out.mkdir(parents=True,exist_ok=True)
    report=[]
    target=None
    for i in range(1,6):
        measured,record=measure(f'REAL{i:02}')
        report.append(measured)
        if measured['signer']==args.signer: target=record
    (out/'measurements.json').write_text(json.dumps({'method':'raw coordinates, no smoothing; 3D metric units not assumed',
                                                    'signers':report},ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    five=next(r for r in report if r['signer']==args.signer)
    lines=[f'# 맞다 {args.signer} 원본 손 관절 실측','',
           f"평가구간 f{five['range'][0]}~f{five['range'][1]}, {five['frames']}프레임. 추정 FPS {five['fps_estimated']:.4f}, 프레임 간격 약 {five['frame_interval_ms']:.2f}ms.",
           f"어깨너비 중앙값 {five['median_shoulder_pixels']:.2f}px, 손목~중지 MCP 중앙값 {five['median_palm_pixels']:.2f}px.",
           '픽셀은 실측 좌표이며 실제 cm가 아닙니다. 3D도 단위·캘리브레이션을 검증하지 않아 cm/s로 환산하지 않았습니다.',
           '손목 기준 이동과 손바닥 강체 정렬 잔차로 손 전체의 이동·회전 영향을 분리합니다. 3D 재구성도 추정값입니다.', '',
           f"현재 인식기가 쓰는 2D 엄지 방향 지표의 인접 프레임 최대 변화: {max(x['degrees'] for x in five['thumb_direction_changes_degrees']):.2f}도. 이는 해부학적 관절각이 아닙니다.", '',
           '|번호|관절|최대 이동 px|손목 기준 최대 이동 px|손바닥 정렬 후 최대 잔차 px|손목 기준 최대 이동 프레임|',
           '|---:|---|---:|---:|---:|---|']
    for j in five['joints']:
        rigid=j['palm_rigid_residual_pixels']
        rigid_text=f"{rigid['max']:.2f}" if rigid else '—'
        lines.append(f"|{j['id']}|{j['name']}|{j['raw_step_pixels']['max']:.2f}|{j['wrist_relative_step_pixels']['max']:.2f}|{rigid_text}|{j['peak_relative_2d_frames']}|")
    lines+=['','## 엄지 연결 길이의 3D 일관성','',
            '같은 마디의 3D 길이가 크게 변하면 강체 손가락 모형과 맞지 않는 추정 좌표입니다. 2D 길이는 투영 때문에 달라질 수 있어 단독으로 판정하지 않습니다.', '',
            '|연결|평가구간 3D 최대/최소 길이|인접 프레임 최대 길이비|그 프레임|', '|---|---:|---:|---|']
    for bone in five['bones']:
        if bone['edge'][1]<=4:
            lines.append(f"|{bone['edge']}|{bone['max_min_3d_ratio']:.2f}|{bone['max_adjacent_3d_length_ratio']:.2f}|{bone['peak_adjacent_frames']}|")
    lines+=['','## 다른 수어자와 비교','',
            '|수어자|엄지 뿌리 최대 손목 상대 이동 / 손바닥 길이|엄지 1→2의 3D 최대/최소 길이|엄지 2→3의 3D 최대/최소 길이|',
            '|---|---:|---:|---:|']
    for item in report:
        b={tuple(b['edge']):b for b in item['bones']}
        lines.append(f"|{item['signer']}|{item['joints'][1]['peak_relative_2d_median_palm_fraction']:.2f}|{b[1,2]['max_min_3d_ratio']:.2f}|{b[2,3]['max_min_3d_ratio']:.2f}|")
    lines+=['','보간·EMA·약한 보정 없이 원본을 측정했습니다. 인체의 절대 가동 범위 판정이나 임상 판단은 하지 않습니다.',
            '이 결과만으로 실제 사람의 움직임을 판정하지 말고, 좌표를 정답 특징으로 사용할 품질인지 판단하는 근거로 사용하세요.']
    (out/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    events=set()
    for j in five['joints'][1:5]: events.update(j['peak_relative_2d_frames'])
    for bone in five['bones']:
        if bone['edge'][1]<=4 and bone['peak_adjacent_frames']: events.update(bone['peak_adjacent_frames'])
    chosen=sorted(events)
    fs={f['source_frame']:f for f in target['frames']}
    box=rv.extent(p for f in target['frames'] for p in f['right_hand'] if p is not None)
    tiles=[]
    for frame_id in chosen:
        f=fs[frame_id]
        img=rv.draw_scene(f,(300,380),box,parts=('right_hand',))
        x0,y0,x1,y1=box
        scale=min(250/max(x1-x0,1),320/max(y1-y0,1))
        for j in range(1,5):
            p=f['right_hand'][j]
            if p is not None:
                pt=(round(150+(p[0]-(x0+x1)/2)*scale),round(190+(p[1]-(y0+y1)/2)*scale))
                cv2.circle(img,pt,4,(0,240,255),1)
                cv2.putText(img,str(j),(pt[0]+5,pt[1]-5),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,240,255),1)
        tiles.append(rv.caption(img,[((8,8),args.signer+' f'+str(frame_id))]))
    while len(tiles)%4: tiles.append(np.full((380,300,3),24,np.uint8))
    cv2.imwrite(str(out/'worst_thumb_frames.png'),np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]))
    print(json.dumps({'target':five['range'],'fps':five['fps_estimated'],'thumb_joints':five['joints'][1:5],
                      'thumb_bones':[b for b in five['bones'] if b['edge'][1]<=4]},ensure_ascii=True),flush=True)
    print('Saved:',out)


if __name__=='__main__': main()
