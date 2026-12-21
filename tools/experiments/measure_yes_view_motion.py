"""Compare raw yes REAL05 right-hand jumps across F/L/R/U/D; no filtering."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.experiments.augment_keypoints import load_reference
from tools.experiments.measure_reference_motion import array,stats
from tools.ksl import render_face_review as rv


def main():
    _,_,_,bounds=load_reference('yes','REAL05')
    out=ROOT/'output/check/yes_REAL05_motion_measurement/views'
    out.mkdir(parents=True,exist_ok=True)
    data={}
    for view in ('F','L','R','U','D'):
        name='NIA_SL_WORD1174_REAL05_'+view
        source=ROOT/'data/keypoint/kr_yes/REAL05'/name
        frames=[]
        xyz=[]
        for index in range(bounds[0],bounds[1]+1):
            raw=json.loads((source/f'{name}_{index:012d}_keypoints.json').read_text(encoding='utf-8-sig'))
            person=raw['people'][0] if isinstance(raw['people'],list) else raw['people']
            hand=np.array(person['hand_right_keypoints_2d']).reshape(21,3)
            hand[(hand[:,2]<=0)|~np.isfinite(hand).all(axis=1)|(hand[:,:2]==0).all(axis=1),:2]=np.nan
            body=np.array(person['pose_keypoints_2d']).reshape(25,3)
            frames.append({'frame':index,'right_hand':[p[:2].tolist() if np.isfinite(p[:2]).all() else None for p in hand],
                           'face_anchors':{},'shoulders':[body[2,:2].tolist(),body[5,:2].tolist()]})
            xyz.append(np.array(person['hand_right_keypoints_3d']).reshape(21,4))
        data[view]={'frames':frames,'xyz':np.array(xyz)}
    report=[]
    for view,items in data.items():
        frames=items['frames']
        xy=np.array([array(f['right_hand']) for f in frames])
        relative=xy-xy[:,0:1]
        steps=np.linalg.norm(np.diff(relative,axis=0),axis=2)
        scale=float(np.median([np.linalg.norm(np.subtract(*f['shoulders'])) for f in frames]))
        joints=[]
        for joint in (1,2,3,4):
            peak=int(np.nanargmax(steps[:,joint]))
            joints.append({'joint':joint,'wrist_relative_step_pixels':stats(steps[:,joint]),
                           'max_shoulder_fraction':float(steps[peak,joint]/scale),
                           'peak_frames':[frames[peak]['frame'],frames[peak+1]['frame']]})
        same=[bool(np.allclose(a,b,rtol=1e-10,atol=1e-10,equal_nan=True)) for a,b in zip(items['xyz'],data['F']['xyz'])]
        report.append({'view':view,'range':list(bounds),'median_shoulder_pixels':scale,'thumb_joints':joints,
                       '3d_identical_to_F_frames':sum(same),'frames':len(same)})
    xyz=data['F']['xyz'][:,:,:3]
    rel=xyz-xyz[:,0:1]
    axis_max=np.nanmax(np.abs(np.diff(rel,axis=0)),axis=0)
    (out/'measurements.json').write_text(json.dumps({'views':report,
        '3d_axis_max_step_source_units':{str(j):axis_max[j].tolist() for j in (1,2,3,4)}},ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    lines=['# 맞다 REAL05 방향별 확인','',f'평가구간 f{bounds[0]}~f{bounds[1]}, 필터·증강 없는 원본.',
           '각 방향의 픽셀 축척은 다릅니다. 어깨너비 비율도 함께 표시합니다.', '',
           '|방향|엄지 뿌리 최대 손목 상대 이동 px|엄지 끝 최대 손목 상대 이동 px|엄지 끝 / 어깨너비|끝 최대 이동 프레임|F와 같은 3D 프레임|',
           '|---|---:|---:|---:|---|---:|']
    for row in report:
        root,tip=row['thumb_joints'][0],row['thumb_joints'][3]
        lines.append(f"|{row['view']}|{root['wrist_relative_step_pixels']['max']:.2f}|{tip['wrist_relative_step_pixels']['max']:.2f}|{tip['max_shoulder_fraction']:.1%}|{tip['peak_frames']}|{row['3d_identical_to_F_frames']}/{row['frames']}|")
    lines+=['','F/L/R/U/D 파일이 동일한 3D 결과를 공유하므로 다섯 개의 독립적인 3D 검출 결과로 해석하면 안 됩니다.',
            '여기서 3D는 XYZ 좌표이며, 모든 방향 영상을 이미 확인했다는 뜻이 아닙니다.',
            '2D 이동만으로 실제 인체 속도 한계를 판정하지 않습니다. 뼈 길이가 급변하는 공통 3D 재구성 오류도 함께 고려해야 합니다.']
    (out/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    chosen=(43,44,45,46,48,49,52,53)
    rows=[]
    for view,items in data.items():
        frames={f['frame']:f for f in items['frames']}
        box=rv.extent(p for f in frames.values() for p in f['right_hand'] if p is not None)
        tiles=[]
        for index in chosen:
            image=rv.draw_scene(frames[index],(260,320),box,parts=('right_hand',))
            image=rv.caption(image,[((6,6),view+' f'+str(index))])
            tiles.append(image)
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(out/'all_views_thumb_frames.png'),np.vstack(rows))
    print('\n'.join(lines))


if __name__=='__main__': main()
