"""Reconstruct a saved batch case without rerunning recognition or changing references."""
from pathlib import Path
import base64
import hashlib
import io

import cv2
import numpy as np
from PIL import Image

from tools.ksl import frame_review as rv, sign_feedback as fb
from tools.experiments.augment_keypoints import load_reference
from tools.experiments.run_augmentation_experiments import transform, ROOT


def load_case(report, index):
    if type(index) is not int or not 0 <= index < len(report['사례']):
        raise ValueError('결과 목록에 있는 사례 번호를 선택하세요.')
    row = report['사례'][index]
    if row.get('excluded'):
        raise ValueError('생성·평가에서 제외된 번호입니다: '+row.get('제외이유','품질 제외'))
    original, full, path, bounds = load_reference(row['단어'], row['수어자'])
    expected = report['설정']['원본해시'][str(path.relative_to(ROOT))]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected or list(bounds) != row['평가구간']:
        raise ValueError('실험 이후 원본 또는 평가구간이 변경됐습니다. 예전 결과로 재현할 수 없습니다.')
    src = Path(full['source'])
    annotation = ROOT/'data/morpheme'/Path(*src.parts[2:]).with_name(src.name+'_morpheme.json')
    expected = report['설정'].get('원본동작라벨해시', {}).get(str(annotation.relative_to(ROOT)))
    if expected and hashlib.sha256(annotation.read_bytes()).hexdigest() != expected:
        raise ValueError('실험 이후 동작 라벨이 변경됐습니다.')
    changed = transform(original, full, row['단어'], row)
    return original, changed, row


def animation(original, changed, word, speed=.5, zoom='상체', labels=('원본','증강')):
    """Return GIF HTML; same coordinate mapping and real source FPS on both sides."""
    if not .1 <= speed <= 2 or zoom not in ('상체', '오른손', '왼손'):
        raise ValueError('배속은 0.1~2, 확대는 상체/오른손/왼손 중 선택하세요.')
    parts = ('pose_openpose', 'left_hand', 'right_hand')
    extents = ('pose', 'left_hand', 'right_hand') if zoom == '상체' else (
        'right_hand' if zoom == '오른손' else 'left_hand',)
    box = rv.extent(p for rec in (original, changed) for f in rec['frames']
                    for part in extents for p in f.get(part, []) or [] if p is not None)
    x0,y0,x1,y1 = box
    scale = min(430/max(x1-x0,1),420/max(y1-y0,1))
    def pixel(x,y):
        return round(240+(x-(x0+x1)/2)*scale),round(240+(y-(y0+y1)/2)*scale)
    masks=[]
    for rec in (original,changed):
        band=fb.chest_band(rec) if word in fb.CHEST_BAND_WORDS else None
        face=(fb.face_box(rec) if word in fb.FACE_BOX_WORDS else
              fb.chest_box(rec) if word in fb.CHEST_BOX_WORDS else None)
        masks.append((band,face))
    frames=[]
    for i in range(max(len(original['frames']),len(changed['frames']))):
        tiles=[]
        for rec,title,(band,face) in zip((original,changed),labels,masks):
            frame=rec['frames'][min(i,len(rec['frames'])-1)]
            img=rv.draw_scene(frame,(480,480),box,parts=parts)
            if band:
                for y in band:
                    py=pixel(0,y)[1]
                    cv2.line(img,(0,py),(479,py),(0,230,255),1)
            if face:
                cv2.rectangle(img,pixel(face[0],face[1]),pixel(face[2],face[3]),(0,230,255),1)
            text=f"{title} / 원본 f{frame['source_frame']}"
            tiles.append(rv.caption(img,[((8,8),text)]))
        frames.append(Image.fromarray(cv2.cvtColor(np.hstack(tiles),cv2.COLOR_BGR2RGB)))
    data=io.BytesIO()
    frames[0].save(data,format='GIF',save_all=True,append_images=frames[1:],loop=0,
                   duration=max(20,round(1000/original['fps']/speed)))
    return '<img src="data:image/gif;base64,'+base64.b64encode(data.getvalue()).decode()+'">'
