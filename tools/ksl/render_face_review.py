"""25개 기준의 모든 원본 2D 점과 공통 얼굴 기준점을 영상으로 확인합니다.

실행: .venv/Scripts/python.exe tools/ksl/render_face_review.py
먼저 prepare_reference.py를 실행하세요. 출력: output/check/face_anchor_review/
"""

import json
import argparse
import math
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.ksl import evaluate_wrist as ev


W, H, FPS = 960, 720, 30
NAMES = {'hello': '안녕하세요', 'no': '아니', 'what': '무엇', 'yes': '맞다', 'you': '당신'}
BODY_EDGES = ((0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7), (1, 8),
              (8, 9), (9, 10), (10, 11), (8, 12), (12, 13), (13, 14),
              (0, 15), (15, 17), (0, 16), (16, 18), (14, 19), (19, 20),
              (14, 21), (11, 22), (22, 23), (11, 24))
FACE_EDGES = tuple((i, i + 1) for a, b in ((0, 16), (17, 21), (22, 26), (27, 30), (31, 35),
                                         (36, 41), (42, 47), (48, 59), (60, 67)) for i in range(a, b))
FACE_EDGES += ((41, 36), (47, 42), (59, 48), (67, 60))
COLORS = {'pose_openpose': (180, 180, 180), 'face_openpose': (230, 205, 95),
          'left_hand': (110, 225, 90), 'right_hand': (90, 140, 255)}
EDGES = {'pose_openpose': BODY_EDGES, 'face_openpose': FACE_EDGES,
         'left_hand': ev.HAND_EDGES, 'right_hand': ev.HAND_EDGES}
FONT = ImageFont.truetype('C:/Windows/Fonts/malgun.ttf', 20)


def caption(image, lines):
    picture = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(picture)
    for xy, text in lines:
        draw.text(xy, text, font=FONT, fill=(235, 235, 235))
    return cv2.cvtColor(np.array(picture), cv2.COLOR_RGB2BGR)


def extent(points):
    points = [p for p in points if p is not None]
    if not points:
        return (0, 0, 1, 1)
    return (min(p[0] for p in points), min(p[1] for p in points),
            max(p[0] for p in points), max(p[1] for p in points))


def draw_scene(frame, size, box, anchors=False, parts=None):
    width, height = size
    image = np.full((height, width, 3), 24, np.uint8)
    x0, y0, x1, y1 = box
    scale = min((width - 50) / max(x1 - x0, 1), (height - 60) / max(y1 - y0, 1))
    def pixel(point):
        return (round(width / 2 + (point[0] - (x0 + x1) / 2) * scale),
                round(height / 2 + (point[1] - (y0 + y1) / 2) * scale))
    for part, color in COLORS.items():
        if parts is not None and part not in parts:
            continue
        points = frame.get(part) or []
        for a, b in EDGES[part]:
            if a < len(points) and b < len(points) and points[a] is not None and points[b] is not None:
                cv2.line(image, pixel(points[a]), pixel(points[b]), color, 1, cv2.LINE_AA)
        for point in points:
            if point is not None:
                cv2.circle(image, pixel(point), 2, color, -1, cv2.LINE_AA)
    for name, point in frame['face_anchors'].items():
        if point is None or parts is not None:
            continue
        p = pixel(point)
        cv2.circle(image, p, 4, (0, 240, 255), 1, cv2.LINE_AA)
        if anchors:
            offsets = {'nose': (-15, -12), 'chin': (-10, 20), 'mouth_center': (-35, 18),
                       'mouth_left': (8, -3), 'mouth_right': (-110, -3),
                       'ear_left': (8, -6), 'ear_right': (-100, -6)}
            dx, dy = offsets[name]
            cv2.putText(image, name, (p[0] + dx, p[1] + dy), cv2.FONT_HERSHEY_SIMPLEX,
                        .38, (0, 240, 255), 1, cv2.LINE_AA)
    return image


def load(path):
    record = ev.read_record(path)
    if 'face_openpose' not in record['frames'][0]:
        raise ValueError(f'얼굴 정보가 없습니다. prepare_reference.py를 먼저 실행하세요: {path}')
    source = Path(record['source'])
    annotation = ev.ROOT / 'data/morpheme' / Path(*source.parts[2:]).with_name(f'{source.name}_morpheme.json')
    duration = json.loads(annotation.read_text(encoding='utf-8-sig'))['metaData']['duration']
    fps = (max(f['frame'] for f in record['frames']) + 1) / duration
    frames = sorted(record['frames'], key=lambda f: f['frame'])
    boxes = {}
    boxes['full'] = extent(p for f in frames for part in COLORS for p in f.get(part, []))
    boxes['face'] = extent(p for f in frames for p in [*f['face_openpose'], *f['face_anchors'].values()])
    for hand in ('left_hand', 'right_hand'):
        boxes[hand] = extent(p for f in frames for p in f[hand])
    return dict(record=record, frames=frames, fps=fps, duration=duration, boxes=boxes,
                bounds=ev.annotated_reference_range(record), signer=source.parent.name)


def render(data, index, word):
    frame = data['frames'][index]
    image = np.full((H, W, 3), 32, np.uint8)
    for name, x, y, width, height in (('full', 10, 65, 400, 610), ('face', 430, 65, 520, 340),
                                     ('left_hand', 430, 435, 250, 240), ('right_hand', 700, 435, 250, 240)):
        hand_view = name in ('left_hand', 'right_hand')
        box = extent(frame.get(name) or []) if hand_view else data['boxes'][name]
        image[y:y + height, x:x + width] = draw_scene(frame, (width, height), box, name == 'face',
                                                    (name,) if hand_view else None)
    image = caption(image, [((14, 8), f"{NAMES[word]} · {data['signer']} · 원본 전체 키포인트"),
                             ((440, 38), '얼굴 확대 · 노란색: 공통 기준점'),
                             ((435, 407), '수어자 왼손'), ((705, 407), '수어자 오른손')])
    in_range = data['bounds'][0] <= frame['frame'] <= data['bounds'][1]
    status = 'EVALUATION' if in_range else 'PREP / RETURN'
    cv2.putText(image, f"frame {frame['frame']} | {frame['frame']/data['fps']:.2f}s | {status}",
                (15, 704), cv2.FONT_HERSHEY_SIMPLEX, .5, (100, 240, 130) if in_range else (180, 180, 180), 1)
    return image


def writer(path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    output = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), FPS, size)
    if not output.isOpened():
        raise OSError(f'Cannot write {path}')
    return output


def verify(path):
    cap = cv2.VideoCapture(str(path))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, _ = cap.read()
    if count > 1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, count - 1)
        last, _ = cap.read()
    else:
        last = ok
    cap.release()
    if not ok or not last:
        raise OSError(f'Video validation failed: {path}')
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--word', choices=NAMES, help='이 단어의 영상만 갱신')
    args = parser.parse_args()
    out = ev.ROOT / 'output/check/face_anchor_review'
    manifest = out / 'manifest.json'
    report = json.loads(manifest.read_text(encoding='utf-8')) if args.word and manifest.exists() else {}
    for word, (reference, _) in ev.SIGN_PROFILES.items():
        if args.word and word != args.word:
            continue
        paths = sorted(reference.parent.glob('*_REAL*_F.json'))
        if len(paths) != 5:
            raise ValueError(f'Expected five signers: {word}')
        items = [load(path) for path in paths]
        # Each panel keeps original time, holds its final frame when the shorter clip ends.
        outputs = [writer(out / word / f"{item['signer']}.mp4", (W, H)) for item in items]
        grid_path = out / f'{word}_all_signers.mp4'
        grid_writer = writer(grid_path, (1920, 960))
        legend = np.full((480, 640, 3), 28, np.uint8)
        legend = caption(legend, [((20, 30), f'{NAMES[word]} · 수어자 5명'),
                                  ((20, 80), '몸 25점 + 얼굴 70점 + 양손 각 21점'),
                                  ((20, 120), '회색: 몸 / 하늘색: 얼굴'),
                                  ((20, 160), '초록: 왼손 / 주황: 오른손'),
                                  ((20, 200), '노랑: 코·턱·입꼬리·귀·입 중심'),
                                  ((20, 250), '전체 원본 구간 · 실제 시간으로 재생'),
                                  ((20, 290), 'EVALUATION: 현재 평가 구간'),
                                  ((20, 330), '개별 확대 영상은 단어 폴더에 저장')])
        sample = round(sum(items[0]['bounds']) / 2 / items[0]['fps'] * FPS)
        try:
            for step in range(math.ceil(max(item['duration'] for item in items) * FPS)):
                grid = np.zeros((960, 1920, 3), np.uint8)
                grid[480:, 1280:] = legend
                for i, item in enumerate(items):
                    idx = min(len(item['frames']) - 1, round(step / FPS * item['fps']))
                    image = render(item, idx, word)
                    if step / FPS < item['duration']:
                        outputs[i].write(image)
                    x, y = i % 3 * 640, i // 3 * 480
                    grid[y:y + 480, x:x + 640] = cv2.resize(image, (640, 480), interpolation=cv2.INTER_AREA)
                grid_writer.write(grid)
                if step == sample:
                    cv2.imwrite(str(out / f'{word}_preview.jpg'), grid)
        finally:
            grid_writer.release()
            for output in outputs:
                output.release()
        report[word] = {'comparison': str(grid_path.relative_to(ev.ROOT)), 'frames': verify(grid_path),
                        'signers': [{'signer': item['signer'], 'frames': verify(out / word / f"{item['signer']}.mp4"),
                                     'evaluation_range': item['bounds']} for item in items]}
        print(f'{word}: five individual videos + comparison verified', flush=True)
    (out / 'manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(out)


if __name__ == '__main__':
    main()
