"""전체 정면 수어 키포인트와 공통 얼굴 기준점을 영상으로 확인합니다.

실행: .venv/Scripts/python.exe tools/ksl/render_face_review.py
data/keypoint 원본을 직접 읽습니다. 출력: output/check/face_anchor_review_all/
6개 단어·구문, 모든 REAL 수어자의 정면(F)을 렌더링하며 비교 영상은 5명씩 나눕니다.
--word hello 로 단어 선택, --output 경로 로 출력 위치 지정.
라벨이 없으면 30 FPS를 가정하고 RANGE UNKNOWN을 표시합니다.
정규 *_keypoints.json만 읽으며 사본·프레임 공백은 manifest.json에 기록합니다.
원본은 변경하지 않습니다. 같은 출력 경로에 재실행하면 해당 결과를 덮어씁니다.
"""

import json
import argparse
import math
import bisect
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.ksl import evaluate_wrist as ev
from tools.ksl.prepare_reference import convert_frame


W, H, FPS = 960, 720, 30
NAMES = {'hello': '안녕하세요', 'no': '아니', 'what': '무엇', 'yes': '맞다', 'you': '당신',
         'what_name': '이름 무엇'}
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


def draw_scene(frame, size, box, anchors=False, parts=None, numbers=False):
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
        if numbers and part in ('left_hand', 'right_hand'):
            occupied = []
            positions = [(i, pixel(p)) for i, p in enumerate(points) if p is not None]
            for i, (x, y) in positions:
                label = str(i)
                (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .42, 1)
                candidates = [(x + dx, y + dy) for dx, dy in
                              ((5, -5), (5, 15), (-tw-5, -5), (-tw-5, 15),
                               (-tw//2, -14), (-tw//2, 26), (15, 4), (-tw-15, 4))]
                def penalty(pos):
                    u, v = pos
                    rect = (u-2, v-th-2, u+tw+2, v+baseline+2)
                    return (sum(not (rect[2] < a or rect[0] > c or rect[3] < b or rect[1] > d)
                                for a, b, c, d in occupied)
                            + sum(rect[0] <= px <= rect[2] and rect[1] <= py <= rect[3]
                                  for _, (px, py) in positions))
                candidates = [(max(2, min(width-tw-3, u)), max(th+2, min(height-baseline-3, v)))
                              for u, v in candidates]
                u, v = min(candidates, key=penalty)
                occupied.append((u-2, v-th-2, u+tw+2, v+baseline+2))
                cv2.line(image, (x, y), (u+tw//2, v-th//2), color, 1, cv2.LINE_AA)
                cv2.putText(image, label, (u, v), cv2.FONT_HERSHEY_SIMPLEX, .42, (24, 24, 24), 3, cv2.LINE_AA)
                cv2.putText(image, label, (u, v), cv2.FONT_HERSHEY_SIMPLEX, .42, (245, 245, 245), 1, cv2.LINE_AA)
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
    warnings = []
    if path.is_dir():
        prefix = path.name + '_'
        files = sorted(path.glob(prefix + '*_keypoints.json'))
        duplicates = list(path.glob(prefix + '*_keypoints(*).json'))
        if duplicates:
            warnings.append(f'Ignored {len(duplicates)} copy-suffixed files; using canonical filenames only')
        if not files:
            raise ValueError(f'No canonical keypoint frames: {path}')
        record = {'source': path.relative_to(ev.ROOT).as_posix(),
                  'frames': [convert_frame(p, int(p.name.removeprefix(prefix).removesuffix('_keypoints.json')))
                             for p in files]}
    else:
        record = ev.read_record(path)
    if 'face_openpose' not in record['frames'][0]:
        raise ValueError(f'얼굴 정보가 없습니다. prepare_reference.py를 먼저 실행하세요: {path}')
    source = Path(record['source'])
    annotation = ev.ROOT / 'data/morpheme' / Path(*source.parts[2:]).with_name(f'{source.name}_morpheme.json')
    if annotation.is_file():
        duration = json.loads(annotation.read_text(encoding='utf-8-sig'))['metaData']['duration']
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f'Invalid duration: {annotation}')
        fps = (max(f['frame'] for f in record['frames']) + 1) / duration
        timing = 'annotation'
    else:
        fps = record.get('fps', FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f'Invalid FPS: {path}')
        duration = (max(f['frame'] for f in record['frames']) + 1) / fps
        timing = 'record' if 'fps' in record else 'assumed_30fps'
        warnings.append('No morpheme label; evaluation range unknown')
    frames = sorted(record['frames'], key=lambda f: f['frame'])
    ids = [f['frame'] for f in frames]
    if len(set(ids)) != len(ids):
        raise ValueError(f'Duplicate frame indices: {path}')
    gaps = ids[-1] + 1 - len(ids)
    if gaps:
        warnings.append(f'{gaps} missing frame indices; playback holds previous frame')
    boxes = {}
    boxes['full'] = extent(p for f in frames for part in COLORS for p in f.get(part, []))
    boxes['face'] = extent(p for f in frames for p in [*f['face_openpose'], *f['face_anchors'].values()])
    for hand in ('left_hand', 'right_hand'):
        boxes[hand] = extent(p for f in frames for p in f[hand])
    return dict(record=record, frames=frames, fps=fps, duration=duration, boxes=boxes,
                bounds=ev.annotated_reference_range(record), signer=source.parent.name,
                frame_ids=ids, timing=timing, warnings=warnings)


def render(data, index, word):
    frame = data['frames'][index]
    image = np.full((H, W, 3), 32, np.uint8)
    for name, x, y, width, height in (('full', 10, 65, 400, 610), ('face', 430, 65, 520, 340),
                                     ('left_hand', 430, 435, 250, 240), ('right_hand', 700, 435, 250, 240)):
        hand_view = name in ('left_hand', 'right_hand')
        box = extent(frame.get(name) or []) if hand_view else data['boxes'][name]
        image[y:y + height, x:x + width] = draw_scene(frame, (width, height), box, name == 'face',
                                                    (name,) if hand_view else None, numbers=hand_view)
    image = caption(image, [((14, 8), f"{NAMES[word]} · {data['signer']} · 원본 전체 키포인트"),
                             ((440, 38), '얼굴 확대 · 노란색: 공통 기준점'),
                             ((435, 407), '수어자 왼손'), ((705, 407), '수어자 오른손')])
    in_range = data['bounds'] is not None and data['bounds'][0] <= frame['frame'] <= data['bounds'][1]
    status = ('EVALUATION' if in_range else 'PREP / RETURN') if data['bounds'] else 'RANGE UNKNOWN'
    if data.get('timing') == 'assumed_30fps':
        status += ' | FPS ASSUMED 30'
    cv2.putText(image, f"frame {frame['frame']} | {frame['frame']/data['fps']:.2f}s | {status}",
                (15, 704), cv2.FONT_HERSHEY_SIMPLEX, .5, (100, 240, 130) if in_range else (180, 180, 180), 1)
    return image


def writer(path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    for codec in ('avc1', 'mp4v'):  # H.264 first (plays in VS Code / browsers), mp4v as fallback
        output = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), FPS, size)
        if output.isOpened():
            return output
        output.release()
    raise OSError(f'Cannot write {path}')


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


def render_group(items, word, out, page):
    outputs = []
    grid_writer = None
    grid_path = out / f'{word}_group{page:02}.mp4'
    try:
        # Each panel keeps original time, holds its final frame when the shorter clip ends.
        for item in items:
            outputs.append(writer(out / word / f"{item['signer']}.mp4", (W, H)))
        grid_writer = writer(grid_path, (1920, 960))
        legend = np.full((480, 640, 3), 28, np.uint8)
        legend = caption(legend, [((20, 30), f'{NAMES[word]} · {len(items)}명 · 그룹 {page}'),
                                  ((20, 80), '몸 25점 + 얼굴 70점 + 양손 각 21점'),
                                  ((20, 120), '회색: 몸 / 하늘색: 얼굴'),
                                  ((20, 160), '초록: 왼손 / 주황: 오른손'),
                                  ((20, 200), '노랑: 코·턱·입꼬리·귀·입 중심'),
                                  ((20, 250), '라벨 없으면 30 FPS 가정 · 화면 표기 확인'),
                                  ((20, 290), 'EVALUATION: 현재 평가 구간'),
                                  ((20, 330), '개별 확대 영상은 단어 폴더에 저장')])
        sample = round(items[0]['duration'] / 2 * FPS)
        try:
            for step in range(math.ceil(max(item['duration'] for item in items) * FPS)):
                grid = np.zeros((960, 1920, 3), np.uint8)
                grid[480:, 1280:] = legend
                for i, item in enumerate(items):
                    idx = max(0, bisect.bisect_right(item['frame_ids'], step / FPS * item['fps']) - 1)
                    image = render(item, idx, word)
                    if step / FPS < item['duration']:
                        outputs[i].write(image)
                    x, y = i % 3 * 640, i // 3 * 480
                    grid[y:y + 480, x:x + 640] = cv2.resize(image, (640, 480), interpolation=cv2.INTER_AREA)
                grid_writer.write(grid)
                if step == sample:
                    if not cv2.imwrite(str(out / f'{word}_group{page:02}_preview.jpg'), grid):
                        raise OSError('Cannot write preview image')
        finally:
            grid_writer.release()
            for output in outputs:
                output.release()
        return {'comparison': str(grid_path), 'frames': verify(grid_path),
                'signers': [{'signer': item['signer'], 'frames': verify(out / word / f"{item['signer']}.mp4"),
                             'evaluation_range': item['bounds'], 'fps': item['fps'],
                             'timing': item['timing'], 'warnings': item['warnings']}
                            for item in items]}
    finally:
        if grid_writer is not None:
            grid_writer.release()
        for output in outputs:
            output.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--word', choices=NAMES, help='이 단어만 렌더링')
    parser.add_argument('--output', type=Path, default=ev.ROOT / 'output/check/face_anchor_review_all')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / 'manifest.json'
    report = json.loads(manifest.read_text(encoding='utf-8')) if manifest.exists() else {}
    errors = []
    for word in NAMES:
        if args.word and word != args.word:
            continue
        paths = sorted((ev.ROOT / 'data/keypoint' / f'kr_{word}').glob('REAL*/*_F'))
        items, failures = [], []
        for path in paths:
            try:
                items.append(load(path))
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                failures.append({'source': str(path), 'error': str(exc)})
                print(f'SKIP {path.name}: {exc}', flush=True)
        if not paths:
            failures.append({'source': word, 'error': 'No frontal sequences found'})
        groups = []
        for start in range(0, len(items), 5):
            try:
                group = render_group(items[start:start + 5], word, out, start // 5 + 1)
                groups.append(group)
                print(f'{word}: group {start // 5 + 1} verified', flush=True)
            except (OSError, ValueError, cv2.error) as exc:
                failures.append({'source': f'{word}/group{start // 5 + 1}', 'error': str(exc)})
        report[word] = {'groups': groups, 'errors': failures, 'sequences_found': len(paths)}
        errors.extend(failures)
        manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(out)
    if errors:
        raise SystemExit(f'{len(errors)} errors; see {manifest}')


if __name__ == '__main__':
    main()
