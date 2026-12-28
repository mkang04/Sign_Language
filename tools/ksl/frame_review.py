"""브라우저에서 확인용 영상(기본: frame_review.py --export face 결과)을 한 프레임씩 넘겨 보고, 이상한 프레임에 표시를 남긴다.

ASL clip_review.py처럼 서버가 영상을 프레임별 JPEG로 풀어서 보내므로, 코덱(mp4v / H.264)과 상관없이 정확히 한
프레임씩 볼 수 있다. 영상과 키포인트는 바꾸지 않는다.

사용법 (어디서 실행해도 됨; 경로는 프로젝트 루트 기준):
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py                      # http://127.0.0.1:8767 열림
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py --root <영상 폴더>            # 다른 폴더의 영상
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py --own                  # 직접 찍은 영상 (data/example)
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py --own --signer 19 21    # 그 수어자 영상만
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py --port 8800 --no-browser
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py --export face --word hello
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py --export ranges --word hello
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py --export preview --view F
    .venv\\Scripts\\python.exe tools\\ksl\\frame_review.py --export all-views --word hello
    상단 자료 선택에서 검토 영상, 촬영 영상, OWN 정답, 촬영 좌표, NIA 정면·다각도,
    정답 비교, 증강 비교, 동작 변형을 전환한다. 비교 화면은 동작 진행률을 맞춰 재생한다.
    NIA 정면은 원본 프레임 번호로 구간을 저장하며, 잘라 둔 OWN JSON은 조회만 가능하다.
    Ctrl+C로 종료.

키:  ← →  또는 A D  1프레임 (Shift: 10프레임)   Space  재생 / 멈춤   Home End  처음 / 끝
     ↑ ↓  이전 / 다음 영상             M  이 프레임 표시 (메모와 함께) / 표시 지우기
     R    이 영상의 키포인트 JSON 전체를 "이상함"으로 표시 / 다시 누르면 해제 (메모 칸 내용이 이유로 저장)
     E    이 영상의 Evaluation 구간(evaluation_ranges.json의 start/end_frame)을 다시 정해야 함 / 다시 누르면 해제
          (누른 프레임과 메모 칸 내용이 함께 저장)
     [ ]  지금 프레임을 Evaluation 구간의 시작 / 끝으로 정해 evaluation_ranges.json에 바로 저장
          (화면 아래에 지금 구간과 키포인트 프레임 번호가 보인다. "구간 원래대로" 버튼 = 그 영상 줄 삭제)
          라벨(data/morpheme) 구간보다 넓혀도 되고, 영상 안 어디든 정할 수 있다. 직접 찍은 영상(--own)은 인식용 템플릿(references/kr_<word>/OWN_*.json)도 새 구간으로 바로 다시 잘라 쓴다 (아직 없으면 구간만 저장)
     K    양손 확대 화면의 관절 번호 (0~20) 표시 / 숨기기
     T    (--own) 원본 영상을 키포인트 아래에 보이기 / 숨기기. 처음에는 키포인트만 보인다
영상 속 "frame N" 글자는 원본 키포인트 프레임 번호이고, 화면 아래 "영상 프레임"은 이 영상의 프레임 번호다.
표시는 <root>/frame_marks.csv 에 바로 저장된다: video, frame (영상 프레임, 0부터), seconds, note, time.
R 표시는 <root>/bad_files.csv: video, keypoint (그 영상의 키포인트 JSON / 폴더, 프로젝트 기준), note, time.
E 표시는 <root>/range_redo.csv: video, keypoint, reference (evaluation_ranges.json에 쓰는 이름), frame (누른 영상 프레임),
note, time.

--own (data/example, live_demo.py 촬영 화면에서 찍은 원본 영상): 그 영상의 키포인트(evaluate_examples.py --extract-only 결과,
output/example_evaluate/keypoint/<word>/<class>/<video>.json)가 있으면 몸·손 점을 그리고 오른쪽에 왼손 /
오른손 확대를 붙인다. 처음에는 점만 어두운 바탕에 보이고, T를 누르면 원본 영상이 점 아래에 깔린다 (파랑 = 수어자 왼손, 빨강 = 수어자 오른손, 앱과 같은 색). 키포인트가 없으면 원본만 보인다.
여기서는 영상 프레임 = 키포인트 프레임 번호다.
"""
import argparse
import glob
from copy import deepcopy
import bisect
import math
from functools import lru_cache
from tempfile import NamedTemporaryFile
import csv
import json
import os
import re
import sys
import threading
import time
import webbrowser
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.ksl import evaluate_wrist as ev
from tools.ksl.prepare_reference import convert_frame, read_points, valid_edges, bad_pose_joints

DEFAULT_ROOT = ROOT / "output/check/face_anchor_review_all"
OWN_ROOT = ROOT / "data/example"
OWN_KEYPOINTS = ROOT / "output/example_evaluate/keypoint"
BODY = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24))
HAND = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20))
COLORS = {"left_hand": (255, 140, 60), "right_hand": (60, 60, 255)}   # BGR: left blue, right red (app colours)
VIEW_H, PANEL_W = 720, 420      # own videos: picture scaled to 720 high, hand panel on the right
MARK_FIELDS = ["video", "frame", "seconds", "note", "time"]
BAD_FIELDS = ["video", "keypoint", "note", "time"]
RANGE_FIELDS = ["video", "keypoint", "reference", "frame", "note", "time"]
REVIEW_FPS = 30                  # frame_review.py --export face writes every review video at 30 fps
CACHE_VIDEOS = 6                 # decoded videos kept in memory

lock = threading.Lock()
cache = OrderedDict()            # video -> {"fps", "w", "h", "frames": [jpeg bytes]}
state = {"root": DEFAULT_ROOT, "signers": None, "run": str(int(time.time()))}   # run: changes every start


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
REVIEW_COLORS = {'pose_openpose': (180, 180, 180), 'face_openpose': (230, 205, 95),
          'left_hand': (110, 225, 90), 'right_hand': (90, 140, 255)}
EDGES = {'pose_openpose': BODY_EDGES, 'face_openpose': FACE_EDGES,
         'left_hand': ev.HAND_EDGES, 'right_hand': ev.HAND_EDGES}
@lru_cache(maxsize=1)
def review_font():
    return ImageFont.truetype('C:/Windows/Fonts/malgun.ttf', 20)


def caption(image, lines):
    picture = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(picture)
    for xy, text in lines:
        draw.text(xy, text, font=review_font(), fill=(235, 235, 235))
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
    for part, color in REVIEW_COLORS.items():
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
    boxes['full'] = extent(p for f in frames for part in REVIEW_COLORS for p in f.get(part, []))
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
                                                    (name,) if hand_view else None)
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


TILE_W, TILE_H = 320, 360


def points(frame):
    result = {joint: point for joint in ev.UPPER_BODY
              if (point := ev.pose_point(frame, joint)) is not None}
    for hand in ev.WRISTS:
        for joint, point in enumerate(frame.get(f"{hand}_hand") or []):
            if point is not None and len(point) >= 2 and all(map(math.isfinite, point[:2])):
                result[hand, joint] = point[:2]
    return result


def render_sequence(path, hands):
    record = ev.read_record(path)
    original = ev.annotated_reference_range(record, use_overrides=False)
    current = ev.annotated_reference_range(record)
    if original is None or current is None:
        raise ValueError(f"No annotated interval: {path}")
    start, end = original
    frames = {frame['frame']: frame for frame in record['frames']}
    source = Path(record['source'])
    label_path = ev.ROOT / 'data/morpheme' / Path(*source.parts[2:]).with_name(f'{source.name}_morpheme.json')
    label = json.loads(label_path.read_text(encoding='utf-8-sig'))
    fps = record.get('fps') or (max(frames) + 1) / label['metaData']['duration']
    chosen = [start] + [round(current[0] + (current[1] - current[0]) * step / 5) for step in range(5)]
    chosen += [current[1], end, min(max(frames), end + round(fps * 0.2))]
    chosen = [min(frames, key=lambda idx: abs(idx - requested)) for requested in chosen]
    labels = ['ORIGINAL START', 'PROJECT START'] + ['IN RANGE'] * 4 + ['PROJECT END', 'ORIGINAL END', 'AFTER END']
    order = sorted(range(len(chosen)), key=lambda i: chosen[i])       # a project range may be wider than the label
    chosen, labels = [chosen[i] for i in order], [labels[i] for i in order]
    low_frame, high_frame = min(start, current[0]), max(end, current[1])
    fitting = [point for idx, frame in frames.items() if low_frame <= idx <= max(chosen)
               for point in points(frame).values()]
    if not fitting:
        raise ValueError(f"No visible points: {path}")
    low = tuple(min(p[axis] for p in fitting) for axis in (0, 1))
    high = tuple(max(p[axis] for p in fitting) for axis in (0, 1))
    scale = min((TILE_W - 36) / max(high[0] - low[0], 1),
                (TILE_H - 130) / max(high[1] - low[1], 1))
    ox = (TILE_W - scale * (low[0] + high[0])) / 2
    oy = 78 - scale * low[1]
    edges = list(ev.UPPER_BODY_EDGES) + [
        ((hand, a), (hand, b)) for hand in ev.WRISTS for a, b in ev.HAND_EDGES]
    tiles = []
    for col, idx in enumerate(chosen):
        frame = frames[idx]
        tile = np.full((TILE_H, TILE_W, 3), 25, dtype=np.uint8)
        pixels = {joint: (round(p[0] * scale + ox), round(p[1] * scale + oy))
                  for joint, p in points(frame).items()}
        for a, b in edges:
            if a in pixels and b in pixels:
                active = (a in (11, 13) and 'left' in hands) or (a in (12, 14) and 'right' in hands)
                active = active or (isinstance(a, tuple) and a[0] in hands)
                cv2.line(tile, pixels[a], pixels[b], (60, 230, 110) if active else (130, 130, 130), 2, cv2.LINE_AA)
        for hand in hands:
            if ev.WRISTS[hand] in pixels:
                cv2.circle(tile, pixels[ev.WRISTS[hand]], 4, (70, 100, 255), -1)
        status = labels[col]
        color = (255, 180, 80) if status == 'AFTER END' else (70, 230, 110) if 'PROJECT' in status else (0, 210, 255)
        cv2.putText(tile, f'{source.parent.name} f{idx} {idx/fps:.2f}s', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .5, (240, 240, 240), 1)
        cv2.putText(tile, status, (8, 44), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
        cv2.putText(tile, f'source {start}-{end} / project {current[0]}-{current[1]}', (8, 65), cv2.FONT_HERSHEY_SIMPLEX, .42, (190, 190, 190), 1)
        missing = [hand for hand in hands if not frame.get(f'{hand}_hand')]
        if missing:
            cv2.putText(tile, 'HAND MISSING: ' + ','.join(missing), (8, TILE_H - 16), cv2.FONT_HERSHEY_SIMPLEX, .42, (70, 100, 255), 1)
        if start <= idx <= end and not current[0] <= idx <= current[1]:
            cv2.rectangle(tile, (0, 72), (TILE_W - 1, TILE_H - 1), (70, 100, 255), 1)
        tiles.append(tile)
    tracks = {hand: [[idx, *point] for idx, frame in frames.items() if low_frame <= idx <= high_frame
                    and (point := ev.pose_point(frame, ev.WRISTS[hand])) is not None]
              for hand in hands}
    assert len(tiles) == 9 and chosen == sorted(chosen) and current[0] < current[1]
    return np.hstack(tiles), dict(reference=path.relative_to(ev.ROOT).as_posix(),
                                  original_range=original, project_range=current, fps=fps,
                                  sampled_frames=chosen, wrist_tracks_source_pixels=tracks)


def render_ranges(out, selected=None):
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "signer_motion_ranges.json"
    report = json.loads(manifest.read_text(encoding="utf-8")) if selected and manifest.exists() else {}
    for word, (reference_path, hand) in ev.SIGN_PROFILES.items():
        if selected and word != selected:
            continue
        paths = sorted(reference_path.parent.glob(reference_path.name.replace('REAL01', 'REAL*')))
        if not paths:
            raise ValueError(f'No signer references: {reference_path.parent}')
        hands = tuple(ev.WRISTS) if hand == 'both' else (hand,)
        rendered = [render_sequence(path, hands) for path in paths]
        sheet = np.vstack([row for row, _ in rendered])
        report[word] = [entry for _, entry in rendered]
        suffix = '_adjusted' if word == 'you' else ''
        image_path = out / f'{word}_signer_motion_ranges{suffix}.jpg'
        if not cv2.imwrite(str(image_path), sheet):
            raise OSError(f'Cannot save {image_path}')
        assert cv2.imread(str(image_path)).shape == (TILE_H * len(paths), TILE_W * 9, 3)
        print(f'{word}: {len(paths)} signers -> {image_path}', flush=True)
    manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


def export_face(args):
    if args.export == 'ranges':
        return render_ranges((args.output or ev.ROOT / 'output/check').resolve(), args.word)
    out = (args.output or ev.ROOT / 'output/check/face_anchor_review_all').resolve()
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


DEFAULT = (0., 0., 1., 0.)


def normalized(frame, point):
    left, right = (ev.pose_point(frame, j) for j in (11, 12))
    if left is None or right is None or point is None:
        return None
    scale = math.dist(left, right)
    if scale < 1:
        return None
    return ((point[0] - (left[0] + right[0]) / 2) / scale,
            (point[1] - (left[1] + right[1]) / 2) / scale)


def deform(record, bounds, transforms):
    """Shift wrist+hand together, scale its trajectory, and bend distal finger chains."""
    result = deepcopy(record)
    anchors = {}
    for frame in result["frames"]:
        if not bounds[0] <= frame["frame"] <= bounds[1]:
            continue
        for hand, (dx, dy, amplitude, bend) in transforms.items():
            wrist = ev.pose_point(frame, ev.WRISTS[hand])
            point = normalized(frame, wrist)
            if point is None:
                continue
            anchor = anchors.setdefault(hand, point)
            left, right = (ev.pose_point(frame, j) for j in (11, 12))
            scale = math.dist(left, right)
            shift = [((point[i] - anchor[i]) * (amplitude - 1) + offset) * scale
                     for i, offset in enumerate((dx, dy))]
            pose = frame["pose"][ev.WRISTS[hand]]
            frame["pose"][ev.WRISTS[hand]] = [pose[0] + shift[0], pose[1] + shift[1], *pose[2:]]
            landmarks = frame.get(f"{hand}_hand")
            if not landmarks:
                continue
            for i, p in enumerate(landmarks):
                if p is not None:
                    landmarks[i] = [p[0] + shift[0], p[1] + shift[1], *p[2:]]
            angle = math.radians(bend)
            for base in (1, 5, 9, 13, 17):
                if len(landmarks) <= base + 3 or landmarks[base + 1] is None:
                    continue
                pivot = landmarks[base + 1]
                for i in (base + 2, base + 3):
                    p = landmarks[i]
                    if p is not None:
                        x, y = p[0] - pivot[0], p[1] - pivot[1]
                        landmarks[i] = [pivot[0] + x * math.cos(angle) - y * math.sin(angle),
                                        pivot[1] + x * math.sin(angle) + y * math.cos(angle), *p[2:]]
    return result


SRC_W, SRC_H = 1920, 1080          # original video size (camera principal point ~ 955, 570)
PANEL_W, PANEL_H = 480, 270        # each panel = 1/4 scale
HOLD = 15                          # frames to hold the last pose before looping ends

BODY_PAIRS = [(1, 8), (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (8, 9), (9, 10), (10, 11),
              (8, 12), (12, 13), (13, 14), (1, 0), (0, 15), (15, 17), (0, 16), (16, 18)]
HAND_PAIRS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11),
              (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
COL_BODY, COL_FACE = (200, 200, 200), (120, 120, 120)
COL_LEFT, COL_RIGHT = (255, 140, 60), (60, 60, 255)   # signer's left = blue, right = red (BGR)


def pts(flat):
    """[x, y, c, x, y, c, ...] -> (N, 3) array scaled to the panel."""
    points = read_points({"points": flat}, "points", len(flat) // 3)
    a = np.array([[*point, 1] if point is not None else [0, 0, 0]
                  for point in points], dtype=float).reshape(-1, 3)
    a[:, 0] *= PANEL_W / SRC_W
    a[:, 1] *= PANEL_H / SRC_H
    return a


def draw_skel(img, a, pairs, col, thick):
    points = [point[:2] if point[2] > 0 else None for point in a]
    for first, second in valid_edges(points, pairs):
        cv2.line(img, tuple(map(int, first)), tuple(map(int, second)), col, thick, cv2.LINE_AA)
    for x, y, c in a:
        if c > 0:
            cv2.circle(img, (int(x), int(y)), 2, col, -1, cv2.LINE_AA)


def load_seq(folder):
    """One take folder -> list of OpenPose 'people' dicts in frame order."""
    files = sorted(glob.glob(os.path.join(folder, "*_keypoints.json")))
    return [json.loads(Path(f).read_text(encoding="utf-8-sig"))["people"] for f in files]


def render_preview(p, label, idx, total):
    img = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
    if p:
        for x, y, c in pts(p["face_keypoints_2d"]):
            if c > 0:
                cv2.circle(img, (int(x), int(y)), 1, COL_FACE, -1)
        draw_skel(img, pts(p["pose_keypoints_2d"]), BODY_PAIRS, COL_BODY, 2)
        draw_skel(img, pts(p["hand_left_keypoints_2d"]), HAND_PAIRS, COL_LEFT, 1)
        draw_skel(img, pts(p["hand_right_keypoints_2d"]), HAND_PAIRS, COL_RIGHT, 1)
    cv2.putText(img, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"{min(idx, total - 1) + 1}/{total}", (8, PANEL_H - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
    return img


def write_grid(path, seqs, labels, cols, *, all_views=False):
    """seqs side by side in a grid; shorter takes hold their last frame."""
    n = max(len(s) for s in seqs) + HOLD
    rows = -(-len(seqs) // cols)
    vw = writer(Path(path), (PANEL_W * cols, PANEL_H * rows))
    blank = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
    draw = render_checked if all_views else render_preview
    try:
        for i in range(n):
            panels = [draw(s[min(i, len(s) - 1)], lab, i, len(s)) for s, lab in zip(seqs, labels)]
            panels += [blank] * (rows * cols - len(panels))
            vw.write(np.vstack([np.hstack(panels[r * cols:(r + 1) * cols]) for r in range(rows)]))
    finally:
        vw.release()
    if verify(Path(path)) != n:
        raise OSError(f"Frame count mismatch: {path}")
    print(f"{path}  ({len(seqs)} takes, {n} frames)")


def render_checked(p, *args):
    if p:
        bad = bad_pose_joints(p)
        if bad:
            pose = list(p["pose_keypoints_2d"])
            for i in bad:
                pose[3 * i:3 * i + 2] = [0, 0]
            p = {**p, "pose_keypoints_2d": pose}
    return render_preview(p, *args)


def export_preview(view, out, word_filter=None):
    out.mkdir(parents=True, exist_ok=True)
    first = []  # (word, REAL01 sequence) for the comparison video
    for wdir in sorted(glob.glob(os.path.join(ROOT / "data/keypoint", "kr_*"))):
        word = os.path.basename(wdir)
        if word_filter and word != f"kr_{word_filter}":
            continue
        takes = sorted(glob.glob(os.path.join(wdir, "REAL*", f"*_{view}")))
        if not takes:
            print(f"{word}: no {view} view, skip")
            continue
        seqs = [load_seq(t) for t in takes]
        reals = [os.path.basename(os.path.dirname(t)) for t in takes]
        word_id = os.path.basename(takes[0]).split("_")[2]           # NIA_SL_<WORDID>_REALxx_<view>
        write_grid(f"{out}/{word}_{word_id}_{reals[0]}-{reals[-1][-2:]}_{view}.mp4",
                   seqs, [f"{word} {r}" for r in reals], cols=len(seqs))
        first.append((word, seqs[0], reals[0]))

    if first:
        write_grid(f"{out}/compare_{len(first)}words_REAL01_{view}.mp4",
                   [s for _, s, _ in first], [f"{w} {r}" for w, _, r in first], cols=min(len(first), 3))


def export_all_views(word, out):
    wdir = os.path.join(ROOT / "data/keypoint", word)
    reals = sorted(os.path.basename(p) for p in glob.glob(os.path.join(wdir, "REAL*")))
    if not reals:
        raise SystemExit(f"no takes in {wdir}")
    seqs, labels, word_id = [], [], None
    for r in reals:
        for v in VIEWS:
            take = glob.glob(os.path.join(wdir, r, f"*_{r}_{v}"))
            if not take:
                raise SystemExit(f"{word} {r}: no {v} view")
            word_id = word_id or os.path.basename(take[0]).split("_")[2]   # NIA_SL_<WORDID>_REALxx_<view>
            seqs.append(load_seq(take[0]))
            labels.append(f"{word} {r} {v}")
    out.mkdir(parents=True, exist_ok=True)
    write_grid(f"{out}/{word}_{word_id}_{reals[0]}-{reals[-1][-2:]}_allviews.mp4",
                   seqs, labels, cols=len(VIEWS), all_views=True)


class Server(ThreadingHTTPServer):
    # Windows lets a second server bind a port that is already taken when SO_REUSEADDR is on, and the browser then
    # talks to whichever one answers (an old one without --own shows no keypoints). One server per port.
    allow_reuse_address = False


def videos(root, signers=None):
    """Review videos under root (relative, '/'), comparison videos first, then each word folder.
    signers: only videos whose name has one of these IDs (REAL19 ...)."""
    found = [p.relative_to(root).as_posix() for p in root.rglob("*.mp4")]
    if signers:
        found = [v for v in found if any(f"_{s}_" in f"_{Path(v).stem}_" for s in signers)]
    return sorted(found, key=lambda v: (v.count("/"), v))


def keypoints_for(path):
    """Keypoint frames of an own recording (data/example/...mp4), by frame number, or None."""
    try:
        rel = path.resolve().relative_to(OWN_ROOT.resolve())
    except ValueError:
        return None
    kp = OWN_KEYPOINTS / rel.with_suffix(".json")
    if not kp.is_file():
        return None
    return {f["frame"]: f for f in json.loads(kp.read_text(encoding="utf-8"))["frames"]}


def _line(img, pts, pairs, color, scale, ox=0.0, oy=0.0, thick=2):
    if not pts:
        return
    xy = [None if p is None else (round(p[0] * scale + ox), round(p[1] * scale + oy)) for p in pts]
    for a, b in pairs:
        if a < len(xy) and b < len(xy) and xy[a] and xy[b]:
            cv2.line(img, xy[a], xy[b], color, thick, cv2.LINE_AA)
    for p in xy:
        if p:
            cv2.circle(img, p, thick + 1, color, -1, cv2.LINE_AA)


def hand_zoom(points, color, size, label, original=None):
    """One hand enlarged to fill its box (the box follows the hand), 'no hand' if it was not found."""
    w, h = size
    tile = np.full((h, w, 3), 26, np.uint8)
    pts = [p for p in (points or []) if p is not None]
    if pts:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        scale = min((w - 40) / max(max(xs) - min(xs), 1), (h - 60) / max(max(ys) - min(ys), 1))
        ox = w / 2 - (min(xs) + max(xs)) / 2 * scale
        oy = (h + 20) / 2 - (min(ys) + max(ys)) / 2 * scale
        _line(tile, original, HAND, (0, 225, 255), scale, ox, oy, 5)
        _line(tile, points, HAND, color, scale, ox, oy, 2)
    else:
        cv2.putText(tile, "no hand", (16, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (90, 90, 230), 2, cv2.LINE_AA)
    cv2.putText(tile, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return tile


def compose(img, frame, index, show_video=False, original=None):
    """Own recording frame + its keypoints (720 high), hands enlarged on the right.
    show_video=False: the points on a dark background (default view); True: on the camera picture (T key)."""
    scale = VIEW_H / img.shape[0]
    size = (round(img.shape[1] * scale), VIEW_H)
    view = (cv2.resize(img, size, interpolation=cv2.INTER_AREA) if show_video
            else np.full((VIEW_H, size[0], 3), 24, np.uint8))
    panel = np.full((VIEW_H, PANEL_W, 3), 20, np.uint8)
    if frame is not None:
        _line(view, frame.get("pose"), BODY, (230, 230, 230), scale)
        face = (frame.get("pose") or [])[:11]                     # nose, eyes, ears, mouth: where the head is
        _line(view, face, (), (200, 200, 200), scale)
        for hand, color in COLORS.items():
            if original is not None:
                _line(view, original.get(hand), HAND, (0, 225, 255), scale, thick=5)
            _line(view, frame.get(hand), HAND, color, scale)
        half = (VIEW_H - 40) // 2
        for j, (hand, color) in enumerate(COLORS.items()):
            label = hand.split("_")[0].upper() + " hand"
            raw = original.get(hand) if original is not None else None
            panel[j*half:(j+1)*half] = hand_zoom(frame.get(hand), color, (PANEL_W, half), label, raw)
        text = f"frame {index}"
    else:
        text = f"frame {index} | no keypoints"
    cv2.putText(panel, text, (10, VIEW_H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
    return np.hstack([view, panel])


def resolve(root, video):
    """A listed video path -> absolute path, or None (outside root / not an mp4)."""
    path = (root / video).resolve()
    if path.suffix.lower() != ".mp4" or not path.is_file() or root.resolve() not in path.parents:
        return None
    return path


def decode(path, quality=88):
    """All frames of a video as JPEG bytes (exact frames, whatever the codec)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"영상을 열 수 없습니다: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, videos_, w, h = [], [], 0, 0
    kp = keypoints_for(path)
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            i = len(frames)
            if kp is not None:                                     # own recording: points only + points on video
                source_shape = img.shape
                ok, jpg = cv2.imencode(".jpg", compose(img, kp.get(i), i, True), [cv2.IMWRITE_JPEG_QUALITY, quality])
                videos_.append(jpg.tobytes())
                img = compose(img, kp.get(i), i)
            h, w = img.shape[:2]
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
            frames.append(jpg.tobytes())
    finally:
        cap.release()
    if not frames:
        raise OSError(f"프레임이 없습니다: {path}")
    data = {"fps": fps, "w": w, "h": h, "frames": frames, "video_frames": videos_ or None}
    if kp is not None:
        data["source_shape"] = source_shape
        data["own"] = [kp.get(i, {"frame": i}) for i in range(len(frames))]
    return data


REFERENCES = ROOT / "tools/ksl/references"
NIA_ROOT = ROOT / "output/keypoints"
VIEWS = ("F", "L", "R", "U", "D")


def catalog(mode):
    """Only listed local files may be opened by the browser."""
    if mode == "own":
        return own_json_files()
    if mode == "capture":
        root, pattern = OWN_KEYPOINTS, "*/*/*.json"
    elif mode in ("nia", "views"):
        root, pattern = NIA_ROOT, "kr_*/NIA_*_F.json"
    elif mode == "camera":
        root, pattern = OWN_ROOT, "*/*/*.mp4"
    elif mode == "aug":
        root, pattern = ROOT / "output/check", "augmentation*/results.json"
    else:
        raise ValueError("Unknown review mode")
    signers = state["signers"]
    found = {}
    for path in sorted(root.glob(pattern)):
        if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
            continue
        if mode != "aug" and signers and not any(f"_{s}_" in f"_{path.stem}_" for s in signers):
            continue
        if mode in ("nia", "views") and not re.fullmatch(r"NIA_.*_REAL\d+_F", path.stem):
            continue
        found[f"{mode}/{path.relative_to(root).as_posix()}"] = path
    if mode in ("nia", "views"):
        raw = ROOT / "data/keypoint"
        for take in sorted(raw.glob("kr_*/REAL*/NIA_*_F")):
            if not take.is_dir() or not take.resolve().is_relative_to(raw.resolve()):
                continue
            if not re.fullmatch(r"NIA_.*_REAL\d+_F", take.name) or take.name.split("_")[-2] != take.parent.name:
                continue
            if signers and take.parent.name not in signers:
                continue
            key = f"{mode}/{take.parent.parent.name}/{take.name}.json"
            found.setdefault(key, take)
        if mode == "views":
            found = {key: path for key, path in found.items()
                     if path.is_dir() or (raw / path.parent.name / path.stem.split("_")[-2] / path.stem).is_dir()}
    return found


def review_path(video):
    mode = video.split("/", 1)[0]
    if mode in ("nia", "views", "capture", "camera", "aug"):
        return catalog(mode)[video]
    if video.endswith(".json"):
        return own_json_files()[video]
    return resolve(state["root"], video)


def nia_record(video):
    path = review_path(video)
    if path.is_dir():
        return path.relative_to(ROOT).as_posix()
    signer = path.stem.split("_")[-2]
    source = Path("data/keypoint") / path.parent.name / signer / path.stem
    return source.as_posix()


def view_frames(video):
    """Synchronize camera views by original frame number, including gaps."""
    folder = ROOT / nia_record(video)
    views = {}
    for side in VIEWS:
        take = folder.with_name(folder.name[:-1] + side)
        if not take.resolve().is_relative_to((ROOT / "data/keypoint").resolve()):
            raise ValueError("Invalid camera folder")
        paths = {}
        for p in take.glob(take.name + "_*_keypoints.json"):
            number = p.name[len(take.name)+1:-len("_keypoints.json")]
            if number.isdigit() and p.resolve().is_relative_to(take.resolve()):
                paths[int(number)] = p
        views[side] = paths
    return views


def draw_views(views, number):
    panels = []
    for side, paths in views.items():
        img = np.full((360, 640, 3), 24, np.uint8)
        if number in paths:
            person = json.loads(paths[number].read_text(encoding="utf-8-sig"))["people"]
            if isinstance(person, list):
                person = person[0] if person else {}
            pose = read_points(person, "pose_keypoints_2d", 25)
            for i in bad_pose_joints(person):
                if i < len(pose):
                    pose[i] = None
            _line(img, pose, BODY_EDGES, (220, 220, 220), 1/3)
            _line(img, read_points(person, "face_keypoints_2d", 70), FACE_EDGES, (220, 190, 90), 1/3, thick=1)
            for hand, color in COLORS.items():
                pts = read_points(person, "hand_" + hand.split("_")[0] + "_keypoints_2d", 21)
                _line(img, pts, HAND, color, 1/3, thick=1)
        label = f"{side}  {number}" + ("  missing" if number not in paths else "")
        cv2.putText(img, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .7, (240, 240, 240), 2)
        panels.append(img)
    panels.append(np.full_like(panels[0], 24))
    return np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])])


def load_review(video):
    path = review_path(video)
    data = load(path)
    if data["record"].get("source") != nia_record(video):
        raise ValueError("NIA source mismatch")
    data.update(w=W, h=H, video_frames=None, word=Path(video).parts[1][3:])
    if video.startswith("views/"):
        data.update(views=view_frames(video), w=1920, h=720)
    return data


def compare_record(video):
    if video.startswith("nia/"):
        data = video_data(video)
        return data["record"], data["bounds"]
    if not (video.startswith(("capture/", "kr_")) and video.endswith(".json")):
        raise ValueError("Invalid comparison source")
    record = ev.read_record(review_path(video))
    bounds = record.get("range")
    if video.startswith("capture/"):
        from tools.ksl import recognize_dtw as rd
        bounds = rd.segment(record)
    return record, bounds


def hand_limits(values):
    if len(values) != 4:
        raise ValueError("잘못된 판정 기준입니다.")
    shape, low, high, amplitude = values
    limits = {}
    if shape:
        limits["shape_joint_error_max"] = float(shape)
    if low or high:
        limits["height_range"] = [float(low), float(high)]
    if amplitude:
        limits["amplitude_error_max"] = float(amplitude)
    return limits


def saved_limits(video):
    word = Path(video).parts[1][3:]
    path = Path(__file__).with_name("rules") / f"{word}.json"
    return ev.validate_rules(json.loads(path.read_text(encoding="utf-8-sig"))) if path.is_file() else {}


@lru_cache(maxsize=6)
def comparison(video, other, case, hand, transform, revision, opposite=DEFAULT, limits=()):
    rules = {}
    if video.startswith("aug/"):
        from tools.experiments.augmentation_review import load_case
        first, second, row = load_case(video_data(video)["report"], case)
        bounds = [None, None]
        title = f"{row['단어']} · {row['수어자']} · {row['kind']} · {row['value']}"
    else:
        first, start = compare_record(video)
        if other:
            second, end = compare_record(other)
        else:
            if hand not in ev.WRISTS:
                raise ValueError("Invalid hand transform")
            transforms = {h: transform if h == hand else opposite for h in ev.WRISTS}
            for values in transforms.values():
                if len(values) != 4 or not all(lo <= v <= hi for v, lo, hi in
                                               zip(values, (-1, -1, 0, -120), (1, 1, 2, 120))):
                    raise ValueError("Invalid hand transform")
            rules = saved_limits(video)
            for side, values in limits:
                rules[side] = hand_limits(values)
            ev.validate_rules(rules)
            start = start or (first["frames"][0]["frame"], first["frames"][-1]["frame"])
            second, end = deform(first, start, transforms), start
        bounds = [start, end]
        title = Path(other).stem if other else "변형 미리보기"
    clips = [list(ev.frames_in_range(record, interval)[2]) for record, interval in zip((first, second), bounds)]
    if not all(clips):
        raise ValueError("Empty comparison interval")
    metrics = ev.compare(first, second, tuple(ev.WRISTS), *bounds, dtw=True, rules=rules)
    return clips, title, metrics


def pair_data(q):
    values = tuple(float(v) for v in q.get("transform", "0,0,1,0").split(","))
    opposite = tuple(float(v) for v in q.get("opposite", "0,0,1,0").split(","))
    limits = tuple((side, tuple(q[side].split(","))) for side in ev.WRISTS if side in q)
    return comparison(q["v"], q.get("other", ""), int(q.get("case", 0)), q.get("hand", "right"),
                      values, q.get("revision", ""), opposite, limits)


def draw_pair(clips, index, numbers):
    """Use the same shoulder-relative scale for both clips, aligned by motion progress."""
    panels = []
    for frames in clips:
        pos = round(index * (len(frames)-1) / max(1, max(map(len, clips))-1))
        frame = frames[pos]
        tile = np.full((600, 720, 3), 24, np.uint8)
        for key, edges, color in (("pose", BODY, (220, 220, 220)),
                                  ("left_hand", HAND, COLORS["left_hand"]),
                                  ("right_hand", HAND, COLORS["right_hand"])):
            points = [normalized(frame, p) for p in frame.get(key) or []]
            _line(tile, points, edges, color, 180, 360, 250)
            if numbers and key != "pose":
                draw_numbers(tile, points, lambda p: (round(360+p[0]*180), round(250+p[1]*180)))
        cv2.putText(tile, f"frame {frame['frame']}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (230, 230, 230), 2)
        panels.append(tile)
    return np.hstack(panels)


def own_json_files():
    signers = state["signers"]
    return {p.relative_to(REFERENCES).as_posix(): p for p in sorted(REFERENCES.glob("kr_*/OWN_*.json"))
            if p.resolve().is_relative_to(REFERENCES.resolve())
            and (not signers or any(f"_{s}_" in p.stem for s in signers))}


def decode_json(path):
    record = json.loads(path.read_text(encoding="utf-8-sig"))
    w, h, fps = record["width"], record["height"], float(record["fps"])
    frames = sorted(record["frames"], key=lambda f: f["frame"])
    if not frames or min(w, h, fps) <= 0 or max(w, h) > 8192 or w > 5*h:
        raise ValueError("Invalid OWN metadata")
    canvas = np.empty((h, w, 3), np.uint8)
    images = []
    for frame in frames:
        image = compose(canvas, frame, frame["frame"])
        images.append(cv2.imencode(".jpg", image)[1].tobytes())
    return {"fps": fps, "w": w, "h": h, "frames": images, "video_frames": None, "own": frames}


def smooth_hands(frames, fps, mode):
    result = [dict(frame) for frame in frames]
    for hand in COLORS:
        previous = {}
        for i, frame in enumerate(frames):
            if i and frame["frame"] != frames[i-1]["frame"] + 1:
                previous.clear()
            points = frame.get(hand) or []
            result[i][hand] = points.copy()
            for j, point in enumerate(points):
                if point is None:
                    previous.pop(j, None)
                    continue
                xy = np.array(point[:2])
                if mode == "mean":
                    if not 0 < i < len(frames)-1:
                        continue
                    neighbors = []
                    for offset in (-1, 1):
                        other = frames[i+offset]
                        adj = other.get(hand) or []
                        if other["frame"] == frame["frame"] + offset and j < len(adj) and adj[j] is not None:
                            neighbors.append(np.array(adj[j][:2]))
                    if len(neighbors) != 2:
                        continue
                    filtered = .6 * xy + .2 * (neighbors[0] + neighbors[1])
                else:
                    # One Euro, velocity in pixels per second.
                    raw, last, velocity = previous.get(j, (xy, xy, np.zeros(2)))
                    velocity += ((xy - raw) * fps - velocity) / (1 + fps / math.tau)
                    cutoff = 1 + .02 * np.linalg.norm(velocity)
                    filtered = last + (xy - last) / (1 + fps / (math.tau * cutoff))
                    previous[j] = xy, filtered, velocity
                result[i][hand][j] = filtered.tolist() + point[2:]
            if mode == "euro":
                previous = {j: value for j, value in previous.items() if j < len(points)}
    return result


def video_data(video):
    with lock:
        if video in cache:
            cache.move_to_end(video)
            return cache[video]
    if video.startswith(("nia/", "views/")):
        data = load_review(video)
    elif video.startswith("aug/"):
        report = json.loads(review_path(video).read_text(encoding="utf-8-sig"))
        data = {"report": report}
    elif video.endswith(".json"):
        data = decode_json(review_path(video))
    else:
        path = review_path(video)
        if path is None:
            raise FileNotFoundError(video)
        data = decode(path)
    with lock:
        cache[video] = data
        while len(cache) > CACHE_VIDEOS:
            cache.popitem(last=False)
    return data


def keypoint_source(video):
    """The keypoint file behind a listed video, relative to the project ('' if unknown):
    own recording -> output/example_evaluate/keypoint/<word>/<class>/<video>.json,
    face review video <word>/REALnn.mp4 -> data/keypoint/kr_<word>/REALnn (the NIA frame folder)."""
    if video.startswith("nia/"):
        return nia_record(video)
    path = review_path(video)
    if path is None:
        return ""
    try:
        rel = path.relative_to(OWN_ROOT.resolve())
        kp = OWN_KEYPOINTS / rel.with_suffix(".json")
        return kp.relative_to(ROOT).as_posix() if kp.is_file() else ""
    except ValueError:
        pass
    parts = Path(video).parts
    if len(parts) == 2 and parts[1].startswith("REAL"):
        folders = sorted((ROOT / "data/keypoint" / f"kr_{parts[0]}" / Path(parts[1]).stem).glob("*_F"))
        if folders:
            return folders[0].relative_to(ROOT).as_posix()
    return ""


def draw_numbers(img, points, pixel):
    """Label visible hand joints using their original indices."""
    occupied = []
    for i, point in enumerate(points or []):
        if point is None:
            continue
        x, y = pixel(point)
        label = str(i)
        (w, h), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .45, 1)
        candidates = [(x+dx, y+dy) for dx, dy in
                      ((5,-5), (5,16), (-w-5,-5), (-w-5,16), (15,4), (-w-15,4))]
        candidates = [(max(2, min(img.shape[1]-w-2, u)),
                       max(h+2, min(img.shape[0]-base-2, v))) for u,v in candidates]
        def score(pos):
            u,v = pos
            return sum(not (u+w < a or u > c or v < b or v-h > d)
                       for a,b,c,d in occupied)
        u,v = min(candidates, key=score)
        occupied.append((u-2,v-h-2,u+w+2,v+base+2))
        cv2.line(img, (x,y), (u+w//2,v-h//2), (170,170,170), 1, cv2.LINE_AA)
        cv2.putText(img, label, (u,v), cv2.FONT_HERSHEY_SIMPLEX, .45, (24,24,24), 3, cv2.LINE_AA)
        cv2.putText(img, label, (u,v), cv2.FONT_HERSHEY_SIMPLEX, .45, (250,250,250), 1, cv2.LINE_AA)


@lru_cache(maxsize=18)
def review_source(source):
    return load(Path(source))


def review_sources(video):
    source = keypoint_source(video)
    if source:
        return [source]
    manifest = state["root"] / "manifest.json"
    if manifest.is_file():
        for word, entry in json.loads(manifest.read_text(encoding="utf-8")).items():
            for group in entry.get("groups", []):
                if Path(group["comparison"]).name == video:
                    return [str(next((ROOT / "data/keypoint" / f"kr_{word}" / item["signer"]).glob("*_F"), ""))
                            for item in group["signers"]]
    return []


def numbered_frame(video, index, jpeg, fps, frame=None):
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    path = review_path(video)
    own = {index: frame} if frame is not None else (video_data(video).get("own") if video.endswith(".json") else keypoints_for(path))
    if own is not None:
        frame = own[index] if isinstance(own, list) else own.get(index, {})
        half = (VIEW_H - 40) // 2
        for j, hand in enumerate(COLORS):
            points = frame.get(hand)
            pts = [p for p in (points or []) if p is not None]
            if not pts:
                continue
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            scale = min((PANEL_W-40)/max(max(xs)-min(xs),1), (half-60)/max(max(ys)-min(ys),1))
            ox = PANEL_W/2-(min(xs)+max(xs))/2*scale
            oy = (half+20)/2-(min(ys)+max(ys))/2*scale
            tile = img[j*half:(j+1)*half, -PANEL_W:]
            draw_numbers(tile, points, lambda p: (round(p[0]*scale+ox), round(p[1]*scale+oy)))
    else:
        sources = review_sources(video)
        for j, source in enumerate(sources):
            if not source:
                continue
            data = video_data(video) if video.startswith("nia/") else review_source(str(ROOT / source))
            idx = index if video.startswith("nia/") else max(0, bisect.bisect_right(data["frame_ids"], index/fps*data["fps"])-1)
            frame = data["frames"][idx]
            grouped = len(sources)>1 or "/" not in video
            panel = img[j//3*480:(j//3+1)*480, j%3*640:(j%3+1)*640] if grouped else img
            for hand, x in (("left_hand",430), ("right_hand",700)):
                points = frame.get(hand)
                x0,y0,x1,y1 = extent(points or [])
                scale = min(200/max(x1-x0,1),180/max(y1-y0,1))
                sx,sy = panel.shape[1]/W,panel.shape[0]/H
                draw_numbers(panel, points, lambda p: (round((x+125+(p[0]-(x0+x1)/2)*scale)*sx),
                                                       round((435+120+(p[1]-(y0+y1)/2)*scale)*sy)))
    ok, encoded = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return encoded.tobytes() if ok else jpeg


def review_id(video):
    if video.startswith("nia/"):
        path = Path(nia_record(video))
        return f"{path.parts[2][3:]}/{path.parent.name}.mp4"
    return video.removeprefix("camera/")


def log_root(video):
    if video.startswith("nia/"):
        return DEFAULT_ROOT
    if video.startswith("camera/"):
        return OWN_ROOT
    return state["root"]


def bad_path(video=""):
    return log_root(video) / "bad_files.csv"


def read_bad(video=""):
    path = bad_path(video)
    if not path.is_file():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def set_bad(video, bad, note=""):
    """Mark (bad=True) or unmark one video's keypoint file as wrong. Returns that video's row or None."""
    with lock:
        rows = [r for r in read_bad(video) if r["video"] != review_id(video)]
        row = None
        if bad:
            row = {"video": review_id(video), "keypoint": keypoint_source(video), "note": note,
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            rows.append(row)
        bad_path(video).parent.mkdir(parents=True, exist_ok=True)
        with open(bad_path(video), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=BAD_FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: r["video"]))
        return row


def range_path(video=""):
    return log_root(video) / "range_redo.csv"


def read_range(video=""):
    path = range_path(video)
    if not path.is_file():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def set_range(video, redo, frame=0, note=""):
    """Mark (redo=True) or unmark one video as needing its evaluation range set again. Returns its row or None.
    reference: the key evaluation_ranges.json uses for that keypoint file (NIA_..._REALnn_F / OWN_...)."""
    with lock:
        rows = [r for r in read_range(video) if r["video"] != review_id(video)]
        row = None
        if redo:
            kp = keypoint_source(video)
            row = {"video": review_id(video), "keypoint": kp, "reference": Path(kp).stem if kp else "", "frame": str(frame),
                   "note": note, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            rows.append(row)
        range_path(video).parent.mkdir(parents=True, exist_ok=True)
        with open(range_path(video), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=RANGE_FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: r["video"]))
        return row


def range_record(video):
    """NIA review video <word>/REALnn.mp4 -> its keypoint record (frame numbers only), or None."""
    if video.startswith("nia/"):
        path = review_path(video)
        if path.is_dir():
            return load_review(video)["record"]
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        if record.get("source") != nia_record(video):
            raise ValueError("NIA source mismatch")
        return record
    kp = keypoint_source(video)
    if not kp.startswith("data/keypoint/"):
        return None
    folder = ROOT / kp
    prefix = folder.name + "_"
    ids = sorted(int(f.name[len(prefix):-len("_keypoints.json")]) for f in folder.glob(prefix + "*_keypoints.json"))
    if not ids:
        return None
    return {"source": kp, "frames": [{"frame": i} for i in ids]}


def own_reference(video):
    """Own recording with keypoints -> (word, clip record, reference path), else None. The path may not exist yet:
    the clip was not added with add_reference.py."""
    from tools.ksl import add_reference as ar
    path = review_path(video)
    try:
        rel = path.relative_to(OWN_ROOT.resolve())
    except (AttributeError, ValueError):
        return None
    word, kp = rel.parts[0], OWN_KEYPOINTS / rel.with_suffix(".json")
    if not kp.is_file() or word not in ar.rd.WORDS + tuple(ar.rd.PART_WORDS):
        return None
    folder = ar.rd.OWN_REF_ROOT / f"kr_{word}"
    source = f'"source":{json.dumps(path.stem)}'
    target = next((p for p in sorted(folder.glob("OWN_*.json"))                # added with --signer: other name
                   if source in p.read_text(encoding="utf-8")[:400]), None)
    return word, json.loads(kp.read_text(encoding="utf-8")), target or folder / f"{ar.reference_name(word, path.stem)}.json"


def own_range_info(video, n):
    """range_info of an own recording (video frame = keypoint frame). label: the Segmenter's interval."""
    from tools.ksl import add_reference as ar
    own = own_reference(video)
    if own is None or not own[1]["frames"]:
        return None
    _, record, target = own
    ids = [f["frame"] for f in record["frames"]]
    entry = read_ranges().get(target.stem)
    auto = ar.rd.segment(record)
    return {"reference": target.stem, "kp_frames": list(range(n)), "label": auto,
            "current": (entry["start_frame"], entry["end_frame"]) if entry else auto,
            "limit": (min(ids), max(ids)), "overridden": entry is not None, "own": True, "template": target.is_file()}


def cut_own_reference(video, bounds):
    """Cut an own recording's reference again (bounds None: the Segmenter's interval). Not added yet: only checked."""
    from tools.ksl import add_reference as ar
    _, record, target = own_reference(video)
    ref = ar.slim(record, Path(video).stem, bounds)
    if ref is None or not any(f.get("left_hand") or f.get("right_hand") for f in ref["frames"]):
        raise ValueError("이 구간에는 손 키포인트가 없어서 정답 템플릿으로 쓸 수 없어요.")
    if target.is_file():
        target.write_text(json.dumps(ref, separators=(",", ":")), encoding="utf-8")


def range_info(video, n):
    """Evaluation range of a NIA review video or an own recording (own_range_info), in keypoint frame numbers:
    kp_frames: keypoint frame shown at each video frame (as frame_review.py --export face samples them),
    current: range in use now (label + evaluation_ranges.json), label: range from data/morpheme (None: no label),
    limit: what evaluation_ranges.json may hold (the whole clip, also outside the label), overridden: has an entry."""
    record = range_record(video)
    if record is None:
        return own_range_info(video, n)
    ids = [f["frame"] for f in record["frames"]]
    source = Path(record["source"])
    annotation = ROOT / "data/morpheme" / Path(*source.parts[2:]).with_name(f"{source.name}_morpheme.json")
    fps = REVIEW_FPS
    if annotation.is_file():
        fps = (ids[-1] + 1) / json.loads(annotation.read_text(encoding="utf-8-sig"))["metaData"]["duration"]
    kp_frames = ids if video.startswith("nia/") else [
        ids[max(0, bisect.bisect_right(ids, step / REVIEW_FPS * fps) - 1)] for step in range(n)]
    label = ev.annotated_reference_range(record, use_overrides=False)
    try:
        current = ev.annotated_reference_range(record)
    except ValueError:                                           # a broken entry: show the label range
        current = label
    settings = read_ranges()
    return {"reference": source.name, "kp_frames": kp_frames, "current": current, "label": label,
            "limit": (ids[0], ids[-1]), "overridden": source.name in settings}


def check_nia_range(video, bounds):
    """Refuse a range the recognizer could not load as a reference (no hand in it; 이름 무엇: one word cut off)."""
    source = Path(keypoint_source(video))
    path = ROOT / "output/keypoints" / source.parts[2] / f"{source.name}.json"
    if not path.is_file() and not video.startswith("nia/"):
        return
    record = range_record(video) if video.startswith("nia/") else ev.read_record(path)
    if not any(f.get("left_hand") or f.get("right_hand") for f in ev.frames_in_range(record, bounds)[2]):
        raise ValueError("이 구간에는 손 키포인트가 없어서 정답으로 쓸 수 없어요.")
    if source.parts[2] == "kr_what_name":
        first, second = (ev.annotated_morpheme_range(record, i) for i in (0, 1))
        if bounds[0] >= first[1] - 1 or bounds[1] <= second[0] + 1:
            raise ValueError(f"이름({first[0]}~{first[1]})과 무엇({second[0]}~{second[1]})이 모두 들어가야 해요.")


def read_ranges():
    if not ev.RANGE_SETTINGS.is_file():
        return {}
    return json.loads(ev.RANGE_SETTINGS.read_text(encoding="utf-8-sig"))


def write_ranges(settings):
    """evaluation_ranges.json in its own layout: one reference per line, existing order kept."""
    body = ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in settings.items())
    temp = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", newline="\r\n", dir=ev.RANGE_SETTINGS.parent,
                                delete=False) as f:
            temp = Path(f.name)
            f.write("{\n" + body + "\n}\n")
        temp.replace(ev.RANGE_SETTINGS)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def set_eval_range(video, start=None, end=None, reset=False):
    """Save (or with reset remove) the evaluation range of a video, in keypoint frame numbers.
    Own recording: its reference is cut again to that range.
    start / end None: keep the current one. Returns the new range_info (without kp_frames)."""
    n = len(video_data(video)["frames"])                      # before the lock: video_data takes it too
    with lock:
        info = range_info(video, n)
        if info is None:
            raise ValueError("이 영상은 구간을 정할 수 없어요 (키포인트가 없거나 비교 영상이에요).")
        settings = read_ranges()
        bounds = None
        if reset:
            settings.pop(info["reference"], None)
        else:
            cur = info["current"] or info["limit"]
            lo, hi = info["limit"]
            a, b = cur[0] if start is None else int(start), cur[1] if end is None else int(end)
            if not a < b:
                raise ValueError(f"시작({a})이 끝({b})보다 앞이어야 해요.")
            if a < lo or b > hi:
                raise ValueError(f"영상 {lo}~{hi} 안에서만 정할 수 있어요 (지금 {a}~{b}).")
            if video.startswith("nia/") and (a not in info["kp_frames"] or b not in info["kp_frames"]):
                raise ValueError("실제 키포인트가 있는 프레임을 선택하세요.")
            bounds = (a, b)
            settings[info["reference"]] = {"start_frame": a, "end_frame": b}
        if info.get("own"):                                       # first: a refused range is not saved
            cut_own_reference(video, bounds)
        elif bounds:
            check_nia_range(video, bounds)
        write_ranges(settings)
        if video.startswith("nia/"):
            cache.pop(video, None)
        info = range_info(video, n)
        info.pop("kp_frames")
        return info


def marks_path(video=""):
    return log_root(video) / "frame_marks.csv"


def read_marks(video=""):
    path = marks_path(video)
    if not path.is_file():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_marks(rows, video=""):
    marks_path(video).parent.mkdir(parents=True, exist_ok=True)
    with open(marks_path(video), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MARK_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["video"], int(r["frame"]))))


def set_mark(video, frame, note, fps, remove=False):
    """Add / replace (or remove) the mark of one video frame. Returns that video's marks."""
    with lock:
        rows = [r for r in read_marks(video) if not (r["video"] == video and int(r["frame"]) == frame)]
        if not remove:
            rows.append({"video": video, "frame": str(frame), "seconds": f"{frame / fps:.2f}", "note": note,
                         "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        write_marks(rows, video)
        return [r for r in rows if r["video"] == video]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype, cache_ok=False):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600" if cache_ok else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def js(self, obj, code=200):
        self.send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
            if url.path == "/api/videos":
                mode = q.get("mode", "video")
                if mode != "video":
                    files = list(catalog(mode))
                    return self.js({"run": state["run"], "videos": files, "own": mode in ("own", "capture")})
                files = videos(state["root"], state["signers"])
                if not files and (references := own_json_files()):
                    return self.js({"root": str(REFERENCES), "run": state["run"], "videos": list(references), "own": True})
                return self.js({"root": str(state["root"]), "run": state["run"],
                                "videos": files,
                                "bad": {r["video"]: r["note"] for r in read_bad()},
                                "range": {r["video"]: r["note"] for r in read_range()}})
            if url.path == "/api/info":
                video = q["v"]
                d = video_data(video)
                if "report" in d:
                    cases = d["report"]["사례"]
                    return self.js({"cases": [{"id": i, "word": row["단어"], "signer": row["수어자"],
                                               "kind": row["kind"]} for i, row in enumerate(cases)
                                              if not row.get("excluded") and
                                              (not state["signers"] or row["수어자"] in state["signers"])]})
                if "views" in d:
                    return self.js({"n": len(d["frames"]), "fps": d["fps"], "w": d["w"], "h": d["h"],
                                    "marks": [], "has_video": False, "frame_ids": d["frame_ids"]})
                if "own" in d and video.endswith(".json"):
                    return self.js({"n": len(d["frames"]), "fps": d["fps"], "w": d["w"], "h": d["h"],
                                    "marks": [], "has_video": False, "frame_ids": [f["frame"] for f in d["own"]]})
                marks = [r for r in read_marks(video) if r["video"] == video]
                bad = next((r for r in read_bad(video) if r["video"] == review_id(video)), None)
                return self.js({"n": len(d["frames"]), "fps": d["fps"], "w": d["w"], "h": d["h"], "marks": marks,
                                "rules": saved_limits(video) if video.startswith("nia/") else {},
                                "has_video": d["video_frames"] is not None,
                                "frame_ids": d.get("frame_ids"),
                                "bad": bad, "keypoint": keypoint_source(q["v"]),
                                "range": next((r for r in read_range(video) if r["video"] == review_id(video)), None),
                                "eval": range_info(q["v"], len(d["frames"]))})
            if url.path == "/api/pair":
                clips, title, metrics = pair_data(q)
                hand = q.get("hand", "right")
                wrists = [normalized(f, ev.pose_point(f, ev.WRISTS[hand])) for f in clips[1]]
                return self.js({"n": max(map(len, clips)), "title": title, "metrics": metrics,
                                "wrists": wrists, "frame_ids": [f["frame"] for f in clips[0]]})
            if url.path == "/frame":
                i = int(q["i"])
                if q.get("pair") == "1":
                    clips, _, _ = pair_data(q)
                    if not 0 <= i < max(map(len, clips)):
                        raise ValueError("Invalid frame")
                    image = draw_pair(clips, i, q.get("k") == "1")
                    return self.send(200, cv2.imencode(".jpg", image)[1].tobytes(), "image/jpeg")
                d = video_data(q["v"])
                frames = d["video_frames"] if q.get("bg") == "1" and d["video_frames"] else d["frames"]
                if 0 <= i < len(frames):
                    if "views" in d:
                        image = draw_views(d["views"], d["frame_ids"][i])
                        return self.send(200, cv2.imencode(".jpg", image)[1].tobytes(), "image/jpeg", cache_ok=True)
                    if q["v"].startswith("nia/"):
                        image = render(d, i, d["word"])
                        body = cv2.imencode(".jpg", image)[1].tobytes()
                        if q.get("k") == "1":
                            body = numbered_frame(q["v"], i, body, d["fps"])
                        return self.send(200, body, "image/jpeg")
                    body = frames[i]
                    frame = None
                    mode = q.get("filter")
                    if mode in ("mean", "euro") and "own" in d:
                        with lock:
                            if mode not in d:
                                d[mode] = smooth_hands(d["own"], d["fps"], mode)
                        frame = d[mode][i]
                        canvas = np.empty(d.get("source_shape", (d["h"], d["w"], 3)), np.uint8)
                        raw = d["own"][i] if q.get("overlay") == "1" else None
                        image = compose(canvas, frame, frame["frame"], original=raw)
                        body = cv2.imencode(".jpg", image)[1].tobytes()
                    if q.get("k") == "1":
                        body = numbered_frame(q["v"], i, body, d["fps"], frame)
                    return self.send(200, body, "image/jpeg", cache_ok=True)
        except (KeyError, ValueError, FileNotFoundError, IndexError, TypeError) as exc:
            if url.path.startswith("/api/"):
                return self.js({"error": str(exc)}, 404)
            pass
        except OSError as e:
            return self.js({"error": str(e)}, 500)
        self.send(404, b"not found", "text/plain")

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            video = body["video"]
            if not (video.startswith("nia/") or video.endswith(".mp4")) or not review_path(video):
                return self.js({"error": "not found"}, 404)
            if urlparse(self.path).path == "/api/bad":
                return self.js({"bad": set_bad(body["video"], bool(body.get("bad")), str(body.get("note", "")))})
            if urlparse(self.path).path == "/api/range":
                return self.js({"range": set_range(body["video"], bool(body.get("redo")), int(body.get("frame", 0)),
                                                   str(body.get("note", "")))})
            if urlparse(self.path).path == "/api/eval":
                return self.js(set_eval_range(body["video"], body.get("start"), body.get("end"), bool(body.get("reset"))))
            if urlparse(self.path).path == "/api/mark":
                data = video_data(video)
                fps = data["fps"]
                if video.startswith("nia/") and int(body["frame"]) not in data["frame_ids"]:
                    raise ValueError("Invalid frame")
                return self.js(set_mark(body["video"], int(body["frame"]), str(body.get("note", "")), fps,
                                        bool(body.get("remove"))))
            self.js({"error": "not found"}, 404)
        except PermissionError:
            self.js({"error": "frame_marks.csv / bad_files.csv / range_redo.csv / evaluation_ranges.json이 다른 프로그램(Excel 등)에서 열려 있어요. 닫고 다시 해 주세요."}, 409)
        except (KeyError, ValueError, TypeError) as e:
            self.js({"error": str(e)}, 400)


PAGE = r"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>프레임 단위 확인</title>
<style>
body{margin:0;font-family:"Malgun Gothic",system-ui,sans-serif;background:#16141d;color:#e8e4f0;display:flex;height:100vh}
#side{width:270px;overflow:auto;border-right:1px solid #2c2838;padding:8px;font-size:13px;flex:none}
#side .dir{color:#9a93ad;margin:10px 4px 4px;font-weight:700}
#side a{display:flex;align-items:center;gap:2px;padding:4px 8px;border-radius:6px;color:#d8d2e6;text-decoration:none;cursor:pointer}
#side a.on{background:#3b3550;color:#fff}#side a .n{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#side a .m{color:#ffb22c;flex:none;margin-left:4px}#side a .x,#side a .e{flex:none}#side a .x{color:#ff5b6e;font-weight:700;margin-left:4px}
#side a .e{color:#5bc8ff;font-weight:700;margin-left:4px}
#rangebox{display:none;background:#123a52;color:#cdeeff;border:1px solid #5bc8ff;border-radius:6px;padding:4px 10px}
#evalbox{color:#9be6a8}#evalbox b{color:#c8ffd0}
#slider{accent-color:#6fd88a}
#badbox{display:none;background:#5a1622;color:#ffd0d6;border:1px solid #ff5b6e;border-radius:6px;padding:4px 10px}
#main{flex:1;display:flex;flex-direction:column;min-width:0;padding:10px;gap:8px}
#view{flex:1;display:flex;align-items:center;justify-content:center;min-height:0;background:#0d0c12;border-radius:8px}
#img{max-width:100%;max-height:100%;image-rendering:auto}
#img.drag{touch-action:none;cursor:grab}
#transform input{width:90px;vertical-align:middle}
#other{max-width:55vw}
#bar{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
button,select,input{font:inherit;background:#2a2638;color:#eee;border:1px solid #3d3850;border-radius:6px;padding:5px 10px}
button:hover{background:#3a3550}#slider{flex:1;min-width:200px}
#pos{font-variant-numeric:tabular-nums;min-width:230px}
#note{flex:1;min-width:160px}#marks{font-size:13px;max-height:110px;overflow:auto}
#marks span{display:inline-block;margin:2px 6px 2px 0;padding:2px 8px;border-radius:10px;background:#4a3a14;color:#ffd27a;cursor:pointer}
#marks span.on{outline:2px solid #ffb22c}
.mk{color:#ffb22c;font-weight:700}.help{color:#8c859f;font-size:12px}#err{color:#ff7b8c}
</style></head><body>
<div id="side"></div>
<div id="main">
 <div id="bar">
  <select id="source" aria-label="검토 자료" onchange="init()">
   <option value="video">검토 영상</option>
   <option value="camera">촬영 영상</option>
   <option value="own">OWN 정답 JSON</option>
   <option value="capture">촬영 키포인트</option>
   <option value="nia">NIA 정면</option>
   <option value="views">NIA 다각도</option>
   <option value="compare">정답 · 촬영 비교</option>
   <option value="aug">증강 비교</option>
   <option value="play">동작 변형</option>
  </select>
  <select id="other" aria-label="비교 대상" hidden onchange="openPair()"></select>
  <span id="transform" hidden>
   <select id="hand" aria-label="변형할 손" onchange="selectHand()"><option value="right">오른손</option><option value="left">왼손</option></select>
   <label>좌우 <input type="range" id="dx" min="-1" max="1" step=".01" value="0"></label>
   <label>높이 <input type="range" id="dy" min="-1" max="1" step=".01" value="0"></label>
   <label>이동량 <input type="range" id="amp" min="0" max="2" step=".05" value="1"></label>
   <label>손끝 회전 <input type="range" id="bend" min="-120" max="120" step="1" value="0"></label>
   <button onclick="resetTransform()">초기화</button>
   <details><summary>선택한 손의 임시 판정 기준</summary>
    <label>관절 차이 상한(°) <input type="number" id="shapeLimit" step="any" min="0"></label>
    <label>높이 하한 <input type="number" id="heightLow" step="any"></label>
    <label>높이 상한 <input type="number" id="heightHigh" step="any"></label>
    <label>이동량 차이 상한 <input type="number" id="motionLimit" step="any" min="0"></label>
    <button onclick="applyLimits()">적용</button> 빈칸은 기준 미설정
   </details>
  </span>
  <span id="metrics"></span>
 </div>
 <div id="bar"><b id="title">영상을 고르세요</b><span id="badbox"></span><span id="rangebox"></span><span id="evalbox"></span><span id="err"></span></div>
 <div id="view"><img id="img" alt=""></div>
 <div id="bar">
  <button onclick="seek(0)">⏮</button><button onclick="step(-10)">-10</button><button onclick="step(-1)">◀</button>
  <button id="play" onclick="toggle()">▶ 재생</button>
  <button onclick="step(1)">▶</button><button onclick="step(10)">+10</button><button onclick="seek(n-1)">⏭</button>
  <select id="speed"><option value="0.25">0.25배</option><option value="0.5">0.5배</option><option value="1" selected>1배</option></select>
  <input id="slider" type="range" min="0" value="0" oninput="pause();seek(+this.value)">
  <span id="pos">-</span>
 </div>
 <div id="bar">
  <input id="note" placeholder="메모 (예: 오른손 엄지 튐)" onkeydown="if(event.key==='Enter'){event.preventDefault();mark();this.blur()}else if(event.key==='Escape')this.blur()">
  <button onclick="mark()">M 이 프레임 표시</button><button onclick="unmark()">표시 지우기</button>
  <button onclick="toggleBad()">R 이 JSON 이상함 표시 / 해제</button>
  <button onclick="toggleRange()">E 구간 재지정 필요 / 해제</button>
  <span id="evalctl" style="display:none"><button onclick="setEval('start')">[ 여기서 시작</button><button onclick="setEval('end')">] 여기서 끝</button><button onclick="resetEval()">구간 원래대로</button></span>
  <button id="kbtn" onclick="toggleNumbers()">K 번호 표시</button>
  <span id="filters" hidden>
    <button onclick="selectFilter('')" data-filter="">원본</button>
    <button onclick="selectFilter('mean')" data-filter="mean">가중평균</button>
    <button onclick="selectFilter('euro')" data-filter="euro">One Euro</button>
    <button onclick="compareOriginal()" id="overlay">P 원본 겹치기</button>
  </span>
  <button id="vbtn" onclick="toggleVideo()" style="display:none">T 영상 보기</button>
 </div>
 <div id="marks"></div>
 <div class="help">← → 또는 A D 1프레임 (Shift 10) · Space 재생 · Home/End · ↑ ↓ 영상 이동 · M 프레임 표시 · [ ] Evaluation 구간 시작/끝 (evaluation_ranges.json에 저장) · T 영상 보기/숨기기 (직접 찍은 영상) · R 이 영상의 JSON 전체 이상함 · E Evaluation 구간 재지정 필요 (R·E 모두 메모 칸 = 이유, 메모 후 Esc → R/E) · 표시는 frame_marks.csv / bad_files.csv / range_redo.csv에 저장</div>
</div>
<script>
let run='',showNumbers=false,showVideo=false,hasVideo=false,list=[],cur=null,n=0,fps=30,fi=0,timer=null,imgs=[],marks=[],counts={},badMap={},curBad=null,curKp='',rangeMap={},curRange=null,ev=null;
const $=id=>document.getElementById(id);
const defaultHelp=document.querySelector('.help').textContent;
const simpleHelp='← → 프레임 이동 · Shift 10프레임 · Space 재생 · Home/End · ↑ ↓ 파일 이동';
const sliders=['dx','dy','amp','bend'];
const limits=['shapeLimit','heightLow','heightHigh','motionLimit'];
let transforms={},rules={};
let mode='video',pair=false,pairQuery='',generation=0,revision=0,wrists=[],drag=null;
function resetTransform(){
  transforms={};
  sliders.forEach((key,i)=>$(key).value=[0,0,1,0][i]);
  if(cur&&mode==='play')openPair();
}
function selectHand(){
  const hand=$('hand').value;
  sliders.forEach((key,i)=>$(key).value=(transforms[hand]||[0,0,1,0])[i]);
  limits.forEach((key,i)=>$(key).value=rules[hand]?.[i]??'');
  openPair();
}
function applyLimits(){
  rules[$('hand').value]=limits.map(key=>$(key).value);
  openPair();
}
let changeTimer;
function changeTransform(){
  transforms[$('hand').value]=sliders.map(k=>$(k).value);
  pause();clearTimeout(changeTimer);
  changeTimer=setTimeout(()=>{if(mode==='play')openPair()},70);
}
for(const key of sliders)$(key).oninput=changeTransform;
const picture=$('img');
picture.draggable=false;
picture.onpointerdown=e=>{
  if(mode!=='play'||!n)return;
  const wrist=wrists[Math.round(fi*(wrists.length-1)/Math.max(1,n-1))];
  if(!wrist)return;
  const rect=picture.getBoundingClientRect(),scale=rect.width/1440;
  const x=(e.clientX-rect.left)/scale,y=(e.clientY-rect.top)/scale;
  if(Math.hypot(x-1080-wrist[0]*180,y-250-wrist[1]*180)>35)return;
  pause();picture.setPointerCapture(e.pointerId);
  drag={x:e.clientX,y:e.clientY,dx:+$('dx').value,dy:+$('dy').value,scale};
};
picture.onpointermove=e=>{
  if(!drag||mode!=='play')return;
  $('dx').value=drag.dx+(e.clientX-drag.x)/(180*drag.scale);
  $('dy').value=drag.dy+(e.clientY-drag.y)/(180*drag.scale);
  changeTransform();
};
picture.onlostpointercapture=()=>{drag=null};
function pairParams(){
  const q=new URLSearchParams({v:cur,revision,hand:$('hand').value,transform:sliders.map(k=>$(k).value).join(',')});
  if(mode==='aug')q.set('case',$('other').value);
  if(mode==='compare')q.set('other',$('other').value);
  if(mode==='play'){
    const other=$('hand').value==='left'?'right':'left';
    if(transforms[other])q.set('opposite',transforms[other].join(','));
    for(const [key,values] of Object.entries(rules))q.set(key,values.join(','));
  }
  return q.toString();
}
async function openPair(){
  if(!cur||mode!=='play'&&!$('other').value)return;
  pause();
  const request=++generation,query=pairParams();
  const res=await fetch('/api/pair?'+query),d=await res.json();
  if(request!==generation)return;
  if(!res.ok){$('err').textContent=d.error;$('img').removeAttribute('src');n=0;return}
  $('err').textContent='';
  pairQuery=query;n=d.n;fps=30;frameIds=d.frame_ids;wrists=d.wrists;
  $('slider').max=n-1;
  $('title').textContent=cur+'  ↔  '+d.title;
  $('metrics').textContent=Object.entries(d.metrics).map(([hand,r])=>{
    const num=k=>r[k]==null?'–':r[k].toFixed(2);
    const status={pass:'통과',fail:'초과',unconfigured:'미설정',insufficient_data:'검출 부족'};
    const checks=mode==='play'?' · 모양 '+status[r.shape_status]+' / 높이 '+status[r.height_status]+' / 이동 '+status[r.amplitude_status]:'';
    return (hand==='left'?'왼손':'오른손')+' 위치 '+num('position_error')+' · 관절 '+num('shape_joint_error_max')+'° · 이동 '+num('amplitude_error')+checks;
  }).join('  /  ');
  loadImgs();seek(fi);
}
function options(items){
  $('other').replaceChildren(...items.map(([id,text])=>new Option(text,id)));
}
async function pairOptions(v,request){
  if(mode==='play'){
    const data=await (await fetch('/api/info?v='+encodeURIComponent(v))).json();
    if(request!==generation)return;
    if(data.error){$('err').textContent=data.error;return}
    transforms={};rules={};$('hand').value='right';
    for(const [side,r] of Object.entries(data.rules||{}))
      rules[side]=[r.shape_joint_error_max??'',...(r.height_range||['','']),r.amplitude_error_max??''];
    return selectHand();
  }
  if(mode==='aug'){
    const res=await fetch('/api/info?v='+encodeURIComponent(v)),d=await res.json();
    if(request!==generation)return;
    if(!res.ok){$('err').textContent=d.error;return}
    options(d.cases.map(c=>[c.id,(c.id+1)+' · '+c.word+' '+c.signer+' '+c.kind]));
  }else{
    const word=v.split('/')[1].slice(3);
    const sources=await Promise.all(['own','capture','nia'].map(m=>fetch('/api/videos?mode='+m).then(r=>r.json())));
    if(request!==generation)return;
    const matches=sources.flatMap(r=>r.videos).filter(f=>f!==v&&(f.startsWith('kr_'+word+'/')||
      f.startsWith('capture/'+word+'/')||f.startsWith('nia/kr_'+word+'/')));
    options(matches.map(f=>[f,f]));
  }
  if($('other').options.length)openPair();
  else $('err').textContent='비교할 자료가 없습니다.';
}
async function init(){
  pause();cur=null;n=0;fi=0;mode=$('source').value;
  clearTimeout(changeTimer);drag=null;picture.classList.toggle('drag',mode==='play');
  const request=++generation;
  pair=['compare','aug','play'].includes(mode);
  $('side').replaceChildren();$('img').removeAttribute('src');$('marks').replaceChildren();
  for(const id of ['err','title','pos','metrics','evalbox','rangebox','badbox'])$(id).textContent='';
  $('slider').style.background='';$('slider').max=0;ev=null;
  $('other').hidden=!pair||mode==='play';$('other').replaceChildren();
  $('transform').hidden=mode!=='play';
  const r=await (await fetch('/api/videos?mode='+(['compare','play'].includes(mode)?'nia':mode))).json();
  if(request!==generation)return;
  list=r.videos;badMap=r.bad||{};rangeMap=r.range||{};run=r.run;
  if(mode==='video'&&r.own){mode='own';$('source').value=mode}
  if(mode==='video'&&!list.length){$('source').value='nia';return init()}
  ownMode=pair||['own','views','capture'].includes(mode);
  for(const control of $('note').parentElement.children)
    control.hidden=ownMode&&!['kbtn','filters','vbtn'].includes(control.id);
  $('filters').hidden=true;$('vbtn').style.display='none';$('evalctl').style.display='none';
  $('kbtn').hidden=mode==='views';
  document.querySelector('.help').textContent=ownMode?simpleHelp+(mode==='views'?'':' · K 번호 표시'):defaultHelp;
  if(mode==='play')document.querySelector('.help').textContent+=' · 오른쪽 화면의 손목을 끌어 이동';
  let dir=null;
  for(const v of list){
    const d=v.includes('/')?v.slice(0,v.lastIndexOf('/')):'비교 영상';
    if(d!==dir){const group=document.createElement('div');group.className='dir';group.textContent=d;$('side').append(group);dir=d}
    const link=document.createElement('a');link.dataset.v=v;link.title=v;link.onclick=()=>open_(v);
    for(const cls of ['n','x','e','m']){
      const span=document.createElement('span');span.className=cls;
      span.textContent=cls==='n'?label(v).replace(/\.json$/,''):cls==='x'&&v in badMap?'X':cls==='e'&&v in rangeMap?'E':'';
      link.append(span);
    }
    $('side').append(link);
  }
  if(list.length)open_(list[0]);
  else $('err').textContent='선택한 자료가 없습니다.';
}
function label(v){   // file name without what the folder already says: hello/normal/hello_normal_REAL21_20261223_152211.mp4 -> REAL21 12-23 15:22:11
  const parts=v.split('/');let f=parts.pop().replace(/\.mp4$/i,'');
  const pre=parts.join('_')+'_';if(parts.length&&f.startsWith(pre))f=f.slice(pre.length);
  return f.replace(/(?:^|_)\d{4}(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})$/,(m,mo,d,h,mi,se)=>(m.startsWith('_')?' ':'')+`${mo}-${d} ${h}:${mi}:${se}`)}
async function open_(v){
  pause();cur=v;n=0;fi=0;ev=null;const request=++generation;
  $('slider').style.background='';$('pos').textContent='';$('note').value='';
  $('filters').hidden=true;$('vbtn').style.display='none';
  $('evalctl').style.display='none';$('evalbox').textContent='';$('marks').replaceChildren();
  $('badbox').style.display='none';$('rangebox').style.display='none';
  $('img').removeAttribute('src');$('err').textContent='';$('title').textContent=v+' (불러오는 중...)';
  document.querySelectorAll('#side a').forEach(a=>a.classList.toggle('on',a.dataset.v===v));
  if(pair){$('other').replaceChildren();$('metrics').textContent='';return pairOptions(v,request)}
  const res=await fetch('/api/info?v='+encodeURIComponent(v));const d=await res.json();
  if(request!==generation)return;
  if(d.error||!res.ok){$('err').textContent=d.error||'열 수 없음';return}
  if(cur!==v)return;
  frameIds=d.frame_ids;
  n=d.n;fps=d.fps;marks=d.marks;curBad=d.bad;curKp=d.keypoint||'';curRange=d.range;ev=d.eval;showBad();showRange();$('slider').max=n-1;$('title').textContent=`${v}  (${d.w}×${d.h}, ${fps.toFixed(1)} fps, ${n}프레임)`;
  hasVideo=d.has_video;activeFilter='';overlay=false;$('filters').hidden=!(['own','capture'].includes(mode)||hasVideo);
  loadImgs();showMode();$('evalctl').style.display=ev?'':'none';
  seek(0);showMarks();
}
let activeFilter='',overlay=false;
function selectFilter(mode){
  if(!n||$('filters').hidden)return;
  pause();
  showVideo=false;
  activeFilter=mode;
  if(!mode)overlay=false;
  loadImgs();showMode();seek(fi);
}
function compareOriginal(){
  if(!activeFilter)return;
  overlay=!overlay;
  loadImgs();showMode();seek(fi);
}
function loadImgs(){const bg=hasVideo&&showVideo&&!activeFilter?1:0;   // preload the frames of the current view
  if(pair||mode==='nia'||mode==='views'){imgs=[];return}
  imgs=[];for(let i=0;i<n;i++){const im=new Image();im.src=`/frame?v=${encodeURIComponent(cur)}&i=${i}&bg=${bg}&k=${showNumbers?1:0}&run=${run}&filter=${activeFilter}&overlay=${+overlay}`;imgs.push(im)}}
function showMode(){const b=$('vbtn');b.style.display=hasVideo&&!activeFilter?'':'none';
  for(const button of $('filters').querySelectorAll('button')){
    const selected=button.id==='overlay'?overlay:button.dataset.filter===activeFilter;
    button.setAttribute('aria-pressed',selected);
    button.style.outline=selected?'2px solid #5bc8ff':'';
  }
  $('overlay').disabled=!activeFilter;
  $('overlay').textContent=overlay?'P 원본 숨기기 (노란색)':'P 원본 겹치기';
  $('overlay').style.color=overlay?'#ffe100':'';
  b.textContent=showVideo?'T 영상 숨기기 (키포인트만)':'T 영상 보기 (키포인트 아래)'}
function toggleNumbers(){if(mode==='views')return;showNumbers=!showNumbers;$('kbtn').textContent=showNumbers?'K 번호 숨기기':'K 번호 표시';if(cur&&n){loadImgs();seek(fi)}}
function toggleVideo(){if(!hasVideo||activeFilter)return;showVideo=!showVideo;loadImgs();showMode();seek(fi)}
function seek(i){if(!cur||!n)return;fi=Math.max(0,Math.min(n-1,i));$('slider').value=fi;
  const q=pair?pairQuery+'&pair=1':'v='+encodeURIComponent(cur)+'&run='+run+'&revision='+revision;
  $('img').src=imgs[fi]?imgs[fi].src:'/frame?'+q+'&i='+fi+'&k='+Number(showNumbers);
  if(pair){$('pos').textContent=(fi+1)+' / '+n;return}
  if(ownMode){
    $('pos').textContent=`키포인트 프레임 ${frameIds[fi]} · ${fi+1} / ${n} · ${((frameIds[fi]-frameIds[0])/fps).toFixed(2)}s`;
    return;
  }
  const m=marks.find(r=>+r.frame===storedFrame());
  $('pos').innerHTML=`영상 프레임 <b>${fi}</b> / ${n-1} · ${(fi/fps).toFixed(2)}s`+(ev?` · 키포인트 프레임 <b>${ev.kp_frames[fi]}</b>`:'')+(m?` <span class="mk">● 표시됨</span>`:'');
  showEval();
  if(mode==='nia')$('pos').textContent='원본 프레임 '+frameIds[fi]+' · '+(fi+1)+' / '+n+' · '+(frameIds[fi]/fps).toFixed(2)+'s';
  $('note').value=m?m.note:'';document.querySelectorAll('#marks span').forEach(s=>s.classList.toggle('on',+s.dataset.f===storedFrame()))}
function step(d){pause();seek(fi+d)}
function play(){if(timer||!cur||!n)return;$('play').textContent='❚❚ 멈춤';
  timer=setInterval(()=>{if(fi>=n-1){pause();return}seek(fi+1)},1000/(fps*+$('speed').value))}
function pause(){clearInterval(timer);timer=null;$('play').textContent='▶ 재생'}
function toggle(){timer?pause():play()}
async function post(body){const r=await fetch('/api/mark',{method:'POST',body:JSON.stringify(body)});const d=await r.json();
  if(body.video!==cur)return;
  if(!r.ok){$('err').textContent=d.error;return}marks=d;showMarks();seek(fi)}
function storedFrame(){return mode==="nia"?frameIds[fi]:fi}
function mark(){if(cur)post({video:cur,frame:storedFrame(),note:$('note').value})}
function unmark(){if(cur)post({video:cur,frame:storedFrame(),remove:true})}
function showMarks(){
  $('marks').textContent=marks.length?'표시한 프레임: ':'';
  for(const r of marks){
    const span=document.createElement('span');
    span.dataset.f=r.frame;span.title=r.note||'';
    span.textContent=r.frame+(r.note?' · '+r.note:'');
    span.onclick=()=>{pause();seek(mode==='nia'?frameIds.indexOf(+r.frame):+r.frame)};
    $('marks').append(span);
  }
  const a=document.querySelector(`#side a[data-v="${cur}"] .m`);if(a)a.textContent=marks.length?'●'+marks.length:'';
}
function showBad(){const b=$('badbox');
  if(curBad){b.style.display='inline-block';b.textContent='✖ 이상한 JSON'+(curBad.note?' · '+curBad.note:'')+(curKp?'  ('+curKp+')':'')}
  else b.style.display='none';
  const a=document.querySelector(`#side a[data-v="${cur}"] .x`);if(a)a.textContent=curBad?'✖':''}
async function toggleBad(){if(!cur)return;
  const r=await fetch('/api/bad',{method:'POST',body:JSON.stringify({video:cur,bad:!curBad,note:$('note').value})});const d=await r.json();
  if(!r.ok){$('err').textContent=d.error;return}curBad=d.bad;if(curBad)badMap[cur]=curBad.note;else delete badMap[cur];showBad()}
function showRange(){const b=$('rangebox');
  if(curRange){b.style.display='inline-block';b.textContent='⟷ 구간 재지정 필요 (프레임 '+curRange.frame+')'+(curRange.note?' · '+curRange.note:'')}
  else b.style.display='none';
  const a=document.querySelector(`#side a[data-v="${cur}"] .e`);if(a)a.textContent=curRange?'⟷':''}
async function toggleRange(){if(!cur)return;
  const r=await fetch('/api/range',{method:'POST',body:JSON.stringify({video:cur,redo:!curRange,frame:storedFrame(),note:$('note').value})});const d=await r.json();
  if(!r.ok){$('err').textContent=d.error;return}curRange=d.range;if(curRange)rangeMap[cur]=curRange.note;else delete rangeMap[cur];showRange()}
function showEval(){const b=$('evalbox');if(!ev){b.textContent='';$('slider').style.background='';return}
  const c=ev.current,k=ev.kp_frames[fi],inR=c&&c[0]<=k&&k<=c[1];
  b.innerHTML=c?`Evaluation <b>${c[0]}~${c[1]}</b>${ev.overridden?' (직접 지정)':ev.own?' (자동)':' (라벨)'} ${ev.overridden&&ev.label?` · ${ev.own?'자동':'라벨'} ${ev.label[0]}~${ev.label[1]}`:''} · 지정 가능 ${ev.limit[0]}~${ev.limit[1]} · 지금 ${inR?'<b>구간 안</b>':'구간 밖'}${ev.own&&!ev.template?' · 아직 정답 템플릿에 없음':''}`:'Evaluation 구간 없음 · [ ]로 지정';
  if(c){const first=ev.kp_frames.findIndex(x=>x>=c[0]),last=ev.kp_frames.reduce((a,x,i)=>x<=c[1]?i:a,-1);   // range on the slider
    const p=i=>(i/Math.max(n-1,1)*100).toFixed(2)+'%';
    $('slider').style.background=first>=0&&last>=first?`linear-gradient(90deg,#2a2638 ${p(first)},#2f6b3d ${p(first)},#2f6b3d ${p(last)},#2a2638 ${p(last)})`:''}}
async function postEval(body){const target=cur;const r=await fetch('/api/eval',{method:'POST',body:JSON.stringify({video:cur,...body})});const d=await r.json();
  if(target!==cur||!ev)return;
  if(!r.ok){$('err').textContent=d.error;return}$('err').textContent='';Object.assign(ev,d);revision++;if(mode==='nia')seek(fi);showEval()}
function setEval(which){if(cur&&ev)postEval({[which]:ev.kp_frames[fi]})}
function resetEval(){if(cur&&ev&&confirm(`이 영상의 evaluation_ranges.json 줄을 지우고 ${ev.own?'자동으로 찾은':'라벨'} 구간으로 되돌릴까요?`))postEval({reset:true})}
function nav(d){const i=list.indexOf(cur)+d;if(i>=0&&i<list.length)open_(list[i])}
document.addEventListener('keydown',e=>{
  if(ownMode && ['KeyM','KeyR','KeyE','BracketLeft','BracketRight'].includes(e.code))return;
  if(e.target.tagName==='SELECT'||e.target.tagName==='INPUT'&&e.target.id!=='slider')return;const k=e.code;
  if(k==='Space'){e.preventDefault();toggle()}
  else if(['ArrowRight','ArrowLeft','KeyD','KeyA'].includes(k)&&!e.ctrlKey&&!e.metaKey&&!e.altKey){e.preventDefault();step((k==='ArrowRight'||k==='KeyD'?1:-1)*(e.shiftKey?10:1))}
  else if(k==='ArrowDown'){e.preventDefault();nav(1)}else if(k==='ArrowUp'){e.preventDefault();nav(-1)}
  else if(k==='Home'){e.preventDefault();step(-n)}else if(k==='End'){e.preventDefault();step(n)}
  else if(k==='KeyM'){e.preventDefault();pause();$('note').focus()}
  else if(k==='KeyR'){e.preventDefault();toggleBad()}
  else if(k==='KeyE'){e.preventDefault();toggleRange()}
  else if(e.key==='['){e.preventDefault();setEval('start')}else if(e.key===']'){e.preventDefault();setEval('end')}
  else if(k==='KeyP'&&!e.ctrlKey&&!e.metaKey&&!e.altKey){e.preventDefault();if(!e.repeat)compareOriginal()}
  else if(k==='KeyK'){e.preventDefault();if(!e.repeat)toggleNumbers()}
  else if(k==='KeyT'){e.preventDefault();toggleVideo()}});
let ownMode=false;
let frameIds=[];
init();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description="확인용 영상을 프레임 단위로 보기")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="영상 폴더 (기본: output/check/face_anchor_review_all)")
    ap.add_argument("--own", action="store_true", help="직접 찍은 영상 (data/example) + 추출한 키포인트")
    ap.add_argument("--signer", nargs="+", help="이 수어자 영상만, 예: --signer 19 21 22 23")
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--export", choices=("face", "ranges", "preview", "all-views"),
                    help="얼굴 영상, 동작 구간 이미지, 단일 방향 영상, 다각도 영상 중 하나를 저장")
    ap.add_argument("--word", choices=NAMES, help="출력할 단어")
    ap.add_argument("--view", choices=VIEWS, default="F", help="단일 방향 영상의 촬영 방향")
    ap.add_argument("--output", type=Path, help="출력 폴더")
    a = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")
    if a.export in ("face", "ranges"):
        if a.export == "ranges" and a.word and a.word not in ev.SIGN_PROFILES:
            ap.error(f"No range profile for {a.word}")
        return export_face(a)
    if a.export in ("preview", "all-views"):
        out = (a.output or ROOT / "preview").resolve()
        if a.export == "preview":
            return export_preview(a.view, out, a.word)
        words = [f"kr_{a.word}"] if a.word else sorted(p.name for p in (ROOT / "data/keypoint").glob("kr_*"))
        for word in words:
            export_all_views(word, out)
        return
    root = OWN_ROOT if a.own else a.root if a.root.is_absolute() else ROOT / a.root
    if a.signer:
        from tools.ksl.add_reference import signer_id
        state["signers"] = [signer_id(s) for s in a.signer]
    if not root.is_dir() and not own_json_files() and not catalog("nia"):
        raise SystemExit(f"폴더가 없습니다: {root} (먼저 tools/ksl/frame_review.py --export face 실행)")
    state["root"] = root.resolve()
    os.chdir(ROOT)
    try:
        srv = Server(("127.0.0.1", a.port), Handler)
    except OSError:
        raise SystemExit(f"포트 {a.port}을(를) 이미 다른 프로그램이 쓰고 있어요. 예전에 켠 frame_review가 있으면 그 창에서 "
                         f"Ctrl+C로 끄거나, --port 8768처럼 다른 포트로 실행하세요.")
    url = f"http://127.0.0.1:{a.port}/"
    count = len(videos(state["root"], state["signers"]))
    print(f"프레임 단위 확인: {url}   ({count}개 영상, {state['root']})  Ctrl+C로 종료", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
