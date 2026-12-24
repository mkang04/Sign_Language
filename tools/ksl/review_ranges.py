"""Render each sign's five frontal signers across source/project motion ranges.

Run: .venv/Scripts/python.exe tools/ksl/review_ranges.py
Writes output/check/<sign>_signer_motion_ranges.jpg and signer_motion_ranges.json.
You's adjusted sheet uses _adjusted.jpg so the original comparison stays available.
Only source keypoints and timing are read; no camera, extraction or evaluation is run.
"""

import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.ksl import evaluate_wrist as ev  # noqa: E402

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


def main():
    out = ev.ROOT / 'output/check'
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for word, (reference_path, hand) in ev.SIGN_PROFILES.items():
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
    (out / 'signer_motion_ranges.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
