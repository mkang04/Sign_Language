"""안녕하세요: 오른손 검지 끝이 왼쪽 전완을 따라 이동했는지 검사.

2D 근접은 실제 접촉을 증명하지 않는다. 단위는 매 프레임의 왼쪽 전완 길이.
고정 시간/원본 프레임 번호를 쓰지 않아 속도와 촬영 배율에 독립적이다.
"""
import numpy as np

MAX_DISTANCE = .55
MIN_PROGRESS = .20
MIN_ALONG = -.25
MAX_ALONG = 1.60  # 손가락 끝은 왼손목보다 조금 밖으로 나갈 수 있음


def check_frames(frames, pose_point):
    observations = []
    for i, frame in enumerate(frames):
        elbow, wrist = pose_point(frame, 13), pose_point(frame, 15)
        hand = frame.get('right_hand')
        if elbow is None or wrist is None or not hand or len(hand) <= 8 or hand[8] is None:
            continue
        tip = np.asarray(hand[8][:2], float)
        axis = np.subtract(wrist, elbow)
        length = float(np.linalg.norm(axis))
        if not np.all(np.isfinite(tip)) or not np.isfinite(length) or length < 1:
            continue
        delta = tip - elbow
        along = float(delta @ axis / length**2)
        distance = float(abs(axis[0]*delta[1]-axis[1]*delta[0]) / length**2)
        if MIN_ALONG <= along <= MAX_ALONG and distance <= MAX_DISTANCE:
            observations.append((i, along))
    # Ordered positive progress rejects a static touch and the reversed motion.
    minimum, progress, pair = float('inf'), 0., None
    start = None
    for i, along in observations:
        if along - minimum > progress:
            progress, pair = along - minimum, [start, i]
        if along < minimum:
            minimum, start = along, i
    passed = len(observations) >= 2 and progress >= MIN_PROGRESS
    return {'passed': bool(passed),
            'reason': None if passed else 'hello_sweep_missing',
            'progress': float(progress), 'near_frames': len(observations),
            'sample_pair': pair,
            'thresholds': {'max_distance': MAX_DISTANCE, 'min_progress': MIN_PROGRESS,
                           'along_range': [MIN_ALONG, MAX_ALONG]}}
