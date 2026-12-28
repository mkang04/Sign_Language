"""안녕하세요: 오른손 검지 끝이 왼쪽 전완을 따라 이동했는지 검사.

2D 근접은 실제 접촉을 증명하지 않는다. 단위는 매 프레임의 왼쪽 전완 길이.
고정 시간/원본 프레임 번호를 쓰지 않아 속도와 촬영 배율에 독립적이다.
"""
import numpy as np

MAX_DISTANCE = .55
MIN_PROGRESS = .20
MIN_ALONG = -.25
MAX_ALONG = 1.60  # 손가락 끝은 왼손목보다 조금 밖으로 나갈 수 있음
MIN_SEEN = 10     # sweep_hint: 손과 팔이 함께 보인 프레임이 이보다 적으면 판단하지 않음 (앱 웹캠은 초당 약 10장)
ARMS = {"right": (13, 15), "left": (14, 16)}   # 쓰는 손 -> 반대쪽 팔의 pose (팔꿈치, 손목)


def check_frames(frames, pose_point, hand_side="right"):
    elbow_id, wrist_id = ARMS[hand_side]
    observations, seen = [], 0
    for i, frame in enumerate(frames):
        elbow, wrist = pose_point(frame, elbow_id), pose_point(frame, wrist_id)
        hand = frame.get(f'{hand_side}_hand')
        if elbow is None or wrist is None or not hand or len(hand) <= 8 or hand[8] is None:
            continue
        tip = np.asarray(hand[8][:2], float)
        axis = np.subtract(wrist, elbow)
        length = float(np.linalg.norm(axis))
        if not np.all(np.isfinite(tip)) or not np.isfinite(length) or length < 1:
            continue
        seen += 1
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
            'progress': float(progress), 'near_frames': len(observations), 'seen_frames': seen,
            'sample_pair': pair,
            'thresholds': {'max_distance': MAX_DISTANCE, 'min_progress': MIN_PROGRESS,
                           'along_range': [MIN_ALONG, MAX_ALONG]}}


def sweep_hint(frames, pose_point):
    """따라 하기 안내용 (불합격 아님): 어느 손으로든 반대쪽 팔을 쓸었으면 None.
    아니면 (코드, 쓰는 손, 진행량). sweep_short = 팔 근처지만 덜 움직임, sweep_far = 손끝이 팔에서 멂.
    손과 팔이 충분히 보이지 않았으면 쓸지 않은 것인지 알 수 없으므로 None."""
    tries = {side: check_frames(frames, pose_point, side) for side in ARMS}
    if any(t['passed'] for t in tries.values()):
        return None
    if max(t['seen_frames'] for t in tries.values()) < MIN_SEEN:
        return None
    side = max(tries, key=lambda s: (tries[s]['progress'], tries[s]['near_frames']))      # 같으면 오른손
    best = tries[side]
    return ('sweep_short' if best['near_frames'] >= 2 else 'sweep_far'), side, best['progress']
