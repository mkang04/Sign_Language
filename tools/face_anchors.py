"""Common XY face anchors, using the signer's anatomical left/right.

OpenPose face-70 and MediaPipe face-468 retain their own topology; only these
anatomical anchors correspond. The nose/ears use body points in both sources.
"""

import math


def point(points, index, *, visibility=False):
    if not points or index >= len(points):
        return None
    value = points[index]
    if value is None or len(value) < 2 or not all(math.isfinite(v) for v in value[:2]):
        return None
    if visibility and len(value) >= 4 and (not math.isfinite(value[3]) or value[3] < .5):
        return None
    return list(value[:2])


def _anchors(body, face, mapping, *, visibility=False):
    result = {name: point(body if part == 'body' else face, index,
                          visibility=visibility and part == 'body')
              for name, (part, index) in mapping.items()}
    left, right = result['mouth_left'], result['mouth_right']
    result['mouth_center'] = [(a + b) / 2 for a, b in zip(left, right)] if left and right else None
    return result


def openpose_anchors(body, face):
    return _anchors(body, face, {
        'nose': ('body', 0), 'chin': ('face', 8),
        'mouth_left': ('face', 54), 'mouth_right': ('face', 48),
        'ear_left': ('body', 18), 'ear_right': ('body', 17)})


def mediapipe_anchors(pose, face):
    return _anchors(pose, face, {
        'nose': ('body', 0), 'chin': ('face', 152),
        'mouth_left': ('face', 291), 'mouth_right': ('face', 61),
        'ear_left': ('body', 7), 'ear_right': ('body', 8)}, visibility=True)
