"""Weak offline suppression of isolated hand-landmark spikes; never edits the source.

Uses one preceding/following frame after robust hand-translation alignment. This is applied to
completed clips, not the shared ASL extractor. Missing values and endpoints stay raw.
"""
from copy import deepcopy

import numpy as np

PALM = (0, 5, 9, 13, 17)
STRENGTH = .25
MAX_CORRECTION = .06  # hand size; cap each correction, even for large outliers
MIN_RESIDUAL = .08  # ignore tiny motion; correct only clear isolated spikes


def _xy(points):
    out = np.full((21, 2), np.nan)
    if points is not None:
        for i, point in enumerate(points[:21]):
            if point is not None and len(point) >= 2 and np.isfinite(point[:2]).all():
                out[i] = point[:2]
    return out


def stabilize(record):
    """Return (independent corrected copy, diagnostics). All 21 points of both hands.

    A spike must reverse direction and exceed both local motion and a hand-size
    floor. Only 25% of its residual is corrected, capped at 6% of hand size.
    Median inter-frame displacement preserves coherent translation; fast whole-hand motion
    and missing/gapped frames are left intact. XY only; z/confidence untouched.
    """
    result = deepcopy(record)
    indexed = sorted(enumerate(record['frames']), key=lambda pair: pair[1]['frame'])
    frames = [f for _, f in indexed]
    times = np.array([f['frame'] for f in frames], dtype=float)
    gaps = np.diff(times)
    step = float(np.median(gaps[gaps > 0])) if np.any(gaps > 0) else 1.
    changes = []
    for hand in ('left', 'right'):
        values = np.array([_xy(f.get(hand+'_hand')) for f in frames])
        if len(values) < 3:
            continue
        centers = np.full((len(values), 2), np.nan)
        sizes = np.full(len(values), np.nan)
        for t, points in enumerate(values):
            palm = points[list(PALM)]
            palm = palm[np.isfinite(palm).all(axis=1)]
            if len(palm) >= 3:
                centers[t] = np.median(palm, axis=0)
                distances = np.linalg.norm(palm-centers[t], axis=1)
                sizes[t] = max(1., 2*float(np.median(distances)))
        for t in range(1, len(frames)-1):
            if not (0 < times[t]-times[t-1] <= 1.5*step
                    and 0 < times[t+1]-times[t] <= 1.5*step):
                continue
            if not np.isfinite(centers[t-1:t+2]).all():
                continue
            weight = (times[t]-times[t-1])/(times[t+1]-times[t-1])
            before=values[t]-values[t-1]
            after=values[t+1]-values[t]
            valid_before=before[np.isfinite(before).all(axis=1)]
            valid_after=after[np.isfinite(after).all(axis=1)]
            if min(len(valid_before),len(valid_after)) < 10:
                continue
            before=before-np.median(valid_before,axis=0)
            after=after-np.median(valid_after,axis=0)
            residual=weight*after-(1-weight)*before
            amplitude = np.linalg.norm(residual,axis=1)
            motion = np.linalg.norm(before+after,axis=1)
            reversal = np.sum(before*after,axis=1) < 0
            size = float(np.median(sizes[t-1:t+2]))
            targets = np.flatnonzero(reversal & np.isfinite(amplitude)
                                     & (amplitude > np.maximum(MIN_RESIDUAL*size,.75*motion)))
            frame = result['frames'][indexed[t][0]]
            for joint in targets:
                delta = residual[joint]*min(STRENGTH,MAX_CORRECTION*size/amplitude[joint])
                point = frame[hand+'_hand'][joint]
                point[:2] = (values[t,joint]+delta).tolist()
                # Pose wrists are independent detections: do not propagate a hand correction to them.
                changes.append({'frame':int(times[t]),'hand':hand,'joint':int(joint),
                                'correction_pixels':float(np.linalg.norm(delta)),
                                'residual_pixels':float(amplitude[joint]),'hand_size':size})
    return result, {'strength':STRENGTH,'max_hand_fraction':MAX_CORRECTION,'minimum_hand_fraction':MIN_RESIDUAL,
                    'changes':changes,'changed_points':len(changes)}
