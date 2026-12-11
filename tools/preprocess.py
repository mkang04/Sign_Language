"""Shared preprocessing: keypoint dict (tools/keypoints.py format) -> fixed-size feature array for the model.

The same preprocess() must run on the training data, in the inference code and on user videos, so import it,
never re-implement it.

    from preprocess import preprocess
    x = preprocess(kp)        # kp = JSON dict from keypoints.extract_keypoints() or data/keypoint_trim/*.json
    x.shape == (T, F)         # (32, 104), float32

Steps (in order)
  1. points     x, y only (no z: the Korean data comes from 2D OpenPose). Pose POSE_IDX (9 points that also exist in
                OpenPose BODY_25: nose, eyes, shoulders, elbows, wrists) + left hand 21 + right hand 21 = 51 points.
  2. gaps       pose: every missing frame interpolated (or nearest frame at the ends).
                hands: a dropout of <= MAX_GAP frames between two detections of the same hand is interpolated;
                longer dropouts and frames before the first / after the last detection stay missing.
  3. normalize  origin = shoulder centre, unit = shoulder width (pose 11-12), both the median over the clip.
  4. resample   the whole clip to T frames, evenly spaced in time (any fps / length -> T). Hands: linear between two
                present frames, else the nearest frame's state.
  5. features   per frame [pose 9 x (x, y), left hand 21 x (x, y), right hand 21 x (x, y), left present, right present];
                a missing hand is 0 with its present flag 0.
No left/right mirroring (decided 2026-12-03).

usage (build the training set from the trimmed English keypoints):
    .venv\\Scripts\\python.exe tools\\preprocess.py
    .venv\\Scripts\\python.exe tools\\preprocess.py --background
        # + word "none" (거절): 수어가 아닌 동작. 원본 영상에서 수동 구간 앞(준비) / 뒤(손 내리기) 부분, 그리고
        # 구간 첫머리의 손 올리기를 자동으로 찾아 만든 "손 올리고 멈춤", "손 올렸다 내림" (background_pieces 참고)
        # -> data/processed/en_T32_bg/ (meta.csv에 kind, source_word 열 추가)
outputs: data/processed/en_T32/
    X.npy (N, T, F) float32 · meta.csv (one row per sample: index, word, video, split, signer, dataset, hand, frames...)
    config.json (every setting + feature names, to reproduce or load the data)
"""
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "tools", "asl"), os.path.join(ROOT, "tools")]

T = 32
MAX_GAP = 3
POSE_IDX = [0, 2, 5, 11, 12, 13, 14, 15, 16]
POSE_LABELS = ["nose", "left_eye", "right_eye", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
               "left_wrist", "right_wrist"]
L_SH, R_SH = 3, 4                     # positions of shoulders inside POSE_IDX
HANDS = ("left_hand", "right_hand")
N_POSE, N_HAND = len(POSE_IDX), 21
F = N_POSE * 2 + 2 * N_HAND * 2 + 2   # 104


def feature_names():
    from keypoints import HAND_NAMES
    names = [f"pose_{p}_{c}" for p in POSE_LABELS for c in "xy"]
    for h in ("left", "right"):
        names += [f"{h}_{p}_{c}" for p in HAND_NAMES for c in "xy"]
    return names + ["left_present", "right_present"]


def to_arrays(kp):
    """-> pose (n, 9, 2), hands (n, 2, 21, 2); NaN where not detected."""
    n = len(kp["frames"])
    pose = np.full((n, N_POSE, 2), np.nan, np.float64)
    hands = np.full((n, 2, N_HAND, 2), np.nan, np.float64)
    for i, f in enumerate(kp["frames"]):
        if f["pose"]:
            pose[i] = np.asarray(f["pose"], np.float64)[POSE_IDX, :2]
        for h, part in enumerate(HANDS):
            if f[part]:
                hands[i, h] = np.asarray(f[part], np.float64)[:, :2]
    return pose, hands


def fill_gaps(a, max_gap=None):
    """Interpolate missing frames of a (n, ...) array along time. A frame is missing when its first value is NaN.
    max_gap=None: fill everything (ends take the nearest frame). Else only inner runs of <= max_gap frames."""
    a = a.copy()
    ok = ~np.isnan(a.reshape(len(a), -1)[:, 0])
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return a
    if max_gap is None:
        t = np.arange(len(a))
        flat = a.reshape(len(a), -1)
        for j in range(flat.shape[1]):
            flat[:, j] = np.interp(t, idx, flat[idx, j])
        return flat.reshape(a.shape)
    for a0, a1 in zip(idx[:-1], idx[1:]):
        gap = a1 - a0 - 1
        if 0 < gap <= max_gap:
            for k in range(1, gap + 1):
                w = k / (gap + 1)
                a[a0 + k] = (1 - w) * a[a0] + w * a[a1]
    return a


def normalize(pose, hands):
    """Shift to the shoulder centre and scale by the shoulder width (clip medians)."""
    centre = np.nanmedian((pose[:, L_SH] + pose[:, R_SH]) / 2, axis=0)
    width = np.nanmedian(np.linalg.norm(pose[:, L_SH] - pose[:, R_SH], axis=-1))
    if not np.isfinite(width) or width < 1e-6:
        raise ValueError("no usable shoulders in this clip")
    return (pose - centre) / width, (hands - centre) / width


def resample(pose, hands, t_out=T):
    """Evenly spaced in time: n frames -> t_out frames."""
    n = len(pose)
    pos = np.linspace(0, n - 1, t_out)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, n - 1)
    w = (pos - i0)[:, None, None]
    p = (1 - w) * pose[i0] + w * pose[i1]
    h = np.full((t_out, 2, N_HAND, 2), np.nan)
    present = np.zeros((t_out, 2), np.float32)
    ok = ~np.isnan(hands[:, :, 0, 0])                              # (n, 2)
    for k in range(t_out):
        for s in range(2):
            a, b, wk = i0[k], i1[k], w[k, 0, 0]
            if ok[a, s] and ok[b, s]:
                h[k, s] = (1 - wk) * hands[a, s] + wk * hands[b, s]
            else:
                near = a if wk < 0.5 else b
                if ok[near, s]:
                    h[k, s] = hands[near, s]
            present[k, s] = not np.isnan(h[k, s, 0, 0])
    return p, h, present


def preprocess(kp, t_out=T, max_gap=MAX_GAP):
    """Keypoint dict -> (t_out, F) float32. See the module docstring for the steps."""
    pose, hands = to_arrays(kp)
    if np.isnan(pose[:, :, 0]).all():
        raise ValueError("no pose detected in any frame")
    pose = fill_gaps(pose)
    hands = np.stack([fill_gaps(hands[:, s], max_gap) for s in range(2)], axis=1)
    pose, hands = normalize(pose, hands)
    p, h, present = resample(pose, hands, t_out)
    h = np.nan_to_num(h, nan=0.0)
    x = np.concatenate([p.reshape(t_out, -1), h.reshape(t_out, -1), present], axis=1)
    return x.astype(np.float32)


RAISE_TRAVEL = 0.6     # the hand raise ends when the top wrist has covered this share of the way to the sign height
HOLD_SEC = 0.8         # raise + hold: how long the raised hand is held still (live stillness cut needs >= 1 s in all)
MIN_HAND_FRAMES = 4    # a background piece needs at least this many frames with a hand


def raise_end(kp, start, end):
    """Last frame (0-based) of the hand raise inside the trimmed sign [start, end], or None.
    Height = the higher wrist, in shoulder widths from the shoulder centre. The sign height is the median over the
    last two thirds of the clip; the raise ends at the first frame that has covered RAISE_TRAVEL of the way there
    from the first frame with a hand."""
    pose, hands = to_arrays(kp)
    if np.isnan(pose[:, :, 0]).all():
        return None
    pose = fill_gaps(pose)
    cy = np.nanmedian((pose[:, L_SH, 1] + pose[:, R_SH, 1]) / 2)
    w = np.nanmedian(np.linalg.norm(pose[:, L_SH] - pose[:, R_SH], axis=-1))
    wrist = hands[start:end + 1, :, 0, 1]
    seen = ~np.isnan(wrist).all(1)
    if seen.sum() < MIN_HAND_FRAMES:
        return None
    y = (np.where(seen, np.nanmin(np.where(np.isnan(wrist), np.inf, wrist), 1), np.nan) - cy) / w
    first = int(np.flatnonzero(seen)[0])
    top = np.nanmedian(y[len(y) // 3:])
    if not y[first] - top > 0.1:                       # the hand never goes up (already at sign height)
        return None
    k = np.flatnonzero(seen & ((y[first] - y) / (y[first] - top) >= RAISE_TRAVEL))
    return start + int(k[0]) if len(k) else None


def background_pieces(kp, start, end):
    """Movements that are not a sign, cut from one raw recording whose sign is frames [start, end] (0-based):
        before       raw frames before the sign (preparation)               if they have hands
        after        raw frames after the sign (lowering the hands)         if they have hands
        raise_hold   the hand raise of this sign, then the hand held still for HOLD_SEC
        raise_lower  the hand raise of this sign, then the same frames backwards (the hand goes down again)
    -> list of (kind, keypoint dict)."""
    frames = kp["frames"]
    has = lambda fs: sum(bool(f["left_hand"] or f["right_hand"]) for f in fs)  # noqa: E731
    out = []
    for kind, fs in (("before", frames[:start]), ("after", frames[end + 1:])):
        if has(fs) >= MIN_HAND_FRAMES:
            out.append((kind, fs))
    k = raise_end(kp, start, end)
    if k is not None:
        up = frames[start:k + 1]
        out.append(("raise_hold", up + [frames[k]] * max(1, round(HOLD_SEC * (kp["fps"] or 30)))))
        out.append(("raise_lower", up + up[::-1]))
    return [(kind, kp | {"frames": fs}) for kind, fs in out]


def main():
    from extract_all import load_splits
    background = "--background" in sys.argv
    out_dir = f"data/processed/en_T{T}" + ("_bg" if background else "")
    trim = [r for r in csv.DictReader(open("data/trim_meta.csv", encoding="utf-8-sig")) if r["status"] == "done"]
    splits = load_splits()
    reviews = {}
    if os.path.exists("output/hand_review.csv"):
        reviews = {r["video"]: r["review"] for r in csv.DictReader(open("output/hand_review.csv", encoding="utf-8-sig"))}
    X, meta = [], []
    for r in trim:
        path = f"data/keypoint_trim/en_{r['word']}/{r['video']}.json"
        kp = json.load(open(path, encoding="utf-8"))
        x = preprocess(kp)
        split, signer = splits.get(r["video"] + ".mp4", ("", ""))
        pose, hands = to_arrays(kp)
        X.append(x)
        meta.append({"index": len(meta), "word": r["word"], "video": r["video"], "split": split, "signer": signer,
                     "dataset": "WLASL" if r["video"].startswith("wlasl_") else "ASL Citizen",
                     "hand": reviews.get(r["video"], kp["dominant_hand"]), "hand_reviewed": int(r["video"] in reviews),
                     "frames": len(kp["frames"]), "fps": round(kp["fps"], 3),
                     "left_present": round(float(x[:, -2].mean()), 3), "right_present": round(float(x[:, -1].mean()), 3),
                     "max_gap": r["max_gap"], "keypoint": path, "kind": "sign"})
        if background:
            raw_path = f"data/keypoint/en_{r['word']}/{r['video']}.json"
            raw = json.load(open(raw_path, encoding="utf-8"))
            for kind, piece in background_pieces(raw, int(r["trim_start"]) - 1, int(r["trim_end"]) - 1):
                xb = preprocess(piece)
                X.append(xb)
                meta.append(meta[-1] | {"index": len(meta), "word": "none", "kind": kind, "keypoint": raw_path,
                                        "frames": len(piece["frames"]), "source_word": r["word"],
                                        "left_present": round(float(xb[:, -2].mean()), 3),
                                        "right_present": round(float(xb[:, -1].mean()), 3)})
    for m in meta:
        m.setdefault("source_word", m["word"])
    X = np.stack(X)
    if not np.isfinite(X).all():
        raise SystemExit("non-finite values in X")
    os.makedirs(out_dir, exist_ok=True)
    np.save(f"{out_dir}/X.npy", X)
    with open(f"{out_dir}/meta.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    cfg = {"T": T, "max_gap": MAX_GAP, "pose_idx": POSE_IDX, "pose_labels": POSE_LABELS, "coords": "x, y",
           "normalize": "origin = shoulder centre, unit = shoulder width (clip medians)", "mirror": False,
           "resample": "whole clip evenly spaced in time", "missing_hand": "0 with present flag 0",
           "F": F, "features": feature_names(), "source": "data/keypoint_trim (trim_meta.csv status done)",
           "n": len(X)}
    if background:
        cfg |= {"background": "word none = background_pieces() of data/keypoint (raw) around the manual trim",
                "raise_travel": RAISE_TRAVEL, "hold_sec": HOLD_SEC, "min_hand_frames": MIN_HAND_FRAMES,
                "kinds": {k: sum(m["kind"] == k for m in meta) for k in sorted({m["kind"] for m in meta})}}
    json.dump(cfg, open(f"{out_dir}/config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{out_dir}: X {X.shape}  ({len(set(m['word'] for m in meta))} words)")


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
