"""추론: 영상 파일 (또는 키포인트 JSON) -> {표현 id, ASL 라벨, 신뢰도}.

학습과 같은 코드를 import해서 같은 파이프라인을 쓴다:
    keypoints.extract_keypoints  (MediaPipe Holistic, 고정 설정)
    -> segment()                 원본 영상에서 수어 구간만 잘라냄 (trimmed=True면 건너뜀)
    -> preprocess.preprocess     (T=32, F=104, 어깨 기준 정규화)
    -> models/en_v3/model.pt의 신경망 앙상블 (softmax 평균)

    from infer import Recognizer
    rec = Recognizer()                                  # models/en_v3
    rec.predict_video("clip.mp4")                       # 원본 영상: 수어 구간을 자동으로 잘라냄
    rec.predict_video("clip_trimmed.mp4", trimmed=True) # 이미 수어 구간만 잘린 영상
    rec.predict_keypoints(kp)                           # keypoints.extract_keypoints 결과 / 키포인트 JSON의 dict
    -> {"id": 4, "label": "you", "asl": "YOU", "confidence": 0.71, "recognized": True,
        "probs": {"hello": .., ...}, "segment": [start, end] (입력 프레임 기준, 0부터, 끝 포함)}

    none (거절)으로 판단되면 recognized False, reason "background_closer" (손 올리기 / 내리기 같은 준비·마무리 동작).
    id / asl은 models/en_v3/class_map.json에서 읽으므로, 팀에서 표현 id를 바꾸면 그 파일만 고치면 된다.
    recognized = confidence >= threshold; 기준 미만이면 답을 "인식 불가"로 보여줘야 한다.
    THRESHOLD는 임시값이다 (아래 참고): 실제 웹캠 테스트로 조정할 것.

사용법:
    .venv\\Scripts\\python.exe tools\\asl\\infer.py video.mp4 [more.mp4 | keypoint.json ...] [--trimmed] [--out result.json]
    .venv\\Scripts\\python.exe tools\\asl\\infer.py --check
        # 따로 떼어둔 test 분할로 자체 점검: 수동으로 자른 클립 (train.py 결과와 같아야 함)과 원본 영상 + segment()
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "tools", "asl"), os.path.join(ROOT, "tools")]

from nets import ARCHS                      # noqa: E402
from preprocess import preprocess           # noqa: E402

MODEL_DIR = os.path.join(ROOT, "models", "en_v3")
# en_v3 = en_v2 + velocity input (nets.VelNet, train.py --background --vel; CV picked cnn_vel). 2026-12-21, test split,
# this rule at 0.4: signs accepted 63/66 (en_v2 63/66), raise-and-hold rejected 56/57 (en_v2 30/57), all background
# 154/155 (en_v2 125/155); unchanged with webcam-sized keypoint jitter (sigma 0.007-0.015 shoulder widths).
# Live Segmenter on the test signs: 65/66 at the original fps, 64/66 at 12 fps (en_v2 58/66, 61/66).
# en_v2 = 5 words + "none" (거절: raising / lowering the hands, preparation; train.py --background). A "none" answer is
# returned as recognized False with reason "background_closer" (the app shows "preparation movement").
# Back to en_v2: Recognizer(os.path.join(ROOT, "models", "en_v2")).
# "인식 불가" cut-off for the words, chosen 2026-12-11 on the test split run through the live Segmenter at 12 fps:
#   en_v1 0.5: signs accepted 62/66, fake "raise, hold, lower" streams accepted 46/57
#   en_v2 0.5: 52/66, 20/57 · 0.45: 55/66, 25/57 · 0.4: 58/66, 27/57 · 0.35: 60/66, 29/57
# (most fakes still accepted are HELLO / WHAT raised to the sign position and held). Re-tune with webcam tests.
# models/en_v1 (no "none" class) still loads: Recognizer(os.path.join(ROOT, "models", "en_v1"), 0.5).
THRESHOLD = 0.4
MARGIN = 5          # frames kept before the first hand detection (same rule as the manual trimming)


def segment(kp, margin=MARGIN):
    """Cut a raw recording to the sign, following the manual trimming rule as far as keypoints allow:
    start = MARGIN frames before the first frame with a hand, end = the last frame with a hand.
    (By hand the end was cut where the sign ends, ~6 frames earlier than the last hand frame on average, before the
    hands drop. The model tolerates the extra frames, see --check.) Returns (start, end) 0-based inclusive,
    or None when no hand is ever detected."""
    has = [bool(f["left_hand"] or f["right_hand"]) for f in kp["frames"]]
    idx = np.flatnonzero(has)
    if len(idx) == 0:
        return None
    return max(0, int(idx[0]) - margin), int(idx[-1])


def cut(kp, start, end):
    return kp | {"frames": kp["frames"][start:end + 1]}


class Recognizer:
    def __init__(self, model_dir=MODEL_DIR, threshold=THRESHOLD):
        ck = torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu", weights_only=False)
        self.nets = []
        for sd in ck["state_dicts"]:
            net = ARCHS[ck["arch"]](ck["f_in"], ck["n_cls"])
            net.load_state_dict(sd)
            net.eval()
            self.nets.append(net)
        self.labels = ck["labels"]                      # model output order
        self.t = ck["preprocess"]["T"]
        self.max_gap = ck["preprocess"]["max_gap"]
        cmap = json.load(open(os.path.join(model_dir, "class_map.json"), encoding="utf-8"))
        by_label = {c["label"]: c for c in cmap["classes"]}
        self.classes = [by_label[w] for w in self.labels]
        self.threshold = threshold

    @torch.no_grad()
    def proba(self, x):
        """(T, F) or (N, T, F) preprocessed features -> mean softmax over the ensemble."""
        x = torch.from_numpy(np.asarray(x, np.float32))
        if x.ndim == 2:
            x = x[None]
        return np.mean([torch.softmax(n(x), -1).numpy() for n in self.nets], 0)

    def predict_keypoints(self, kp, trimmed=False):
        seg = (0, len(kp["frames"]) - 1) if trimmed else segment(kp)
        if seg is None:
            return self._none("no hand detected")
        try:
            x = preprocess(cut(kp, *seg), self.t, self.max_gap)
        except ValueError as e:                         # no pose / shoulders in the clip
            return self._none(str(e))
        p = self.proba(x)[0]
        k = int(p.argmax())
        c = self.classes[k]
        probs = {w: round(float(v), 4) for w, v in zip(self.labels, p)}
        if c["label"] == "none":                        # en_v2+: not a sign (raising / lowering the hands, ...)
            return self._none("background_closer") | {"confidence": round(float(p[k]), 4), "probs": probs,
                                                      "segment": list(seg)}
        return {"id": c["id"], "label": c["label"], "asl": c["asl"], "confidence": round(float(p[k]), 4),
                "recognized": bool(p[k] >= self.threshold), "probs": probs, "segment": list(seg)}

    def predict_video(self, path, trimmed=False):
        from keypoints import extract_keypoints
        return self.predict_keypoints(extract_keypoints(path), trimmed) | {"video": path}

    def predict_file(self, path, trimmed=False):
        """.json = keypoint file (keypoints.py format), anything else = video."""
        if path.lower().endswith(".json"):
            kp = json.load(open(path, encoding="utf-8"))
            return self.predict_keypoints(kp, trimmed) | {"video": kp.get("video", path)}
        return self.predict_video(path, trimmed)

    def _none(self, reason):
        return {"id": None, "label": None, "asl": None, "confidence": 0.0, "recognized": False, "probs": {},
                "segment": None, "reason": reason}


def check():
    """Held-out test split: (1) hand-trimmed keypoints must reproduce train.py's result exactly,
    (2) the raw (untrimmed) keypoints cut by segment() show what to expect from unedited recordings."""
    import csv
    rec = Recognizer()
    meta = [m for m in csv.DictReader(open(os.path.join(ROOT, "data/processed/en_T32/meta.csv"), encoding="utf-8-sig"))
            if m["split"] == "test"]
    trims = {r["video"]: r for r in csv.DictReader(open(os.path.join(ROOT, "data/trim_meta.csv"), encoding="utf-8-sig"))}
    test = json.load(open(os.path.join(MODEL_DIR, "metrics.json"), encoding="utf-8"))["test"]
    expected = (test.get("background") or {}).get("sign_correct", test["correct"])   # en_v2: signs only
    res = {"trimmed": [], "raw": []}
    for m in meta:
        kt = json.load(open(os.path.join(ROOT, m["keypoint"]), encoding="utf-8"))
        kr = json.load(open(os.path.join(ROOT, f"data/keypoint/en_{m['word']}/{m['video']}.json"), encoding="utf-8"))
        a, b = rec.predict_keypoints(kt, trimmed=True), rec.predict_keypoints(kr)
        res["trimmed"].append((m, a))
        t = trims[m["video"]]
        res["raw"].append((m, b | {"manual": [int(t["trim_start"]) - 1, int(t["trim_end"]) - 1]}))
    for name, rows in res.items():
        ok = [r["label"] == m["word"] for m, r in rows]
        conf = np.array([r["confidence"] for _, r in rows])
        rej = sum(not r["recognized"] for _, r in rows)
        print(f"{name:8s} {sum(ok)}/{len(ok)} = {np.mean(ok):.3f}   confidence correct {conf[ok].mean():.3f}"
              + (f" / wrong {conf[~np.array(ok)].mean():.3f}" if not all(ok) else "")
              + f"   below threshold {THRESHOLD}: {rej}")
        for (m, r), o in zip(rows, ok):
            if not o or not r["recognized"]:
                extra = f"  seg {r['segment']} manual {r['manual']}" if "manual" in r else ""
                print(f"   {'WRONG' if not o else 'low  '} {m['video']:34s} {m['word']:5s} -> {r['label']} "
                      f"{r['confidence']:.3f}{extra}")
    n_ok = sum(r["label"] == m["word"] for m, r in res["trimmed"])
    print("trimmed matches train.py:", "yes" if n_ok == expected else f"NO ({n_ok} vs {expected})")


def main(args):
    if "--check" in args:
        return check()
    trimmed = "--trimmed" in args
    out = args[args.index("--out") + 1] if "--out" in args else None
    paths = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] != "--out")]
    if not paths:
        sys.exit(__doc__)
    rec = Recognizer()
    results = []
    for p in paths:
        r = rec.predict_file(p, trimmed)
        results.append(r)
        shown = r["asl"] if r["recognized"] else f"인식 불가 (best {r['asl']})"
        print(f"{os.path.basename(p)}: id {r['id']}  {shown}  confidence {r['confidence']:.3f}  segment {r['segment']}")
    if out:
        json.dump(results, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("saved:", out)


if __name__ == "__main__":
    main(sys.argv[1:])
