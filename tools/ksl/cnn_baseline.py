"""KSL DTW-feature CNN baseline. Training does not change the app (it uses engine.KSL_MODEL) or the reference bank.

python -m tools.ksl.cnn_baseline train --none --vel --name five_none    # five words + "not a sign"
python -m tools.ksl.cnn_baseline train --name five                      # five words only

Every training is saved as a new numbered model, models/ksl_<number>_<name>/ (1 is DTW, so files start at 2).
live_demo.py lists them in that order; earlier models are never overwritten.
python -m tools.ksl.cnn_baseline predict recording.json --trimmed
"""
import argparse
import json
import re
from functools import partial
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from tools.ksl import recognize_dtw as rd
from tools.nets import VEL_SCALE, CNNGRUNet, CNNNet


DIMS = {"pos": 2, "tip": 2, "shape": 10, "dir": 2, "thumb": 2}
MODELS = rd.ROOT / "models"                            # ksl_<number>_<name>/model.pt; number 1 = DTW (no file)
CHANNELS = 32
WORDS = ('hello', 'no', 'what', 'name', 'yes')
NONE = "none"                                          # --none: not a sign (always the last label)
NONE_SOURCES = ('hello', 'no', 'what', 'name', 'yes', 'you')   # recordings the non-sign movements are cut from
THRESHOLD = 0.5                                        # same provisional value as live_demo.CNN_THRESHOLD


def numbered_models(root=None):
    """[(number, folder)] of the trained KSL models, oldest first."""
    found = [(int(m[1]), p) for p in Path(root or MODELS).glob("ksl_*") if (m := re.match(r"ksl_(\d+)_", p.name))]
    return sorted(found, key=lambda item: (item[0], item[1].name))


def new_model_dir(name, root=None):
    """The folder for the next training: one number after the highest one in use."""
    if not re.fullmatch(r"\w[\w-]*", name):
        raise ValueError(f"Model name: letters, digits, _ and - only: {name!r}")
    return Path(root or MODELS) / f"ksl_{max([1, *(n for n, _ in numbered_models(root))]) + 1:02d}_{name}"


def features(seq):
    """(32, 46): left/right features (18 values + 5 validity flags each).

    Angles are divided by pi; missing values become zero with validity zero.
    No velocity: this is the position/shape baseline for later comparisons.
    """
    values, masks = [], []
    for hand in ("left", "right"):
        for name, dim in DIMS.items():
            raw = seq[hand][name]
            a = np.full((rd.L, dim), np.nan) if raw is None else np.asarray(raw, float)
            if a.shape != (rd.L, dim):
                raise ValueError(f"Invalid {hand}/{name} shape: {a.shape}")
            valid = np.isfinite(a).all(axis=1, keepdims=True)
            values.append(np.where(valid, a / (np.pi if name == "shape" else 1), 0))
            masks.append(valid.astype(float))
    return np.concatenate(values + masks, axis=1).astype(np.float32)


def signer(name):
    match = re.search(r"_(REAL\d+)_", name)
    if match:
        return match[1]
    if name.startswith("OWN_"):
        # shortcut: own recordings lack signer IDs; keep all together until IDs are supplied.
        return "OWN"
    raise ValueError(f"Unknown signer: {name}")


def _filled(points):
    """Points without a position (None: seen too poorly) as NaN, so the list can become an array."""
    size = max((len(p) for p in points or [] if p is not None), default=0)
    return [[np.nan] * size if p is None else p for p in points] if size else None


def pieces(record, bounds):
    """Non-sign movements around / inside one recording whose sign is the frame range `bounds`: the preparation before
    it, the hands going down after it, a raise that stops, a raise that goes down again (preprocess.background_pieces,
    as for the ASL "none" class). Cut to the frames with a hand, since the live Segmenter needs one to start."""
    from tools.preprocess import MIN_HAND_FRAMES, background_pieces
    frames = sorted(record["frames"], key=lambda f: f["frame"])
    inside = [i for i, f in enumerate(frames) if bounds[0] <= f["frame"] <= bounds[1]]
    if not inside:
        return []
    kp = {**record, "fps": record.get("fps") or 30,
          "frames": [{"frame": f["frame"], **{k: _filled(f.get(k)) for k in ("pose", "left_hand", "right_hand")}}
                     for f in frames]}
    out = []
    for kind, piece in background_pieces(kp, inside[0], inside[-1]):
        fs = piece["frames"]
        seen = [i for i, f in enumerate(fs) if f["left_hand"] or f["right_hand"]]
        fs = fs[seen[0]:seen[-1] + 1]
        if len(seen) >= MIN_HAND_FRAMES and any(f["pose"] for f in fs):
            out.append((kind, {**kp, "frames": [{**f, "frame": i} for i, f in enumerate(fs)]}))
    return out


def none_clips():
    """Templates of the "none" class, named after the recording they come from, so a signer's movements are held out
    together with that signer's signs. Own recordings give the raises only: they were cut where the live Segmenter
    saw a pause, not at a labelled end, so what follows the cut is mostly the rest of the sign (2026-12-28: a model
    trained with it as "none" still named the recorded word in 93 of the 100 it answered)."""
    recordings = []
    for word in NONE_SOURCES:
        for path in sorted((rd.OWN_REF_ROOT / f"kr_{word}").glob("*.json")):
            if (word, path.stem) in rd.EXCLUDED_REFERENCES or signer(path.stem) == "OWN":
                continue
            record = rd.ew.read_record(path)
            bounds = tuple(record["range"])
            recordings.append((word, path.stem, record, bounds))
        for path in sorted((rd.REF_ROOT / f"kr_{word}").glob("*.json")):
            if (word, path.stem) in rd.EXCLUDED_REFERENCES:
                continue
            record = rd.ew.read_record(path)
            label, reviewed = (rd.ew.annotated_reference_range(record, use_overrides=o) for o in (False, True))
            if label is None:
                continue
            recordings.append((word, path.stem, record, (min(label[0], reviewed[0]), max(label[1], reviewed[1]))))
    out = []
    for word, name, record, bounds in recordings:
        for kind, piece in pieces(record, bounds):
            seq = rd.sequence(piece)
            if features(seq)[:, 36:].any():
                out.append({"word": NONE, "name": name, "phase": kind, "source_word": word,
                            "range": list(bounds), "seq": seq})
    return out


class VelNet(torch.nn.Module):
    """CNNNet (or `inner`) that also sees how much every feature changed since the previous frame (0 unless valid in both), as
    nets.VelNet does for ASL: a raised hand that stays still looks like a sign from its positions alone."""

    def __init__(self, f_in, classes, ch, inner=CNNNet):
        super().__init__()
        dims = [d for _ in ("left", "right") for d in DIMS.values()]
        self.values = sum(dims)
        self.register_buffer("mask_of", torch.repeat_interleave(torch.arange(len(dims)), torch.tensor(dims)),
                             persistent=False)            # validity column of each value
        self.net = inner(f_in + self.values, classes, ch=ch)

    def forward(self, x):
        value, valid = x[..., :self.values], x[..., self.values:][..., self.mask_of]
        delta = torch.zeros_like(value)
        delta[:, 1:] = (value[:, 1:] - value[:, :-1]) * valid[:, 1:] * valid[:, :-1]
        return self.net(torch.cat([x, delta * VEL_SCALE], -1))


ARCHS = {"cnn": CNNNet, "cnn_vel": VelNet, "cnn_gru": CNNGRUNet, "cnn_gru_vel": partial(VelNet, inner=CNNGRUNet)}


def fit(x, y, epochs, seed, classes=len(WORDS), arch="cnn"):
    torch.manual_seed(seed)
    net = ARCHS[arch](x.shape[-1], classes, ch=CHANNELS)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    counts = np.bincount(y, minlength=classes)
    if np.any(counts == 0):
        raise ValueError("Training data must contain every class")
    weight = torch.tensor(len(y) / (classes * counts), dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    net.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(net(x), y)
        loss.backward()
        optimizer.step()
    return net.eval()


def nia_augmentations(templates, seed, mode="both"):
    """Keep the source index so a held-out signer never contributes augmented training data."""
    from tools.experiments.augment_keypoints import augment, load_reference

    for i, template in enumerate(templates):
        word, name = template["word"], template["name"]
        if word not in ("hello", "yes") or not name.startswith("NIA_"):
            continue
        record, _, path, bounds = load_reference(word, signer(name))
        if path.stem != name or list(bounds) != template["range"]:
            raise ValueError(f"Augmentation source mismatch: {name}")
        speed = 0.85 if int(signer(name)[4:]) % 2 else 1.15
        hands = ("left", "right") if word == "hello" else ("right",)
        for method, kind, value in (("speed", "속도", speed), ("noise", "검출", 0.005)):
            if mode not in ("both", method):
                continue
            changed = augment(record, kind, value, seed + i, hands=hands, dropout=0)
            yield i, features(rd.sequence(changed))


def own_position_augmentations(templates):
    from tools.experiments.augment_keypoints import move_point, shoulder

    for i, template in enumerate(templates):
        name = template["name"]
        if template["word"] != "yes" or not name.startswith("OWN_"):
            continue
        record = rd.ew.read_record(rd.OWN_REF_ROOT / "kr_yes" / f"{name}.json")
        frames = list(rd.ew.frames_in_range(record, template["range"])[2])
        width = np.median([shoulder(f)[1] for f in frames
                           if all(rd.ew.pose_point(f, j) is not None for j in (11, 12))])
        if not np.isfinite(width):
            raise ValueError(f"Missing shoulder width: {name}")
        shift = np.array([width * (0.03 if int(signer(name)[4:]) % 2 else -0.03), 0])
        for frame in frames:
            if frame.get("right_hand"):
                frame["right_hand"] = [move_point(p, lambda xy: xy + shift) for p in frame["right_hand"]]
            if frame.get("pose"):
                frame["pose"][16] = move_point(frame["pose"][16], lambda xy: xy + shift)
        yield i, features(rd.sequence(record, template["range"]))


def own_no_augmentations(templates, mode):
    """Change one hand in a copy of each OWN no clip, keeping its original timeline."""
    for i, template in enumerate(templates):
        name = template["name"]
        if template["word"] != "no" or not name.startswith("OWN_"):
            continue
        record = rd.ew.read_record(rd.OWN_REF_ROOT / "kr_no" / f"{name}.json")
        frames = list(rd.ew.frames_in_range(record, template["range"])[2])
        hand = ("left", "right")[i % 2]
        count = 1 + (i // 2) % 2
        if mode == "gap":
            for side in (hand, "right" if hand == "left" else "left"):
                key, wrist = side + "_hand", rd.WRIST[side]
                starts = [j for j in range(1, len(frames) - count)
                          if all(f.get(key) for f in frames[j-1:j+count+1])]
                if starts:
                    break
            if not starts:
                raise ValueError(f"No continuous hand track: {name}")
            start = min(starts, key=lambda j: abs(2*j + count - len(frames)))
            for frame in frames[start:start+count]:
                frame[key] = None
                if frame.get("pose"):
                    frame["pose"][wrist] = None
        else:
            key, wrist = hand + "_hand", rd.WRIST[hand]
            for j in range(len(frames)-1, -1, -1):
                frame = frames[j]
                previous = frames[max(0, j-count)]
                frame[key] = previous.get(key)
                if frame.get("pose"):
                    frame["pose"][wrist] = (previous.get("pose") or [None]*33)[wrist]
        yield i, features(rd.sequence(record, template["range"]))


def train(out, epochs=100, seed=0, nia_only=False, none=False, vel=False, gru=False, augment_nia=False,
          augmentation=None):
    """gru: CNNGRUNet. vel: velocity input (VelNet). none: also learn NONE from none_clips(). The word results then count a "none" answer as not recognized."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Output must be empty to preserve previous runs: {out}")
    templates = [t for t in rd.load_templates(WORDS) if signer(t["name"]) != "OWN"]
    templates.extend(rd._part_templates("what", ("what_name", 1, 0)))
    labels, arch = (*WORDS, NONE) if none else WORDS, "cnn" + "_gru" * gru + "_vel" * vel
    if none:
        templates.extend(none_clips())
    eligible = np.array([not nia_only or t["word"] in ("no", NONE) or not t["name"].startswith("OWN_")
                         for t in templates])
    x = np.stack([features(t["seq"]) for t in templates])
    y = np.array([labels.index(t["word"]) for t in templates], dtype=np.int64)
    groups = np.array([signer(t["name"]) for t in templates])
    if augment_nia:
        augmentation = "both"
    if augmentation in ("gap", "timing"):
        variants = list(own_no_augmentations(templates, augmentation))
    elif augmentation == "position":
        variants = list(own_position_augmentations(templates))
    elif augmentation:
        variants = list(nia_augmentations(templates, seed, augmentation))
    else:
        variants = []
    if augmentation and not variants:
        raise ValueError("No eligible signs to augment")
    source_ids = np.array([i for i, _ in variants], dtype=int)
    train_x = np.concatenate([x, np.stack([v for _, v in variants])]) if variants else x
    train_y = np.concatenate([y, y[source_ids]])
    rows, folds, truth, predicted = [], [], [], []
    for group in sorted(set(groups)):
        held = groups == group
        training = eligible & ~held
        training = np.concatenate([training, training[source_ids]])
        missing = sorted(set(range(len(labels))) - set(train_y[training]))
        fold = {"group": group, "train_count": int(training.sum()), "eval_count": int(held.sum())}
        if missing:
            fold.update(status="not_evaluable", missing_training_labels=[labels[i] for i in missing])
            folds.append(fold)
            print(f"{group}: skipped, missing training labels {fold['missing_training_labels']}", flush=True)
            continue
        net = fit(train_x[training], train_y[training], epochs, seed, len(labels), arch)
        with torch.no_grad():
            probs = net(torch.from_numpy(x[held])).softmax(-1).numpy()
        pred, words = probs.argmax(1), y[held] < len(WORDS)
        fold.update(status="evaluated", accuracy=float((pred == y[held])[words].mean()) if words.any() else None)
        folds.append(fold)
        truth.extend(y[held].tolist())
        predicted.extend(pred.tolist())
        for index, p in zip(np.flatnonzero(held), probs):
            rows.append({"name": templates[index]["name"], "group": group, "target": labels[y[index]],
                         "prediction": labels[p.argmax()], "score": round(float(p.max()), 4),
                         "probs": dict(zip(labels, p.tolist())),
                         **({"phase": templates[index]["phase"]} if y[index] == len(WORDS) else {})})
        print(f"{group}: accuracy={fold['accuracy'] if words.any() else float('nan'):.3f}", flush=True)
    if not truth:
        raise ValueError("No evaluable signer folds")
    ids = list(range(len(labels)))
    answered = [r["prediction"] != NONE and r["score"] >= THRESHOLD for r in rows]
    on_words = [(r, a) for r, a in zip(rows, answered) if r["target"] != NONE]
    on_none = [(r, a) for r, a in zip(rows, answered) if r["target"] == NONE]
    report = {
        "nia_only": nia_only, "labels": list(labels), "epochs": epochs, "seed": seed,
        "augment_nia": augmentation in ("both", "speed", "noise"), "augmentation": augmentation,
        "augmented_count": len(variants),
        "feature_version": "dtw_features_v1", "arch": arch, "channels": CHANNELS,
        "evaluation": "leave-one-group-out; fixed epochs, no model selection or independent test",
        "limitations": ["OWN recordings without signer IDs excluded",
                        "Skipped folds and zero-support classes are not evaluated",
                        "none = movements cut from these recordings; other everyday movements are not covered"
                        if none else "Closed-set five-word baseline; no none class or calibrated rejection",
                        "Reference clips only; no webcam or feedback integration"],
        "samples": [{"name": t["name"], "label": t["word"], "group": g,
                     "range": t["range"]} for t, g in zip(templates, groups.tolist())],
        "folds": folds, "predictions": rows,
        "evaluated_count": len(on_words), "total_count": int((y < len(WORDS)).sum()),     # word clips
        "accuracy_evaluated_only": float(np.mean([r["target"] == r["prediction"] for r, _ in on_words])),
        "threshold": THRESHOLD,                          # below it (or "none") = not recognized
        "accuracy_with_threshold": float(np.mean([a and r["target"] == r["prediction"] for r, a in on_words])),
        "none": {"count": len(on_none), "rejected": float(np.mean([not a for _, a in on_none]))} if on_none else None,
        "classification_report": classification_report(truth, predicted, labels=ids,
            target_names=list(labels), output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=ids).tolist(),
    }
    final = np.concatenate([eligible, eligible[source_ids]])
    net = fit(train_x[final], train_y[final], epochs, seed, len(labels), arch)
    torch.save({"state_dict": net.state_dict(), "labels": list(labels),
                "feature_version": "dtw_features_v1", "length": rd.L,
                "f_in": x.shape[-1], "arch": arch, "channels": CHANNELS}, out / "model.pt")
    (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {out}; words {report['accuracy_with_threshold']:.1%} ({report['evaluated_count']}/{report['total_count']}"
          f" clips evaluated)" + (f", non-signs rejected {report['none']['rejected']:.1%}" if on_none else ""), flush=True)
    return report


class Recognizer:
    """Experimental inference; score is not a correctness probability. A model trained with --none can answer "none"."""

    def __init__(self, model=None):
        if model is None:                                # the newest one
            model = numbered_models()[-1][1] / "model.pt"
        ck = torch.load(model, map_location="cpu", weights_only=True)
        if ck["feature_version"] != "dtw_features_v1" or ck["length"] != rd.L:
            raise ValueError("Incompatible feature preprocessing")
        self.labels = ck["labels"]
        self.net = ARCHS[ck.get("arch", "cnn")](ck["f_in"], len(self.labels), ch=ck["channels"])
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()

    @torch.no_grad()
    def predict_keypoints(self, record, trimmed=False):
        if len(record.get("frames", [])) < 2:
            return {"label": None, "reason": "insufficient_frames", "experimental": True}
        bounds = None if trimmed else rd.segment(record)
        if not trimmed and bounds is None:
            return {"label": None, "reason": "no_segment", "experimental": True}
        x = features(rd.sequence(record, bounds))
        if not x[:, 36:].any():
            return {"label": None, "reason": "no_valid_hand_features", "experimental": True}
        p = self.net(torch.from_numpy(x)[None]).softmax(-1)[0].numpy()
        return {"label": self.labels[int(p.argmax())],
                "probs": dict(zip(self.labels, map(float, p))), "experimental": True,
                "segment": list(bounds) if bounds is not None else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--name", help="saved as models/ksl_<next number>_<name> (default: cnn / cnn_none)")
    training.add_argument("--output", type=Path, help="another (empty) folder instead; live_demo does not list it")
    training.add_argument("--none", action="store_true", help='also learn "not a sign" (raising / lowering the hands)')
    training.add_argument("--vel", action="store_true", help="velocity input (recommended with --none)")
    training.add_argument("--gru", action="store_true", help="CNN followed by a GRU")
    training.add_argument("--nia-only", action="store_true", help="Use only NIA for hello and what")
    augment = training.add_mutually_exclusive_group()
    augment.add_argument("--augment-nia", action="store_true", help="Add speed and landmark noise to NIA hello and yes")
    augment.add_argument("--augmentation", choices=("speed", "noise", "position", "gap", "timing"),
                         help="NIA hello/yes speed or noise, OWN yes shift, or OWN no hand gap or delay")
    training.add_argument("--epochs", type=int, default=100)
    training.add_argument("--seed", type=int, default=0)
    inference = commands.add_parser("predict")
    inference.add_argument("record", type=Path)
    inference.add_argument("--model", type=Path, help="default: the newest numbered model")
    inference.add_argument("--trimmed", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "train":
        out = args.output or new_model_dir(args.name or ("cnn_none" if args.none else "cnn"))
        train(out, args.epochs, args.seed, args.nia_only, args.none, args.vel, args.gru, args.augment_nia,
              args.augmentation)
    else:
        print(json.dumps(Recognizer(args.model).predict_keypoints(
            rd.ew.read_record(args.record), args.trimmed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
