"""KSL DTW-feature CNN baseline; does not change the app or reference bank.

python -m tools.ksl.cnn_baseline train
python -m tools.ksl.cnn_baseline predict recording.json --trimmed
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from tools.ksl import recognize_dtw as rd
from tools.nets import CNNGRUNet, CNNNet, GRUNet


DIMS = {"pos": 2, "tip": 2, "shape": 10, "dir": 2, "thumb": 2}
DEFAULT_OUT = rd.ROOT / "output/check/ksl_cnn_baseline"
CHANNELS = 32
WORDS = ('hello', 'no', 'what', 'name', 'yes')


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


def build_model(arch, f_in, n_cls, channels):
    if arch == "cnn_gru":
        return CNNGRUNet(f_in, n_cls, hidden=channels)
    if arch == "gru":
        return GRUNet(f_in, n_cls, hidden=channels)
    if arch == "cnn":
        return CNNNet(f_in, n_cls, ch=channels)
    raise ValueError(f"Unknown architecture: {arch}")


def fit(x, y, epochs, seed, arch="cnn"):
    torch.manual_seed(seed)
    net = build_model(arch, x.shape[-1], len(WORDS), CHANNELS)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    counts = np.bincount(y, minlength=len(WORDS))
    if np.any(counts == 0):
        raise ValueError("Training data must contain every class")
    weight = torch.tensor(len(y) / (len(WORDS) * counts), dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    net.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(net(x), y)
        loss.backward()
        optimizer.step()
    return net.eval()


def train(out, epochs=100, seed=0, nia_only=False, arch="cnn"):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Output must be empty to preserve previous runs: {out}")
    templates = [t for t in rd.load_templates(WORDS) if signer(t["name"]) != "OWN"]
    templates.extend(rd._part_templates("what", ("what_name", 1, 0)))
    eligible = np.array([not nia_only or t["word"] == "no" or not t["name"].startswith("OWN_")
                         for t in templates])
    x = np.stack([features(t["seq"]) for t in templates])
    y = np.array([WORDS.index(t["word"]) for t in templates], dtype=np.int64)
    groups = np.array([signer(t["name"]) for t in templates])
    rows, folds, truth, predicted = [], [], [], []
    for group in sorted(set(groups)):
        held = groups == group
        training = eligible & ~held
        missing = sorted(set(range(len(WORDS))) - set(y[training]))
        fold = {"group": group, "train_count": int(training.sum()), "eval_count": int(held.sum())}
        if missing:
            fold.update(status="not_evaluable", missing_training_labels=[WORDS[i] for i in missing])
            folds.append(fold)
            print(f"{group}: skipped, missing training labels {fold['missing_training_labels']}", flush=True)
            continue
        net = fit(x[training], y[training], epochs, seed, arch)
        with torch.no_grad():
            probs = net(torch.from_numpy(x[held])).softmax(1).numpy()
            pred = probs.argmax(1)
        fold.update(status="evaluated", accuracy=float((pred == y[held]).mean()))
        folds.append(fold)
        truth.extend(y[held].tolist())
        predicted.extend(pred.tolist())
        for index, p, scores in zip(np.flatnonzero(held), pred, probs):
            rows.append({"name": templates[index]["name"], "group": group,
                         "target": WORDS[y[index]], "prediction": WORDS[p],
                         "probs": dict(zip(WORDS, scores.tolist()))})
        print(f"{group}: accuracy={fold['accuracy']:.3f}", flush=True)
    if not truth:
        raise ValueError("No evaluable signer folds")
    labels = list(range(len(WORDS)))
    report = {
        "arch": arch, "nia_only": nia_only, "labels": list(WORDS), "epochs": epochs, "seed": seed,
        "feature_version": "dtw_features_v1", "channels": CHANNELS,
        "evaluation": "leave-one-group-out; fixed epochs, no model selection or independent test",
        "limitations": ["OWN recordings without signer IDs excluded",
                        "Skipped folds and zero-support classes are not evaluated",
                        "Closed-set five-word baseline; no none class or calibrated rejection",
                        "Reference clips only; no webcam or feedback integration"],
        "samples": [{"name": t["name"], "label": t["word"], "group": g,
                     "range": t["range"]} for t, g in zip(templates, groups.tolist())],
        "folds": folds, "predictions": rows,
        "evaluated_count": len(truth), "total_count": len(y),
        "accuracy_evaluated_only": float(np.mean(np.array(truth) == predicted)),
        "classification_report": classification_report(truth, predicted, labels=labels,
            target_names=list(WORDS), output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=labels).tolist(),
    }
    net = fit(x[eligible], y[eligible], epochs, seed, arch)
    torch.save({"arch": arch, "state_dict": net.state_dict(), "labels": list(WORDS),
                "feature_version": "dtw_features_v1", "length": rd.L,
                "f_in": x.shape[-1], "channels": CHANNELS}, out / "model.pt")
    (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {out}; evaluated {len(truth)}/{len(y)} clips", flush=True)
    return report


class Recognizer:
    """Experimental closed-set inference; score is not a correctness probability."""

    def __init__(self, model=DEFAULT_OUT / "model.pt"):
        ck = torch.load(model, map_location="cpu", weights_only=True)
        if ck["feature_version"] != "dtw_features_v1" or ck["length"] != rd.L:
            raise ValueError("Incompatible feature preprocessing")
        self.labels = ck["labels"]
        self.net = build_model(ck.get("arch", "cnn"), ck["f_in"], len(self.labels), ck["channels"])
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
    training.add_argument("--arch", choices=("cnn", "gru", "cnn_gru"), default="cnn")
    training.add_argument("--output", type=Path, default=DEFAULT_OUT)
    training.add_argument("--nia-only", action="store_true", help="Use only NIA for hello and what")
    training.add_argument("--epochs", type=int, default=100)
    training.add_argument("--seed", type=int, default=0)
    inference = commands.add_parser("predict")
    inference.add_argument("record", type=Path)
    inference.add_argument("--model", type=Path, default=DEFAULT_OUT / "model.pt")
    inference.add_argument("--trimmed", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "train":
        train(args.output, args.epochs, args.seed, args.nia_only, args.arch)
    else:
        print(json.dumps(Recognizer(args.model).predict_keypoints(
            rd.ew.read_record(args.record), args.trimmed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
