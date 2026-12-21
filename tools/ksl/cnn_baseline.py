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
from tools.nets import CNNNet


DIMS = {"pos": 2, "tip": 2, "shape": 10, "dir": 2, "thumb": 2}
DEFAULT_OUT = rd.ROOT / "output/check/ksl_cnn_baseline"
CHANNELS = 32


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


def fit(x, y, epochs, seed):
    torch.manual_seed(seed)
    net = CNNNet(x.shape[-1], len(rd.WORDS), ch=CHANNELS)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    counts = np.bincount(y, minlength=len(rd.WORDS))
    if np.any(counts == 0):
        raise ValueError("Training data must contain every class")
    weight = torch.tensor(len(y) / (len(rd.WORDS) * counts), dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    net.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(net(x), y)
        loss.backward()
        optimizer.step()
    return net.eval()


def train(out, epochs=100, seed=0):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Output must be empty to preserve previous runs: {out}")
    templates = rd.load_templates(rd.WORDS)
    x = np.stack([features(t["seq"]) for t in templates])
    y = np.array([rd.WORDS.index(t["word"]) for t in templates], dtype=np.int64)
    groups = np.array([signer(t["name"]) for t in templates])
    rows, folds, truth, predicted = [], [], [], []
    for group in sorted(set(groups)):
        held = groups == group
        missing = sorted(set(range(len(rd.WORDS))) - set(y[~held]))
        fold = {"group": group, "train_count": int((~held).sum()), "eval_count": int(held.sum())}
        if missing:
            fold.update(status="not_evaluable", missing_training_labels=[rd.WORDS[i] for i in missing])
            folds.append(fold)
            print(f"{group}: skipped, missing training labels {fold['missing_training_labels']}", flush=True)
            continue
        net = fit(x[~held], y[~held], epochs, seed)
        with torch.no_grad():
            pred = net(torch.from_numpy(x[held])).argmax(1).numpy()
        fold.update(status="evaluated", accuracy=float((pred == y[held]).mean()))
        folds.append(fold)
        truth.extend(y[held].tolist())
        predicted.extend(pred.tolist())
        for index, p in zip(np.flatnonzero(held), pred):
            rows.append({"name": templates[index]["name"], "group": group,
                         "target": rd.WORDS[y[index]], "prediction": rd.WORDS[p]})
        print(f"{group}: accuracy={fold['accuracy']:.3f}", flush=True)
    if not truth:
        raise ValueError("No evaluable signer folds")
    labels = list(range(len(rd.WORDS)))
    report = {
        "labels": list(rd.WORDS), "epochs": epochs, "seed": seed,
        "feature_version": "dtw_features_v1", "channels": CHANNELS,
        "evaluation": "leave-one-group-out; fixed epochs, no model selection or independent test",
        "limitations": ["OWN identity unknown; all own recordings grouped together",
                        "Skipped folds and zero-support classes are not evaluated",
                        "Closed-set five-word baseline; no none class or calibrated rejection",
                        "Reference clips only; no webcam or feedback integration"],
        "samples": [{"name": t["name"], "label": t["word"], "group": g,
                     "range": t["range"]} for t, g in zip(templates, groups.tolist())],
        "folds": folds, "predictions": rows,
        "evaluated_count": len(truth), "total_count": len(y),
        "accuracy_evaluated_only": float(np.mean(np.array(truth) == predicted)),
        "classification_report": classification_report(truth, predicted, labels=labels,
            target_names=list(rd.WORDS), output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=labels).tolist(),
    }
    net = fit(x, y, epochs, seed)
    torch.save({"state_dict": net.state_dict(), "labels": list(rd.WORDS),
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
        self.net = CNNNet(ck["f_in"], len(self.labels), ch=ck["channels"])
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
    training.add_argument("--output", type=Path, default=DEFAULT_OUT)
    training.add_argument("--epochs", type=int, default=100)
    training.add_argument("--seed", type=int, default=0)
    inference = commands.add_parser("predict")
    inference.add_argument("record", type=Path)
    inference.add_argument("--model", type=Path, default=DEFAULT_OUT / "model.pt")
    inference.add_argument("--trimmed", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "train":
        train(args.output, args.epochs, args.seed)
    else:
        print(json.dumps(Recognizer(args.model).predict_keypoints(
            rd.ew.read_record(args.record), args.trimmed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
