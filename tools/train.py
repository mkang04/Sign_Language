"""Train the English (ASL) 5-sign recognizer on data/processed/en_T32 and evaluate it once on the test split.

Protocol (signer-independent throughout)
  1. model selection: GroupKFold (groups = signer) on train + val, every candidate under the same folds and seeds.
     Candidates: logistic regression on time statistics (baseline), bidirectional GRU, 1D-CNN.
     For the neural nets the CV also picks the number of epochs (best mean fold accuracy).
  2. final model: the best candidate retrained on all of train + val with that epoch count (several seeds averaged
     = ensemble of N_SEEDS nets, which also makes the confidence better calibrated).
  3. test: evaluated once. Accuracy (+ 95% CI), per-class precision / recall / F1, confusion matrix,
     accuracy per dataset and per signing hand.

usage:
    .venv\\Scripts\\python.exe tools\\train.py
outputs: models/en_v1/
    model.pt          weights of every seed + architecture, class map, preprocessing config (everything inference needs)
    class_map.json    expression id <-> label (confirmed 2026-12-04: 0-4 in alphabetical order)
    metrics.json      CV results of every candidate + test results
    confusion_test.png
    (console log: output/train_en_v1.log when run with | tee)
"""
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nets import ARCHS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = "data/processed/en_T32"
OUT = "models/en_v1"
LABELS = ["hello", "no", "what", "yes", "you"]          # expression ids = list index (confirmed, do not reorder)
ASL = {"hello": "HELLO", "no": "NO", "what": "WHAT", "yes": "YES", "you": "YOU"}
N_FOLDS, SEED, N_SEEDS = 5, 0, 5
EPOCHS, BATCH, LR, WD = 200, 16, 1e-3, 1e-3
N_COORD = 102                                            # 51 points x (x, y); then left / right present flags


# ---------------------------------------------------------------- augmentation (training only, no mirroring)
def augment(xb, rng):
    """Random rotation +-10 deg, scale 0.9-1.1, shift +-0.05, noise 0.01 on present points; random time crop
    80-100% resampled back to T. Missing hands stay 0 with present 0."""
    b, t, _ = xb.shape
    out = xb.copy()
    for i in range(b):
        x = out[i]
        # time crop + resample
        L = rng.uniform(0.8, 1.0) * (t - 1)
        s = rng.uniform(0, (t - 1) - L)
        pos = np.linspace(s, s + L, t)
        i0 = np.floor(pos).astype(int)
        i1 = np.minimum(i0 + 1, t - 1)
        w = (pos - i0)[:, None]
        pres = x[:, N_COORD:]
        nx = (1 - w) * x[i0] + w * x[i1]
        npres = np.where(w < 0.5, pres[i0], pres[i1])
        both = (pres[i0] > 0) & (pres[i1] > 0)           # keep interpolated hands only where both ends exist
        nx[:, N_COORD:] = npres
        hand = nx[:, 18:N_COORD].reshape(t, 2, 21, 2)
        near = np.where((w < 0.5)[:, :, None, None], x[i0, 18:N_COORD].reshape(t, 2, 21, 2),
                        x[i1, 18:N_COORD].reshape(t, 2, 21, 2))
        hand = np.where(both[:, :, None, None], hand, near) * (npres > 0)[:, :, None, None]
        nx[:, 18:N_COORD] = hand.reshape(t, -1)
        # spatial
        a = np.deg2rad(rng.uniform(-10, 10))
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * rng.uniform(0.9, 1.1)
        pts = nx[:, :N_COORD].reshape(t, 51, 2) @ R.T + rng.uniform(-0.05, 0.05, 2)
        pts += rng.normal(0, 0.01, pts.shape)
        mask = np.concatenate([np.ones((t, 9)), np.repeat(npres, 21, axis=1)], axis=1)[:, :, None]
        nx[:, :N_COORD] = (pts * mask).reshape(t, -1)
        out[i] = nx
    return out.astype(np.float32)


# ---------------------------------------------------------------- training helpers
def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)


def train_net(arch, Xtr, ytr, epochs, seed, Xva=None, yva=None):
    """Returns the net and (if val given) the val accuracy after every epoch."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    net = ARCHS[arch](Xtr.shape[2], len(LABELS))
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    curve = []
    for ep in range(epochs):
        net.train()
        order = rng.permutation(len(Xtr))
        for k in range(0, len(order), BATCH):
            idx = order[k:k + BATCH]
            xb = torch.from_numpy(augment(Xtr[idx], rng))
            loss = lossf(net(xb), torch.from_numpy(ytr[idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if Xva is not None:
            curve.append(float((predict_proba([net], Xva).argmax(1) == yva).mean()))
    return net, curve


@torch.no_grad()
def predict_proba(nets, X):
    """Mean softmax over an ensemble of nets."""
    ps = []
    for net in nets:
        net.eval()
        ps.append(torch.softmax(net(torch.from_numpy(X)), -1).numpy())
    return np.mean(ps, 0)


def stats_features(X):
    """(N, T, F) -> (N, 4F): mean, std, min, max over time."""
    return np.concatenate([X.mean(1), X.std(1), X.min(1), X.max(1)], 1)


def make_lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 3), round(c + h, 3)


# ---------------------------------------------------------------- main
def main():
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    X = np.load(f"{DATA}/X.npy")
    meta = list(csv.DictReader(open(f"{DATA}/meta.csv", encoding="utf-8-sig")))
    cfg = json.load(open(f"{DATA}/config.json", encoding="utf-8"))
    y = np.array([LABELS.index(m["word"]) for m in meta], dtype=np.int64)   # int64: torch loss needs long (Windows default is int32)
    dev = np.array([m["split"] in ("train", "val") for m in meta])
    test = np.array([m["split"] == "test" for m in meta])
    groups = np.array([m["signer"] for m in meta])
    Xd, yd, gd = X[dev], y[dev], groups[dev]
    folds = list(GroupKFold(n_splits=N_FOLDS).split(Xd, yd, gd))
    print(f"dev {len(Xd)} clips / {len(set(gd))} signers, test {test.sum()} clips; {N_FOLDS}-fold signer CV")

    results = {}
    t0 = time.time()
    # baseline
    accs = []
    for tr, va in folds:
        m = make_lr().fit(stats_features(Xd[tr]), yd[tr])
        accs.append(float((m.predict(stats_features(Xd[va])) == yd[va]).mean()))
    results["logreg"] = {"fold_acc": accs, "mean": float(np.mean(accs)), "std": float(np.std(accs))}
    print(f"logreg  CV {np.mean(accs):.3f} +- {np.std(accs):.3f}   {[round(a, 2) for a in accs]}")
    # neural nets: one seed per fold for selection (same folds, same seed for both archs)
    for arch in ARCHS:
        curves = []
        for f, (tr, va) in enumerate(folds):
            _, c = train_net(arch, Xd[tr], yd[tr], EPOCHS, SEED + f, Xd[va], yd[va])
            curves.append(c)
        curves = np.array(curves)                            # (folds, epochs)
        smooth = np.convolve(curves.mean(0), np.ones(9) / 9, mode="same")   # pick from a smoothed curve, not a spike
        best_ep = int(np.argmax(smooth[20:]) + 20 + 1)
        accs = curves[:, best_ep - 1]
        results[arch] = {"fold_acc": accs.tolist(), "mean": float(accs.mean()), "std": float(accs.std()),
                         "best_epochs": best_ep, "final_epoch_mean": float(curves[:, -1].mean())}
        print(f"{arch:7s} CV {accs.mean():.3f} +- {accs.std():.3f} at {best_ep} epochs   {[round(a, 2) for a in accs]}"
              f"   (last epoch {curves[:, -1].mean():.3f})   {time.time() - t0:.0f}s")

    best = max(results, key=lambda k: results[k]["mean"])
    print(f"selected: {best}")

    # final model on all of dev, evaluated once on test
    os.makedirs(OUT, exist_ok=True)
    if best == "logreg":
        model = make_lr().fit(stats_features(Xd), yd)
        proba = model.predict_proba(stats_features(X[test]))
        import pickle
        pickle.dump(model, open(f"{OUT}/model.pkl", "wb"))
        ckpt = None
    else:
        nets = [train_net(best, Xd, yd, results[best]["best_epochs"], 100 + s)[0] for s in range(N_SEEDS)]
        proba = predict_proba(nets, X[test])
        ckpt = {"arch": best, "f_in": X.shape[2], "n_cls": len(LABELS), "state_dicts": [n.state_dict() for n in nets],
                "labels": LABELS, "asl_labels": [ASL[w] for w in LABELS], "preprocess": cfg | {"features": None},
                "epochs": results[best]["best_epochs"], "trained_on": "train+val", "n_train": int(len(Xd))}
        torch.save(ckpt, f"{OUT}/model.pt")

    yt, pred = y[test], proba.argmax(1)
    mt = [meta[i] for i in np.flatnonzero(test)]
    k, n = int((pred == yt).sum()), int(len(yt))
    cm = confusion_matrix(yt, pred, labels=range(len(LABELS)))
    rep = classification_report(yt, pred, target_names=LABELS, output_dict=True, zero_division=0)
    sub = lambda key: {v: {"n": int(sum(m[key] == v for m in mt)),  # noqa: E731
                           "acc": round(float(np.mean([p == t for p, t, m in zip(pred, yt, mt) if m[key] == v])), 3)}
                       for v in sorted({m[key] for m in mt})}
    conf = proba.max(1)
    test_res = {"model": best, "n": n, "correct": k, "accuracy": round(k / n, 3), "ci95": wilson(k, n),
                "per_class": {c: {m: round(rep[c][m], 3) for m in ("precision", "recall", "f1-score")} | {"n": int(rep[c]["support"])}
                              for c in LABELS},
                "macro_f1": round(rep["macro avg"]["f1-score"], 3), "confusion": cm.tolist(),
                "by_dataset": sub("dataset"), "by_hand": sub("hand"),
                "confidence": {"correct_mean": round(float(conf[pred == yt].mean()), 3) if k else None,
                               "wrong_mean": round(float(conf[pred != yt].mean()), 3) if k < n else None},
                "errors": [{"video": m["video"], "true": LABELS[t], "pred": LABELS[p], "conf": round(float(c), 3),
                            "dataset": m["dataset"], "hand": m["hand"]}
                           for m, t, p, c in zip(mt, yt, pred, conf) if t != p]}
    json.dump({"cv": results, "selected": best, "test": test_res,
               "settings": {"folds": N_FOLDS, "epochs_max": EPOCHS, "batch": BATCH, "lr": LR, "weight_decay": WD,
                            "ensemble_seeds": N_SEEDS, "data": DATA}},
              open(f"{OUT}/metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({"provisional": False, "confirmed": "2026-12-04",
               "note": "표현 ID 확정 (0~4, 알파벳 순서). 한국어 모델도 같은 ID를 사용",
               "classes": [{"id": i, "label": w, "asl": ASL[w]} for i, w in enumerate(LABELS)]},
              open(f"{OUT}/class_map.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    save_confusion(cm, f"{OUT}/confusion_test.png", f"{best} · test acc {k}/{n} = {k / n:.1%}")
    print(f"TEST {best}: {k}/{n} = {k / n:.3f}  95% CI {wilson(k, n)}  macro F1 {test_res['macro_f1']}")
    print("confusion (rows = true, cols = pred):", LABELS)
    for w, row in zip(LABELS, cm):
        print(f"  {w:6s} {row.tolist()}")
    print("by dataset", test_res["by_dataset"], "\nby hand", test_res["by_hand"])
    print("confidence", test_res["confidence"])
    print("errors:", [(e["video"], e["true"], "->", e["pred"], e["conf"]) for e in test_res["errors"]])


def save_confusion(cm, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(LABELS)), [ASL[w] for w in LABELS])
    ax.set_yticks(range(len(LABELS)), [ASL[w] for w in LABELS])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
