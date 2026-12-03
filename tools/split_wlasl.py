"""Re-split the kept WLASL clips by signer (WLASL's own split is per video, so signers leak across splits).

Rules
  - every clip of a signer goes to one split (signer-independent, like ASL Citizen)
  - SAME_PERSON groups signer ids that are probably one person (WLASL ids are per source site, not per person)
  - target share of clips per word: TARGET (train / val / test); every word gets >= 1 clip in val and test
  - deterministic: a seeded random search picks the assignment closest to the target

Writes column `split` to data/wlasl_meta.csv (the original `wlasl_split` is kept untouched).
extract_all.py reads it into output/summary.csv (signer = "W" + signer_id, to stay apart from ASL Citizen P*).

usage (from anywhere; paths are resolved from the project root):
    .venv\\Scripts\\python.exe tools\\split_wlasl.py
"""
import csv
import os
import random
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
META = "data/wlasl_meta.csv"
SPLITS = ("train", "val", "test")
TARGET = {"train": 0.60, "val": 0.15, "test": 0.25}
SAME_PERSON = {"64": "5"}   # both from aslu (Lifeprint) -> treat as one signer
SEED, TRIES = 0, 200_000


def score(assign, clips, words, need):
    cnt = Counter((w, assign[g]) for g, w in clips)
    s = 0.0
    for w in words:
        for sp in SPLITS:
            c = cnt[(w, sp)]
            s += abs(c - need[(w, sp)])
            if sp != "train" and c == 0:
                s += 100                  # a word missing from val/test is not acceptable
    return s


def main():
    rows = list(csv.DictReader(open(META, encoding="utf-8-sig")))
    fields = list(rows[0].keys()) + (["split"] if "split" not in rows[0] else [])
    kept = [r for r in rows if r["status"] != "excluded"]
    group = lambda r: SAME_PERSON.get(r["signer_id"], r["signer_id"])  # noqa: E731
    clips = [(group(r), r["word"]) for r in kept]
    groups = sorted({g for g, _ in clips}, key=int)
    words = sorted({w for _, w in clips})
    per_word = Counter(w for _, w in clips)
    need = {(w, sp): per_word[w] * TARGET[sp] for w in words for sp in SPLITS}

    rng = random.Random(SEED)
    best, best_s = None, float("inf")
    for _ in range(TRIES):
        a = {g: rng.choices(SPLITS, weights=[TARGET[s] for s in SPLITS])[0] for g in groups}
        s = score(a, clips, words, need)
        if s < best_s:
            best, best_s = a, s

    for r in rows:
        r["split"] = best[group(r)] if r["status"] != "excluded" else ""
    tmp = META + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, META)

    by = defaultdict(list)
    for g in groups:
        by[best[g]].append(g)
    cnt = Counter((r["word"], r["split"]) for r in kept)
    print(f"score {best_s:.2f}   (signer groups {len(groups)}, clips {len(kept)})")
    for sp in SPLITS:
        n = sum(cnt[(w, sp)] for w in words)
        print(f"{sp:5s} {n:3d} clips ({n / len(kept):.0%})  signers {by[sp]}  "
              + "  ".join(f"{w}:{cnt[(w, sp)]}" for w in words))
    print(f"saved: {META} (column split)")


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
