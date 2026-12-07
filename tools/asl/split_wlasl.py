"""남긴 WLASL 클립을 수어자 기준으로 다시 분할한다 (WLASL 자체 분할은 영상 단위라 수어자가 분할 사이에 섞인다).

규칙
  - 한 수어자의 모든 클립은 하나의 분할에만 들어간다 (ASL Citizen처럼 수어자 독립)
  - SAME_PERSON은 같은 사람일 가능성이 높은 signer id를 묶는다 (WLASL id는 사람 단위가 아니라 출처 사이트 단위)
  - 단어별 클립 비율 목표: TARGET (train / val / test); 모든 단어는 val과 test에 최소 1개씩 들어간다
  - 결정적: 시드를 고정한 무작위 탐색으로 목표에 가장 가까운 배정을 고른다

data/wlasl_meta.csv에 `split` 열을 쓴다 (원래 `wlasl_split` 열은 그대로 둔다).
extract_all.py가 이것을 output/summary.csv로 읽어간다 (signer = "W" + signer_id, ASL Citizen의 P*와 구분하기 위함).

사용법 (어디서 실행해도 됨; 경로는 프로젝트 루트 기준):
    .venv\\Scripts\\python.exe tools\\asl\\split_wlasl.py
"""
import csv
import os
import random
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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
