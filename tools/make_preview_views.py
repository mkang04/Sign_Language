"""All five camera views of one Korean word in one video: rows = signers (REAL01-05), columns = views.
Drawing and layout come from tools/make_preview.py, so both previews always look the same.

usage (from anywhere; paths are resolved from the project root):
    .venv\\Scripts\\python.exe tools\\make_preview_views.py            # kr_yes
    .venv\\Scripts\\python.exe tools\\make_preview_views.py kr_hello

output:
    preview/<word>_<WORDID>_REAL01-05_allviews.mp4    5 x 5 grid (F, L, R, U, D left to right)
                                                      joints off the image / on a shared spot are drawn as missing
                                                      the views of one take are frame-synchronised
"""
import glob
import os
import sys

import numpy as np

import make_preview as mp_

VIEWS = ["F", "L", "R", "U", "D"]

# Outside the front view, undetected joints (knees, ankles, feet, ears) are not stored at (0, 0) but all at one
# shared point with confidence 1.0, often off the image: (-267.6, 15.4) in kr_yes REAL03_U, (404.4, 150.7) in
# REAL04_R. make_preview.valid() only drops exact (0, 0), so here a point also counts as missing when it is
# outside the image or sits on exactly the same spot as another joint of the same frame.
_valid = mp_.valid


def valid_in_frame(a):
    _, inv, cnt = np.unique(a[:, :2], axis=0, return_inverse=True, return_counts=True)
    shared = cnt[inv.ravel()] > 1
    inside = (a[:, 0] >= 0) & (a[:, 1] >= 0) & (a[:, 0] <= mp_.PANEL_W) & (a[:, 1] <= mp_.PANEL_H)
    return _valid(a) & inside & ~shared


mp_.valid = valid_in_frame


def main(word):
    wdir = os.path.join(mp_.KP_ROOT, word)
    reals = sorted(os.path.basename(p) for p in glob.glob(os.path.join(wdir, "REAL*")))
    if not reals:
        raise SystemExit(f"no takes in {wdir}")
    seqs, labels, word_id = [], [], None
    for r in reals:
        for v in VIEWS:
            take = glob.glob(os.path.join(wdir, r, f"*_{r}_{v}"))
            if not take:
                raise SystemExit(f"{word} {r}: no {v} view")
            word_id = word_id or os.path.basename(take[0]).split("_")[2]   # NIA_SL_<WORDID>_REALxx_<view>
            seqs.append(mp_.load_seq(take[0]))
            labels.append(f"{word} {r} {v}")
    os.makedirs(mp_.OUT, exist_ok=True)
    mp_.write_grid(f"{mp_.OUT}/{word}_{word_id}_{reals[0]}-{reals[-1][-2:]}_allviews.mp4",
                   seqs, labels, cols=len(VIEWS))


if __name__ == "__main__":
    os.chdir(mp_.ROOT)
    main(sys.argv[1] if len(sys.argv) > 1 else "kr_yes")
