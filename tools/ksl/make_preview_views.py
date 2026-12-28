"""All five camera views of one Korean word in one video: rows = signers (REAL01-05), columns = views.
Drawing and layout come from tools/ksl/make_preview.py, so both previews always look the same.

usage (from anywhere; paths are resolved from the project root):
    .venv\\Scripts\\python.exe tools\\ksl\\make_preview_views.py            # every kr_* word
    .venv\\Scripts\\python.exe tools\\ksl\\make_preview_views.py kr_yes kr_no

output:
    preview/<word>_<WORDID>_REAL01-05_allviews.mp4    5 x 5 grid (F, L, R, U, D left to right)
                                                      pose joints with a broken 3D point are drawn as missing
                                                      the views of one take are frame-synchronised
"""
import glob
import os
import sys

import make_preview as mp_
from prepare_reference import bad_pose_joints

VIEWS = ["F", "L", "R", "U", "D"]

# Pose joints with a broken 3D point (prepare_reference.bad_pose_joints: made-up or failed-triangulation joints, which land
# on a shared spot or jump far away in the L / R / U / D views) are set to the (0, 0) sentinel before drawing,
# so read_points() treats them as missing. The source JSON is not changed.
_render = mp_.render


def render_checked(p, *args):
    if p:
        bad = bad_pose_joints(p)
        if bad:
            pose = list(p["pose_keypoints_2d"])
            for i in bad:
                pose[3 * i:3 * i + 2] = [0, 0]
            p = {**p, "pose_keypoints_2d": pose}
    return _render(p, *args)


mp_.render = render_checked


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
    words = sys.argv[1:] or sorted(os.path.basename(p) for p in glob.glob(os.path.join(mp_.KP_ROOT, "kr_*")))
    for w in words:
        main(w)
