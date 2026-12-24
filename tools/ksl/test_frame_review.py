import json
import re
import shutil
import subprocess
import tempfile
import threading
import unittest
import unittest.mock
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from tools.ksl import frame_review as fr


def make_video(path, n=12, size=(64, 48)):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
    for i in range(n):
        out.write(np.full((size[1], size[0], 3), i * 20, np.uint8))
    out.release()


class FrameReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        make_video(self.root / "hello_group01.mp4")
        make_video(self.root / "hello" / "REAL01.mp4", n=7)
        (self.root / "notes.txt").write_text("x", encoding="utf-8")
        fr.state["root"] = self.root.resolve()
        fr.cache.clear()
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), fr.Handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_port}"

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        fr.cache.clear()
        self.tmp.cleanup()

    def get(self, path):
        with urllib.request.urlopen(self.url + path) as r:
            return r.status, r.read()

    def post(self, body):
        req = urllib.request.Request(self.url + "/api/mark", data=json.dumps(body).encode(), method="POST")
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())

    def test_brackets_set_the_evaluation_range(self):
        from tools.ksl import evaluate_wrist as ew
        proj = self.root / "proj"
        folder = proj / "data/keypoint/kr_hello/REAL01/NIA_X_REAL01_F"
        folder.mkdir(parents=True)
        for i in range(7):
            (folder / f"NIA_X_REAL01_F_{i:012}_keypoints.json").write_text("{}", encoding="utf-8")
        label = proj / "data/morpheme/kr_hello/REAL01/NIA_X_REAL01_F_morpheme.json"
        label.parent.mkdir(parents=True)
        label.write_text(json.dumps({"metaData": {"duration": 7 / 30}, "data": [{"start": 0.05, "end": 0.2}]}),
                         encoding="utf-8")
        settings = proj / "evaluation_ranges.json"
        settings.write_text('{\n  "OTHER_F": {"end_frame": 9}\n}\n', encoding="utf-8")
        with unittest.mock.patch.object(fr, "ROOT", proj), unittest.mock.patch.object(ew, "ROOT", proj), \
                unittest.mock.patch.object(ew, "RANGE_SETTINGS", settings):
            info = fr.range_info("hello/REAL01.mp4", 7)
            self.assertEqual((info["reference"], info["label"], info["current"]), ("NIA_X_REAL01_F", (2, 6), (2, 6)))
            self.assertEqual(info["kp_frames"], list(range(7)))
            saved = fr.set_eval_range("hello/REAL01.mp4", end=5)                  # start kept
            self.assertEqual((saved["current"], saved["overridden"]), ((2, 5), True))
            self.assertEqual(json.loads(settings.read_text(encoding="utf-8"))["NIA_X_REAL01_F"],
                             {"start_frame": 2, "end_frame": 5})
            saved = fr.set_eval_range("hello/REAL01.mp4", start=1)                # wider than the label range
            self.assertEqual((saved["current"], saved["label"], saved["limit"]), ((1, 5), (2, 6), (0, 6)))
            with self.assertRaises(ValueError):                                  # past the end of the clip
                fr.set_eval_range("hello/REAL01.mp4", end=7)
            with self.assertRaises(ValueError):                                  # start after end
                fr.set_eval_range("hello/REAL01.mp4", start=5)
            self.assertEqual(fr.set_eval_range("hello/REAL01.mp4", reset=True)["current"], (2, 6))
            self.assertEqual(list(json.loads(settings.read_text(encoding="utf-8"))), ["OTHER_F"])   # others kept
            self.assertIsNone(fr.range_info("hello_group01.mp4", 12))             # no keypoint folder: no range

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_page_script_has_no_syntax_error(self):
        """One syntax error (a line doubled by a merge) stops the whole page: it stays at "영상을 고르세요"."""
        script = self.root / "page.js"
        script.write_text(re.search(r"<script>(.*)</script>", fr.PAGE, re.S)[1], encoding="utf-8")
        done = subprocess.run(["node", "--check", str(script)], capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_lists_and_decodes_every_frame(self):
        listed = json.loads(self.get("/api/videos")[1])["videos"]
        self.assertEqual(listed, ["hello_group01.mp4", "hello/REAL01.mp4"])     # comparison videos first
        info = json.loads(self.get("/api/info?v=hello/REAL01.mp4")[1])
        self.assertEqual((info["n"], info["w"], info["h"]), (7, 64, 48))
        status, body = self.get("/frame?v=hello/REAL01.mp4&i=6")
        self.assertEqual(status, 200)
        self.assertEqual(body[:2], b"\xff\xd8")                                  # JPEG

    def test_only_videos_inside_the_root(self):
        for path in ("/frame?v=../x.mp4&i=0", "/api/info?v=notes.txt", "/frame?v=hello/REAL01.mp4&i=99"):
            with self.subTest(path=path), self.assertRaises(urllib.error.HTTPError):
                self.get(path)

    def test_marks_are_saved_replaced_and_removed(self):
        self.post({"video": "hello/REAL01.mp4", "frame": 3, "note": "오른손 엄지 튐"})
        marks = self.post({"video": "hello/REAL01.mp4", "frame": 3, "note": "엄지 튐 (확인)"})
        self.assertEqual([(m["frame"], m["note"]) for m in marks], [("3", "엄지 튐 (확인)")])   # replaced, not doubled
        self.post({"video": "hello_group01.mp4", "frame": 1, "note": ""})
        self.assertEqual(len(fr.read_marks()), 2)
        info = json.loads(self.get("/api/info?v=hello/REAL01.mp4")[1])
        self.assertEqual(info["marks"][0]["seconds"], "0.10")
        self.assertEqual(self.post({"video": "hello/REAL01.mp4", "frame": 3, "remove": True}), [])
        self.assertEqual([m["video"] for m in fr.read_marks()], ["hello_group01.mp4"])


class OwnRecordingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.own, self.kp = base / "example", base / "keypoint"
        video = self.own / "no" / "normal" / "no_normal_REAL21_20261223_150000.mp4"
        make_video(video, n=5, size=(160, 120))
        make_video(self.own / "no" / "normal" / "no_normal_REAL22_20261223_150100.mp4", n=3)
        hand = [[60.0 + i, 50.0 + i, 0.0, 1.0] for i in range(21)]
        frames = [{"frame": i, "pose": [[80.0, 60.0, 0.0, 1.0]] * 33, "left_hand": None,
                   "right_hand": hand if i != 2 else None} for i in range(5)]
        (self.kp / "no" / "normal").mkdir(parents=True)
        (self.kp / "no" / "normal" / "no_normal_REAL21_20261223_150000.json").write_text(
            json.dumps({"frames": frames}), encoding="utf-8")
        self.patches = [unittest.mock.patch.object(fr, "OWN_ROOT", self.own),
                        unittest.mock.patch.object(fr, "OWN_KEYPOINTS", self.kp),
                        unittest.mock.patch.object(fr, "ROOT", base)]
        for p in self.patches:
            p.start()
        fr.state.update(root=self.own.resolve(), signers=None)
        fr.cache.clear()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        fr.cache.clear()
        fr.state.update(root=fr.DEFAULT_ROOT, signers=None)
        self.tmp.cleanup()

    def test_signer_filter_and_keypoint_overlay(self):
        self.assertEqual(len(fr.videos(self.own)), 2)
        self.assertEqual(fr.videos(self.own, ["REAL21"]), ["no/normal/no_normal_REAL21_20261223_150000.mp4"])
        with_kp = fr.video_data("no/normal/no_normal_REAL21_20261223_150000.mp4")
        without = fr.video_data("no/normal/no_normal_REAL22_20261223_150100.mp4")
        self.assertEqual((with_kp["h"], with_kp["w"]), (fr.VIEW_H, round(160 * fr.VIEW_H / 120) + fr.PANEL_W))
        self.assertEqual((without["h"], without["w"]), (48, 64))                 # no keypoints: picture as it is
        self.assertEqual(len(with_kp["frames"]), 5)
        self.assertEqual(len(with_kp["video_frames"]), 5)                     # T: the same frames on the camera picture
        self.assertNotEqual(with_kp["frames"][0], with_kp["video_frames"][0])
        self.assertIsNone(without["video_frames"])

    def test_r_marks_the_keypoint_json(self):
        video = "no/normal/no_normal_REAL21_20261223_150000.mp4"
        row = fr.set_bad(video, True, "왼손이 안 잡힘")
        self.assertEqual(row["keypoint"], "keypoint/no/normal/no_normal_REAL21_20261223_150000.json")
        fr.set_bad(video, True, "왼손이 계속 안 잡힘")                             # replaced, not doubled
        self.assertEqual([(r["video"], r["note"]) for r in fr.read_bad()], [(video, "왼손이 계속 안 잡힘")])
        self.assertIsNone(fr.set_bad(video, False))
        self.assertEqual(fr.read_bad(), [])

    def test_e_marks_the_range_for_redo(self):
        video = "no/normal/no_normal_REAL21_20261223_150000.mp4"
        row = fr.set_range(video, True, 42, "끝이 너무 늦음")
        self.assertEqual((row["reference"], row["frame"]), ("no_normal_REAL21_20261223_150000", "42"))
        fr.set_range(video, True, 50, "끝 다시")                                  # replaced, not doubled
        self.assertEqual([(r["frame"], r["note"]) for r in fr.read_range()], [("50", "끝 다시")])
        self.assertIsNone(fr.set_range(video, False))
        self.assertEqual(fr.read_range(), [])

    def test_brackets_cut_the_own_reference_again(self):
        from tools.ksl import add_reference as ar
        from tools.ksl import evaluate_wrist as ew
        video = "no/normal/no_normal_REAL21_20261223_150000.mp4"
        name = "OWN_no_20261223_150000_REAL21_F"
        base = Path(self.tmp.name)
        settings, refs = base / "ranges.json", base / "references"
        settings.write_text('{\n  "OTHER_F": {"end_frame": 9}\n}\n', encoding="utf-8")
        clip = self.kp / "no/normal/no_normal_REAL21_20261223_150000.json"
        with unittest.mock.patch.object(ew, "RANGE_SETTINGS", settings), \
                unittest.mock.patch.object(ar.ew, "RANGE_SETTINGS", settings), \
                unittest.mock.patch.object(ar.rd, "OWN_REF_ROOT", refs):
            info = fr.range_info(video, 5)
            self.assertEqual((info["reference"], info["limit"], info["template"]), (name, (0, 4), False))
            fr.set_eval_range(video, start=0, end=3)                              # not a template: only the range
            self.assertFalse((refs / "kr_no" / f"{name}.json").exists())
            target, = ar.add("no", [clip], out_root=refs)                         # add_reference uses the saved range
            self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["range"], [0, 3])
            fr.set_eval_range(video, start=1)                                     # template: cut again
            ref = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual((ref["range"], [f["frame"] for f in ref["frames"]]), ([0, 2], [0, 1, 2]))
            self.assertEqual(json.loads(settings.read_text(encoding="utf-8"))[name], {"start_frame": 1, "end_frame": 3})
            before = target.read_bytes()
            with self.assertRaises(ValueError):                                  # past the end of the clip
                fr.set_eval_range(video, end=9)
            self.assertEqual(target.read_bytes(), before)
            fr.set_eval_range(video, reset=True)
            self.assertEqual(list(json.loads(settings.read_text(encoding="utf-8"))), ["OTHER_F"])
            self.assertIsNone(fr.range_info("no/normal/no_normal_REAL22_20261223_150100.mp4", 3))   # no keypoints

if __name__ == "__main__":
    unittest.main()
