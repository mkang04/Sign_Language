import json
import math
from copy import deepcopy
from unittest.mock import patch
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
from tools.ksl import evaluate_wrist as ev
from tools.ksl.frame_review import DEFAULT, deform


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

    def test_nia_json_uses_source_ids_for_review_and_range_edits(self):
        from tools.ksl import evaluate_wrist as ew
        rv = fr
        root = self.root / "project"
        nia = root / "output/keypoints"
        path = nia / "kr_hello/NIA_X_REAL01_F.json"
        path.parent.mkdir(parents=True)
        source = "data/keypoint/kr_hello/REAL01/NIA_X_REAL01_F"
        frames = [{"frame": i, "pose_openpose": [None] * 25, "face_openpose": [None] * 70,
                   "face_anchors": {}, "left_hand": [[10, 20]] * 21, "right_hand": [None] * 21}
                  for i in (4, 7, 10)]
        path.write_text(json.dumps({"source": source, "frames": frames, "fps": 30}), encoding="utf-8")
        settings = root / "ranges.json"
        with unittest.mock.patch.object(fr, "ROOT", root), unittest.mock.patch.object(fr, "NIA_ROOT", nia), \
                unittest.mock.patch.object(fr, "DEFAULT_ROOT", self.root), \
                unittest.mock.patch.object(ew, "ROOT", root), unittest.mock.patch.object(ew, "RANGE_SETTINGS", settings):
            video = json.loads(self.get("/api/videos?mode=nia")[1])["videos"][0]
            info = json.loads(self.get("/api/info?v=" + video)[1])
            self.assertEqual(info["eval"]["kp_frames"], [4, 7, 10])
            with unittest.mock.patch.object(rv, "render", return_value=np.zeros((720, 960, 3), np.uint8)):
                self.assertEqual(self.get("/frame?v=" + video + "&i=1&k=1")[1][:2], b"\xff\xd8")
            self.assertEqual(fr.set_eval_range(video, 7, 10)["current"], (7, 10))
            with self.assertRaises(ValueError):
                fr.set_eval_range(video, 6, 10)
            self.assertEqual(fr.set_bad(video, True)["video"], "hello/REAL01.mp4")
            self.assertEqual(fr.set_bad(video, True)["keypoint"], source)
            self.assertEqual(len(fr.read_bad(video)), 1)
            with self.assertRaises(urllib.error.HTTPError):
                self.get("/api/info?v=nia/../ranges.json")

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

class ReviewTests(unittest.TestCase):
    def fixture(self, root):
        path = root / 'data/keypoint/kr_what_name/REAL18/NIA_SL_SEN0337_REAL18_F'
        path.mkdir(parents=True)
        for index in (0, 2):
            (path / f'{path.name}_{index:012}_keypoints.json').write_text('{}')
        (path / f'{path.name}_000000000000_keypoints(1).json').write_text('{}')
        return path

    @staticmethod
    def frame(path, index):
        return {'frame': index, 'pose': [None] * 33, 'pose_openpose': [None] * 25,
                'face_openpose': [None] * 70, 'face_anchors': {},
                'left_hand': [None] * 21, 'right_hand': [None] * 21}

    def test_raw_missing_label_gap_and_video_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.fixture(root)
            with patch.object(fr.ev, 'ROOT', root), patch.object(fr.ev, 'RANGE_SETTINGS', root / 'none'), patch.object(fr, 'convert_frame', side_effect=self.frame):
                data = fr.load(source)
            self.assertEqual(data['frame_ids'], [0, 2])
            self.assertIsNone(data['bounds'])
            self.assertEqual(data['timing'], 'assumed_30fps')
            self.assertEqual(len(data['warnings']), 3)
            image = fr.render(data, 0, 'what_name')
            self.assertEqual(image.shape, (720, 960, 3))
            result = fr.render_group([data], 'what_name', root / 'out', 4)
            self.assertEqual(len(result['signers']), 1)
            self.assertEqual(result['frames'], 3)
            self.assertTrue((root / 'out/what_name_group04.mp4').exists())

    def test_annotation_timing_and_compound_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.fixture(root)
            label = root / 'data/morpheme/kr_what_name/REAL18' / (source.name + '_morpheme.json')
            label.parent.mkdir(parents=True)
            label.write_text(json.dumps({'metaData': {'duration': .1}, 'data': [
                {'start': 0, 'end': .03, 'attributes': [{'name': '이름'}]},
                {'start': .04, 'end': .09, 'attributes': [{'name': '무엇'}]}]}), encoding='utf-8')
            with patch.object(fr.ev, 'ROOT', root), patch.object(fr.ev, 'RANGE_SETTINGS', root / 'none'), \
                    patch.object(fr, 'convert_frame', side_effect=self.frame):
                data = fr.load(source)
            self.assertEqual(data['timing'], 'annotation')
            self.assertEqual(data['bounds'], (0, 2))

    def test_all_six_words_and_eighteen_signers_in_main(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for word in fr.NAMES:
                for i in range(1, 19):
                    (root / f'data/keypoint/kr_{word}/REAL{i:02}/SEQ_F').mkdir(parents=True)
            with patch.object(fr.ev, 'ROOT', root), \
                    patch.object(fr, 'load', side_effect=lambda p: {'source': str(p)}), \
                    patch.object(fr, 'render_group', return_value={}) as render, \
                    patch('sys.argv', ['review', '--export', 'face', '--output', str(root / 'out')]):
                fr.main()
            self.assertEqual(render.call_count, 24)
            self.assertEqual([len(c.args[0]) for c in render.call_args_list[:4]], [5, 5, 5, 3])


class DeformTests(unittest.TestCase):
    def test_hand_limits_validate_and_remain_temporary(self):
        limits = fr.hand_limits(("40", "-0.5", "0.5", "0.02"))
        self.assertEqual(ev.validate_rules({"left": limits})["left"]["height_range"], [-0.5, 0.5])
        with self.assertRaises(ValueError):
            ev.validate_rules({"right": fr.hand_limits(("", "1", "0", ""))})

    def setUp(self):
        frames = []
        for i in range(30):
            pose = [None] * 33
            pose[11], pose[12], pose[16] = [0, 0], [100, 0], [100 + i, 20]
            hand = [[100 + i + j, 20 + j % 4] for j in range(21)]
            frames.append(dict(frame=i, pose=pose, right_hand=hand))
        self.record = dict(frames=frames)

    def test_identity_and_immutability(self):
        original = deepcopy(self.record)
        result = deform(self.record, (0, 29), {'right': DEFAULT})
        self.assertEqual(result, original)
        self.assertEqual(self.record, original)
        self.assertIsNot(result['frames'][0], self.record['frames'][0])

    def test_shift_and_amplitude_move_entire_hand(self):
        result = deform(self.record, (0, 29), {'right': (.2, -.3, 2, 0)})
        first, last = result['frames'][0], result['frames'][-1]
        self.assertEqual(first['pose'][16], [120, -10])
        self.assertEqual(last['pose'][16], [178, -10])
        self.assertEqual(first['right_hand'][0], first['pose'][16])
        self.assertEqual(last['right_hand'][0], last['pose'][16])
        self.assertEqual(first['pose'][11], self.record['frames'][0]['pose'][11])

    def test_bend_rotates_distal_chain_and_preserves_bone_lengths(self):
        result = deform(self.record, (0, 29), {'right': (0, 0, 1, 45)})
        a = self.record['frames'][0]['right_hand']
        b = result['frames'][0]['right_hand']
        self.assertEqual(a[6], b[6])
        self.assertNotEqual(a[7], b[7])
        self.assertAlmostEqual(math.dist(a[6], a[7]), math.dist(b[6], b[7]))
        self.assertAlmostEqual(math.dist(a[7], a[8]), math.dist(b[7], b[8]))
        self.assertGreater(ev.compare(self.record, result, ['right'])['right']['shape_error'], 0)

    def test_outside_interval_and_other_hand_unchanged(self):
        result = deform(self.record, (5, 20), {'left': (.5, .5, 2, 45)})
        self.assertEqual(result, self.record)
        result = deform(self.record, (5, 20), {'right': (.5, .5, 2, 45)})
        self.assertEqual(result['frames'][0], self.record['frames'][0])
        self.assertEqual(result['frames'][29], self.record['frames'][29])


if __name__ == "__main__":
    unittest.main()
