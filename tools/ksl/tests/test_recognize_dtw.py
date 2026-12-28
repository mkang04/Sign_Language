"""recognize_dtw 단위 테스트 (정답 파일 없이 합성 키포인트로).

Run: .venv/Scripts/python.exe -m unittest tools/ksl/tests/test_recognize_dtw.py
"""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import recognize_dtw as R  # noqa: E402
import add_reference as il  # noqa: E402


def frame(i, wrist, curl=0.0):
    """Shoulders 100 px apart at y=300; right wrist at (x, y) in shoulder widths from the shoulder centre."""
    pose = [None] * 33
    pose[11], pose[12] = [350.0, 300.0], [250.0, 300.0]
    pose[15] = [350.0, 500.0]                       # left hand resting low
    x, y = 300 + 100 * wrist[0], 300 + 100 * wrist[1]
    pose[16] = [x, y]
    hand = [[x, y]]
    for f in range(5):                              # five straight (curl=0) or bent fingers
        bx = x - 20 + 10 * f
        for k in range(1, 5):
            hand.append([bx + curl * 8 * k * k, y - 10 * k])
    return {"frame": i, "pose": pose, "left_hand": None, "right_hand": hand}


def record(path, curl=0.0):
    return {"frames": [frame(i, p, curl) for i, p in enumerate(path)]}


def line(a, b, n):
    return [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for t in np.linspace(0, 1, n)]


class DTWTests(unittest.TestCase):
    def test_identical_cost_is_zero(self):
        self.assertEqual(R.dtw(np.zeros((R.L, R.L))), 0.0)

    def test_dtw_absorbs_local_speed_change(self):
        a = R.sequence(record(line((0, 0), (0, -1), 30)))
        b = R.sequence(record(line((0, 0), (0, -0.5), 5) + line((0, -0.5), (0, -1), 25)))
        cost = R.frame_costs(a, b)
        warped, path = R.dtw(cost, return_path=True)
        self.assertEqual(warped, R.dtw(cost))
        self.assertAlmostEqual(warped, np.mean([cost[i, j] for i, j in path]))
        rigid = float(np.mean(np.diag(cost)))
        self.assertLess(warped, rigid)

    def test_resting_hand_matches_missing_hand(self):
        seq = R.sequence(record(line((0, 0), (0, -1), 20)))
        self.assertIsNone(seq["left"]["pos"])        # below REST_Y -> treated like an unseen hand
        self.assertEqual(float(np.sum(R._part(None, None, None, 1.0))), 0.0)


class ThumbTests(unittest.TestCase):
    def hand(self):
        hand = [[0., 0.] for _ in range(21)]
        hand[9], hand[2], hand[4] = [0., -1.], [-.5, -.1], [-1., -.1]
        return hand

    def test_relative_direction_is_translation_scale_and_rotation_invariant(self):
        hand = self.hand()
        expected = R._thumb_direction(hand)
        np.testing.assert_allclose(expected, [0, -1])
        transformed = [[3 - 2 * y, 4 + 2 * x] for x, y in hand]
        np.testing.assert_allclose(R._thumb_direction(transformed), expected)

    def test_signed_direction_distinguishes_mirrored_side(self):
        hand = self.hand()
        mirrored = [[-x, y] for x, y in hand]
        np.testing.assert_allclose(R._thumb_direction(mirrored), [0, 1])
        self.assertGreater(np.linalg.norm(R._thumb_direction(hand) - R._thumb_direction(mirrored)), 1.9)

    def test_missing_or_degenerate_is_not_a_direction(self):
        hand = self.hand()
        hand[4] = hand[2]
        self.assertIsNone(R._thumb_direction(hand))
        hand = self.hand()
        hand[9] = hand[0]
        self.assertIsNone(R._thumb_direction(hand))
        hand = self.hand()
        hand[4] = None
        self.assertIsNone(R._thumb_direction(hand))
        self.assertIsNone(R._thumb_direction(None))
        hand = self.hand()
        hand[20] = None  # unrelated finger missing: thumb direction remains measurable
        self.assertIsNotNone(R._thumb_direction(hand))

    def test_feature_weight_can_disable_direction_difference(self):
        from copy import deepcopy
        first = record([(0, .5)] * 10)
        second = deepcopy(first)
        for f in second['frames']:
            h = f['right_hand']
            h[4] = [h[2][0] + 10, h[2][1]]
        a, b = R.sequence(first), R.sequence(second)
        weights = {key: 0 for key in R.FEATURES}
        self.assertEqual(float(np.sum(R.frame_costs(a, b, weights))), 0)
        weights['thumb'] = .5
        self.assertGreater(float(np.sum(R.frame_costs(a, b, weights))), 0)
        self.assertIsNone(a['left']['thumb'])

    def test_legacy_weights_get_the_new_default(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.json'
            path.write_text(json.dumps({'hello': {'pos': 2, 'dir': .25}}), encoding='utf-8')
            weights = R.load_weights(path)
        self.assertEqual(weights['hello']['thumb'], .5)
        self.assertEqual(weights['hello']['pos'], 2)
        self.assertEqual(weights['hello']['dir'], .25)


class RecognizerTests(unittest.TestCase):
    def setUp(self):
        templates = []
        for word, path, curl in (("yes", line((0, 0.5), (0, -0.8), 30), 0.0),
                                 ("you", line((-0.5, 0.5), (0.5, 0.5), 30), 1.0)):
            for signer in range(2):
                jitter = [(x + 0.02 * signer, y) for x, y in path]
                templates.append({"word": word, "name": f"X_{word}_REAL0{signer + 1}_F",
                                  "seq": R.sequence(record(jitter, curl))})
        self.templates = templates
        self.rec = R.DTWRecognizer(templates, weights_file=None)

    def test_nearest_word_at_another_speed(self):
        attempt = record(line((0, 0.5), (0, -0.8), 12))               # "yes", faster
        result = self.rec.predict_keypoints(attempt, trimmed=True)
        self.assertEqual(result["label"], "yes")
        self.assertEqual(result["id"], R.WORDS.index("yes"))
        self.assertGreater(result["margin"], 0.3)
        self.assertTrue(result["recognized"])

    def test_left_handed_sign_is_mirrored_to_the_right_hand_references(self):
        right = record(line((0, 0.5), (0, -0.8), 20))
        left = R.mirror_record(right | {"width": 600})
        self.assertIsNotNone(left["frames"][0]["left_hand"])
        self.assertIsNone(left["frames"][0]["right_hand"])
        self.assertEqual(left["frames"][0]["pose"][15][0], 600 - right["frames"][0]["pose"][16][0])  # wrist swapped
        self.assertTrue(R.left_only(R.sequence(left)) and not R.left_only(R.sequence(right)))
        plain = R.DTWRecognizer(self.templates, weights_file=None)
        result = plain.predict_keypoints(left, trimmed=True)
        self.assertEqual((result["label"], result["recognized"], result["mirrored"]), ("yes", True, True))
        self.assertEqual(result["ratio"], plain.predict_keypoints(right, trimmed=True)["ratio"])
        self.assertFalse(plain.predict_keypoints(right, trimmed=True)["mirrored"])
        both = {"frames": [f | {"left_hand": g["left_hand"], "pose": [*f["pose"][:15], g["pose"][15], *f["pose"][16:]]}
                           for f, g in zip(right["frames"], left["frames"])]}
        self.assertFalse(R.left_only(R.sequence(both)))                 # two hands up: never mirrored

    def test_mirror_twice_is_the_original(self):
        rec = record(line((0, 0), (0.3, -1), 10)) | {"width": 640}
        rec["frames"][0]["face_anchors"] = {"ear_left": [1, 2], "nose": [3, 4]}
        again = R.mirror_record(R.mirror_record(rec))
        self.assertEqual(again, rec)
        self.assertIn("ear_right", R.mirror_record(rec)["frames"][0]["face_anchors"])

    def test_no_shoulders_is_not_recognized(self):
        attempt = record(line((0, 0), (0, -1), 10))
        for f in attempt["frames"]:
            f["pose"][11] = f["pose"][12] = None
        result = self.rec.predict_keypoints(attempt, trimmed=True)
        self.assertIsNone(result["label"])
        self.assertFalse(result["recognized"])

    def test_background_closer_rejects_even_an_accepted_word(self):
        attempt = R.sequence(record(line((0, .5), (0, -.8), 12)))
        self.assertTrue(self.rec.predict_sequence(attempt)['recognized'])
        self.rec.background_templates = [{'word': 'you', 'name': 'X_bg_REAL03_F',
                                          'phase': 'before', 'range': [0, 10], 'seq': attempt}]
        result = self.rec.predict_sequence(attempt)
        self.assertFalse(result['recognized'])
        self.assertEqual(result['reason'], 'background_closer')
        self.assertEqual(result['label'], 'yes')
        self.assertEqual(result['background_distance'], 0)
        result = self.rec.predict_sequence(attempt, exclude=lambda t: 'REAL03' in t['name'])
        self.assertTrue(result['recognized'])

    def test_raising_backgrounds_do_not_reject_a_raise_sign(self):
        attempt = R.sequence(record(line((0, 0.5), (0, -0.8), 30)))
        raise_bg = {"word": "yes", "name": "BG_yes_REAL09_F", "phase": "before", "range": [0, 1], "seq": attempt}
        for word, rejected in (("yes", True), ("you", False)):
            templates = [dict(t, word=word if t["word"] == "yes" else "what") for t in self.templates]
            rec = R.DTWRecognizer(templates, weights_file=None, background_templates=[raise_bg],
                                  words=(word, "what"))
            r = rec.predict_sequence(attempt)
            self.assertEqual((r["label"], r["reason"] == "background_closer"), (word, rejected))

    def test_original_motion_interval_is_excluded_from_background(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'kr_yes').mkdir()
            (root / 'kr_yes/demo_REAL01_F.json').write_text('{}', encoding='utf-8')
            source = record(line((0, .5), (0, -.8), 30))
            with patch.object(R, 'REF_ROOT', root), patch.object(R.ew, 'read_record', return_value=source), \
                    patch.object(R.ew, 'annotated_reference_range', return_value=(8, 20)) as interval:
                bank = R.load_templates(('yes',), background=True)
            interval.assert_any_call(source, use_overrides=False)
            self.assertEqual([t['range'] for t in bank], [[0, 7], [21, 29]])
            self.assertEqual([t['phase'] for t in bank], ['before', 'after'])
            for reviewed, expected in (((10, 18), [[0, 7], [21, 29]]),          # narrowed: the cut part is not background
                                       ((4, 24), [[0, 3], [25, 29]])):          # widened: the added part is not either
                with patch.object(R, 'REF_ROOT', root), patch.object(R.ew, 'read_record', return_value=source), \
                        patch.object(R.ew, 'annotated_reference_range',
                                     side_effect=lambda r, use_overrides=True: reviewed if use_overrides else (8, 20)):
                    self.assertEqual([t['range'] for t in R.load_templates(('yes',), background=True)], expected)


class ReferenceExclusionTests(unittest.TestCase):
    def test_excluded_take_is_left_out_of_sign_and_background_banks(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            paths=[root/'kr_yes/NIA_SL_WORD1174_REAL05_F.json',
                   root/'kr_yes/demo_REAL01_F.json',root/'kr_hello/NIA_SL_SEN0354_REAL03_F.json']
            for path in paths:
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text('{}',encoding='utf-8')
            source=record(line((0,.5),(0,-.8),30))
            with patch.object(R,'REF_ROOT',root), patch.object(R,'_own_templates',return_value=[]), \
                    patch.object(R.ew,'read_record',return_value=source) as read, \
                    patch.object(R.ew,'annotated_reference_range',return_value=(8,20)):
                for background,expected_count in ((False,2),(True,4)):
                    read.reset_mock()
                    bank=R.load_templates(('yes','hello'),background=background)
                    self.assertEqual(len(bank),expected_count)
                    self.assertNotIn(paths[0].stem,{t['name'] for t in bank})
                    self.assertIn(paths[2].stem,{t['name'] for t in bank})
                    self.assertEqual(read.call_count,2)
            self.assertTrue(paths[0].is_file())

    def test_excluded_own_take_and_name_cut_out_are_left_out(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            own=[root/'own/kr_name'/f'OWN_name_20261223_{t}_F.json' for t in ('152011_REAL22','150000_REAL19')]
            phrase=[root/'nia/kr_what_name'/f'NIA_SL_SEN0337_REAL{n}_F.json' for n in ('07','01')]
            source=record(line((0,.5),(0,-.8),30))|{'range':[0,29]}
            for path in own+phrase:
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(json.dumps(source),encoding='utf-8')
            with patch.object(R,'REF_ROOT',root/'nia'), patch.object(R,'OWN_REF_ROOT',root/'own'), \
                    patch.object(R.ew,'read_record',return_value=source), \
                    patch.object(R.ew,'annotated_morpheme_range',return_value=(8,20)):
                names={t['name'] for t in R.load_templates(('name',))}
            self.assertEqual(names,{own[1].stem,phrase[1].stem})


class BonusVocabularyTests(unittest.TestCase):
    def test_bonus_id_and_vocabulary_are_separate_from_basic_five(self):
        self.assertEqual(len(R.WORDS), 5)
        self.assertNotIn("what_name", R.WORDS)
        self.assertEqual(R.KSL_WORDS.index("what_name"), 5)
        templates = []
        for word, curl in (("what", 0.), ("what_name", 1.)):
            for k in range(2):
                seq = R.sequence(record(line((k * .02, .5), (k * .02, -.5), 30), curl))
                templates.append({"word": word, "name": f"{word}_{k}", "seq": seq})
        rec = R.DTWRecognizer(templates, words=R.KSL_WORDS, weights_file=None)
        result = rec.predict_sequence(templates[2]["seq"])
        self.assertEqual(result["label"], "what_name")
        self.assertEqual(result["id"], 5)
        self.assertFalse(result["recognized"])  # No morpheme-labelled references: fail closed.
        self.assertEqual(result['reason'],'phrase_order_unavailable')
        with self.assertRaises(ValueError):
            R.DTWRecognizer(templates, words=("unknown",), weights_file=None)


def live_record(n=12, hand=True):
    pose = [[300.0, 200.0, 0.0, 1.0] for _ in range(33)]
    pose[11], pose[12] = [400.0, 200.0, 0.0, 1.0], [200.0, 200.0, 0.0, 1.0]
    frames = [{"frame": i, "pose": pose, "left_hand": None, "face": None,
               "right_hand": [[250.0 + 8 * i + 3 * j, 220.0 - 5 * j, 0.0, 1.0] for j in range(21)] if hand else None}
              for i in range(n)]
    return {"video": "live", "width": 640, "height": 480, "fps": 10.0, "dominant_hand": "", "frames": frames}


class ImportLiveTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.session, self.out = Path(tmp.name) / "20261228_235950", Path(tmp.name) / "references"
        self.session.mkdir()

    def write(self, *rows):
        """rows: (time, truth, mode, record)"""
        fields = ["n", "time", "label", "mode", "truth", "keypoints"]
        with open(self.session / "log.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            for n, (clock, truth, mode, rec) in enumerate(rows, 1):
                name = f"seg_{n:03d}.json"
                w.writerow(dict(zip(fields, (n, clock, "yes", mode, truth, name))))
                (self.session / name).write_text(json.dumps(rec), encoding="utf-8")

    def run_import(self, signer="REAL19", **kw):
        return il.import_session(self.session, signer, self.out, **kw)

    def files(self):
        return sorted(p.relative_to(self.out).as_posix() for p in self.out.rglob("*.json"))

    def test_truth_decides_the_word_and_midnight_moves_the_date(self):
        self.write(("23:59:55", "no", "auto-still", live_record()), ("00:00:05", "hello", "auto-lower", live_record()))
        self.assertEqual(self.run_import(), {"no": 1, "hello": 1})
        self.assertEqual(self.files(), ["kr_hello/OWN_hello_20261229_000005_REAL19_F.json",
                                        "kr_no/OWN_no_20261228_235955_REAL19_F.json"])

    def test_auto_segment_is_kept_whole_and_readable(self):
        self.write(("23:59:55", "no", "auto-still", live_record()))
        self.run_import()
        ref = json.loads((self.out / self.files()[0]).read_text(encoding="utf-8"))
        self.assertEqual((ref["range"], len(ref["frames"])), ([0, 11], 12))
        self.assertNotIn("face", ref["frames"][0])
        self.assertIsNotNone(R.sequence(ref, tuple(ref["range"]))["right"]["pos"])

    def test_unlabelled_not_sign_and_empty_are_skipped(self):
        self.write(("23:59:51", "", "auto", live_record()), ("23:59:52", "not_sign", "auto", live_record()),
                   ("23:59:53", "no", "auto", live_record(hand=False)), ("23:59:54", "no", "manual", live_record(hand=False)))
        self.assertEqual(self.run_import(), {"정답 없음": 1, "수어 아님": 1, "키포인트 부족": 2})
        self.assertFalse(self.out.exists())

    def test_never_imported_twice_even_as_another_word_or_signer(self):
        self.write(("23:59:55", "no", "auto", live_record()))
        self.run_import()
        self.write(("23:59:55", "yes", "auto", live_record()))
        self.assertEqual(self.run_import("REAL20"), {"이미 옮김": 1})
        self.assertEqual(len(self.files()), 1)

    def test_dry_run_writes_nothing(self):
        self.write(("23:59:55", "no", "auto", live_record()))
        self.assertEqual(self.run_import(dry_run=True), {"no": 1})
        self.assertFalse(self.out.exists())

    def test_nia_signer_numbers_are_refused(self):
        self.write(("23:59:55", "no", "auto", live_record()))
        with self.assertRaises(SystemExit):
            il.live_main([str(self.session), "--signer", "18"])


class OwnReferenceTests(unittest.TestCase):
    def test_add_reference_keeps_the_sign_interval_and_replaces_the_nia_templates(self):
        import add_reference
        clip = record(line((0, 0.5), (0, -0.8), 20)) | {"width": 600, "height": 400, "fps": 10}
        with tempfile.TemporaryDirectory() as tmp,                 patch.object(R, 'segment', return_value=(3, 12)),                 patch.object(add_reference.ew, 'read_record', return_value=clip):
            written = add_reference.add('no', [Path(tmp) / 'no_normal_20261207_011018.json'], tmp)
            self.assertEqual([p.name for p in written], ['OWN_no_011018_F.json'])
            ref = json.loads(written[0].read_text(encoding='utf-8'))
            self.assertEqual((ref['range'], len(ref['frames']), ref['source']), ([0, 9], 10, 'no_normal_20261207_011018'))
            nia = {"word": "no", "name": "NIA_no", "phase": "sign", "range": [0, 1], "seq": None}
            with patch.object(R, 'OWN_REF_ROOT', Path(tmp)), patch.object(R, 'REF_ROOT', Path(tmp) / 'none'):
                templates = R.load_templates(("no",))
        self.assertEqual([t["name"] for t in templates], ['OWN_no_011018_F'])     # no NIA 아니 template
        self.assertNotIn(nia["name"], [t["name"] for t in templates])
        self.assertEqual(templates[0]["source"], 'no_normal_20261207_011018')

    def test_reference_name_with_signer(self):
        import add_reference as A
        self.assertEqual(A.signer_id("19"), "REAL19")
        self.assertEqual(A.signer_id("real19"), "REAL19")
        self.assertEqual(A.signer_id(7), "REAL07")
        with self.assertRaises(SystemExit):
            A.signer_id("abc")
        self.assertEqual(A.reference_name("no", "no_normal_20261223_142534"), "OWN_no_142534_F")      # as before
        self.assertEqual(A.reference_name("no", "no_normal_20261223_142534", "REAL19"),
                         "OWN_no_20261223_142534_REAL19_F")
        self.assertEqual(A.reference_name("no", "no_normal_REAL19_20261223_142534"),                 # from ksl_capture --signer
                         "OWN_no_20261223_142534_REAL19_F")
        name = A.reference_name("no", "no_normal_REAL19_20261223_142534")
        self.assertEqual(name.split("_")[-2], "REAL19")                     # evaluate_recognizer
        from tools.ksl.cnn_baseline import signer
        self.assertEqual(signer(name), "REAL19")

    def test_own_name_references_join_the_nia_cut_outs(self):
        import add_reference
        clip = record(line((0, 0.5), (0, -0.8), 20)) | {"width": 600, "height": 400, "fps": 10}
        cut = {"word": "name", "name": "NIA_SL_SEN0336_REAL01_F", "phase": "sign", "range": [0, 5], "seq": None}
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(R, 'segment', return_value=(3, 12)), \
                patch.object(add_reference.ew, 'read_record', return_value=clip):
            written = add_reference.add('name', [Path(tmp) / 'name_normal_REAL19_20261223_150000.json'], tmp)
            self.assertEqual([p.name for p in written], ['OWN_name_20261223_150000_REAL19_F.json'])
            with patch.object(R, 'OWN_REF_ROOT', Path(tmp)), patch.object(R, '_part_templates', return_value=[cut]):
                templates = R.load_templates(("name",))
                background = R.load_templates(("name",), background=True)
        self.assertEqual([t["name"] for t in templates], ['NIA_SL_SEN0336_REAL01_F', 'OWN_name_20261223_150000_REAL19_F'])
        self.assertEqual(background, [])                                  # own clips are signs, never backgrounds
        with self.assertRaises(SystemExit):
            add_reference.add('thanks', [], None)

    def test_missing_own_reference_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(R, 'OWN_REF_ROOT', Path(tmp)):
            with self.assertRaises(ValueError):
                R.load_templates(("no",))


class WeightTests(unittest.TestCase):
    def setUp(self):
        path = line((0, 0.5), (0, -0.8), 30)
        self.templates = [{"word": "yes", "name": f"X_yes_REAL0{k + 1}_F",
                           "seq": R.sequence(record([(x + 0.05 * k, y) for x, y in path], curl=0.3 * k))}
                          for k in range(3)]

    def test_missing_file_means_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            weights = R.load_weights(Path(d) / "none.json")
        self.assertEqual(weights["hello"], R.DEFAULT_WEIGHTS)

    def test_set_weight_saves_and_recomputes_spread(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "w.json"
            rec = R.DTWRecognizer(self.templates, weights_file=path)
            before = rec.spread["yes"]
            self.assertEqual(rec.set_weight("yes", "shape", 3.0), 3.0)
            self.assertGreater(rec.spread["yes"], before)          # finger angles differ between the signers
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["yes"]["shape"], 3.0)
            self.assertEqual(saved["hello"], R.DEFAULT_WEIGHTS)
            self.assertEqual(R.DTWRecognizer(self.templates, weights_file=path).weights["yes"]["shape"], 3.0)
            rec.reset_weights("yes")
            self.assertEqual(rec.weights["yes"], R.DEFAULT_WEIGHTS)
            self.assertAlmostEqual(rec.spread["yes"], before)

    def test_clipped_and_never_all_zero(self):
        rec = R.DTWRecognizer(self.templates, weights_file=None)
        self.assertEqual(rec.set_weight("yes", "pos", 99), R.WEIGHT_RANGE[1])
        for f in ("pos", "tip", "shape", "thumb"):
            rec.set_weight("yes", f, 0)
        self.assertEqual(rec.set_weight("yes", "dir", 0), R.DEFAULT_WEIGHTS["dir"])   # refused: last non-zero

    def test_bad_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "w.json"
            path.write_text(json.dumps({"yes": {"pos": -1}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                R.load_weights(path)


if __name__ == "__main__":
    unittest.main()
