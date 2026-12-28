"""Run: .venv/Scripts/python.exe -m unittest tools/ksl/test_import_live.py"""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import add_reference as il  # noqa: E402
import recognize_dtw as rd  # noqa: E402


def record(n=12, hand=True):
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
        self.write(("23:59:55", "no", "auto-still", record()), ("00:00:05", "hello", "auto-lower", record()))
        self.assertEqual(self.run_import(), {"no": 1, "hello": 1})
        self.assertEqual(self.files(), ["kr_hello/OWN_hello_20261229_000005_REAL19_F.json",
                                        "kr_no/OWN_no_20261228_235955_REAL19_F.json"])

    def test_auto_segment_is_kept_whole_and_readable(self):
        self.write(("23:59:55", "no", "auto-still", record()))
        self.run_import()
        ref = json.loads((self.out / self.files()[0]).read_text(encoding="utf-8"))
        self.assertEqual((ref["range"], len(ref["frames"])), ([0, 11], 12))
        self.assertNotIn("face", ref["frames"][0])
        self.assertIsNotNone(rd.sequence(ref, tuple(ref["range"]))["right"]["pos"])

    def test_unlabelled_not_sign_and_empty_are_skipped(self):
        self.write(("23:59:51", "", "auto", record()), ("23:59:52", "not_sign", "auto", record()),
                   ("23:59:53", "no", "auto", record(hand=False)), ("23:59:54", "no", "manual", record(hand=False)))
        self.assertEqual(self.run_import(), {"정답 없음": 1, "수어 아님": 1, "키포인트 부족": 2})
        self.assertFalse(self.out.exists())

    def test_never_imported_twice_even_as_another_word_or_signer(self):
        self.write(("23:59:55", "no", "auto", record()))
        self.run_import()
        self.write(("23:59:55", "yes", "auto", record()))
        self.assertEqual(self.run_import("REAL20"), {"이미 옮김": 1})
        self.assertEqual(len(self.files()), 1)

    def test_dry_run_writes_nothing(self):
        self.write(("23:59:55", "no", "auto", record()))
        self.assertEqual(self.run_import(dry_run=True), {"no": 1})
        self.assertFalse(self.out.exists())

    def test_nia_signer_numbers_are_refused(self):
        self.write(("23:59:55", "no", "auto", record()))
        with self.assertRaises(SystemExit):
            il.live_main([str(self.session), "--signer", "18"])


if __name__ == "__main__":
    unittest.main()
