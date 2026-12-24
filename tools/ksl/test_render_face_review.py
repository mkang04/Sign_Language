import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.ksl import render_face_review as review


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
            with patch.object(review.ev, 'ROOT', root), patch.object(review.ev, 'RANGE_SETTINGS', root / 'none'), patch.object(review, 'convert_frame', side_effect=self.frame):
                data = review.load(source)
            self.assertEqual(data['frame_ids'], [0, 2])
            self.assertIsNone(data['bounds'])
            self.assertEqual(data['timing'], 'assumed_30fps')
            self.assertEqual(len(data['warnings']), 3)
            image = review.render(data, 0, 'what_name')
            self.assertEqual(image.shape, (720, 960, 3))
            result = review.render_group([data], 'what_name', root / 'out', 4)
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
            with patch.object(review.ev, 'ROOT', root), patch.object(review.ev, 'RANGE_SETTINGS', root / 'none'), \
                    patch.object(review, 'convert_frame', side_effect=self.frame):
                data = review.load(source)
            self.assertEqual(data['timing'], 'annotation')
            self.assertEqual(data['bounds'], (0, 2))

    def test_all_six_words_and_eighteen_signers_in_main(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for word in review.NAMES:
                for i in range(1, 19):
                    (root / f'data/keypoint/kr_{word}/REAL{i:02}/SEQ_F').mkdir(parents=True)
            with patch.object(review.ev, 'ROOT', root), \
                    patch.object(review, 'load', side_effect=lambda p: {'source': str(p)}), \
                    patch.object(review, 'render_group', return_value={}) as render, \
                    patch('sys.argv', ['review', '--output', str(root / 'out')]):
                review.main()
            self.assertEqual(render.call_count, 24)
            self.assertEqual([len(c.args[0]) for c in render.call_args_list[:4]], [5, 5, 5, 3])


if __name__ == '__main__':
    unittest.main()
