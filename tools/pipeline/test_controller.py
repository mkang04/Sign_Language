import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from tools.pipeline import SignPipeline
from tools.pipeline import controller as c


KP = {"pose": [[50., 0.]] * 33, "left_hand": None, "right_hand": None}


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.factory = patch.object(c, '_segmenter', side_effect=lambda: Mock(push=Mock(return_value=None)))
        self.factory.start()
        self.addCleanup(self.factory.stop)
        self.pipeline = SignPipeline()
        # Missing-video tests must not depend on the team's registered guide files.
        for guide in self.pipeline.guides.values():
            guide['video'] = None
        self.addCleanup(self.pipeline.close)
        self.asl, self.ksl = Mock(), Mock()
        self.pipeline._models.update(asl=self.asl, ksl=self.ksl)

    def recognize(self, label='hello', accepted=True, now=0):
        model = self.asl if self.pipeline.state == 'asl' else self.ksl
        model.predict_keypoints.return_value = {'label': label, 'recognized': accepted,
                                                **({'confidence': .8} if model is self.asl else {'ratio': 1.2, 'margin': .2})}
        self.pipeline._seg.push.return_value = {'frames': [KP] * 4, 'fps': 10., 'seconds': .3}
        return self.pipeline.process_keypoints(KP, now=now)

    def test_full_flow_skip_countdown_success_and_reset(self):
        result = self.recognize()
        self.assertEqual(result['event'], 'guide_requested')
        self.assertEqual(result['target']['label'], 'hello')
        self.assertFalse(result['guide']['available'])
        old = self.pipeline._seg
        self.assertEqual(self.pipeline.skip_guide(now=1)['state'], 'preparing')
        self.assertEqual(self.pipeline.tick(now=2)['remaining_seconds'], 2)
        self.assertEqual(self.pipeline.process_keypoints(KP, now=3)['state'], 'preparing')
        old.push.assert_not_called()
        self.assertEqual(self.pipeline.tick(now=4)['event'], 'ksl_started')
        result = self.recognize(now=5)
        self.assertEqual(result['state'], 'success')
        self.assertTrue(result['matched'])
        self.assertEqual(result['prediction']['ratio'], 1.2)
        self.assertNotIn('confidence', result['prediction'])
        self.assertEqual(self.pipeline.process_keypoints(KP, now=6)['state'], 'success')
        self.assertIsNone(self.pipeline.reset()['target'])
        self.assertEqual(self.pipeline.state, 'asl')

    def test_some_words_wait_for_the_finger_to_stop(self):
        from tools.asl.live_demo import STILL_MIN_SEC, Segmenter
        from tools.ksl.sign_rules import WAVE_STILL_MIN
        for word, expected in (('what', (True, WAVE_STILL_MIN)), ('hello', (True, WAVE_STILL_MIN)), ('no', (True, WAVE_STILL_MIN)),
                               ('yes', (False, STILL_MIN_SEC))):
            self.pipeline.reset()
            self.recognize(word)
            with patch.object(c, '_segmenter', Segmenter):
                self.pipeline.skip_guide(now=1)
                self.assertFalse(self.pipeline._seg.still_tips)
                self.assertEqual(self.pipeline.tick(now=4)['event'], 'ksl_started')
            self.assertEqual((self.pipeline._seg.still_tips, self.pipeline._seg.still_min), expected)
            self.pipeline._last_now = None

    def test_rejected_asl_does_not_set_target(self):
        result = self.recognize(accepted=False)
        self.assertEqual(result['event'], 'unrecognized')
        self.assertIsNone(result['target'])
        self.assertEqual(result['state'], 'asl')

    def test_background_rejection_never_counts_as_target_match(self):
        self.recognize()
        self.pipeline.skip_guide(now=1)
        self.pipeline.tick(now=4)
        self.ksl.predict_keypoints.return_value = {'label': 'hello', 'recognized': False,
                                                  'reason': 'background_closer', 'ratio': 1.0}
        self.pipeline._seg.push.return_value = {'frames': [KP] * 4, 'fps': 10., 'seconds': .3}
        result = self.pipeline.process_keypoints(KP, now=5)
        self.assertEqual(result['event'], 'unrecognized')
        self.assertIsNone(result['matched'])
        self.assertEqual(result['state'], 'ksl')
        self.assertIn('준비', result['message'])

    def test_ksl_mismatch_and_rejection_keep_target(self):
        self.recognize()
        self.pipeline.skip_guide(now=1)
        self.pipeline.tick(now=4)
        result = self.recognize('no', now=5)
        self.assertEqual(result['event'], 'mismatched')
        self.assertFalse(result['matched'])
        self.assertEqual(result['state'], 'ksl')
        result = self.recognize('hello', False, now=6)
        self.assertIsNone(result['matched'])
        self.assertEqual(result['target']['label'], 'hello')
        result['target']['label'] = 'changed'
        self.assertEqual(self.pipeline.target['label'], 'hello')

    def test_guide_requires_existing_video_and_valid_state(self):
        with self.assertRaises(RuntimeError):
            self.pipeline.skip_guide(now=0)
        self.recognize(now=1)
        with self.assertRaises(RuntimeError):
            self.pipeline.guide_finished(now=2)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'guide.mp4'
            path.write_bytes(b'GUI is responsible for decoding and completion')
            self.pipeline.guides['hello']['video'] = str(path)
            self.assertEqual(self.pipeline.guide_finished(now=2)['state'], 'preparing')
        with self.assertRaises(RuntimeError):
            self.pipeline.guide_finished(now=3)

    def test_missing_pose_does_not_crash_segmenter(self):
        kp = dict(pose=[None] * 33, left_hand=[[1, 1]] * 21, right_hand=None)
        self.pipeline.process_keypoints(kp, now=0)
        passed = self.pipeline._seg.push.call_args.args[1]
        self.assertIsNone(passed['pose'])
        self.assertIsNone(passed['left_hand'])
        self.assertIsNotNone(kp['left_hand'])

    def test_fixed_line_ratio_reaches_every_segmenter(self):
        pipeline = SignPipeline(line_ratio=0.8)
        self.addCleanup(pipeline.close)
        self.assertEqual(pipeline._seg.line_frac, 0.8)
        pipeline.process_keypoints(KP, now=0, width=640, height=480)
        self.assertEqual(pipeline._seg.push.call_args.kwargs['height'], 480)
        pipeline.reset()
        self.assertEqual(pipeline._seg.line_frac, 0.8)
        for value in (0, 1, 1.5, True, '0.8'):
            with self.assertRaises(ValueError):
                SignPipeline(line_ratio=value)

    def to_ksl(self, label='hello'):
        self.recognize(label)
        self.pipeline.skip_guide(now=1)
        self.pipeline.tick(now=4)

    def test_form_check_is_off_by_default(self):
        from tools.ksl import sign_feedback
        with patch.object(sign_feedback, 'check') as check:
            self.to_ksl()
            result = self.recognize(now=5)
        check.assert_not_called()
        self.assertEqual(result['event'], 'matched')
        self.assertIsNone(result['feedback'])
        with self.assertRaises(ValueError):
            SignPipeline(form_check=1)

    def test_form_check_turns_a_word_match_into_form_mismatch(self):
        from tools.ksl import sign_feedback
        self.pipeline.form_check = True
        low = {'passed': False, 'template': 't', 'issues': [
            {'code': 'hand_shape', 'hand': 'right', 'value': 70., 'blocking': False},
            {'code': 'too_low', 'hand': 'right', 'value': .4, 'blocking': True}]}
        ok = {'passed': True, 'template': 't', 'issues': []}
        with patch.object(sign_feedback, 'check', side_effect=[low, low, ok]) as check:
            self.to_ksl()
            result = self.recognize(now=5)
            self.assertEqual(result['event'], 'form_mismatch')
            self.assertEqual(result['state'], 'ksl')
            self.assertFalse(result['matched'])
            self.assertEqual(result['feedback'], low)
            self.assertIn('높여', result['message'])
            self.assertEqual(check.call_args.args[2], 'hello')       # always against the target word
            result = self.recognize('no', now=6)
            self.assertEqual(result['event'], 'mismatched')
            self.assertEqual(result['feedback'], low)
            result = self.recognize(now=7)
        self.assertEqual(result['event'], 'matched')
        self.assertTrue(result['matched'])

    def test_one_hand_on_a_two_handed_sign_is_reported_even_as_a_preparation_movement(self):
        from tools.ksl import sign_feedback
        self.pipeline.form_check = True
        one_hand = {'passed': False, 'template': 't', 'issues': [
            {'code': 'both_hands', 'hand': 'left', 'value': 1., 'blocking': True},
            {'code': 'too_low', 'hand': 'right', 'value': .4, 'blocking': True}]}
        plain = {'passed': False, 'template': 't', 'issues': [
            {'code': 'too_low', 'hand': 'right', 'value': .4, 'blocking': True}]}
        with patch.object(sign_feedback, 'check', side_effect=[one_hand, plain]):
            self.to_ksl()
            self.ksl.predict_keypoints.return_value = {'label': 'you', 'recognized': False,
                                                      'reason': 'background_closer', 'ratio': 1.0}
            self.pipeline._seg.push.return_value = {'frames': [KP] * 4, 'fps': 10., 'seconds': .3}
            result = self.pipeline.process_keypoints(KP, now=5)
            self.assertEqual(result['event'], 'unrecognized')
            self.assertEqual([i['code'] for i in result['feedback']['issues']], ['both_hands'])
            self.assertIn('양손', result['message'])
            result = self.pipeline.process_keypoints(KP, now=6)               # other issues: still "preparation"
            self.assertIsNone(result['feedback'])
            self.assertIn('준비', result['message'])

    def test_form_check_without_shoulders_falls_back_to_the_word(self):
        from tools.ksl import sign_feedback
        self.pipeline.form_check = True
        with patch.object(sign_feedback, 'check', return_value=None):
            self.to_ksl()
            result = self.recognize(now=5)
        self.assertEqual(result['event'], 'matched')
        self.assertIsNone(result['feedback'])

    def test_replay_guide_keeps_the_target_for_another_round(self):
        with self.assertRaises(RuntimeError):
            self.pipeline.replay_guide()
        self.to_ksl()
        self.recognize('no', now=5)
        result = self.pipeline.replay_guide()                       # watch again after a wrong try
        self.assertEqual((result['event'], result['state']), ('guide_requested', 'guide'))
        self.assertIsNone(result['prediction'])
        self.pipeline.skip_guide(now=6)
        self.pipeline.tick(now=9)
        self.assertEqual(self.recognize(now=10)['state'], 'success')
        old = self.pipeline._seg
        result = self.pipeline.replay_guide()                       # next round after a success
        self.assertEqual(result['target']['label'], 'hello')
        self.assertIsNone(result['matched'])
        self.assertIsNot(self.pipeline._seg, old)
        with self.assertRaises(RuntimeError):
            self.pipeline.replay_guide()                            # already in the guide step

    def test_keep_listening_takes_the_next_sign_after_a_success_the_app_did_not_count(self):
        self.to_ksl()
        self.assertEqual(self.recognize(now=5)['state'], 'success')
        self.assertIsNone(self.recognize(now=6)['event'])           # stopped: this sign is not heard
        result = self.pipeline.keep_listening()
        self.assertEqual((result['state'], result['event'], result['matched']), ('ksl', None, False))
        self.assertEqual(self.recognize('no', now=7)['event'], 'mismatched')
        self.assertEqual(self.pipeline.keep_listening()['state'], 'ksl')
        self.assertEqual(self.recognize(now=8)['event'], 'matched')
        self.pipeline.replay_guide()
        self.assertEqual(self.pipeline.keep_listening()['state'], 'guide')      # only a success is changed

    def test_start_ksl_goes_straight_to_the_countdown_from_any_state(self):
        with self.assertRaises(ValueError):
            self.pipeline.start_ksl('apple')
        result = self.pipeline.start_ksl('hello', now=1)              # from asl: no ASL step, no video
        self.assertEqual((result['event'], result['state']), ('prepare_started', 'preparing'))
        self.assertEqual(result['target']['label'], 'hello')
        self.pipeline.tick(now=5)
        self.assertEqual(self.recognize(now=6)['state'], 'success')
        result = self.pipeline.start_ksl('no', now=7)                 # next line of a dialogue, after a success
        self.assertEqual((result['state'], result['target']['label'], result['matched']), ('preparing', 'no', None))

    def test_bonus_phrase_uses_separate_recognizer_and_preserves_basic_vocabulary(self):
        bonus = Mock()
        self.pipeline._models["ksl_bonus"] = bonus
        result = self.pipeline.start_ksl("what_name", now=1)
        self.assertEqual(result["target"]["label"], "what_name")
        self.pipeline.tick(now=5)
        self.pipeline._seg.push.return_value = {"frames": [KP] * 4, "fps": 10., "seconds": .3}
        bonus.predict_keypoints.return_value = {"label": "what_name", "recognized": True, "ratio": 1.}
        result = self.pipeline.process_keypoints(KP, now=6)
        self.assertEqual(result["event"], "matched")
        self.ksl.predict_keypoints.assert_not_called()
        self.pipeline.start_ksl("you", now=7)
        self.pipeline.tick(now=11)
        self.recognize("you", now=12)
        self.ksl.predict_keypoints.assert_called_once()

    def test_bonus_phrase_form_failure_requires_retry(self):
        from tools.ksl import sign_feedback
        self.pipeline.form_check = True
        bonus = Mock()
        self.pipeline._models['ksl_bonus'] = bonus
        self.pipeline.start_ksl('what_name', now=1)
        self.pipeline.tick(now=5)
        self.pipeline._seg.push.return_value = {'frames': [KP] * 4, 'fps': 10., 'seconds': .3}
        bonus.predict_keypoints.return_value = {'label': 'what_name', 'recognized': True}
        bad = {'passed': False, 'issues': [{'code': 'out_of_chest', 'hand': 'right',
                                          'blocking': True, 'value': 0}]}
        with patch.object(sign_feedback, 'check', side_effect=[bad, {'passed': True, 'issues': []}]) as check:
            result = self.pipeline.process_keypoints(KP, now=6)
            self.assertEqual(result['event'], 'form_mismatch')
            self.assertFalse(result['matched'])
            self.assertIs(check.call_args.args[0], bonus)
            self.assertEqual(self.pipeline.process_keypoints(KP, now=7)['event'], 'matched')

    def test_wrong_phrase_order_is_rejected_even_without_form_check(self):
        bonus=Mock()
        self.pipeline._models['ksl_bonus']=bonus
        self.pipeline.start_ksl('what_name',now=1)
        self.pipeline.tick(now=5)
        self.pipeline._seg.push.return_value={'frames':[KP]*4,'fps':10.,'seconds':.3}
        bonus.predict_keypoints.return_value={'label':'what_name','recognized':False,
                                              'reason':'phrase_order_reverse'}
        result=self.pipeline.process_keypoints(KP,now=6)
        self.assertEqual(result['event'],'unrecognized')
        self.assertEqual(result['state'],'ksl')
        self.assertIn('이름을 먼저',result['message'])

    def test_start_guide_skips_asl_and_uses_the_name_recognizer(self):
        with self.assertRaises(ValueError):
            self.pipeline.start_guide('apple')
        result = self.pipeline.start_guide('name')                    # no ASL model for 이름: straight to the video
        self.assertEqual((result['event'], result['state'], result['target']['id']), ('guide_requested', 'guide', 6))
        self.assertEqual(c.BONUS_GUIDES['name']['video'], 'data/kr_temp/kr_name.mp4')
        name = Mock()
        self.pipeline._models["ksl_name"] = name
        self.pipeline.skip_guide(now=1)
        self.pipeline.tick(now=5)
        self.pipeline._seg.push.return_value = {"frames": [KP] * 4, "fps": 10., "seconds": .3}
        name.predict_keypoints.return_value = {"label": "name", "recognized": True, "ratio": 1.}
        self.assertEqual(self.pipeline.process_keypoints(KP, now=6)["event"], "matched")
        self.ksl.predict_keypoints.assert_not_called()

    def use_learned(self, words=('hello', 'no', 'what', 'name', 'yes')):
        learned = Mock(words=words)
        self.pipeline.ksl_model = 'ksl_03_test'
        self.pipeline._models['ksl_learned'] = learned
        return learned

    def test_learned_model_names_the_word_and_dtw_checks_the_form(self):
        from tools.ksl import sign_feedback
        self.pipeline.form_check = True
        learned = self.use_learned()
        low = {'passed': False, 'issues': [{'code': 'too_low', 'hand': 'right', 'value': .4, 'blocking': True}]}
        answers = [{'label': 'hello', 'recognized': True, 'confidence': .9, 'reason': None},
                   {'label': 'hello', 'recognized': False, 'confidence': .4, 'reason': 'low_confidence'},
                   {'label': 'none', 'recognized': False, 'confidence': .9, 'reason': 'background_closer'}]
        self.to_ksl()
        self.pipeline._seg.push.return_value = {'frames': [KP] * 4, 'fps': 10., 'seconds': .3}
        learned.predict_keypoints.side_effect = answers
        with patch.object(sign_feedback, 'check', return_value=low) as check:
            right, unsure, not_sign = [self.pipeline.process_keypoints(KP, now=t) for t in (5, 6, 7)]
        self.assertIs(check.call_args.args[0], self.ksl)                  # the DTW answers, not the trained model
        self.ksl.predict_keypoints.assert_not_called()
        self.assertEqual((right['event'], right['prediction']['confidence']), ('form_mismatch', .9))
        self.assertEqual((unsure['event'], unsure['feedback']), ('unrecognized', low))      # still says what to fix
        self.assertEqual((not_sign['event'], not_sign['feedback']), ('unrecognized', None))
        self.assertIn('준비', not_sign['message'])

    def test_words_the_model_did_not_learn_stay_with_dtw(self):
        learned = self.use_learned()
        self.to_ksl('you')
        self.assertEqual(self.recognize('you', now=5)['event'], 'matched')
        self.ksl.predict_keypoints.assert_called_once()
        learned.predict_keypoints.assert_not_called()
        with self.assertRaises(ValueError):
            SignPipeline(ksl_model='ksl_99_missing')

    def test_learned_answers_become_word_unsure_or_not_a_sign(self):
        model = c.LearnedKSL.__new__(c.LearnedKSL)
        model.none, model.threshold, model.dtw, model.net = 'none', .5, Mock(), Mock()
        model.dtw.left_only.return_value = False
        def answer(label, score):
            model.net.predict_keypoints.return_value = {'label': label, 'probs': {label: score}}
            r = model.predict_keypoints({'frames': []}, trimmed=True)
            return r['recognized'], r['reason']
        self.assertEqual(answer('no', .5), (True, None))
        self.assertEqual(answer('no', .49), (False, 'low_confidence'))
        self.assertEqual(answer('none', .8), (False, 'background_closer'))
        self.assertEqual(answer('none', .4), (False, 'low_confidence'))
        model.dtw.mirror_record.assert_not_called()
        model.dtw.left_only.return_value = True                            # a left-handed sign is mirrored first
        self.assertTrue(model.predict_keypoints({'frames': []}, trimmed=True)['mirrored'])
        self.assertIs(model.net.predict_keypoints.call_args.args[0], model.dtw.mirror_record.return_value)
        model.dtw.sequence.side_effect = ValueError('no shoulders in the clip')
        self.assertFalse(model.predict_keypoints({'frames': []}, trimmed=True)['recognized'])

    def test_close_releases_extractor_once_and_forbids_reuse(self):
        extractor = self.pipeline._extractor = Mock()
        self.pipeline.close()
        self.pipeline.close()
        extractor.close.assert_called_once()
        for method in (self.pipeline.reset, self.pipeline.tick, self.pipeline.skip_guide):
            with self.assertRaises(RuntimeError):
                method()

    def test_bad_config_and_timestamps(self):
        self.pipeline.tick(now=5)
        for value in (4, float('nan'), True):
            with self.assertRaises(ValueError):
                self.pipeline.tick(now=value)
        for value in (-1, float('inf'), True):
            with self.assertRaises(ValueError):
                SignPipeline(prepare_seconds=value)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.json'
            path.write_text(json.dumps({'hello': {}}), encoding='utf-8')
            with self.assertRaises(ValueError):
                SignPipeline(path)

    def test_bgr_route_uses_one_extractor_and_skips_guide_frames(self):
        import numpy as np
        from tools import keypoints
        with patch.object(keypoints, 'Extractor') as factory:
            factory.return_value.process.return_value = KP
            self.pipeline.process_frame(np.zeros((20, 30, 3), dtype=np.uint8), now=0)
            self.pipeline.process_frame(np.zeros((20, 30, 3), dtype=np.uint8), now=1)
            factory.assert_called_once()
            self.assertEqual(factory.return_value.process.call_count, 2)
            self.recognize(now=2)
            self.pipeline.process_frame(None, now=3)
            self.assertEqual(factory.return_value.process.call_count, 2)


if __name__ == '__main__':
    unittest.main()
