"""Home ASL confirmation and camera thread tests without a camera or recognition model.

Run: .venv/Scripts/python.exe -m unittest tools.app.test_sign_app
"""

import json
import os
import tempfile
import time
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtCore import QObject, QRect, Signal, QTimer, Qt
from PySide6.QtGui import QFontMetrics, QImage
from PySide6.QtWidgets import QApplication, QWidget, QLabel
from PySide6.QtTest import QTest

from tools.app import sign_app as ui
import engine


class FakeEngine(QObject):
    frame_ready = Signal(object)
    status = Signal(dict)
    step = Signal(dict)
    cameras_found = Signal(list, object)
    camera_state = Signal(str, str)
    pipeline_ready = Signal(object)
    pipeline_error = Signal(str)

    def __init__(self, *args):
        super().__init__()
        self.active = True
        self.show_hand_labels = False
        self.request, self.start, self.stop = Mock(), Mock(), Mock()


class HomeRecognitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.progress_path = os.path.join(tmp.name, 'progress.json')     # never the real data/app_progress.json
        for name, value, owner in [('Engine', FakeEngine, engine), ('PROGRESS', self.progress_path, ui)]:
            patcher = patch.object(owner, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.win = ui.MainWindow()
        self.addCleanup(self.win.close)

    def result(self, **updates):
        result = dict(gen=self.win.gen, event='guide_requested', state='guide',
                      target={'label': 'hello'}, guide={'path': None, 'available': False},
                      prediction={'recognized': True, 'language': 'asl', 'confidence': .8})
        return result | updates

    def answer(self, accept):
        self.paused = None
        def respond():
            self.paused = not self.win.engine.active
            if accept:
                self.win.popup.accept()
            else:
                QTest.keyClick(self.win.popup, Qt.Key_Escape)
        QTimer.singleShot(0, respond)
        self.win.on_step(self.result())

    def test_home_listens_without_selecting_or_adding_components(self):
        self.assertTrue(self.win.engine.active)
        self.assertIsNone(self.win.target)
        self.assertEqual([w for w, c in self.win.cards.items() if c.isVisibleTo(self.win)],
                         [w['word'] for w in ui.WORDS])          # 이름 only after the bonus stage
        self.assertIs(self.win.pages.currentWidget(), self.win.home)
        self.win.on_pipeline_ready(None)
        self.assertIn('sign in ASL', self.win.camera._pill_text()[0])
        self.assertEqual(self.win.camera.stage, 'asl')

    def test_yes_uses_existing_guide_without_resetting_asl(self):
        self.answer(True)
        self.assertTrue(self.paused)
        self.assertIsNone(self.win.popup)
        self.assertEqual(self.win.target, 'hello')
        self.assertEqual(self.win.stage, 'guide')
        self.assertTrue(self.win.on_word_page())
        self.assertTrue(self.win.cards['hello'].isChecked())
        self.assertTrue(self.win.engine.active)
        self.assertEqual(self.win.reps, 0)
        self.win.engine.request.assert_not_called()
        self.assertEqual(self.win.stats['tries'], 0)

    def test_escape_rejects_and_starts_fresh_home_recognition(self):
        old_gen = self.win.gen
        self.answer(False)
        self.assertTrue(self.paused)
        self.assertIsNone(self.win.target)
        self.assertIsNone(self.win.camera.target)
        self.assertIs(self.win.pages.currentWidget(), self.win.home)
        self.assertTrue(self.win.engine.active)
        self.assertEqual(self.win.gen, old_gen + 1)
        self.win.engine.request.assert_called_once_with('reset', self.win.gen)
        self.assertFalse(any(card.isChecked() for card in self.win.cards.values()))

    def test_stale_unknown_and_non_asl_results_do_not_open_confirmation(self):
        self.assertNotIn('you', self.win.cards)
        with patch.object(ui, 'ConfirmRecognized') as dialog:
            self.win.on_step(self.result(gen=-1))
            self.win.on_step(self.result(event='unrecognized', state='asl'))
            self.win.on_step(self.result(prediction={'recognized': False, 'language': 'asl'}))
            self.win.on_step(self.result(prediction={'recognized': True, 'language': 'ksl'}))
            dialog.assert_not_called()

    def test_you_is_not_practised_but_its_asl_sign_is_named_and_listening_goes_on(self):
        gen = self.win.gen
        with patch.object(ui, 'ConfirmRecognized') as dialog, patch.object(self.win.panel, 'show_result') as show:
            self.win.on_step(self.result(target={'label': 'you'}))
            dialog.assert_not_called()
        self.assertIn('You', show.call_args.args[1])
        self.assertTrue(self.win.engine.active)
        self.assertEqual(self.win.camera.stage, 'asl')
        self.win.engine.request.assert_called_once_with('reset', gen + 1)            # not left waiting in guide
        self.win.select_word('what')                                                 # a picked card, signed as YOU
        with patch.object(self.win.panel, 'show_result') as show:
            self.win.on_step(self.result(target={'label': 'you'}))
        self.assertIn('“You” in ASL', show.call_args.args[2])

    def test_selected_word_still_uses_original_flow_without_confirmation(self):
        self.win.select_word('hello')
        with patch.object(ui, 'ConfirmRecognized') as dialog:
            self.win.on_step(self.result())
            dialog.assert_not_called()
        self.assertTrue(self.win.on_word_page())
        self.assertEqual(self.win.stage, 'guide')
        self.win.go_home()
        self.assertTrue(self.win.engine.active)
        self.assertEqual(self.win.camera.stage, 'asl')
        self.assertIsNone(self.win.target)

    def test_popup_question_is_in_english(self):
        popup = ui.ConfirmRecognized(self.win, 'what')
        texts = [label.text() for label in popup.findChildren(QLabel)]
        self.assertIn('Did you sign “What” in ASL?', texts)
        popup.deleteLater()

    def test_background_rejection_shows_retry_without_awarding_success(self):
        self.win.select_word('hello')
        self.win.on_step(self.result())
        with patch.object(self.win.coach, 'show_result') as show:
            self.win.on_step(self.result(event='unrecognized', state='ksl', matched=None,
                                        prediction={'language': 'ksl', 'recognized': False,
                                                    'reason': 'background_closer', 'label': 'hello'}))
            self.assertIn('preparation movement', show.call_args.args[1])
        self.assertEqual(self.win.reps, 0)
        self.assertEqual(self.win.stage, 'ksl')

    def test_one_handed_try_of_a_two_handed_sign_asks_for_both_hands(self):
        self.win.select_word('no')
        self.win.on_step(self.result(target={'label': 'no'}))
        feedback = {'passed': False, 'issues': [{'code': 'both_hands', 'hand': 'left', 'value': 1., 'blocking': True}]}
        for label, reason in (('you', 'background_closer'), ('you', None)):
            with patch.object(self.win.coach, 'show_result') as show:
                self.win.on_step(self.result(event='mismatched' if reason is None else 'unrecognized', state='ksl',
                                            target={'label': 'no'}, matched=None, feedback=feedback,
                                            prediction={'language': 'ksl', 'recognized': reason is None,
                                                        'reason': reason, 'label': label}))
                self.assertEqual(show.call_args.args[1], 'Use both hands')
                self.assertIn('Raise your left hand too', show.call_args.args[2])

    def hello_try(self, code=None, event='matched'):
        """One KSL try of 안녕하세요; code = the sweep tip that comes with it. Returns coach.show_result's arguments."""
        issues = [{'code': code, 'hand': 'right', 'value': 0., 'blocking': False}] if code else []
        if event == 'form_mismatch':
            issues.insert(0, {'code': 'too_low', 'hand': 'right', 'value': .4, 'blocking': True})
        with patch.object(self.win.coach, 'show_result') as show, patch.object(ui.QTimer, 'singleShot'):
            self.win.on_step(self.result(event=event, state='success' if event == 'matched' else 'ksl',
                                        feedback={'passed': event == 'matched', 'issues': issues},
                                        prediction={'language': 'ksl', 'recognized': True, 'label': 'hello'}))
        return show.call_args.args

    def open_hello(self):
        self.win.select_word('hello')
        self.win.on_step(self.result())

    def test_missing_sweep_counts_but_adds_one_practice_only_once(self):
        self.open_hello()
        shown = self.hello_try('sweep_short')
        self.assertEqual((shown[0], shown[1]), ('ok', 'Correct! 1 of 4'))
        self.assertIn('Sweep your right hand further', shown[2])
        self.assertIn('1 more practice added', shown[3])
        self.assertEqual((self.win.reps, self.win.need, self.win.word_page.stars.total), (1, 4, 4))
        self.assertIn('4 times (+1 added)', self.win.word_page.goal.text())
        self.assertEqual(self.win.camera.notice, ('+1 practice added', 'Now sign it correctly 4 times'))
        self.assertEqual(self.win.word_page.stars.extra, 1)
        self.win.camera.set_image(ui.QImage(640, 480, ui.QImage.Format_RGB888))
        self.assertFalse(self.win.camera.grab().isNull())              # the card can be drawn
        self.win.on_step(self.result(target={'label': 'hello'}))
        self.assertIsNone(self.win.camera.notice)
        shown = self.hello_try('sweep_far')
        self.assertIsNone(self.win.camera.notice)
        self.assertEqual(shown[1], 'Correct! 2 of 4')
        self.assertNotIn('added', shown[3])
        self.assertNotIn('hello', self.win.progress['done'])
        for _ in range(2):
            shown = self.hello_try('sweep_far')
            self.assertEqual(shown[0], 'almost')
            self.assertEqual(self.win.reps, 2)
            self.assertNotIn('hello', self.win.progress['done'])
        self.hello_try()
        shown = self.hello_try()
        self.assertEqual(shown[1], 'All 4 done. Great job!')
        self.assertIn('hello', self.win.progress['done'])
        self.open_hello()                                              # a new visit starts from 3 again
        self.assertEqual((self.win.reps, self.win.need, self.win.word_page.stars.total), (0, 3, 3))
        self.assertNotIn('added', self.win.word_page.goal.text())
        self.assertEqual(self.win.word_page.stars.extra, 0)

    def test_a_try_not_counted_for_the_same_tip_goes_on_listening(self):
        self.open_hello()
        self.hello_try('sweep_short'), self.hello_try('sweep_short')
        self.win.engine.request.reset_mock()
        self.assertEqual(self.hello_try('sweep_short')[0], 'almost')
        self.assertEqual((self.win.reps, self.win.stage), (2, 'ksl'))
        self.win.engine.request.assert_called_once_with('keep_listening', self.win.gen)    # it had stopped at success

    def test_sweep_tip_on_the_last_try_still_adds_one(self):
        self.open_hello()
        self.hello_try(), self.hello_try()
        self.assertEqual(self.hello_try('sweep_short')[1], 'Correct! 3 of 4')
        self.assertNotIn('hello', self.win.progress['done'])
        self.assertEqual(self.hello_try()[1], 'All 4 done. Great job!')

    def test_too_high_or_too_big_adds_one_practice_and_a_failed_try_shows_neither(self):
        tip = lambda code, *hands: [{'code': code, 'hand': h, 'value': 0., 'blocking': False} for h in hands]
        def attempt(word, issues, event='matched'):
            with patch.object(self.win.coach, 'show_result') as show, patch.object(ui.QTimer, 'singleShot'):
                self.win.on_step(self.result(event=event, state='success' if event == 'matched' else 'ksl',
                                            target={'label': word}, feedback={'passed': event == 'matched', 'issues': issues},
                                            prediction={'language': 'ksl', 'recognized': True, 'label': word}))
            return show.call_args.args
        self.win.select_word('no')
        self.win.on_step(self.result(target={'label': 'no'}))
        shown = attempt('no', tip('too_high', 'left', 'right'))
        self.assertEqual(shown[1], 'Correct! 1 of 4')
        self.assertIn('Both hands were higher', shown[2])
        self.win.select_word('what')
        self.win.on_step(self.result(target={'label': 'what'}))
        self.assertEqual(self.win.need, 3)
        small = {'code': 'too_small', 'hand': 'right', 'value': -.4, 'blocking': True}
        shown = attempt('what', tip('too_high', 'right') + [small], 'form_mismatch')
        self.assertEqual((shown[1], self.win.need), ('Bigger movement', 3))
        self.assertNotIn('lower', ' '.join(shown[1:]).lower())
        self.assertIn('Make it smaller', attempt('what', tip('too_big', 'right'))[2])
        self.assertEqual(attempt('what', tip('too_high', 'right'))[1], 'Correct! 2 of 4')       # another tip: still 4
        shape = [{'code': 'hand_shape', 'hand': 'right', 'value': 70., 'blocking': False}]
        self.assertNotIn('Tip', attempt('what', shape)[2])

    def test_three_tries_without_a_tip_and_no_tip_on_a_failed_try(self):
        self.open_hello()
        shown = self.hello_try('sweep_short', event='form_mismatch')
        self.assertEqual(shown[1], 'A little higher')
        self.assertNotIn('weep', ' '.join(shown[1:]))
        self.assertEqual((self.win.reps, self.win.need), (0, 3))
        self.hello_try(), self.hello_try()
        self.assertEqual(self.hello_try()[1], 'All 3 done. Great job!')

    def screen(self):
        """What the KSL card of the word page says: title, main text, small line."""
        coach = self.win.coach
        return coach.title.text(), coach.text.text(), coach.detail.full

    def test_what_to_fix_stays_while_signing_again(self):
        self.open_hello()
        self.win.on_step(ksl(self.win, 'ksl_started', 'hello'))
        self.win.on_step(ksl(self.win, 'form_mismatch', 'hello', feedback=LOW | {'issues': LOW['issues'] + SMALL['issues']}))
        shown = self.screen()
        self.assertEqual(shown, ('A little higher', 'Right word! Your right hand was lower than in the video. '
                                                    'Raise it a little.', ''))        # one fix, no score
        coach = self.win.coach
        for _ in range(2):                                             # the second time: too short, no result came
            signing(self.win, .5)
            self.assertEqual(self.screen(), shown)
            self.assertTrue(coach.meter.isVisibleTo(self.win) and not coach.kicker.isVisibleTo(self.win))
            self.assertAlmostEqual(coach.meter.bar.value, .5)
            signing(self.win, None)
            self.assertEqual(self.screen(), shown)
            self.assertTrue(coach.kicker.isVisibleTo(self.win) and not coach.meter.isVisibleTo(self.win))
        self.win.on_step(ksl(self.win, 'form_mismatch', 'hello', feedback=SMALL))      # the next result replaces it
        self.assertEqual(self.screen()[0], 'Bigger movement')

    def test_an_unclear_try_keeps_the_last_fix_until_the_form_check_no_longer_finds_it(self):
        self.open_hello()
        self.win.on_step(unclear(self.win, 'hello'))
        self.assertEqual(self.screen()[1], 'Lower your hands, then perform the whole sign again.')     # nothing to keep
        self.win.on_step(ksl(self.win, 'form_mismatch', 'hello', feedback=LOW))
        self.win.on_step(unclear(self.win, 'hello'))                   # a preparation movement: no form check
        title, text, _ = self.screen()
        self.assertIn('preparation movement', title)
        self.assertEqual(text, 'Remember: Your right hand was lower than in the video. Raise it a little.')
        self.win.on_step(unclear(self.win, 'hello', 'low_confidence', feedback={'passed': True, 'issues': []}))
        self.assertEqual(self.screen()[0], "Hmm, I couldn't tell")
        self.assertNotIn('Remember', self.screen()[1])                 # compared: the height is right now

    def test_a_tip_goes_along_to_the_next_try(self):
        guide = {'path': 'hello.mp4', 'available': True}
        tip = 'Remember: Sweep your right hand further along your other arm, toward the wrist.'
        def next_round():
            """The video, the countdown, your turn: the main text of each."""
            texts = []
            for step in (self.result(guide=guide), ksl(self.win, 'prepare_started', 'hello', 'preparing', remaining_seconds=3),
                         ksl(self.win, 'ksl_started', 'hello')):
                self.win.on_step(step)
                texts.append(self.screen()[1])
            return texts
        self.win.select_word('hello')
        with patch.object(self.win, '_play_video'):
            self.assertNotIn('Remember', ' '.join(next_round()))       # the first round: nothing to remember
            self.hello_try('sweep_short')
            self.assertEqual(next_round(), [tip] * 3)
            sweep = {'passed': True, 'issues': [{'code': 'sweep_short', 'hand': 'right', 'value': 0., 'blocking': False}]}
            self.win.on_step(unclear(self.win, 'hello', 'low_confidence', feedback=sweep))      # still no sweep
            self.assertEqual(self.screen()[1], tip)
            self.hello_try()                                           # correct, without a tip
            self.assertNotIn('Remember', ' '.join(next_round()))
            self.hello_try('sweep_short')
            self.win.select_word('hello')                              # a new visit starts clean
            self.assertNotIn('Remember', ' '.join(next_round()))

    def test_home_panel_keeps_its_page_while_signing(self):
        panel = self.win.panel
        self.answer(False)                                             # listening on, but no card is picked
        signing(self.win, .5)
        self.assertFalse(panel.meter.isVisibleTo(self.win))
        self.win.select_word('hello')
        for page in (panel.ready, panel.result):
            self.assertIs(panel.stack.currentWidget(), page)
            signing(self.win, .5)
            self.assertIs(panel.stack.currentWidget(), page)
            self.assertTrue(panel.meter.isVisibleTo(self.win))
            signing(self.win, None)
            self.assertIs(panel.stack.currentWidget(), page)
            self.assertFalse(panel.meter.isVisibleTo(self.win))
            self.win.on_step(self.result(target={'label': 'no'}))      # signed as another word: the result page

    def test_settings_pause_home_recognition_and_discard_inflight_results(self):
        observed = []
        def show_settings():
            observed.append((self.win.engine.active, self.win.gen))
            return ui.QDialog.Rejected
        with patch.object(ui, 'SettingsDialog') as dialog:
            dialog.return_value.exec.side_effect = show_settings
            self.win.open_settings()
        self.assertEqual(observed, [(False, 1)])
        self.assertTrue(self.win.engine.active)
        self.assertIsNone(self.win.settings_dialog)
        self.win.engine.request.assert_called_once_with('reset', 1)


def ksl(win, event, label, state='ksl', **extra):
    return dict(gen=win.gen, event=event, state=state, target={'label': label}, guide=None, feedback=None,
                remaining_seconds=0, prediction={'recognized': True, 'language': 'ksl', 'label': label}) | extra


def unclear(win, label, reason='background_closer', **extra):
    return ksl(win, 'unrecognized', label, prediction={'recognized': False, 'language': 'ksl', 'label': label,
                                                       'reason': reason}, **extra)


def signing(win, still):
    """The camera status while a sign is recorded; still: 0..1 of the pause that ends it, None = nothing is recorded."""
    win.on_status({'recording': still is not None, 'still': (still or 0.) * win.still_sec, 'waiting': False, 'elapsed': 1.,
                   'fps': 30., 'line': .8, 'hands': True, 'box': None})


LOW = {'passed': False, 'issues': [{'code': 'too_low', 'hand': 'right', 'value': .4, 'blocking': True}]}
SMALL = {'passed': False, 'issues': [{'code': 'too_small', 'hand': 'right', 'value': -.4, 'blocking': True}]}


class FixTests(unittest.TestCase):
    def test_every_form_check_code_has_a_hint(self):
        from tools.ksl.sign_feedback import ORDER
        self.assertEqual(set(ORDER), set(ui.FIX))

    def test_name_outside_the_chest_box_says_which_side(self):
        for hand, side in (('right', 'left'), ('left', 'right')):
            issue = {'code': 'out_of_chest_box', 'hand': hand, 'value': .2, 'blocking': True}
            (title, detail), = ui.fix_hints({'passed': False, 'issues': [issue]})
            self.assertEqual(title, f'At your {side} chest')
            self.assertIn(f'inside the box on your {side} chest', detail)


class TitleTests(unittest.TestCase):
    """A long result title is made smaller, then wrapped: it is never cut off at the sides of its card."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def assert_shown_whole(self, lab):
        r = lab.contentsRect()
        need = lab.fontMetrics().boundingRect(QRect(0, 0, r.width(), 10000), int(lab.alignment()) | Qt.TextWordWrap, lab.text())
        self.assertTrue(need.width() <= r.width() and need.height() <= r.height() + 1, (lab.text(), need, r))

    def test_home_panel_wraps_a_long_title(self):
        panel = ui.FeedbackPanel(Mock(), Mock())
        self.addCleanup(panel.deleteLater)
        panel.resize(380, 640)
        panel.show()
        title = panel.result_title
        for text, px in (('Not quite', 30), ('That looked like a preparation movement', 24), ('Not quite', 30)):
            panel.show_result('unknown', text, 'Lower your hands, then sign the whole “What” in ASL again.')
            QApplication.sendPostedEvents()                                         # layout only, no timers
            self.assertEqual(title.font().pixelSize(), px)
            self.assert_shown_whole(title)
        self.assertEqual(panel.width(), 380)

    def test_title_size_follows_the_width(self):
        lab = ui.TitleLabel((24, 21, 18))
        self.addCleanup(lab.deleteLater)
        lab.setText('That looked like a preparation movement')
        room = {px: QFontMetrics(ui.font(px, 800)).horizontalAdvance(lab.text()) + 1 for px in lab.sizes}
        lab.show()
        for width, px in ((room[24], 24), (room[21], 21), (room[18], 18), (room[18] // 2, 18), (room[24], 24)):
            lab.resize(width, 200)
            QApplication.sendPostedEvents()
            self.assertEqual(lab.font().pixelSize(), px)


class BonusStageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def make_window(self, done):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, 'progress.json')
        with open(self.path, 'w', encoding='utf-8') as f:
            json.dump({'done': done, 'name': ''}, f)
        for name, value, owner in [('Engine', FakeEngine, engine), ('PROGRESS', self.path, ui)]:
            patcher = patch.object(owner, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        win = ui.MainWindow()
        self.addCleanup(win.close)
        win.on_pipeline_ready(None)
        return win

    def start(self, win, name='Mihyun'):
        def answer():
            win.popup.edit.setText(name)
            win.popup.accept()
        QTimer.singleShot(0, answer)
        win.start_bonus()

    def requested(self, win):
        return [c.args for c in win.engine.request.call_args_list if c.args[0] == 'start_ksl']

    def test_locked_until_every_word_is_done(self):
        win = self.make_window(['hello', 'no', 'yes', 'you'])         # you: saved before it was taken out
        self.assertFalse(win.bonus_unlocked())
        self.assertFalse(win.bonus_btn.unlocked)
        self.assertEqual(win.bonus_btn.text(), 'Bonus 3/4')
        with patch.object(ui, 'NameDialog') as dialog:
            win.start_bonus()
            dialog.assert_not_called()
        self.assertTrue(win.cards['hello'].done and not win.cards['what'].done)

    def test_bonus_does_not_start_without_its_recogniser(self):
        win = self.make_window([w['word'] for w in ui.WORDS])
        win.engine.bonus_error = 'ValueError: Bonus reference missing: kr_what_name'
        with patch.object(ui, 'NameDialog') as dialog:
            win.start_bonus()
            dialog.assert_not_called()
        self.assertFalse(win.on_bonus_page())

    def test_admin_mode_needs_the_pin_and_opens_the_bonus(self):
        win = self.make_window(['hello'])
        self.assertFalse(win.bonus_unlocked())
        pin = ui.AdminPinDialog(win)
        pin.edit.setText('12a7')
        self.assertEqual(pin.edit.text(), '127')                                      # digits only
        self.assertFalse(pin.go.isEnabled())
        pin.edit.setText('1234')
        pin.accept()
        self.assertTrue(pin.error.isVisibleTo(pin))
        self.assertEqual(pin.result(), 0)
        self.assertEqual(pin.edit.text(), '')
        pin.edit.setText('1127')
        pin.accept()
        self.assertEqual(pin.result(), ui.QDialog.Accepted)
        with patch.object(ui, 'AdminPinDialog') as dialog:
            dialog.return_value.exec.return_value = ui.QDialog.Accepted
            win.engine.mirror_view = True
            settings = ui.SettingsDialog(win)
            settings.toggle_admin()
        self.assertTrue(win.admin and win.bonus_unlocked() and win.bonus_btn.unlocked)
        self.start(win)
        self.assertTrue(win.on_bonus_page())
        win.go_home()
        settings.toggle_admin()                                                        # off again: locked
        self.assertFalse(win.bonus_unlocked() or win.bonus_btn.unlocked)

    def test_admin_skip_recognition_counts_the_current_step(self):
        win = self.make_window([])
        win.select_word('hello')
        win.skip_recognition()                                                         # not admin: nothing
        self.assertNotIn(('start_guide', (win.gen, 'hello')), [c.args for c in win.engine.request.call_args_list])
        self.assertFalse(win.admin_skip_btn.isVisibleTo(win))
        win.set_admin(True)
        self.assertTrue(win.admin_skip_btn.isVisibleTo(win))
        win.skip_recognition()                                                         # ASL step -> the word page
        self.assertEqual(win.engine.request.call_args.args, ('start_guide', (win.gen, 'hello')))
        win.on_step(ksl(win, 'guide_requested', 'hello', state='guide', guide={'path': None, 'available': False}))
        self.assertTrue(win.on_word_page())
        win.on_step(ksl(win, 'prepare_started', 'hello', state='preparing', remaining_seconds=2))
        win.skip_recognition()                                                         # countdown -> a correct try
        self.assertEqual((win.reps, win.stage, win.stats['correct']), (1, 'success', 1))
        self.assertFalse(win.engine.active)                                            # a late real result can't count
        win.skip_recognition()                                                         # nothing to skip until next round
        self.assertEqual(win.reps, 1)
        win._next_round(win.gen)
        self.assertTrue(win.engine.active)
        self.assertEqual(win.engine.request.call_args.args, ('start_guide', (win.gen, 'hello')))
        win.go_home()
        self.start(win)                                                                # bonus: the part is done
        win.on_step(ksl(win, 'ksl_started', 'hello'))
        win.skip_recognition()
        self.assertEqual(win.bonus['bubble'].part_texts(), [('안녕하세요', True)])
        self.assertEqual(win.bonus['answered'], 1)
        win.set_admin(False)
        self.assertFalse(win.admin_skip_btn.isVisibleTo(win))

    def test_finishing_the_last_word_unlocks_and_saves(self):
        win = self.make_window(['hello', 'no', 'yes'])
        win.select_word('what')
        win._count(True, word_done=True)
        self.assertTrue(win.bonus_new and win.bonus_unlocked())
        self.assertTrue(win.bonus_btn.unlocked)
        with open(self.path, encoding='utf-8') as f:
            self.assertEqual(sorted(json.load(f)['done']), sorted(w['word'] for w in ui.WORDS))
        win.reset_progress()
        self.assertFalse(win.bonus_unlocked() or win.cards['what'].done)

    def test_dialogue_wrong_answer_repeats_the_line_then_goes_on(self):
        win = self.make_window([w['word'] for w in ui.WORDS])
        self.start(win)
        self.assertTrue(win.on_bonus_page())
        self.assertEqual(win.progress['name'], 'Mihyun')
        b = win.bonus
        self.assertEqual(b['script']['lines'][b['i']]['who'], 'user')                # partner line shown, now the user
        self.assertEqual(self.requested(win), [('start_ksl', (win.gen, 'hello'))])
        self.assertEqual(b['bubble'].part_texts(), [('안녕하세요', False)])            # grey until signed
        self.assertTrue(win.camera.answer_hidden)
        win.on_step(ksl(win, 'form_mismatch', 'hello', feedback=LOW))
        self.assertEqual(b['bubble'].part_texts(), [('안녕하세요', False)])
        self.assertEqual((b['part'], b['answered']), (0, 0))
        self.assertTrue(win.engine.active)
        win.on_step(ksl(win, 'mismatched', 'no'))
        win.on_step(ksl(win, 'mismatched', 'no'))
        self.assertEqual(b['bubble'].part_texts(), [('안녕하세요', False)])
        self.assertIn('Hint', win.bonus_page.coach.detail.text())                     # after two misses
        win.on_step(ksl(win, 'matched', 'hello', state='success'))
        self.assertEqual(b['bubble'].part_texts(), [('안녕하세요', True)])             # black
        self.assertFalse(win.engine.active)                                            # nothing counts in between
        win._bonus_next(win.gen)
        # One part: the continuous SEN0337 name+what phrase.
        bubble = b['bubble']
        self.assertEqual([t for t, _ in bubble.part_texts()], ['이름은 무엇?'])
        self.assertEqual(self.requested(win)[-1], ('start_ksl', (win.gen, 'what_name')))
        wrong_order=ksl(win,'unrecognized','what_name')
        wrong_order['prediction'] |= {'recognized':False,'reason':'phrase_order_reverse'}
        win.on_step(wrong_order)
        self.assertEqual([d for _,d in bubble.part_texts()],[False])
        failed = ksl(win, 'form_mismatch', 'what_name')
        failed['feedback'] = {'passed': False, 'issues': [
            {'code': 'out_of_chest', 'hand': 'right', 'value': 0, 'blocking': True}]}
        win.on_step(failed)
        self.assertEqual([d for _, d in bubble.part_texts()], [False])
        self.assertEqual(win.bonus['part'], 0)
        bg = ksl(win, 'unrecognized', 'what_name')
        bg['prediction'] |= {'recognized': False, 'reason': 'background_closer'}
        win.on_step(bg)
        self.assertEqual([d for _, d in bubble.part_texts()], [False])
        win.on_step(ksl(win, 'unrecognized', 'yes'))  # arbitrary movement no longer counts
        self.assertEqual([d for _, d in bubble.part_texts()], [False])
        win.on_step(ksl(win, 'mismatched', 'what'))    # only the last word is not the full phrase
        self.assertEqual([d for _, d in bubble.part_texts()], [False])
        win.on_step(ksl(win, 'matched', 'what_name', state='success'))
        self.assertEqual([d for _, d in bubble.part_texts()], [True])
        self.assertEqual(b['answered'], 2)
        win._bonus_next(win.gen)
        self.assertEqual(self.requested(win)[-1], ('start_ksl', (win.gen, 'no')))
        win._bonus_next(win.gen)                       # a late timer while the line is unfinished: ignored
        self.assertEqual(self.requested(win)[-1][1][1], 'no')
        win.skip_line()                                                                # stage is not ksl yet
        self.assertEqual(self.requested(win)[-1][1][1], 'no')
        win.on_step(ksl(win, 'ksl_started', 'x'))
        win.skip_line()
        self.assertEqual(self.requested(win)[-1][1][1], 'yes')

    def test_dialogue_fix_stays_while_signing_and_after_an_unclear_try(self):
        win = self.make_window([w['word'] for w in ui.WORDS])
        self.start(win)
        coach = win.bonus_page.coach
        screen = lambda: (coach.title.text(), coach.text.text(), coach.detail.text())
        win.on_step(ksl(win, 'ksl_started', 'hello'))
        both = {'passed': False, 'issues': [{'code': 'both_hands', 'hand': 'left', 'value': 1., 'blocking': True}]}
        win.on_step(ksl(win, 'mismatched', 'no', feedback=both))
        shown = screen()
        self.assertEqual(shown[0], 'Use both hands')
        signing(win, .5)
        self.assertEqual(screen(), shown)
        self.assertTrue(coach.meter.isVisibleTo(win) and not coach.kicker.isVisibleTo(win))
        signing(win, None)
        self.assertEqual(screen(), shown)
        self.assertTrue(coach.kicker.isVisibleTo(win) and not coach.meter.isVisibleTo(win))
        win.on_step(unclear(win, 'hello'))
        self.assertIn('preparation movement', screen()[0])
        self.assertEqual(screen()[1], 'Remember: ' + shown[1])
        win.on_step(ksl(win, 'matched', 'hello', state='success'))
        win._bonus_next(win.gen)                                                       # the next line starts clean
        win.on_step(unclear(win, 'what_name'))
        self.assertNotIn('Remember', screen()[1])

    def test_a_line_of_two_signs_goes_part_by_part(self):
        win = self.make_window([w['word'] for w in ui.WORDS])
        path = os.path.join(os.path.dirname(self.path), 'script.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'lines': [{'who': 'user', 'parts': [{'ko': '아니', 'sign': 'no'}, {'ko': '무엇', 'sign': 'what'}]}]}, f)
        with patch.object(ui, 'BONUS_SCRIPT', path):
            self.start(win)
        bubble = win.bonus['bubble']
        win.on_step(ksl(win, 'matched', 'no', state='success'))
        self.assertEqual([d for _, d in bubble.part_texts()], [True, False])
        win._bonus_next_part(win.gen)
        self.assertEqual(self.requested(win)[-1], ('start_ksl', (win.gen, 'what')))
        win.on_step(ksl(win, 'matched', 'what', state='success'))
        self.assertEqual([d for _, d in bubble.part_texts()], [True, True])
        self.assertEqual(win.bonus['answered'], 1)

    def test_last_answer_celebrates_then_goes_home(self):
        win = self.make_window([w['word'] for w in ui.WORDS])
        self.start(win)
        win.on_step(ksl(win, 'matched', 'hello', state='success'))                      # finish the open line
        win.bonus['i'] = len(win.bonus['script']['lines']) - 2
        with patch.object(ui, 'Celebration') as party:
            party.return_value.exec.return_value = ui.QDialog.Accepted
            win._bonus_next(win.gen)                                                   # the last user line
            win.on_step(ksl(win, 'matched', 'yes', state='success'))
            win._bonus_next(win.gen)
            win._bonus_celebrate(win.gen)
            party.assert_called_once()
        self.assertIs(win.pages.currentWidget(), win.home)
        self.assertIsNone(win.bonus)
        self.assertFalse(win.camera.answer_hidden)
        self.assertIn('이름', party.call_args.args[1])                                  # the new word is announced
        self.assertTrue(win.cards['name'].isVisibleTo(win) and win.progress['bonus_done'])
        with open(self.path, encoding='utf-8') as f:
            self.assertTrue(json.load(f)['bonus_done'])

    def test_name_card_appears_only_after_the_bonus(self):
        win = self.make_window([w['word'] for w in ui.WORDS])
        self.assertFalse(win.cards['name'].isVisibleTo(win))
        self.assertNotIn('name', win.word_order())
        win.pick_key('name')                                                           # key 5: nothing yet
        self.assertIsNone(win.target)
        self.assertTrue(win.bonus_unlocked())                                          # 이름 not needed for it
        win.progress['bonus_done'] = True
        win._show_extra_words()
        win.pick_key('name')
        self.assertEqual(win.target, 'name')
        self.assertEqual(win.engine.request.call_args.args, ('start_guide', (win.gen, 'name')))   # no ASL step
        win.on_step(dict(gen=win.gen, event='guide_requested', state='guide', target={'label': 'name'},
                         guide={'path': None, 'available': False}, prediction=None))
        self.assertTrue(win.on_word_page())
        self.assertEqual(win.word_page.title.text(), 'Name · 이름')
        win.reset_progress()                                                           # fresh start hides it again
        self.assertFalse(win.cards['name'].isVisibleTo(win) or win.progress['bonus_done'])

    def test_script_fills_names_and_checks_answers(self):
        script = ui.load_bonus_script('Mihyun')
        texts = ' '.join(line['ko'] + line['en'] for line in script['lines'])
        self.assertNotIn('{', texts)
        self.assertIn('그럼, Mihyun이야?', texts)
        self.assertIn('Is your name John Doe?', texts)
        same = ' '.join(l['ko'] for l in ui.load_bonus_script('John Doe')['lines'])
        self.assertIn('네 이름은 Mina야?', same)                 # the "is your name ...?" line never uses the real name
        self.assertEqual([ui.with_iya(n) for n in ('민수', '지아', 'Mina', 'Tom')], ['민수야', '지아야', 'Mina야', 'Tom이야'])
        self.assertEqual(ui.with_iya('미현'), '미현이야')
        with tempfile.TemporaryDirectory() as tmp:
            bad = os.path.join(tmp, 'bad.json')
            with open(bad, 'w', encoding='utf-8') as f:
                json.dump({'lines': [{'who': 'user', 'parts': [{'ko': 'hi', 'sign': 'apple'}]}]}, f)
            with self.assertRaises(ValueError):
                ui.load_bonus_script('A', bad)


class SignBoxTests(unittest.TestCase):
    """이름 is signed in a box at the left chest: the engine sends it, the camera view draws it."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def boxes(self, label='name', state='ksl', mirror=False, shoulders=True):
        worker, got = engine.Engine(), []
        worker.pipe = SimpleNamespace(state=state, target={'label': label} if label else None)
        worker._pipe_done.set()
        worker.active, worker.mirror_view = True, mirror
        worker.seg = engine.Segmenter(line_frac=engine.LINE_RATIO)
        worker.status.connect(lambda st: got.append(st['box']))
        pose = [[0.0, 0.0, 0.0, 1.0] for _ in range(33)]
        pose[11], pose[12] = [300.0, 200.0, 0.0, 1.0], [100.0, 200.0, 0.0, 1.0]
        kp = {'pose': pose if shoulders else None, 'left_hand': None, 'right_hand': None}
        worker._recent.append(kp)
        worker._emit(state == 'ksl', (400, 400), kp, [0.0, 0.1])
        worker._emit(False, (1, 1), None, [])                                    # no camera: no box
        self.assertIsNone(got[1])
        return got[0]

    def test_engine_sends_the_box_for_name_only(self):
        for state in ('preparing', 'ksl'):
            np.testing.assert_allclose(self.boxes(state=state), (.525, .45, .825, .825))
        np.testing.assert_allclose(self.boxes(mirror=True), (.175, .45, .475, .825))
        for other in (dict(label='hello'), dict(label='what_name'), dict(label=None), dict(state='success'),
                      dict(state='guide'), dict(shoulders=False)):
            self.assertIsNone(self.boxes(**other), other)

    def test_camera_view_draws_it_only_while_it_counts(self):
        view = ui.CameraView(Mock(), Mock())
        self.addCleanup(view.deleteLater)
        view.resize(804, 604)                                                    # the picture fills 2..802, 2..602
        view.mode, view.ready, view.target = 'live', True, 'name'
        view.image = QImage(400, 300, QImage.Format_RGB888)
        view.image.fill(Qt.black)
        def edge(stage, box=(.25, .5, .5, .75)):
            view.stage, view.status = stage, {'box': box}
            return view.grab().toImage().pixelColor(202, 390).name()             # the middle of the left side
        primary = ui.qc('primary').name()
        self.assertEqual([edge(s) == primary for s in ('ksl', 'preparing', 'success', 'guide')],
                         [True, True, False, False])
        self.assertNotEqual(edge('ksl', None), primary)
        self.assertNotEqual(edge('ksl', (.5, .5, .75, .75)), primary)


class EngineTests(unittest.TestCase):
    def test_phone_preview_holds_only_missing_parts_briefly(self):
        worker = engine.Engine()
        points = {"pose": None, "left_hand": [[1, 2]], "right_hand": None}
        worker._display_points(points, 640, 480, 1.0)
        missing = dict(points, left_hand=None, right_hand=[[3, 4]])
        preview = worker._display_points(missing, 640, 480, 1.1)
        self.assertEqual(preview["left_hand"], points["left_hand"])
        self.assertEqual(preview["right_hand"], missing["right_hand"])
        self.assertIsNone(missing["left_hand"])
        self.assertIsNone(worker._display_points(missing, 640, 480, 1.3)["left_hand"])
        self.assertIsNone(worker._display_points(missing, 480, 640, 1.1)["left_hand"])

    def test_phone_skeleton_preserves_orientation(self):
        from tools.phone_demo.server import to_keypoints
        from tools.phone_demo.test_server import frame_msg

        worker = engine.Engine()
        for w, h in ((720, 1280), (1280, 720)):
            kp, width, height = to_keypoints(frame_msg(w=w, h=h))
            image = worker._skeleton(kp, width, height)
            self.assertEqual(image.width() * h, image.height() * w)
            self.assertNotEqual(image.pixel(0, 0), image.pixel(image.width() - 75, 150))

    """The real camera thread's loop with a fake camera, extractor (slower than the camera) and pipeline."""

    def play(self, commands, frames=60, extract_sec=.05):
        """commands: {number of the shown frame: request() arguments}."""
        import keypoints
        seen = SimpleNamespace(shown=0, errors=[], calls=[], clock=[], cams=[], status=[], steps=[])

        class Grab:
            def __init__(self, src, unmirror=False):
                self.n, self.src, self.unmirror = 0, src, unmirror
                self.t0, self.ok = time.monotonic(), True
                seen.cams.append(self)

            def read(self, last_n):
                while self.ok:
                    self.n = int((time.monotonic() - self.t0) * 100)             # 100 frames a second
                    if self.n and self.n != last_n:
                        return np.zeros((48, 64 + self.src, 3), np.uint8), time.time(), self.n
                    time.sleep(.001)

            def close(self):
                self.ok = False

        class Slow:
            def process(self, img):
                time.sleep(extract_sec)
                hand = [[10.0, 10.0, 0.0, 1.0]] * 21
                return {'pose': None, 'left_hand': None, 'right_hand': hand, 'face': None, 'w': img.shape[1]}

            def close(self):
                pass

        class Pipe:
            state = 'asl'

            def clock(self, now):                                                # as in tools/pipeline/controller.py
                if seen.clock and now < seen.clock[-1]:
                    raise ValueError('time went back')
                seen.clock.append(now)

            def process_keypoints(self, kp, now, width, height):
                self.clock(now)
                seen.calls.append((kp['w'], width, height))
                return {'event': 'frame', 'state': self.state}

            def start_ksl(self, word, now):
                self.clock(now)
                return {'event': 'prepare_started', 'state': 'preparing'}

            def keep_listening(self):
                return {'event': 'kept', 'state': 'ksl'}

            def tick(self, now):
                self.clock(now)
                return {'event': 'tick', 'state': self.state}

            def close(self):
                pass

        worker = engine.Engine()

        def shown(img):
            seen.shown += 1
            if seen.shown in commands:
                worker.request(*commands[seen.shown])
            worker._stop = seen.shown >= frames

        def load():
            worker.pipe = Pipe()
            worker._pipe_done.set()

        worker.frame_ready.connect(shown)
        worker.pipeline_error.connect(seen.errors.append)
        worker.status.connect(seen.status.append)
        worker.step.connect(seen.steps.append)
        cams = [{'index': i, 'name': f'cam{i}', 'ok': True, 'live': True} for i in (0, 1)]
        with patch.object(keypoints, 'Extractor', Slow), patch.object(worker, '_load_pipeline', load), \
                patch.multiple(engine, Grabber=Grab, find_cameras=lambda: cams, default_camera=lambda c: 0,
                               load_cam_settings=dict, save_cam_settings=Mock()):
            worker._run()
        return seen

    def test_picture_is_shown_faster_than_keypoints_are_extracted(self):
        seen = self.play({})
        self.assertEqual((seen.shown, seen.errors), (60, []))
        self.assertGreater(len(seen.calls), 3)
        self.assertGreater(seen.shown, 2 * len(seen.calls))
        self.assertEqual(len(seen.status), len(seen.calls))                      # cues only change with the keypoints
        self.assertEqual(set(seen.calls), {(64, 64, 48)})

    def test_keep_listening_reaches_the_pipeline_only_in_the_same_round(self):
        seen = self.play({10: ('keep_listening', 0), 20: ('keep_listening', 99)})
        self.assertEqual((len([s for s in seen.steps if s['event'] == 'kept']), seen.errors), (1, []))

    def test_clock_never_goes_back_and_camera_change_drops_old_keypoints(self):
        seen = self.play({10: ('start_ksl', (0, 'hello')), 20: ('start_ksl', (0, 'hello')), 30: ('unmirror', True),
                          45: ('camera', 1)}, frames=90)
        self.assertEqual(seen.errors, [])                                        # start_ksl is newer than the next frame
        self.assertEqual(len([s for s in seen.steps if s['event'] == 'prepare_started']), 2)
        self.assertEqual([c.src for c in seen.cams], [0, 1])
        self.assertTrue(seen.cams[0].unmirror and not seen.cams[1].unmirror)
        self.assertEqual(set(seen.calls), {(64, 64, 48), (65, 65, 48)})
        self.assertEqual(seen.calls, sorted(seen.calls))                         # nothing of camera 0 after camera 1


if __name__ == '__main__':
    unittest.main()
