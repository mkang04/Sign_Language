"""Home ASL confirmation tests without a camera or recognition model.

Run: .venv/Scripts/python.exe -m unittest tools.app.test_sign_app
"""

import json
import os
import tempfile
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import unittest
from unittest.mock import Mock, patch

from PySide6.QtCore import QObject, Signal, QTimer, Qt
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
        self.assertEqual(len(self.win.cards), 5)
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
        with patch.object(ui, 'ConfirmRecognized') as dialog:
            self.win.on_step(self.result(gen=-1))
            self.win.on_step(self.result(event='unrecognized', state='asl'))
            self.win.on_step(self.result(prediction={'recognized': False, 'language': 'asl'}))
            self.win.on_step(self.result(prediction={'recognized': True, 'language': 'ksl'}))
            dialog.assert_not_called()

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
        win = self.make_window(['hello', 'no', 'what', 'yes'])
        self.assertFalse(win.bonus_unlocked())
        self.assertFalse(win.bonus_btn.unlocked)
        self.assertEqual(win.bonus_btn.text(), 'Bonus 4/5')
        with patch.object(ui, 'NameDialog') as dialog:
            win.start_bonus()
            dialog.assert_not_called()
        self.assertTrue(win.cards['hello'].done and not win.cards['you'].done)

    def test_finishing_the_last_word_unlocks_and_saves(self):
        win = self.make_window(['hello', 'no', 'what', 'yes'])
        win.select_word('you')
        win._count(True, word_done=True)
        self.assertTrue(win.bonus_new and win.bonus_unlocked())
        self.assertTrue(win.bonus_btn.unlocked)
        with open(self.path, encoding='utf-8') as f:
            self.assertEqual(sorted(json.load(f)['done']), sorted(w['word'] for w in ui.WORDS))
        win.reset_progress()
        self.assertFalse(win.bonus_unlocked() or win.cards['you'].done)

    def test_dialogue_wrong_answer_repeats_the_line_then_goes_on(self):
        win = self.make_window([w['word'] for w in ui.WORDS])
        self.start(win)
        self.assertTrue(win.on_bonus_page())
        self.assertEqual(win.progress['name'], 'Mihyun')
        script = win.bonus['script']
        first = script['lines'][0]['answer']
        self.assertEqual(self.requested(win), [('start_ksl', (win.gen, first))])
        self.assertTrue(win.camera.answer_hidden)
        win.camera.ready, win.camera.status = True, {'hands': True}
        self.assertNotIn(ui.WORD_BY_KEY[first]['ko'], win.camera._pill_text()[0])     # the answer stays hidden
        wrong = next(w['word'] for w in ui.WORDS if w['word'] != first)
        win.on_step(ksl(win, 'mismatched', wrong))
        win.on_step(ksl(win, 'mismatched', wrong))
        self.assertEqual(win.bonus['i'], 0)
        self.assertIn('Hint', win.bonus_page.coach.detail.text())                     # after two misses
        win.on_step(ksl(win, 'matched', first, state='success'))
        self.assertFalse(win.engine.active)                                            # nothing counts in between
        win._bonus_next(win.gen)
        self.assertEqual(win.bonus['i'], 1)
        self.assertEqual(self.requested(win)[-1], ('start_ksl', (win.gen, script['lines'][1]['answer'])))
        self.assertTrue(win.engine.active)
        win.skip_line()                                                                # stage is not ksl yet
        self.assertEqual(win.bonus['i'], 1)
        win.on_step(ksl(win, 'ksl_started', 'x'))
        win.skip_line()
        self.assertEqual(win.bonus['i'], 2)

    def test_last_answer_celebrates_then_goes_home(self):
        win = self.make_window([w['word'] for w in ui.WORDS])
        self.start(win)
        win.bonus['i'] = len(win.bonus['script']['lines']) - 1
        with patch.object(ui, 'Celebration') as party:
            party.return_value.exec.return_value = ui.QDialog.Accepted
            win._bonus_next(win.gen)
            win._bonus_celebrate(win.gen)
            party.assert_called_once()
        self.assertIs(win.pages.currentWidget(), win.home)
        self.assertIsNone(win.bonus)
        self.assertFalse(win.camera.answer_hidden)

    def test_script_fills_names_and_checks_answers(self):
        script = ui.load_bonus_script('Mina')
        texts = ' '.join(line['text'] for line in script['lines'])
        self.assertNotIn('{', texts)
        self.assertNotIn('네 이름이 Mina야', texts)            # the "is your name ...?" line never uses the real name
        with tempfile.TemporaryDirectory() as tmp:
            bad = os.path.join(tmp, 'bad.json')
            with open(bad, 'w', encoding='utf-8') as f:
                json.dump({'lines': [{'text': 'hi', 'answer': 'apple'}]}, f)
            with self.assertRaises(ValueError):
                ui.load_bonus_script('A', bad)


if __name__ == '__main__':
    unittest.main()
