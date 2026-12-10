"""Home ASL confirmation tests without a camera or recognition model.

Run: .venv/Scripts/python.exe -m unittest tools.app.test_sign_app
"""

import os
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


class FakeUsagePage(QWidget):
    def __init__(self, *args):
        super().__init__()
        self.video, self.set_word = Mock(), Mock()


class HomeRecognitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        for name, value, owner in [('Engine', FakeEngine, engine), ('UsagePage', FakeUsagePage, ui)]:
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


if __name__ == '__main__':
    unittest.main()
