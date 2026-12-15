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
        b = win.bonus
        self.assertEqual(b['script']['lines'][b['i']]['who'], 'user')                # partner line shown, now the user
        self.assertEqual(self.requested(win), [('start_ksl', (win.gen, 'hello'))])
        self.assertEqual(b['bubble'].part_texts(), [('안녕하세요', False)])            # grey until signed
        self.assertTrue(win.camera.answer_hidden)
        win.on_step(ksl(win, 'mismatched', 'no'))
        win.on_step(ksl(win, 'mismatched', 'no'))
        self.assertEqual(b['bubble'].part_texts(), [('안녕하세요', False)])
        self.assertIn('Hint', win.bonus_page.coach.detail.text())                     # after two misses
        win.on_step(ksl(win, 'matched', 'hello', state='success'))
        self.assertEqual(b['bubble'].part_texts(), [('안녕하세요', True)])             # black
        self.assertFalse(win.engine.active)                                            # nothing counts in between
        win._bonus_next(win.gen)
        # Two recognised parts: you, then the continuous SEN0337 name+what phrase.
        bubble = b['bubble']
        self.assertEqual([t for t, _ in bubble.part_texts()], ['당신의', '이름은 무엇?'])
        self.assertEqual(self.requested(win)[-1], ('start_ksl', (win.gen, 'you')))
        win.on_step(ksl(win, 'matched', 'you', state='success'))
        self.assertEqual([d for _, d in bubble.part_texts()], [True, False])
        win._bonus_next_part(win.gen)
        self.assertEqual(self.requested(win)[-1], ('start_ksl', (win.gen, 'what_name')))
        wrong_order=ksl(win,'unrecognized','what_name')
        wrong_order['prediction'] |= {'recognized':False,'reason':'phrase_order_reverse'}
        win.on_step(wrong_order)
        self.assertEqual([d for _,d in bubble.part_texts()],[True,False])
        failed = ksl(win, 'form_mismatch', 'what_name')
        failed['feedback'] = {'passed': False, 'issues': [
            {'code': 'out_of_chest', 'hand': 'right', 'value': 0, 'blocking': True}]}
        win.on_step(failed)
        self.assertEqual([d for _, d in bubble.part_texts()], [True, False])
        self.assertEqual(win.bonus['part'], 1)
        bg = ksl(win, 'unrecognized', 'what_name')
        bg['prediction'] |= {'recognized': False, 'reason': 'background_closer'}
        win.on_step(bg)
        self.assertEqual([d for _, d in bubble.part_texts()], [True, False])
        win.on_step(ksl(win, 'unrecognized', 'yes'))  # arbitrary movement no longer counts
        self.assertEqual([d for _, d in bubble.part_texts()], [True, False])
        win.on_step(ksl(win, 'mismatched', 'what'))    # only the last word is not the full phrase
        self.assertEqual([d for _, d in bubble.part_texts()], [True, False])
        win.on_step(ksl(win, 'matched', 'what_name', state='success'))
        self.assertEqual([d for _, d in bubble.part_texts()], [True, True])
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
        win.pick_key('name')                                                           # key 6: nothing yet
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


if __name__ == '__main__':
    unittest.main()
