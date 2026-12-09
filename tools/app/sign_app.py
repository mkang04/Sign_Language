"""Sign Practice: friendly desktop app to practise five signs (Yes, No, You, Hello, What) with a webcam.

Run (or press the VS Code run button on this file):
    .venv\\Scripts\\python.exe tools\\app\\sign_app.py
    .venv\\Scripts\\python.exe tools\\app\\sign_app.py --asl        # start with ASL instead of KSL

First screen: "Choose one of the words below and sign it", five word cards, the camera underneath and a
feedback panel next to it. Pick a word (click or 1-5), raise your hands above the dotted line, sign, pause for a
moment: the panel says whether it matched. R = try again, N = next word, S = camera settings.

Recognition is the same as tools/asl/live_demo.py (engine.py reuses its Segmenter / Models):
    KSL  DTW nearest word (tools/ksl/recognize_dtw.py, weights in tools/ksl/dtw_weights.json)
    ASL  trained model models/en_v1
Camera choice and the left/right fix (좌우 보정) are shared with live_demo.py / ksl_capture.py
(data/camera_settings.json).
"""
import datetime
import os
import sys

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, QVariantAnimation, QEasingCurve
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPainterPath, QPen, QShortcut, QImage
from PySide6.QtWidgets import (QAbstractButton, QApplication, QButtonGroup, QCheckBox, QDialog, QFrame, QHBoxLayout,
                               QLabel, QPushButton, QSizePolicy, QStackedWidget, QToolButton, QVBoxLayout, QWidget)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import icons  # noqa: E402
import theme  # noqa: E402
from theme import C, WORDS, WORD_BY_KEY, font, qc  # noqa: E402

SHADOW = 14          # room around a Card for its soft shadow
MOTION = not theme.reduced_motion()


# ---------------------------------------------------------------- building blocks
class Card(QWidget):
    """White clay card: soft shadow, 2 px border, thicker bottom edge. Children go in self.body (a layout)."""

    def __init__(self, parent=None, radius=theme.RADIUS["card"], fill="surface", pad=24):
        super().__init__(parent)
        self.radius, self.fill = radius, fill
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(SHADOW + pad, SHADOW + pad, SHADOW + pad, SHADOW + pad + 4)

    def card_rect(self):
        return QRectF(self.rect()).adjusted(SHADOW, SHADOW - 4, -SHADOW, -SHADOW)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.card_rect()
        p.setPen(Qt.NoPen)
        for i in range(1, 8):                                       # soft shadow: stacked translucent layers
            p.setBrush(QColor(60, 40, 20, 7))
            p.drawRoundedRect(r.adjusted(-i, -i + 6, i, i + 6), self.radius + i, self.radius + i)
        p.setBrush(qc("line"))
        p.drawRoundedRect(r.translated(0, 4), self.radius, self.radius)   # clay bottom edge
        p.setBrush(qc(self.fill))
        p.setPen(QPen(qc("line"), 2))
        p.drawRoundedRect(r.adjusted(1, 1, -1, -1), self.radius, self.radius)


def label(text, px, weight=500, color="ink", wrap=False, align=None):
    w = QLabel(text)
    w.setFont(font(px, weight))
    w.setStyleSheet(f"color: {C[color] if color in C else color}; background: transparent;")
    w.setWordWrap(wrap)
    if align is not None:
        w.setAlignment(align)
    return w


def button(text, kind="primary", icon_name=None, shortcut_hint=None):
    b = QPushButton(text)
    b.setProperty("kind", kind)
    b.setCursor(Qt.PointingHandCursor)
    if icon_name:
        b.setIcon(icons.icon(icon_name, C["ink"], 20))
        b.setIconSize(QSize(20, 20))
    if shortcut_hint:
        b.setToolTip(shortcut_hint)
    return b


class IconBadge(QWidget):
    """Round soft-coloured badge with a line icon (decorative: the text next to it says the same)."""

    def __init__(self, size=72):
        super().__init__()
        self.setFixedSize(size, size)
        self.name, self.color, self.bg = "hand", C["ink"], C["almost_soft"]

    def set(self, name, color, bg):
        self.name, self.color, self.bg = name, color, bg
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(self.bg))
        p.drawEllipse(QRectF(self.rect()))
        s = self.width() * 0.46
        icons.paint(p, self.name, self.color, QRectF((self.width() - s) / 2, (self.height() - s) / 2, s, s), 2.2)


class PauseMeter(QWidget):
    """'Pause' bar: fills while the raised hands stay still; full = the sign is finished."""

    def __init__(self):
        super().__init__()
        self.value = 0.0
        self.setFixedHeight(18)
        self.setAccessibleName("Pause meter")

    def set(self, v):
        self.value = max(0.0, min(1.0, v))
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        r = QRectF(self.rect()).adjusted(0, 3, 0, -3)
        p.setBrush(qc("line"))
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        if self.value > 0.02:
            p.setBrush(qc("ok") if self.value >= 1 else qc("primary"))
            f = QRectF(r.x(), r.y(), max(r.height(), r.width() * self.value), r.height())
            p.drawRoundedRect(f, r.height() / 2, r.height() / 2)


# ---------------------------------------------------------------- word card
class WordCard(QAbstractButton):
    """A big colourful clay card for one word. Checkable (the selected word), keyboard focusable."""

    def __init__(self, info, number):
        super().__init__()
        self.info, self.number = info, number
        self.done = False
        self.hover = 0.0
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(160, 128)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(140)
        self.setAccessibleName(f"{info['label']} ({info['ko']}), press {number}")
        self.setToolTip(f"Practise “{info['label']}”  (key {number})")
        self.anim = QVariantAnimation(self, duration=160 if MOTION else 0, easingCurve=QEasingCurve.OutCubic)
        self.anim.valueChanged.connect(self._set_hover)

    def _set_hover(self, v):
        self.hover = v
        self.update()

    def enterEvent(self, e):
        self.anim.stop()
        self.anim.setStartValue(self.hover)
        self.anim.setEndValue(1.0)
        self.anim.start()
        super().enterEvent(e)

    def leaveEvent(self, e):
        self.anim.stop()
        self.anim.setStartValue(self.hover)
        self.anim.setEndValue(0.0)
        self.anim.start()
        super().leaveEvent(e)

    def set_done(self, done):
        self.done = done
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        depth = 3 if self.isDown() else 7
        r = QRectF(self.rect()).adjusted(8, 8 + (4 if self.isDown() else 0), -8, -8 - 7)
        radius = theme.RADIUS["card"]
        fill = QColor(self.info["fill"]).lighter(100 + int(8 * self.hover))
        # selection / focus rings drawn outside the card, inside the widget margin
        if self.isChecked():
            p.setPen(QPen(qc("ink"), 4))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(r.adjusted(-5, -5, 5, depth + 5), radius + 5, radius + 5)
        elif self.hasFocus():
            p.setPen(QPen(qc("focus"), 3, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(r.adjusted(-5, -5, 5, depth + 5), radius + 5, radius + 5)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(self.info["edge"]))
        p.drawRoundedRect(r.translated(0, depth), radius, radius)          # clay edge
        p.setBrush(fill)
        p.setPen(QPen(QColor(self.info["edge"]), 3))
        p.drawRoundedRect(r, radius, radius)

        # playful bubble in the corner (decorative)
        path = QPainterPath()
        path.addRoundedRect(r, radius, radius)
        p.save()
        p.setClipPath(path)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, 46))
        p.drawEllipse(QPointF(r.right() - 18, r.top() + 10), 46, 46)
        p.restore()

        text = QColor(self.info["text"])
        # number key badge
        b = QRectF(r.left() + 16, r.top() + 14, 30, 30)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, 235))
        p.drawEllipse(b)
        p.setPen(qc("ink"))
        p.setFont(font(16, 800))
        p.drawText(b.adjusted(0, 2, 0, 0), Qt.AlignCenter, str(self.number))
        # Korean meaning pill
        p.setFont(font(14, 600))
        tw = p.fontMetrics().horizontalAdvance(self.info["ko"]) + 20
        pill = QRectF(b.right() + 8, b.top() + 2, tw, 26)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, 235))
        p.drawRoundedRect(pill, 13, 13)
        p.setPen(qc("ink"))
        p.drawText(pill, Qt.AlignCenter, self.info["ko"])
        # the word
        p.setPen(text)
        p.setFont(font(36, 800))
        p.drawText(r.adjusted(18, 0, -12, -6), Qt.AlignLeft | Qt.AlignBottom, self.info["label"])
        # practised badge
        if self.done:
            c = QRectF(r.right() - 44, r.top() + 14, 30, 30)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#FFFFFF"))
            p.drawEllipse(c)
            icons.paint(p, "check", C["ok"], c.adjusted(6, 6, -6, -6), 3)


# ---------------------------------------------------------------- camera view
class CameraView(QWidget):
    """Rounded camera picture with a dashed start line, a status pill and friendly empty / loading states."""

    def __init__(self, on_retry, on_settings):
        super().__init__()
        self.setMinimumSize(480, 320)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image = None
        self.mode = "searching"          # searching / failed / live
        self.message = ""
        self.status = {}
        self.target = None
        self.no_picture = False
        self.dots = 0
        self.timer = QTimer(self, interval=400, timeout=self._tick)
        if MOTION:
            self.timer.start()
        self.setAccessibleName("Camera")
        # actions for the empty state
        self.actions = QWidget(self)
        lay = QHBoxLayout(self.actions)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        self.retry_btn = button("Look again", "primary", "refresh")
        self.retry_btn.clicked.connect(on_retry)
        self.settings_btn = button("Camera settings", "secondary", "settings")
        self.settings_btn.clicked.connect(on_settings)
        lay.addWidget(self.retry_btn)
        lay.addWidget(self.settings_btn)
        self.actions.hide()

    def _tick(self):
        self.dots = (self.dots + 1) % 4
        if self.mode == "searching" or self.status.get("recording"):
            self.update()

    def set_mode(self, mode, message=""):
        self.mode, self.message = mode, message
        if mode != "live":
            self.image = None
        self.actions.setVisible(mode == "failed")
        self._place_actions()
        self.update()

    def set_image(self, img: QImage):
        self.image = img
        if self.mode != "live":
            self.mode = "live"
            self.actions.hide()
        self.update()

    def resizeEvent(self, e):
        self._place_actions()
        super().resizeEvent(e)

    def _place_actions(self):
        self.actions.adjustSize()
        a = self.actions.sizeHint()
        self.actions.setGeometry(int((self.width() - a.width()) / 2), int(self.height() / 2 + 64), a.width(), a.height())

    def _pill(self, p, x, y, text, dot):
        p.setFont(font(16, 700))
        w = p.fontMetrics().horizontalAdvance(text) + 52
        r = QRectF(x, y, w, 40)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, 240))
        p.drawRoundedRect(r, 20, 20)
        p.setBrush(QColor(dot))
        p.drawEllipse(QPointF(r.left() + 22, r.center().y()), 6, 6)
        p.setPen(qc("ink"))
        p.drawText(r.adjusted(36, 2, -14, 0), Qt.AlignVCenter | Qt.AlignLeft, text)
        return r

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        outer = QRectF(self.rect()).adjusted(2, 2, -2, -2)
        path = QPainterPath()
        path.addRoundedRect(outer, 22, 22)
        p.setClipPath(path)
        p.fillRect(outer, qc("camera_bg"))

        if self.mode != "live" or self.image is None:
            self._empty(p, outer)
            return
        iw, ih = self.image.width(), self.image.height()
        s = min(outer.width() / iw, outer.height() / ih)
        img_r = QRectF(0, 0, iw * s, ih * s)
        img_r.moveCenter(outer.center())
        p.drawImage(img_r, self.image)

        st = self.status
        if st.get("line") is not None and self.target:                  # start line
            y = img_r.top() + st["line"] * img_r.height()
            p.setPen(QPen(qc("primary"), 3, Qt.DashLine))
            p.drawLine(QPointF(img_r.left(), y), QPointF(img_r.right(), y))
            p.setFont(font(14, 700))
            t = "Raise your hands above this line"
            tw = p.fontMetrics().horizontalAdvance(t) + 24
            tag = QRectF(img_r.right() - tw - 16, y - 34, tw, 28)
            p.setPen(Qt.NoPen)
            p.setBrush(qc("primary"))
            p.drawRoundedRect(tag, 14, 14)
            p.setPen(qc("on_primary"))
            p.drawText(tag, Qt.AlignCenter, t)

        if st.get("recording"):
            p.setPen(QPen(qc("rec"), 6))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(outer.adjusted(3, 3, -3, -3), 20, 20)

        if self.no_picture:                                              # camera without a live picture
            p.setFont(font(16, 700))
            t = "No picture from this camera. Open the phone app, or pick another camera (S)."
            tw = min(outer.width() - 36, p.fontMetrics().horizontalAdvance(t) + 32)
            r = QRectF(outer.center().x() - tw / 2, outer.bottom() - 64, tw, 44)
            p.setPen(Qt.NoPen)
            p.setBrush(qc("primary"))
            p.drawRoundedRect(r, 22, 22)
            p.setPen(qc("on_primary"))
            p.drawText(r, Qt.AlignCenter, t)

        # status pill (top left)
        if not self.target:
            text, dot = "Pick a word above to start", C["muted"]
        elif st.get("recording"):
            text, dot = "Watching" + "." * (self.dots if MOTION else 3), C["rec"]
        elif st.get("waiting"):
            text, dot = "Lower your hands, then go again", C["primary_deep"]
        elif not st.get("hands"):
            text, dot = f"Show your hands to sign “{WORD_BY_KEY[self.target]['label']}”", C["primary_deep"]
        else:
            text, dot = f"Ready: sign “{WORD_BY_KEY[self.target]['label']}”", C["ok"]
        self._pill(p, outer.left() + 18, outer.top() + 18, text, dot)

    def _empty(self, p, r):
        p.setPen(Qt.NoPen)
        size = 72
        ic = QRectF(r.center().x() - size / 2, r.center().y() - 96, size, size)
        p.setBrush(QColor(255, 255, 255, 30))
        p.drawEllipse(ic.adjusted(-18, -18, 18, 18))
        if self.mode == "searching":
            icons.paint(p, "camera", "#FFFFFF", ic, 1.8)
            title = "Looking for your camera" + ("." * self.dots if MOTION else "…")
            sub = "This takes a few seconds."
        else:
            icons.paint(p, "camera-off", "#FFFFFF", ic, 1.8)
            title = "We can't see a camera"
            sub = ("Connect a webcam, or open the Iriun app on your phone.\n"
                   "If another program (a browser tab, Zoom, …) is using it, close that first.")
        p.setPen(QColor("#FFFFFF"))
        p.setFont(font(24, 700))
        p.drawText(QRectF(r.left(), ic.bottom() + 28, r.width(), 36), Qt.AlignHCenter | Qt.AlignTop, title)
        p.setPen(QColor(255, 255, 255, 215))
        p.setFont(font(16, 500))
        p.drawText(QRectF(r.left() + 24, ic.bottom() + 66, r.width() - 48, 50), Qt.AlignHCenter | Qt.AlignTop, sub)


# ---------------------------------------------------------------- feedback panel
class FeedbackPanel(Card):
    """Right-hand coaching panel: pick -> ready (steps) -> watching (pause meter) -> result."""

    def __init__(self, on_retry, on_next):
        super().__init__(pad=24)
        self.setFixedWidth(380)
        self.stack = QStackedWidget()
        self.body.addWidget(self.stack)

        # pick
        w, lay = self._page()
        lay.addStretch(1)
        badge = IconBadge(88)
        badge.set("hand", C["almost"], C["almost_soft"])
        lay.addWidget(badge, 0, Qt.AlignHCenter)
        lay.addSpacing(8)
        lay.addWidget(label("Pick a word", 28, 800, align=Qt.AlignHCenter))
        lay.addWidget(label("Choose one of the five cards above.\nYou can also press 1 to 5.", 17, 500, "muted",
                            True, Qt.AlignHCenter))
        lay.addStretch(1)
        self.pick = w

        # ready: the chosen word + three steps
        w, lay = self._page()
        lay.addWidget(label("YOUR WORD", 14, 700, "muted"))
        self.ready_word = QLabel()
        self.ready_word.setFont(font(40, 800))
        self.ready_word.setMinimumHeight(64)
        lay.addWidget(self.ready_word)
        lay.addSpacing(8)
        for n, text in ((1, "Raise your hands above the dotted line"), (2, "Sign the word"),
                        (3, "Pause for a moment when you finish")):
            row = QHBoxLayout()
            row.setSpacing(12)
            num = label(str(n), 16, 800, "on_primary", align=Qt.AlignCenter)
            num.setFixedSize(34, 34)
            num.setStyleSheet(f"background: {C['primary']}; color: {C['on_primary']}; border-radius: 17px;")
            row.addWidget(num, 0, Qt.AlignTop)
            row.addWidget(label(text, 17, 600, "ink", True), 1)
            lay.addLayout(row)
            lay.addSpacing(4)
        lay.addStretch(1)
        self.ready = w

        # watching
        w, lay = self._page()
        lay.addStretch(1)
        badge = IconBadge(88)
        badge.set("hand", C["rec"], C["try_soft"])
        lay.addWidget(badge, 0, Qt.AlignHCenter)
        lay.addSpacing(8)
        lay.addWidget(label("I'm watching", 28, 800, align=Qt.AlignHCenter))
        self.watch_sub = label("When you finish, hold still for a moment.", 17, 500, "muted", True, Qt.AlignHCenter)
        lay.addWidget(self.watch_sub)
        lay.addSpacing(16)
        row = QHBoxLayout()
        row.addWidget(label("Hold still", 15, 700, "ink"))
        row.addStretch(1)
        self.still_state = label("", 15, 700, "ok")
        row.addWidget(self.still_state)
        lay.addLayout(row)
        self.meter = PauseMeter()
        lay.addWidget(self.meter)
        lay.addSpacing(8)
        self.elapsed = label("", 14, 500, "muted")
        lay.addWidget(self.elapsed)
        lay.addStretch(1)
        self.watching = w

        # result
        w, lay = self._page()
        lay.addStretch(1)
        self.result_badge = IconBadge(88)
        lay.addWidget(self.result_badge, 0, Qt.AlignHCenter)
        lay.addSpacing(8)
        self.result_title = label("", 30, 800, align=Qt.AlignHCenter)
        lay.addWidget(self.result_title)
        self.result_body = label("", 17, 500, "ink", True, Qt.AlignHCenter)
        lay.addWidget(self.result_body)
        self.result_detail = label("", 14, 500, "muted", True, Qt.AlignHCenter)
        lay.addWidget(self.result_detail)
        lay.addStretch(1)
        self.retry_btn = button("Try again", "secondary", "rotate-ccw", "Try the same word again (R)")
        self.retry_btn.clicked.connect(on_retry)
        self.next_btn = button("Next word", "primary", "arrow-right", "Go to the next word (N)")
        self.next_btn.setLayoutDirection(Qt.RightToLeft)            # arrow after the text
        self.next_btn.clicked.connect(on_next)
        row = QHBoxLayout()
        row.setSpacing(12)
        row.addWidget(self.retry_btn, 1)
        row.addWidget(self.next_btn, 1)
        lay.addLayout(row)
        self.result = w

        self.stack.setCurrentWidget(self.pick)

    def _page(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.stack.addWidget(w)
        return w, lay

    def show_pick(self):
        self.stack.setCurrentWidget(self.pick)

    def show_ready(self, word):
        info = WORD_BY_KEY[word]
        self.ready_word.setText(info["label"])
        self.ready_word.setStyleSheet(f"color: {C['ink']}; background: transparent;")
        self.stack.setCurrentWidget(self.ready)

    def show_watching(self, still, elapsed, max_sec):
        self.meter.set(still)
        self.still_state.setText("Done!" if still >= 1 else "")
        self.elapsed.setText(f"Signing time {elapsed:.1f} s (up to {max_sec:.0f} s)")
        if self.stack.currentWidget() is not self.watching:
            self.stack.setCurrentWidget(self.watching)

    def show_result(self, kind, title, body, detail):
        icon_name, color, bg = {"ok": ("check", C["ok"], C["ok_soft"]),
                                "almost": ("rotate-ccw", C["almost"], C["almost_soft"]),
                                "try": ("rotate-ccw", C["try"], C["try_soft"]),
                                "unknown": ("help", C["muted"], C["line"])}[kind]
        self.result_badge.set(icon_name, color, bg)
        self.result_title.setText(title)
        self.result_title.setStyleSheet(f"color: {color if kind != 'unknown' else C['ink']}; background: transparent;")
        self.result_body.setText(body)
        self.result_detail.setText(detail)
        self.stack.setCurrentWidget(self.result)
        (self.next_btn if kind == "ok" else self.retry_btn).setFocus()


# ---------------------------------------------------------------- settings dialog
class SettingsDialog(QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Camera settings")
        self.setModal(True)
        self.setMinimumWidth(560)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(32, 28, 32, 28)
        lay.setSpacing(12)
        lay.addWidget(label("Camera settings", 28, 800))
        lay.addWidget(label("Choose the camera you want to use.", 16, 500, "muted"))
        self.list = QVBoxLayout()
        self.list.setSpacing(8)
        lay.addLayout(self.list)
        rescan = button("Look for cameras again", "secondary", "refresh")
        rescan.clicked.connect(win.rescan)
        lay.addWidget(rescan, 0, Qt.AlignLeft)
        lay.addSpacing(12)

        self.mirror = QCheckBox("Show my picture like a mirror")
        self.mirror.setFont(font(17, 600))
        self.mirror.setChecked(win.engine.mirror_view)
        self.mirror.toggled.connect(win.set_mirror)
        lay.addWidget(self.mirror)
        self.unmirror = QCheckBox("Fix left and right")
        self.unmirror.setFont(font(17, 600))
        self.unmirror.setChecked(win.unmirror_on)
        self.unmirror.toggled.connect(win.set_unmirror)
        lay.addWidget(self.unmirror)
        hint = label("Check: raise your RIGHT hand. Its badge on the camera should read R.\n"
                     "If it reads L, turn on “Fix left and right”. It is remembered for this camera.",
                     15, 500, "muted", True)
        lay.addWidget(hint)
        lay.addSpacing(8)
        done = button("Done", "primary")
        done.setDefault(True)
        done.clicked.connect(self.accept)
        lay.addWidget(done, 0, Qt.AlignRight)
        self.refresh()
        QTimer.singleShot(0, done.setFocus)

    def refresh(self):
        while self.list.count():
            item = self.list.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        group = QButtonGroup(self)
        for cam in self.win.cams:
            state = "Working" if cam["live"] else "No picture (phone app closed?)" if cam["ok"] else \
                "In use by another program"
            b = QPushButton(f"{cam['name']}    ·    {state}")
            b.setProperty("kind", "option")
            b.setCheckable(True)
            b.setChecked(cam["index"] == self.win.cam_src)
            b.setEnabled(cam["ok"])
            b.setCursor(Qt.PointingHandCursor if cam["ok"] else Qt.ForbiddenCursor)
            b.setIcon(icons.icon("check" if b.isChecked() else "camera",
                                 C["ok"] if b.isChecked() else C["muted"], 22))
            b.setIconSize(QSize(22, 22))
            b.setAccessibleName(f"{cam['name']}, {state}" + (", selected" if b.isChecked() else ""))
            b.clicked.connect(lambda _=False, i=cam["index"]: self.win.switch_camera(i))
            group.addButton(b)
            self.list.addWidget(b)
        if not self.win.cams:
            self.list.addWidget(label("No cameras found yet.", 16, 600, "muted"))
        self.unmirror.blockSignals(True)
        self.unmirror.setChecked(self.win.unmirror_on)
        self.unmirror.blockSignals(False)


# ---------------------------------------------------------------- main window
class MainWindow(QWidget):
    def __init__(self, model="ksl"):
        super().__init__()
        from engine import Engine
        from live_demo import MAX_SEC, STILL_SEC
        self.max_sec, self.still_sec = MAX_SEC, STILL_SEC
        self.setObjectName("Root")
        self.setWindowTitle("Sign Practice")
        self.setMinimumSize(1180, 780)
        self.target = None
        self.cams, self.cam_src, self.unmirror_on = [], None, False
        self.stats = {"tries": 0, "correct": 0}
        self.settings_dialog = None
        self.showing_result = False

        self.engine = Engine(model)
        self.engine.frame_ready.connect(self.on_frame)
        self.engine.status.connect(self.on_status)
        self.engine.result.connect(self.on_result)
        self.engine.cameras_found.connect(self.on_cameras)
        self.engine.camera_state.connect(self.on_camera_state)
        self.engine.models_ready.connect(self.on_models)

        root = QVBoxLayout(self)
        root.setContentsMargins(36, 24, 36, 16)
        root.setSpacing(0)
        root.addLayout(self._header())
        root.addSpacing(16)
        root.addWidget(label("Choose one of the words below and sign it.", 32, 800, align=Qt.AlignHCenter))
        root.addWidget(label("Raise your hands above the dotted line, sign, then pause for a moment.", 17, 500,
                             "muted", align=Qt.AlignHCenter))
        root.addSpacing(16)

        cards = QHBoxLayout()
        cards.setSpacing(12)
        self.cards = {}
        for n, info in enumerate(WORDS, 1):
            c = WordCard(info, n)
            c.clicked.connect(lambda _=False, w=info["word"]: self.select_word(w))
            self.cards[info["word"]] = c
            cards.addWidget(c)
        root.addLayout(cards)
        root.addSpacing(8)

        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        cam_card = Card(pad=0)
        cam_card.body.setContentsMargins(SHADOW + 10, SHADOW + 8, SHADOW + 10, SHADOW + 12)
        self.camera = CameraView(self.rescan, self.open_settings)
        cam_card.body.addWidget(self.camera)
        bottom.addWidget(cam_card, 1)
        self.panel = FeedbackPanel(self.try_again, self.next_word)
        bottom.addWidget(self.panel)
        root.addLayout(bottom, 1)

        foot = label("Keys:  1–5 choose a word   ·   R try again   ·   N next word   ·   S camera settings",
                     14, 500, "muted")
        root.addWidget(foot, 0, Qt.AlignHCenter)

        for n, info in enumerate(WORDS, 1):
            QShortcut(QKeySequence(str(n)), self, activated=lambda w=info["word"]: self.select_word(w))
        QShortcut(QKeySequence("R"), self, activated=self.try_again)
        QShortcut(QKeySequence("N"), self, activated=self.next_word)
        QShortcut(QKeySequence("S"), self, activated=self.open_settings)
        self.set_model(model)
        self.setFocusPolicy(Qt.ClickFocus)
        QTimer.singleShot(0, self.setFocus)            # no focus ring on a control until the user tabs
        self.engine.start()

    # ------------------------------------------------------------ header
    def _header(self):
        row = QHBoxLayout()
        row.setSpacing(16)
        logo = IconBadge(56)
        logo.set("hand", C["on_primary"], C["primary"])
        row.addWidget(logo)
        col = QVBoxLayout()
        col.setSpacing(0)
        hour = datetime.datetime.now().hour
        greet = "Good morning!" if hour < 12 else "Good afternoon!" if hour < 18 else "Good evening!"
        col.addWidget(label(greet, 26, 800))
        col.addWidget(label("Let's practise sign language", 16, 600, "try"))
        row.addLayout(col)
        row.addStretch(1)

        chip = QFrame()
        chip.setObjectName("Chip")
        chip.setStyleSheet(f"QFrame#Chip {{ background: {C['surface']}; border: 2px solid {C['line']};"
                           f" border-radius: 24px; }}")
        chip.setFixedHeight(48)
        cl = QHBoxLayout(chip)
        cl.setContentsMargins(14, 0, 18, 0)
        cl.setSpacing(8)
        star = QLabel()
        star.setPixmap(icons.pixmap("star", C["primary_deep"], 22, fill=C["primary"]))
        star.setStyleSheet("background: transparent;")
        cl.addWidget(star)
        self.score = label("", 16, 700)
        self.score.setAccessibleName("Score")
        cl.addWidget(self.score)
        row.addWidget(chip)
        self._update_score()

        row.addWidget(label("Sign language", 15, 600, "muted"))
        seg = QFrame()
        seg.setObjectName("Segment")
        sl = QHBoxLayout(seg)
        sl.setContentsMargins(4, 4, 4, 4)
        sl.setSpacing(4)
        self.lang = {}
        group = QButtonGroup(self)
        for key, text, tip in (("ksl", "KSL", "Korean Sign Language"), ("asl", "ASL", "American Sign Language")):
            b = QPushButton(text)
            b.setProperty("kind", "segment")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setToolTip(tip)
            b.setAccessibleName(tip)
            b.clicked.connect(lambda _=False, k=key: self.set_model(k))
            group.addButton(b)
            sl.addWidget(b)
            self.lang[key] = b
        row.addWidget(seg)

        gear = QToolButton()
        gear.setObjectName("IconButton")
        gear.setIcon(icons.icon("settings", C["ink"], 24))
        gear.setIconSize(QSize(24, 24))
        gear.setCursor(Qt.PointingHandCursor)
        gear.setToolTip("Camera settings (S)")
        gear.setAccessibleName("Camera settings")
        gear.clicked.connect(self.open_settings)
        row.addWidget(gear)
        return row

    def _update_score(self):
        t, c = self.stats["tries"], self.stats["correct"]
        self.score.setText(f"{c} correct" + (f" of {t}" if t else ""))

    # ------------------------------------------------------------ actions
    def select_word(self, word):
        self.target = word
        self.engine.target = word
        for w, c in self.cards.items():
            c.setChecked(w == word)
        self.camera.target = word
        self.showing_result = False
        self.panel.show_ready(word)
        self.engine.request("reset")
        self.camera.update()

    def try_again(self):
        if self.target:
            self.select_word(self.target)

    def next_word(self):
        order = [w["word"] for w in WORDS]
        start = order.index(self.target) + 1 if self.target else 0
        rest = order[start:] + order[:start]
        pending = [w for w in rest if not self.cards[w].done]
        self.select_word((pending or rest)[0])

    def set_model(self, key):
        if not self.lang[key].isEnabled():
            key = "asl" if key == "ksl" else "ksl"
        self.engine.model = key
        self.lang[key].setChecked(True)
        if self.target:
            self.select_word(self.target)

    def set_mirror(self, on):
        self.engine.mirror_view = on

    def set_unmirror(self, on):
        self.unmirror_on = on
        self.engine.request("unmirror", on)

    def switch_camera(self, index):
        if index != self.cam_src:
            self.cam_src = index
            self._update_no_picture()
            self.engine.request("camera", index)

    def rescan(self):
        self.engine.request("rescan")

    def open_settings(self):
        if self.settings_dialog is not None:
            return
        self.engine.show_hand_labels = True
        self.settings_dialog = SettingsDialog(self)
        self.settings_dialog.exec()
        self.settings_dialog = None
        self.engine.show_hand_labels = False

    # ------------------------------------------------------------ engine signals
    def on_frame(self, img):
        self.camera.set_image(img)

    def on_status(self, st):
        self.camera.status = st
        if self.target and st["recording"]:
            self.showing_result = False
            self.panel.show_watching(st["still"] / self.still_sec, st["elapsed"], self.max_sec)
        elif self.target and not self.showing_result and self.panel.stack.currentWidget() is self.panel.watching:
            self.panel.show_ready(self.target)            # the movement was too short to count: back to the steps

    def on_result(self, r):
        if r.get("target") != self.target or self.target is None:
            return
        word = WORD_BY_KEY[self.target]["label"]
        seen = WORD_BY_KEY[r["label"]]["label"] if r.get("label") in WORD_BY_KEY else None
        detail = ""
        if r.get("label"):
            detail = (f"KSL · match score {r['confidence']:.2f} (lower is closer)" if r.get("model") == "ksl"
                      else f"ASL · confidence {r['confidence']:.0%}")
        if r.get("reason") == "loading":
            kind, title, body = "unknown", "One moment…", "I'm still getting ready. Please try again in a second."
        elif r.get("label") == self.target and r.get("recognized"):
            kind, title, body = "ok", "Great job!", f"That was “{word}”."
        elif r.get("label") == self.target:
            kind, title, body = "almost", "Almost there!", f"That looked a little like “{word}”. Try once more, nice and clear."
        elif seen and r.get("recognized"):
            kind, title, body = "try", "Not quite", f"That looked like “{seen}”. Let's try “{word}” again."
        else:
            kind, title, body = "unknown", "Hmm, I couldn't tell", \
                "Keep your hands and shoulders in the picture, then try again."
        self.stats["tries"] += 1
        if kind == "ok":
            self.stats["correct"] += 1
            self.cards[self.target].set_done(True)
        self._update_score()
        self.showing_result = True
        self.panel.show_result(kind, title, body, detail)

    def on_cameras(self, cams, src):
        self.cams, self.cam_src = cams, src
        self._update_no_picture()
        if self.settings_dialog:
            self.settings_dialog.refresh()

    def _update_no_picture(self):
        cur = next((c for c in self.cams if c["index"] == self.cam_src), None)
        self.camera.no_picture = cur is not None and not cur["live"]
        self.camera.update()

    def on_camera_state(self, state, message):
        if state == "open":
            from cameras import load_cam_settings
            self.unmirror_on = bool(load_cam_settings().get(message, {}).get("unmirror", False))
            if self.settings_dialog:
                self.settings_dialog.refresh()
            return
        self.camera.set_mode(state, message)

    def on_models(self, errors):
        for key, err in errors.items():
            if err:
                self.lang[key].setEnabled(False)
                self.lang[key].setToolTip(f"Not available: {err}")
        if errors.get(self.engine.model) and not all(errors.values()):
            self.set_model("asl" if self.engine.model == "ksl" else "ksl")

    def closeEvent(self, e):
        self.engine.stop()
        super().closeEvent(e)


def main(args):
    if hasattr(Qt, "HighDpiScaleFactorRoundingPolicy"):
        QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    theme.load_fonts()
    app.setFont(font(16, 500))
    app.setStyleSheet(theme.stylesheet())
    win = MainWindow("asl" if "--asl" in args else "ksl")
    screen = app.primaryScreen().availableGeometry()
    w, h = min(1440, int(screen.width() * 0.92)), min(940, int(screen.height() * 0.92))
    win.resize(max(w, win.minimumWidth()), max(h, win.minimumHeight()))
    win.move(screen.center().x() - win.width() // 2, screen.center().y() - win.height() // 2)
    win.show()
    return app.exec()


if __name__ == "__main__":
    code = main(sys.argv[1:])
    sys.stdout.flush()
    os._exit(code)        # camera probe threads (cameras.find_cameras) may still block; exit right away
