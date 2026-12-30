"""Sign Practice: friendly desktop app to practise four signs (Correct, No, Hello, What) with a webcam.

Run (or press the VS Code run button on this file):
    .venv\\Scripts\\python.exe tools\\app\\sign_app.py

Two screens, one round per word, run by tools/pipeline (SignPipeline):
    Home  "Choose one of the words below and sign it": four word cards, the camera and a coaching panel.
          1 ASL    pick a word (click or 1-4) and sign it in ASL; it must be recognised as the word you picked
          (이름, key 5, appears after the bonus stage: no ASL model, so it starts at the answer video)
                   Or sign without picking: confirm "Did you sign ...?" to open that word's KSL page.
    Word  one page per word (filled from word_info.json + sign_guides.json):
          camera (top left), feedback on your KSL sign (bottom left), about the word (top right),
          answer video (bottom right; the Korean Sign Language Dictionary video once it is added)
          2 Watch  the answer video plays (no video yet: "Skip video" developer button)
          3 KSL    short countdown, then copy it in KSL. It counts when it is recognised as the same word (by the
                   trained model engine.KSL_MODEL; the bonus phrase by DTW) AND
                   the form check passes (hands in view, height, movement size; tools/ksl/sign_feedback.py).
                   Wrong: the feedback says what to fix; sign again, or "Watch again" (P) first.
          Do it 3 times (one star each): after each correct try the video plays again, then the next try.
          Some correct tries also show a tip (안녕하세요 without the sweep along the arm, 아니 / 무엇 too high,
          무엇 too big): it still counts, but adds one practice, once per visit (4 at most).
          "Skip practice" (Esc) asks "Are you sure?" and goes back to Home without finishing.
          After the last correct try: confetti and "Congratulations!", then (4 s) back to Home. Finished words are
          saved in data/app_progress.json ("Reset finished words" in the camera settings).
    Bonus once all four words are finished (Bonus button in the header, Home only): type your name, then a short dialogue
          (tools/app/bonus_dialogue.json): the partner's line is text, you answer each line in KSL. A wrong
          answer repeats the line (a hint after two misses); "Skip this line" goes on.
Raise your hands above the yellow line, sign, then pause for a moment: that ends a sign.
Keys: Home 1-4 (5 = 이름 after the bonus) pick a word, R start over, N next word; Word P watch the video again, Esc skip practice;
Bonus Esc back to main; S camera settings everywhere; M sound on/off.
Admin mode (Settings, PIN): the bonus stage opens early, and "Skip recognition" (K) in the header counts the current
step as recognised (picked card -> word page, a KSL try -> correct, a bonus part -> done) for live demos.

The GUI owns the camera, the display and the video player; engine.py feeds the left/right corrected camera
keypoints to the pipeline in one worker thread. Answer videos and Korean names: tools/pipeline/sign_guides.json;
word descriptions: tools/app/word_info.json. Camera choice and the left/right fix (좌우 보정) are shared with
live_demo.py (data/camera_settings.json).
"""
import datetime
import json
import math
import os
import random
import sys
import time

from PySide6.QtCore import (QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, QUrl, QVariantAnimation,
                            QEasingCurve)
from PySide6.QtGui import QColor, QFontMetrics, QKeySequence, QPainter, QPainterPath, QPen, QShortcut, QImage
from PySide6.QtWidgets import (QAbstractButton, QApplication, QButtonGroup, QCheckBox, QDialog, QFrame, QHBoxLayout,
                               QLabel, QLayout, QLineEdit, QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QToolButton,
                               QVBoxLayout, QWidget)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import icons  # noqa: E402
import sounds  # noqa: E402
import theme  # noqa: E402
from theme import C, EXTRA_WORDS, WORDS, WORD_BY_KEY, font, qc  # noqa: E402

SHADOW = 14          # room around a Card for its soft shadow
CAMERA_MIN_H = 320   # camera view minimum height (lower inside the bonus chat bubble)
MOTION = not theme.reduced_motion()
GUIDES = os.path.join(ROOT, "tools", "pipeline", "sign_guides.json")
WORD_INFO = os.path.join(HERE, "word_info.json")
STAGE_LANG = {"asl": "ASL", "ksl": "KSL"}
REPS = 3                 # correct KSL tries needed per word on the word page
MAX_REPS = REPS + 1      # with the one extra practice a tip on a correct try adds (see tip_hint)
NEXT_ROUND_MS = 2200     # after a correct try: time to read "Correct!" before the video plays again
TIP_MS = 5000            # the same when the correct try also shows a tip
VIDEO_SOURCE = ("Video source: 국립국어원 한국수어사전 "          # answer videos (word_info.json _video_source wins)
                "(National Institute of Korean Language, Korean Sign Language Dictionary)")


def load_word_texts(guides_path=GUIDES, info_path=WORD_INFO):
    """Korean names come from the pipeline's sign_guides.json (yes = 맞다, as in the original KSL label);
    the description and hands line of the word page from word_info.json. Missing files keep the defaults."""
    global VIDEO_SOURCE
    try:
        with open(guides_path, encoding="utf-8-sig") as f:
            guides = json.load(f)
        for w in WORDS:
            w["ko"] = guides[w["word"]]["korean"]
    except (OSError, KeyError, ValueError) as exc:
        print("sign_guides.json not read, keeping the built-in Korean names:", exc)
    try:
        with open(info_path, encoding="utf-8-sig") as f:
            info = json.load(f)
        VIDEO_SOURCE = info.get("_video_source", VIDEO_SOURCE)
    except (OSError, ValueError) as exc:
        print("word_info.json not read:", exc)
        info = {}
    for w in WORDS + EXTRA_WORDS:
        entry = info.get(w["word"], {})
        w["description"] = entry.get("description", "")
        w["hands"] = entry.get("hands", "")


load_word_texts()

EXTRA_WORDS_KEYS = {w["word"] for w in EXTRA_WORDS}   # learnt without an ASL step (start_guide)
PROGRESS = os.path.join(ROOT, "data", "app_progress.json")   # local to this PC (data/ is not in git)
BONUS_SCRIPT = os.path.join(HERE, "bonus_dialogue.json")
BONUS_NAME_MAX = 12
# Admin mode (Settings): opens the bonus stage without finishing every word. Only the PIN's SHA-256 is kept here.
ADMIN_PIN_SHA256 = "7377a71607a8dabc029ab10e7a6a895b92e87762538b10ce8b10c4c9ddc74448"
ADMIN_PIN_LEN = 4


def admin_pin_ok(pin):
    import hashlib
    import hmac
    return hmac.compare_digest(hashlib.sha256(pin.encode("utf-8")).hexdigest(), ADMIN_PIN_SHA256)
NEXT_LINE_MS = 1600      # bonus: time to read "Correct!" before the partner's next line
NEXT_PART_MS = 900       # bonus: time between two words of the user's line


def load_progress(path=None):
    """{"done": [words practised REPS times], "name": last bonus name, "bonus_done": bonus stage finished once
    (adds 이름 to the home screen)}. Missing or broken file = fresh start."""
    try:
        with open(path or PROGRESS, encoding="utf-8-sig") as f:
            data = json.load(f)
        done = [w for w in data.get("done", []) if w in {x["word"] for x in WORDS + EXTRA_WORDS}]
        return {"done": done, "name": str(data.get("name", ""))[:BONUS_NAME_MAX],
                "bonus_done": data.get("bonus_done") is True}
    except (OSError, ValueError, AttributeError):
        return {"done": [], "name": "", "bonus_done": False}


def save_progress(progress, path=None):
    path = path or PROGRESS
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(progress, f, ensure_ascii=False, indent=2)
    except OSError as exc:
        print("practice progress not saved:", exc)


# Bonus-only composite signs have their own DTW templates; they never accept arbitrary movements.
BONUS_SIGNS = {"what_name": {"ko": "이름 무엇", "en": "what is your name"}}
# Teaching videos for a system line with "teach" (path from the project root, 국립국어원 한국수어사전).
TEACH_VIDEOS = {"name": {"ko": "이름", "en": "name", "video": "data/kr_temp/kr_name.mp4"}}


def sign_ko(sign):
    return WORD_BY_KEY[sign]["ko"] if sign in WORD_BY_KEY else BONUS_SIGNS[sign]["ko"]


def with_iya(name):
    """name + 이야 / 야 (Korean "is it ...?"): 이야 after a final consonant. Latin names: 야 after a vowel letter."""
    last = name.strip()[-1:] or "a"
    if "가" <= last <= "힣":
        return name + ("이야" if (ord(last) - 0xAC00) % 28 else "야")
    return name + ("야" if last.lower() in "aeiouy" else "이야")


def load_bonus_script(name, path=None):
    """bonus_dialogue.json with the names filled in (see its _note):
    {"partner", "lines": [{"who": partner|system|user, "ko", "en", "parts": [{"ko", "sign"}] (user only)}],
     "end": {"ko", "en"}}. A user line whose sign is not a word of the app or BONUS_SIGNS is an error."""
    with open(path or BONUS_SCRIPT, encoding="utf-8-sig") as f:
        data = json.load(f)
    partner = data.get("partner") or "Sora"
    others = [n for n in data.get("other_names", []) if n.strip().lower() != name.strip().lower()] or ["Mina"]
    fill = {"name": name, "partner": partner, "other_name": others[0], "name_iya": with_iya(name),
            "other_name_iya": with_iya(others[0])}
    lines = []
    for n, line in enumerate(data["lines"], 1):
        who = line.get("who", "partner")
        if who not in ("partner", "system", "user"):
            raise ValueError(f"bonus_dialogue.json line {n}: who must be partner, system or user")
        out = {"who": who, "en": line.get("en", "").format(**fill)}
        if who == "user":
            parts = line.get("parts") or []
            if not parts or any(p.get("sign") not in WORD_BY_KEY and p.get("sign") not in BONUS_SIGNS for p in parts):
                raise ValueError(f"bonus_dialogue.json line {n}: every part needs a sign "
                                 f"({', '.join(list(WORD_BY_KEY) + list(BONUS_SIGNS))})")
            out["parts"] = [{"ko": p.get("ko", "").format(**fill), "sign": p["sign"]} for p in parts]
            out["ko"] = " ".join(p["ko"] for p in out["parts"])
        else:
            out["ko"] = line.get("ko", "").format(**fill)
            if line.get("teach"):
                if line["teach"] not in WORD_BY_KEY and line["teach"] not in TEACH_VIDEOS:
                    raise ValueError(f"bonus_dialogue.json line {n}: teach must be a word or a TEACH_VIDEOS key")
                out["teach"] = line["teach"]
        lines.append(out)
    if not any(line["who"] == "user" for line in lines):
        raise ValueError("bonus_dialogue.json has no user line")
    end = data.get("end") or {}
    if isinstance(end, str):
        end = {"ko": end, "en": ""}
    return {"partner": partner, "lines": lines,
            "end": {"ko": end.get("ko", "").format(**fill), "en": end.get("en", "").format(**fill)}}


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


class ElideLabel(QLabel):
    """One-line label that ends in … when it does not fit (full text in the tooltip). Never widens its layout."""

    def __init__(self, px, weight=500, color="ink"):
        super().__init__()
        self.full = ""
        self.setFont(font(px, weight))
        self.setStyleSheet(f"color: {C[color]}; background: transparent;")
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def setText(self, text):
        self.full = text
        self.setToolTip(text)
        self._elide()

    def _elide(self):
        super().setText(self.fontMetrics().elidedText(self.full, Qt.ElideRight, max(0, self.width())))

    def resizeEvent(self, e):
        self._elide()
        super().resizeEvent(e)


class TitleLabel(QLabel):
    """Title that is never cut off: the largest of the font sizes that fits on one line; if none does, the smallest,
    wrapped. Never widens its layout."""

    def __init__(self, sizes, weight=800, color="ink", align=None):
        super().__init__()
        self.sizes, self.weight = sizes, weight
        self.setFont(font(sizes[0], weight))
        self.setStyleSheet(f"color: {C[color]}; background: transparent;")
        self.setWordWrap(True)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        if align is not None:
            self.setAlignment(align)

    def setText(self, text):
        super().setText(text)
        self._fit()

    def _fit(self):
        fits = (px for px in self.sizes
                if QFontMetrics(font(px, self.weight)).horizontalAdvance(self.text()) < self.contentsRect().width())
        px = next(fits, self.sizes[-1])
        if px != self.font().pixelSize():
            self.setFont(font(px, self.weight))

    def resizeEvent(self, e):
        self._fit()
        super().resizeEvent(e)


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
        if self.isEnabled():
            sounds.play("hover")                  # 카드 위에 올리면 작은 "틱"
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


# ---------------------------------------------------------------- step indicator
class StepBar(QWidget):
    """Header progress: 1 ASL -> 2 Watch -> 3 KSL. Done steps get a check, the current one is highlighted."""

    STEPS = ("ASL", "Watch", "KSL")
    INDEX = {"asl": 0, "guide": 1, "preparing": 2, "ksl": 2, "success": 3}

    def __init__(self):
        super().__init__()
        self.current = None          # None = no word picked yet
        self.setFixedHeight(48)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        f = font(15, 700)
        from PySide6.QtGui import QFontMetrics
        fm = QFontMetrics(f)
        self.widths = [fm.horizontalAdvance(s) + 58 for s in self.STEPS]
        self.setFixedWidth(sum(self.widths) + 8 + 18 * (len(self.STEPS) - 1))
        self._name()

    def set_stage(self, stage):
        self.current = self.INDEX.get(stage) if stage else None
        self._name()
        self.update()

    def _name(self):
        if self.current is None:
            text = "Steps: ASL, watch, KSL. Pick a word to start."
        elif self.current >= len(self.STEPS):
            text = "All three steps done"
        else:
            text = f"Step {self.current + 1} of 3: {self.STEPS[self.current]}"
        self.setAccessibleName(text)
        self.setToolTip(text)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#EFEAE1"))
        p.drawRoundedRect(QRectF(self.rect()), 16, 16)
        x = 4
        for i, (name, w) in enumerate(zip(self.STEPS, self.widths)):
            r = QRectF(x, 4, w, self.height() - 8)
            cur, done = i == self.current, self.current is not None and i < self.current
            if cur:
                p.setPen(QPen(qc("line"), 2))
                p.setBrush(qc("surface"))
                p.drawRoundedRect(r, 12, 12)
            dot = QRectF(r.left() + 10, r.center().y() - 13, 26, 26)
            p.setPen(Qt.NoPen)
            p.setBrush(qc("ok") if done else qc("primary") if cur else qc("line"))
            p.drawEllipse(dot)
            if done:
                icons.paint(p, "check", "#FFFFFF", dot.adjusted(5, 5, -5, -5), 3)
            else:
                p.setPen(qc("ink") if cur else qc("muted"))
                p.setFont(font(14, 800))
                p.drawText(dot.adjusted(0, 2, 0, 0), Qt.AlignCenter, str(i + 1))
            p.setPen(qc("ink") if cur or done else qc("muted"))
            p.setFont(font(15, 700))
            p.drawText(r.adjusted(44, 2, -8, 0), Qt.AlignVCenter | Qt.AlignLeft, name)
            x += w
            if i < len(self.STEPS) - 1:                       # small chevron between steps
                icons.paint(p, "arrow-right", C["muted"], QRectF(x + 1, r.center().y() - 8, 16, 16), 2)
                x += 18


# ---------------------------------------------------------------- camera view
class CameraView(QWidget):
    """Rounded camera picture with a dashed start line, a status pill, a get-ready countdown and friendly
    empty / loading states. One instance, moved between the home screen and the word page."""

    def __init__(self, on_retry, on_settings):
        super().__init__()
        self.setMinimumSize(480, CAMERA_MIN_H)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image = None
        self.mode = "searching"          # searching / failed / live
        self.message = ""
        self.status = {}
        self.target = None
        self.stage = "asl"               # pipeline state
        self.answer_hidden = False       # bonus dialogue: the target is the answer, so never name it
        self.ready = False               # recognisers loaded
        self.countdown = None            # whole seconds left while preparing
        self.notice = None               # (title, text): big card over the picture until the next step
        self.notice_size = 1.0
        self.notice_anim = QVariantAnimation(self, startValue=0.6, endValue=1.0, duration=420,
                                             easingCurve=QEasingCurve.OutBack)
        self.notice_anim.valueChanged.connect(self._grow_notice)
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
        if self.mode == "searching" or self.status.get("recording") or (self.target and not self.ready):
            self.update()

    def _grow_notice(self, v):
        self.notice_size = v
        self.update()

    def show_notice(self, title, text):
        self.notice, self.notice_size = (title, text), 1.0
        if MOTION:
            self.notice_anim.start()
        self.update()

    def _paint_notice(self, p, outer):
        title, text = self.notice
        p.save()
        p.fillRect(outer, QColor(31, 27, 46, 120))
        p.translate(outer.center())
        s = self.notice_size * min(1.0, (outer.width() - 24) / 440)
        p.scale(s, s)
        card = QRectF(-220, -100, 440, 200)
        p.setPen(QPen(qc("primary_deep"), 5))
        p.setBrush(qc("primary"))
        p.drawRoundedRect(card, 26, 26)
        icons.paint(p, "star", C["primary_deep"], QRectF(-32, -88, 64, 64), 2, fill="#FFFFFF")
        p.setPen(qc("on_primary"))
        p.setFont(font(38, 800))
        p.drawText(QRectF(-210, -22, 420, 52), Qt.AlignCenter, title)
        p.setFont(font(21, 700))
        p.drawText(QRectF(-210, 38, 420, 36), Qt.AlignCenter, text)
        p.restore()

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

    @staticmethod
    def _fit(img, box):
        s = min(box.width() / img.width(), box.height() / img.height())
        r = QRectF(0, 0, img.width() * s, img.height() * s)
        r.moveCenter(box.center())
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
        img_r = self._fit(self.image, outer)
        p.drawImage(img_r, self.image)

        st = self.status
        signing = self.ready and self.stage in ("asl", "ksl")
        if st.get("line") is not None and signing:                       # start line (only while signing counts)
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

        if st.get("box") is not None and self.ready and self.stage in ("preparing", "ksl"):
            self._paint_box(p, img_r, st["box"])

        if st.get("recording") and signing:
            p.setPen(QPen(qc("rec"), 6))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(outer.adjusted(3, 3, -3, -3), 20, 20)

        if self.countdown is not None:                                   # get-ready countdown before KSL
            p.fillRect(outer, QColor(31, 27, 46, 120))
            c = QRectF(0, 0, 150, 150)
            c.moveCenter(outer.center() - QPointF(0, 16))
            p.setPen(QPen(qc("primary_deep"), 6))
            p.setBrush(qc("primary"))
            p.drawEllipse(c)
            p.setPen(qc("on_primary"))
            p.setFont(font(84, 800))
            p.drawText(c.adjusted(0, 8, 0, 0), Qt.AlignCenter, str(self.countdown))
            p.setPen(QColor("#FFFFFF"))
            p.setFont(font(22, 700))
            p.drawText(QRectF(outer.left(), c.bottom() + 14, outer.width(), 36), Qt.AlignHCenter | Qt.AlignTop,
                       "Get ready to sign in KSL")

        if self.notice is not None:
            self._paint_notice(p, outer)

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

        text, dot = self._pill_text()
        self._pill(p, outer.left() + 18, outer.top() + 18, text, dot)

    @staticmethod
    def _paint_box(p, img_r, box):
        """Where the word has to be signed (이름: the chest box of the form check), with its label above it."""
        x0, y0, x1, y1 = box
        r = QRectF(QPointF(img_r.left() + x0 * img_r.width(), img_r.top() + y0 * img_r.height()),
                   QPointF(img_r.left() + x1 * img_r.width(), img_r.top() + y1 * img_r.height()))
        p.setPen(QPen(qc("primary"), 4))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(r, 14, 14)
        p.setFont(font(14, 700))
        t = "Sign inside this box"
        tw = p.fontMetrics().horizontalAdvance(t) + 24
        x = min(max(r.center().x() - tw / 2, img_r.left() + 8), img_r.right() - tw - 8)
        tag = QRectF(x, max(r.top() - 34, img_r.top() + 8), tw, 28)
        p.setPen(Qt.NoPen)
        p.setBrush(qc("primary"))
        p.drawRoundedRect(tag, 14, 14)
        p.setPen(qc("on_primary"))
        p.drawText(tag, Qt.AlignCenter, t)

    def _pill_text(self, english=False):
        st = self.status
        if not self.target:
            if not self.ready:
                return "Getting ready" + ("." * self.dots if MOTION else "…"), C["muted"]
            if st.get("recording"):
                return "Watching" + ("." * self.dots if MOTION else "…"), C["rec"]
            if st.get("waiting"):
                return "Lower your hands, then go again", C["primary_deep"]
            return "Pick a word, or sign in ASL", C["muted"]
        if not self.ready:
            return "Getting ready" + ("." * self.dots if MOTION else "…"), C["muted"]
        info = WORD_BY_KEY.get(self.target) or {"label": BONUS_SIGNS[self.target]["en"],
                                                    "ko": BONUS_SIGNS[self.target]["ko"]}
        if self.stage == "guide":
            return "Watch the answer video on the right", C["primary_deep"]
        if self.stage == "preparing":
            return "Get ready", C["primary_deep"]
        if self.stage == "success":
            return "Correct!", C["ok"]
        lang = STAGE_LANG.get(self.stage, "")
        word = info["label"] if english or self.stage == "asl" else info["ko"]
        if st.get("recording"):
            return "Watching" + ("." * self.dots if MOTION else "…"), C["rec"]
        if st.get("waiting"):
            return "Lower your hands, then go again", C["primary_deep"]
        if self.answer_hidden:
            return ("Ready: answer in KSL", C["ok"]) if st.get("hands") else \
                ("Show your hands to answer in KSL", C["primary_deep"])
        if not st.get("hands"):
            return f"Show your hands to sign “{word}” in {lang}", C["primary_deep"]
        return f"Ready: sign “{word}” in {lang}", C["ok"]

    def _empty(self, p, r):
        p.setPen(Qt.NoPen)
        size = 72
        ic = QRectF(r.center().x() - size / 2, r.center().y() - 96, size, size)
        p.setBrush(QColor(255, 255, 255, 30))
        p.drawEllipse(ic.adjusted(-18, -18, 18, 18))
        if self.mode == "phone":
            icons.paint(p, "camera", "#FFFFFF", ic, 1.8)
            title = "Waiting for your phone"
            sub = "Open the phone demo link and allow camera access."
        elif self.mode == "searching":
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


# ---------------------------------------------------------------- home: coaching panel (ASL step)
class FeedbackPanel(Card):
    """Home screen, right of the camera: pick -> ready (ASL) -> watching -> result."""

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
        lay.addWidget(label("Choose one of the cards above.\nYou can also press its number key.", 17, 500, "muted",
                            True, Qt.AlignHCenter))
        lay.addStretch(1)
        self.pick = w

        # ready: the word + three steps
        w, lay = self._page()
        lay.addWidget(label("STEP 1 OF 3 · ASL", 14, 700, "muted"))
        self.ready_word = label("", 40, 800)
        self.ready_word.setMinimumHeight(60)
        lay.addWidget(self.ready_word)
        lay.addWidget(label("Sign it in American Sign Language.", 16, 500, "muted", True))
        lay.addSpacing(10)
        for n, text in ((1, "Raise your hands above the yellow line"), (2, "Sign the word"),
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
        lay.addWidget(label("When you finish, hold still for a moment.", 17, 500, "muted", True, Qt.AlignHCenter))
        lay.addSpacing(16)
        self.meter = MeterRow()
        lay.addWidget(self.meter)
        lay.addStretch(1)
        self.watching = w

        # result
        w, lay = self._page()
        lay.addStretch(1)
        self.result_badge = IconBadge(88)
        lay.addWidget(self.result_badge, 0, Qt.AlignHCenter)
        lay.addSpacing(8)
        self.result_title = TitleLabel((30, 24), align=Qt.AlignHCenter)
        lay.addWidget(self.result_title)
        self.result_body = label("", 17, 500, "ink", True, Qt.AlignHCenter)
        lay.addWidget(self.result_body)
        self.result_detail = label("", 14, 500, "muted", True, Qt.AlignHCenter)
        lay.addWidget(self.result_detail)
        lay.addStretch(1)
        self.retry_btn = button("Start over", "secondary", "rotate-ccw", "Start this word again (R)")
        self.retry_btn.clicked.connect(on_retry)
        self.next_btn = button("Next word", "primary", "arrow-right", "Go to the next word (N)")
        self.next_btn.setLayoutDirection(Qt.RightToLeft)            # arrow after the text
        self.next_btn.clicked.connect(on_next)
        self.result_buttons = QWidget()
        row = QHBoxLayout(self.result_buttons)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(12)
        row.addWidget(self.retry_btn, 1)
        row.addWidget(self.next_btn, 1)
        lay.addWidget(self.result_buttons)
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
        self.ready_word.setText(WORD_BY_KEY[word]["label"])
        self.stack.setCurrentWidget(self.ready)

    def show_watching(self, still, elapsed, max_sec):
        self.meter.set(still, elapsed, max_sec)
        if self.stack.currentWidget() is not self.watching:
            self.stack.setCurrentWidget(self.watching)

    def show_result(self, kind, title, body, detail="", buttons=True):
        icon_name, color, bg = RESULT_STYLE[kind]
        self.result_badge.set(icon_name, color, bg)
        self.result_title.setText(title)
        self.result_title.setStyleSheet(f"color: {color if kind != 'unknown' else C['ink']}; background: transparent;")
        self.result_body.setText(body)
        self.result_detail.setText(detail)
        self.result_detail.setVisible(bool(detail))
        self.result_buttons.setVisible(buttons)
        self.stack.setCurrentWidget(self.result)
        if buttons:
            (self.next_btn if kind == "ok" else self.retry_btn).setFocus()


RESULT_STYLE = {"ok": ("check", C["ok"], C["ok_soft"]),
                "almost": ("rotate-ccw", C["almost"], C["almost_soft"]),
                "try": ("rotate-ccw", C["try"], C["try_soft"]),
                "unknown": ("help", C["muted"], C["line"])}


class MeterRow(QWidget):
    """'Hold still' label + bar + signing time, shared by both screens."""

    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        row = QHBoxLayout()
        row.addWidget(label("Hold still", 15, 700, "ink"))
        row.addStretch(1)
        self.state = label("", 15, 700, "ok")
        row.addWidget(self.state)
        lay.addLayout(row)
        self.bar = PauseMeter()
        lay.addWidget(self.bar)
        self.elapsed = label("", 14, 500, "muted")
        lay.addWidget(self.elapsed)

    def set(self, still, elapsed, max_sec):
        self.bar.set(still)
        self.state.setText("Done!" if still >= 1 else "")
        self.elapsed.setText(f"Signing time {elapsed:.1f} s (up to {max_sec:.0f} s)")


# ---------------------------------------------------------------- word page: what to fix (KSL form check)
FIX = {   # code -> (title, sentence); {who} = "Your right hand" / "Both hands", {it} = it / them, {side} = across from {hand}
    "out_of_chest": ("Keep your hands near your chest", "Bring {whose} wrists below your chin and into the chest area."),
    "hand_missing": ("Show {whom}", "Keep {whom} up in the picture while you sign."),
    "both_hands": ("Use both hands", "This sign uses both hands. Raise your {hand} too, like your {other}."),
    "extra_hand": ("Use one hand", "This sign uses only your {other}. Keep your {hand} down."),
    "out_of_box": ("Up to your face", "{who} didn't reach the space between your nose and chin. "
                                            "Bring {it} up in front of your face."),
    "out_of_chest_box": ("At your {side} chest", "Keep your thumb and index finger inside the box on your {side} chest."),
    "too_low": ("A little higher", "{who} {was} lower than in the video. Raise {it} a little."),
    "too_high": ("A little lower", "{who} {was} higher than in the video. Lower {it} a little."),
    "no_wave": ("Wave your finger", "Wave your {hand}'s index finger left and right, two times."),
    "too_small": ("Bigger movement", "Your movement was smaller than in the video. Make it bigger."),
    "too_big": ("Smaller movement", "Your movement was bigger than in the video. Make it smaller."),
    "sweep_short": ("Sweep further", "Sweep your {hand} further along your other arm, toward the wrist."),
    "sweep_far": ("Sweep along your arm", "Bring your {hand} close to your other arm and sweep toward the wrist."),
    "few_waves": ("Wave two times", "Wave your {hand}'s index finger left and right two times."),
    "thumb_inward": ("Turn outward", "Turn {whom} so the thumb points away from your body."),
    "hand_shape": ("Check your hand shape", "{whose} shape looked different. Copy the fingers in the video."),
}


def fix_hints(feedback, tips=False):
    """The pipeline's form check -> [(title, sentence)], most important first (the same fix on both hands once).
    tips: only the advice that never fails a try (blocking False; it is shown with a correct try) instead of the rest.
    The hand shape is neither: it goes with a failed try."""
    merged = {}
    for issue in (feedback or {}).get("issues") or []:
        if (issue.get("blocking") is False and issue["code"] != "hand_shape") != tips:
            continue
        merged.setdefault(issue["code"], []).append(issue["hand"])
    hints = []
    for code, hands in sorted(merged.items(), key=lambda kv: list(FIX).index(kv[0])):
        both = len(hands) == 2
        hand = f"{hands[0]} hand"
        side = "left" if hands[0] == "right" else "right"
        words = {"side": side, "who": "Both hands" if both else f"Your {hand}", "whom": "both hands" if both else f"your {hand}",
                 "whose": "Your hand" if both else f"Your {hand}", "was": "were" if both else "was",
                 "it": "them" if both else "it", "hand": hand,
                 "other": f"{side} hand"}
        title, sentence = FIX[code]
        hints.append((title.format(**words), sentence.format(**words)))
    return hints


def both_hands_hint(r):
    """(title, sentence) when the form check says a two-handed sign was done with one hand, else None."""
    issues = [i for i in ((r.get("feedback") or {}).get("issues") or []) if i["code"] == "both_hands"]
    return fix_hints({"issues": issues})[0] if issues else None


def tip_hint(r):
    """(title, sentence) when a correct try could be better (안녕하세요: no sweep along the arm; 아니, 무엇: too high;
    무엇: too big, waved only once), else None."""
    return next(iter(fix_hints(r.get("feedback"), tips=True)), None)


class RoundStars(QWidget):
    """Word page progress: one star per correct KSL try, REPS in all (MAX_REPS after a tip). The newest star pops in.
    extra: how many of the last stars were added; they carry a +1 until they are earned."""

    def __init__(self, total=REPS):
        super().__init__()
        self.done, self.pop, self.extra = 0, 1.0, 0
        self.set_total(total)
        self.anim = QVariantAnimation(self, startValue=0.4, endValue=1.0, duration=420,
                                      easingCurve=QEasingCurve.OutBack)
        self.anim.valueChanged.connect(self._grow)
        self.set(0)

    def set_total(self, total, extra=0):
        self.total, self.extra = total, extra
        self.setFixedSize(26 + total * 38 + 70, 48)
        self.set(0) if hasattr(self, "anim") else None

    def _grow(self, v):
        self.pop = v
        self.update()

    def set(self, done):
        grew = done > self.done
        self.done = done
        text = f"{done} of {self.total} correct"
        self.setAccessibleName(text)
        self.setToolTip(text)
        if grew and MOTION:
            self.anim.start()
        else:
            self.pop = 1.0
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#EFEAE1"))
        p.drawRoundedRect(QRectF(self.rect()), 16, 16)
        for i in range(self.total):
            c = QPointF(14 + 19 + i * 38, self.height() / 2)
            size = 30 * (self.pop if i == self.done - 1 else 1.0)
            r = QRectF(c.x() - size / 2, c.y() - size / 2, size, size)
            if i < self.done:
                icons.paint(p, "star", C["primary_deep"], r, 2, fill=C["primary"])
            elif i >= self.total - self.extra:
                icons.paint(p, "star", C["primary_deep"], r.adjusted(-3, -3, 3, 3), 2, fill="#FFFFFF")
                p.setPen(qc("almost"))
                p.setFont(font(12, 800))
                p.drawText(r.adjusted(-4, 3, 2, 3), Qt.AlignCenter, "+1")
            else:
                icons.paint(p, "star", C["muted"], r, 2)
        p.setPen(qc("ink"))
        p.setFont(font(16, 800))
        p.drawText(QRectF(14 + self.total * 38 + 6, 0, 60, self.height()), Qt.AlignVCenter | Qt.AlignLeft,
                   f"{self.done} / {self.total}")


# ---------------------------------------------------------------- word page: feedback row (KSL step)
class CoachBar(Card):
    """Word page, under the camera: what to do now and how the KSL sign went. One row: badge, text, buttons."""

    def __init__(self, on_skip, on_again):
        super().__init__(pad=18)
        self.round, self.total = 1, REPS   # which of the correct tries we are working on, of how many
        self.setFixedHeight(2 * SHADOW + 2 * 18 + 4 + 128)
        row = QHBoxLayout()
        row.setSpacing(18)
        self.body.addLayout(row)

        self.badge = IconBadge(72)
        row.addWidget(self.badge, 0, Qt.AlignVCenter)
        self.count = label("", 40, 800, "on_primary", align=Qt.AlignCenter)       # countdown circle
        self.count.setFixedSize(72, 72)
        self.count.setStyleSheet(f"background: {C['primary']}; color: {C['on_primary']}; border-radius: 36px;"
                                 f" border: 3px solid {C['primary_deep']};")
        row.addWidget(self.count, 0, Qt.AlignVCenter)

        col = QVBoxLayout()
        col.setSpacing(2)
        col.addStretch(1)
        self.kicker = label("", 13, 700, "muted")
        col.addWidget(self.kicker)
        self.title = TitleLabel((24, 21, 18))           # the bar has no room for a second title line
        col.addWidget(self.title)
        self.text = label("", 16, 500, "ink", True)
        col.addWidget(self.text)
        self.detail = ElideLabel(13, 500, "muted")      # one line, so the fix text keeps its two lines
        col.addWidget(self.detail)
        self.meter = MeterRow()
        col.addWidget(self.meter)
        col.addStretch(1)
        row.addLayout(col, 1)

        self.skip_btn = button("Skip video (developer)", "secondary", "arrow-right",
                               "Developer option while the answer video is missing: go on to the KSL step")
        self.skip_btn.setLayoutDirection(Qt.RightToLeft)
        self.skip_btn.clicked.connect(on_skip)
        self.again_btn = button("Watch again", "secondary", "play", "Watch the answer video again, then try (P)")
        self.again_btn.clicked.connect(on_again)
        for b in (self.skip_btn, self.again_btn):
            row.addWidget(b, 0, Qt.AlignVCenter)

    def _kicker(self, step):
        return f"ROUND {min(self.round, self.total)} OF {self.total} · {step}"

    def _set(self, kicker, title, text, detail="", badge=None, count=None, meter=False, buttons=()):
        self.kicker.setText(kicker)
        self.title.setText(title)
        self.title.setStyleSheet(f"color: {C['ink']}; background: transparent;")
        self.text.setText(text)
        self.detail.setText(detail)
        self.detail.setVisible(bool(detail))
        self.meter.setVisible(meter)
        self.text.setVisible(bool(text))
        if badge:
            self.badge.set(*badge)
        self.badge.setVisible(count is None)
        self.count.setVisible(count is not None)
        if count is not None:
            self.count.setText(str(count))
        for name, b in (("skip", self.skip_btn), ("again", self.again_btn)):
            if name not in buttons and b.hasFocus():
                self.window().setFocus()          # else Qt hands the focus (and its ring) to the next control
            b.setVisible(name in buttons)

    def show_guide(self, word, state):
        """state: "playing", "missing" (no video registered yet) or "failed" (could not play it)."""
        ko = WORD_BY_KEY[word]["ko"]
        if state == "playing":
            self._set(self._kicker("WATCH"), "Watch the answer video",
                      f"The video of “{ko}” is playing on the right. Your turn starts when it ends.",
                      badge=("video", C["ok"], C["ok_soft"]))
        elif state == "missing":
            self._set(self._kicker("WATCH"), "No answer video yet",
                      "The dictionary video for this word isn't added yet.",
                      badge=("info", C["almost"], C["almost_soft"]), buttons=("skip",))
            self.skip_btn.setFocus()
        else:
            self._set(self._kicker("WATCH"), "The video couldn't be played",
                      "Press “Play again” under the video, or skip it for now.",
                      badge=("camera-off", C["try"], C["try_soft"]), buttons=("skip",))
            self.skip_btn.setFocus()

    def show_prepare(self, word, seconds):
        self._set(self._kicker("GET READY"), "Get ready",
                  f"Copy “{WORD_BY_KEY[word]['ko']}” in KSL when the count ends.", count=seconds)

    def show_ready(self, word):
        self._set(self._kicker("YOUR TURN"), f"Now sign “{WORD_BY_KEY[word]['ko']}” in KSL",
                  "Raise your hands above the yellow line, copy the video, then pause for a moment.",
                  badge=("hand", C["almost"], C["almost_soft"]))

    def show_watching(self, still, elapsed, max_sec):
        if not self.meter.isVisible():
            self._set(self._kicker("YOUR TURN"), "I'm watching", "", badge=("hand", C["rec"], C["try_soft"]),
                      meter=True)
        self.meter.set(still, elapsed, max_sec)

    def is_watching(self):
        return self.meter.isVisible()

    def show_result(self, kind, title, text, detail="", buttons=()):
        icon_name, color, bg = RESULT_STYLE[kind]
        self._set(self._kicker("RESULT"), title, text, detail, badge=(icon_name, color, bg), buttons=buttons)
        self.title.setStyleSheet(f"color: {color if kind != 'unknown' else C['ink']}; background: transparent;")


# ---------------------------------------------------------------- word page: answer video
class VideoView(QWidget):
    """Rounded video area. Shows the current frame, or a friendly empty state (no video yet / could not play)."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(170)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.frame = None
        self.state = "missing"           # missing / failed / ready
        self.setAccessibleName("Answer video")

    def set_frame(self, img):
        self.frame = img
        self.state = "ready"
        self.update()

    def set_state(self, state):
        self.state = state
        if state != "ready":
            self.frame = None
        self.update()

    @staticmethod
    def _fit_height(img, box):
        """Top and bottom of the video touch the box; the sides may be cut (the signer stands in the middle)."""
        s = box.height() / img.height()
        r = QRectF(0, 0, img.width() * s, box.height())
        r.moveCenter(box.center())
        return r

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        path = QPainterPath()
        path.addRoundedRect(r, 18, 18)
        p.setClipPath(path)
        p.fillRect(r, qc("camera_bg"))
        if self.frame is not None:
            p.drawImage(self._fit_height(self.frame, r), self.frame)
            return
        missing = self.state == "missing"
        ic = QRectF(r.center().x() - 22, r.center().y() - 44, 44, 44)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, 30))
        p.drawEllipse(ic.adjusted(-12, -12, 12, 12))
        icons.paint(p, "video" if missing else "camera-off", "#FFFFFF", ic, 1.8)
        p.setPen(QColor("#FFFFFF"))
        p.setFont(font(17, 700))
        p.drawText(QRectF(r.left(), ic.bottom() + 18, r.width(), 26), Qt.AlignHCenter | Qt.AlignTop,
                   "Video coming soon" if missing else "The video couldn't be played")
        p.setPen(QColor(255, 255, 255, 215))
        p.setFont(font(14, 500))
        p.drawText(QRectF(r.left() + 16, ic.bottom() + 46, r.width() - 32, 40), Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap,
                   "The Korean Sign Language Dictionary video will go here." if missing else "Try “Play again”.")


class AnswerCard(Card):
    """Word page, right column: about the word (top) and the answer video (bottom)."""

    def __init__(self, on_replay):
        super().__init__(pad=22)
        self.setFixedWidth(400)
        lay = self.body
        lay.setSpacing(6)
        lay.addWidget(label("ABOUT THIS WORD", 13, 700, "muted"))
        head = QHBoxLayout()
        head.setSpacing(10)
        self.ko = label("", 36, 800)
        head.addWidget(self.ko)
        self.en = label("", 15, 700, align=Qt.AlignCenter)
        self.en.setFixedHeight(30)
        head.addWidget(self.en, 0, Qt.AlignVCenter)
        head.addStretch(1)
        lay.addLayout(head)
        self.desc = label("", 16, 500, "ink", True)
        lay.addWidget(self.desc)
        self.hands = label("", 14, 600, "muted")
        lay.addWidget(self.hands)
        lay.addSpacing(10)
        line = QFrame()
        line.setFixedHeight(2)
        line.setStyleSheet(f"background: {C['line']}; border: none;")
        lay.addWidget(line)
        lay.addSpacing(10)
        lay.addWidget(label("ANSWER VIDEO", 13, 700, "muted"))
        self.video = VideoView()
        lay.addWidget(self.video, 1)
        self.source = label(VIDEO_SOURCE, 12, 500, "muted", True)
        lay.addWidget(self.source)
        self.replay_btn = button("Play again", "secondary", "rotate-ccw", "Play the answer video again (P)")
        self.replay_btn.clicked.connect(on_replay)
        lay.addWidget(self.replay_btn)

    def set_word(self, word, video_available):
        info = WORD_BY_KEY[word]
        self.ko.setText(info["ko"])
        self.en.setText(f"  {info['label']}  ")
        self.en.setStyleSheet(f"background: {info['fill']}; color: {info['text']}; border-radius: 15px;"
                              f" border: 2px solid {info['edge']};")
        self.desc.setText(info.get("description") or "")
        self.desc.setVisible(bool(info.get("description")))
        self.hands.setText(f"Hands: {info['hands']}" if info.get("hands") else "")
        self.hands.setVisible(bool(info.get("hands")))
        self.video.set_state("ready" if video_available else "missing")
        self.source.setVisible(video_available)
        self.replay_btn.setVisible(video_available)


class WordPage(QWidget):
    """Second screen, one per word: camera + feedback on the left, about the word + answer video on the right."""

    def __init__(self, on_skip_practice, on_replay, on_skip_video):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(16)
        top.addSpacing(SHADOW)
        self.title = label("", 28, 800)
        top.addWidget(self.title)
        top.addStretch(1)
        self.goal = label("", 16, 700, "muted")
        top.addWidget(self.goal)
        self.stars = RoundStars()
        top.addWidget(self.stars)
        skip = button("Skip practice", "secondary", "skip-forward", "Stop practising this word (Esc)")
        skip.setLayoutDirection(Qt.RightToLeft)
        skip.clicked.connect(on_skip_practice)
        top.addWidget(skip)
        top.addSpacing(SHADOW)
        lay.addLayout(top)

        content = QHBoxLayout()
        content.setSpacing(8)
        left = QVBoxLayout()
        left.setSpacing(0)
        self.cam_card = Card(pad=0)
        self.cam_card.body.setContentsMargins(SHADOW + 10, SHADOW + 8, SHADOW + 10, SHADOW + 12)
        left.addWidget(self.cam_card, 1)
        self.coach = CoachBar(on_skip_video, on_replay)
        left.addWidget(self.coach)
        content.addLayout(left, 1)
        self.answer = AnswerCard(on_replay)
        content.addWidget(self.answer)
        lay.addLayout(content, 1)
        self.set_total(REPS)

    def set_total(self, total):
        """How many correct tries this visit needs (the stars start again from empty)."""
        extra = total - REPS
        self.goal.setText(f"Sign it correctly {total} times" + (f" (+{extra} added)" if extra else ""))
        self.goal.setStyleSheet(f"color: {C['almost' if extra else 'muted']}; background: transparent;")
        self.stars.set_total(total, extra)
        self.coach.total = total

    def set_word(self, word, video_available):
        info = WORD_BY_KEY[word]
        self.title.setText(f"{info['label']} · {info['ko']}")
        self.answer.set_word(word, video_available)


# ---------------------------------------------------------------- popups over the main window
class Popup(QDialog):
    """Modal layer over the whole main window: dims it and shows a clay card in the middle. Esc = reject."""

    def __init__(self, win, width=560):
        super().__init__(win, Qt.Dialog | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setModal(True)
        self.setGeometry(QRect(win.mapToGlobal(QPoint(0, 0)), win.size()))
        outer = QVBoxLayout(self)
        self.card = Card(pad=28)
        self.card.setFixedWidth(width)
        outer.addWidget(self.card, 0, Qt.AlignCenter)
        self.body = self.card.body
        self.body.setSpacing(10)

    def paintEvent(self, _):
        QPainter(self).fillRect(self.rect(), QColor(31, 27, 46, 128))


class ConfirmSkip(Popup):
    """'Skip practice': are you sure? Accepted = skip (back to the main screen)."""

    def __init__(self, win, word, reps, total=REPS):
        super().__init__(win, 580)
        self.setWindowTitle("Skip practice?")
        head = QHBoxLayout()
        head.setSpacing(16)
        badge = IconBadge(64)
        badge.set("help", C["almost"], C["almost_soft"])
        head.addWidget(badge)
        head.addWidget(label("Are you sure?", 30, 800), 1)
        self.body.addLayout(head)
        ko = WORD_BY_KEY[word]["ko"]
        self.body.addWidget(label(f"You have signed “{ko}” correctly {reps} of {total} times. "
                                  "If you skip now, you'll go back to the main screen.", 17, 500, "ink", True))
        self.body.addSpacing(8)
        row = QHBoxLayout()
        row.setSpacing(12)
        row.addStretch(1)
        skip = button("Skip", "secondary", "skip-forward")
        skip.setLayoutDirection(Qt.RightToLeft)
        skip.clicked.connect(self.accept)
        row.addWidget(skip)
        keep = button("Keep practising", "primary")
        keep.setDefault(True)                      # Enter keeps practising; Esc too (reject)
        keep.clicked.connect(self.reject)
        row.addWidget(keep)
        self.body.addLayout(row)
        QTimer.singleShot(0, keep.setFocus)


class ConfirmRecognized(Popup):
    """Unprompted ASL on home: confirm the word before entering the existing KSL flow."""

    def __init__(self, win, word):
        super().__init__(win, 580)
        self.setWindowTitle("Did I get that right?")
        head = QHBoxLayout()
        head.setSpacing(16)
        badge = IconBadge(64)
        badge.set("help", C["almost"], C["almost_soft"])
        head.addWidget(badge)
        head.addWidget(label("Did I get that right?", 30, 800), 1)
        self.body.addLayout(head)
        name = WORD_BY_KEY[word]["label"]
        self.body.addWidget(label(f'Did you sign “{name}” in ASL?', 24, 700, wrap=True))
        self.body.addWidget(label("If that's right, let's learn the Korean sign for this word.",
                                  17, 500, "muted", True))
        self.body.addSpacing(8)
        row = QHBoxLayout()
        row.setSpacing(12)
        retry = button("No, try again", "secondary")
        retry.clicked.connect(self.reject)
        row.addWidget(retry)
        confirm = button("Yes, that's right", "primary")
        confirm.clicked.connect(self.accept)
        confirm.setDefault(True)
        row.addWidget(confirm)
        self.body.addLayout(row)
        QTimer.singleShot(0, confirm.setFocus)


class Confetti(QWidget):
    """Paper confetti falling over its parent; decorative, clicks pass through. Still picture without animation."""

    COLORS = (C["primary"], C["ok"], C["try"], "#2563EB", "#7C3AED", "#0D9488", "#E8435E")

    def __init__(self, parent, count=150):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setGeometry(parent.rect())
        w, h = max(1, parent.width()), max(1, parent.height())
        rnd = random.Random()
        self.bits = [{"x": rnd.uniform(0, w), "y": rnd.uniform(-h * 0.7, -10) if MOTION else rnd.uniform(0, h),
                      "vx": rnd.uniform(-70, 70), "vy": rnd.uniform(60, 200), "rot": rnd.uniform(0, 360),
                      "vr": rnd.uniform(-300, 300), "size": rnd.uniform(8, 15), "phase": rnd.uniform(0, 6.3),
                      "color": QColor(rnd.choice(self.COLORS)), "round": rnd.random() < 0.3} for _ in range(count)]
        self.last = time.monotonic()
        self.timer = QTimer(self, interval=16, timeout=self._step)
        if MOTION:
            self.timer.start()

    def _step(self):
        now = time.monotonic()
        dt, self.last = min(0.05, now - self.last), now
        for b in self.bits:
            b["vy"] = min(b["vy"] + 260 * dt, 340)                            # gravity, then paper drag
            b["x"] += (b["vx"] + 40 * math.sin(b["phase"] + now * 3)) * dt
            b["y"] += b["vy"] * dt
            b["rot"] += b["vr"] * dt
        if all(b["y"] > self.height() + 20 for b in self.bits):
            self.timer.stop()
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        for b in self.bits:
            p.save()
            p.translate(b["x"], b["y"])
            p.rotate(b["rot"])
            p.setBrush(b["color"])
            s = b["size"]
            if b["round"]:
                p.drawEllipse(QRectF(-s / 3, -s / 3, s / 1.5, s / 1.5))
            else:
                p.scale(1, max(0.2, abs(math.cos(math.radians(b["rot"] * 2)))))   # flutter
                p.drawRect(QRectF(-s / 2, -s / 4, s, s / 2))
            p.restore()


class Celebration(Popup):
    """Confetti and congratulations; closes itself after `seconds` (or the button / Esc). The caller then goes on
    (after a word: back to the main screen; after the bonus dialogue: the same)."""

    def __init__(self, win, text, seconds=4, title="Congratulations!", go="Back to main"):
        super().__init__(win, 600)
        self.setWindowTitle(title)
        self.left = seconds
        badge = IconBadge(88)
        badge.set("star", C["primary_deep"], C["almost_soft"])
        self.body.addWidget(badge, 0, Qt.AlignHCenter)
        self.body.addWidget(label(title, 36, 800, align=Qt.AlignHCenter))
        self.body.addWidget(label(text, 19, 600, "ink", True, Qt.AlignHCenter))
        self.note = label("", 15, 500, "muted", align=Qt.AlignHCenter)
        self.body.addWidget(self.note)
        btn = button(go, "primary", "home")
        btn.setDefault(True)
        btn.clicked.connect(self.accept)
        self.body.addWidget(btn, 0, Qt.AlignHCenter)
        self.confetti = Confetti(self)
        self.confetti.raise_()
        self._tick()
        self.timer = QTimer(self, interval=1000, timeout=self._tick)
        self.timer.start()
        QTimer.singleShot(0, btn.setFocus)

    def _tick(self):
        if self.left <= 0:
            self.timer.stop()
            self.accept()
            return
        self.note.setText(f"Back to the main screen in {self.left} s.")
        self.left -= 1

    def reject(self):          # Esc also goes on (there is nothing to cancel)
        self.accept()


class BonusUnlocked(Popup):
    """All words done: offer the bonus stage now. Accepted = start it."""

    def __init__(self, win):
        super().__init__(win, 600)
        self.setWindowTitle("Bonus stage unlocked")
        badge = IconBadge(88)
        badge.set("gift", C["primary_deep"], C["almost_soft"])
        self.body.addWidget(badge, 0, Qt.AlignHCenter)
        self.body.addWidget(label("Bonus stage unlocked!", 34, 800, align=Qt.AlignHCenter))
        self.body.addWidget(label(f"You practised all {len(WORDS)} words. Now have a short conversation: "
                                  "read what your partner says and answer in KSL.", 18, 500, "ink", True,
                                  Qt.AlignHCenter))
        self.body.addSpacing(8)
        row = QHBoxLayout()
        row.setSpacing(12)
        row.addStretch(1)
        later = button("Later", "secondary")
        later.clicked.connect(self.reject)
        row.addWidget(later)
        go = button("Start the bonus stage", "primary", "arrow-right")
        go.setLayoutDirection(Qt.RightToLeft)
        go.setDefault(True)
        go.clicked.connect(self.accept)
        row.addWidget(go)
        row.addStretch(1)
        self.body.addLayout(row)
        QTimer.singleShot(0, go.setFocus)


class NameDialog(Popup):
    """Bonus stage, first step: the user's name (used in the dialogue). Accepted -> self.name."""

    def __init__(self, win, name=""):
        super().__init__(win, 560)
        self.setWindowTitle("What's your name?")
        head = QHBoxLayout()
        head.setSpacing(16)
        badge = IconBadge(64)
        badge.set("message-circle", C["ok"], C["ok_soft"])
        head.addWidget(badge)
        head.addWidget(label("What's your name?", 30, 800), 1)
        self.body.addLayout(head)
        self.body.addWidget(label("Your partner will use it in the conversation.", 17, 500, "muted", True))
        self.edit = QLineEdit(name)
        self.edit.setMaxLength(BONUS_NAME_MAX)
        self.edit.setPlaceholderText("Your name")
        self.edit.setAccessibleName("Your name")
        self.edit.setFont(font(22, 700))
        self.edit.setMinimumHeight(56)
        self.edit.setStyleSheet(f"QLineEdit {{ background: {C['surface_alt']}; color: {C['ink']};"
                                f" border: 2px solid {C['line']}; border-radius: 16px; padding: 4px 16px; }}"
                                f" QLineEdit:focus {{ border-color: {C['primary_deep']}; }}")
        self.body.addWidget(self.edit)
        self.body.addSpacing(8)
        row = QHBoxLayout()
        row.setSpacing(12)
        row.addStretch(1)
        back = button("Not now", "secondary")
        back.clicked.connect(self.reject)
        row.addWidget(back)
        self.go = button("Start", "primary", "arrow-right")
        self.go.setLayoutDirection(Qt.RightToLeft)
        self.go.setDefault(True)
        self.go.clicked.connect(self.accept)
        row.addWidget(self.go)
        self.body.addLayout(row)
        self.edit.textChanged.connect(lambda t: self.go.setEnabled(bool(t.strip())))
        self.edit.returnPressed.connect(self.accept)
        self.go.setEnabled(bool(name.strip()))
        QTimer.singleShot(0, self.edit.setFocus)

    def accept(self):
        self.name = self.edit.text().strip()
        if self.name:
            super().accept()


class AdminPinDialog(QDialog):
    """Settings -> Admin mode: a 4-digit PIN (shown as dots). Accepted only with the right PIN."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Admin mode")
        self.setModal(True)
        self.setMinimumWidth(420)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 24)
        lay.setSpacing(10)
        lay.addWidget(label("Admin mode", 26, 800))
        lay.addWidget(label(f"Enter the {ADMIN_PIN_LEN}-digit password.", 16, 500, "muted", True))
        self.edit = QLineEdit()
        self.edit.setEchoMode(QLineEdit.Password)
        self.edit.setMaxLength(ADMIN_PIN_LEN)
        self.edit.setAlignment(Qt.AlignCenter)
        self.edit.setAccessibleName("Admin password")
        self.edit.setFont(font(26, 800))
        self.edit.setMinimumHeight(60)
        self.edit.setStyleSheet(f"QLineEdit {{ background: {C['surface_alt']}; color: {C['ink']};"
                                f" border: 2px solid {C['line']}; border-radius: 16px; letter-spacing: 8px; }}"
                                f" QLineEdit:focus {{ border-color: {C['primary_deep']}; }}")
        lay.addWidget(self.edit)
        self.error = label("", 14, 700, "try")
        self.error.setVisible(False)
        lay.addWidget(self.error)
        row = QHBoxLayout()
        row.addStretch(1)
        cancel = button("Cancel", "secondary")
        cancel.clicked.connect(self.reject)
        row.addWidget(cancel)
        self.go = button("Unlock", "primary", "lock")
        self.go.setDefault(True)
        self.go.setEnabled(False)
        self.go.clicked.connect(self.accept)
        row.addWidget(self.go)
        lay.addLayout(row)
        self.edit.textChanged.connect(self._typed)
        self.edit.returnPressed.connect(self.accept)
        QTimer.singleShot(0, self.edit.setFocus)

    def _typed(self, text):
        digits = "".join(c for c in text if c.isdigit())
        if digits != text:                        # digits only
            self.edit.setText(digits)
            return
        if digits:                                # keep "Wrong password" until the next digit is typed
            self.error.setVisible(False)
        self.go.setEnabled(len(digits) == ADMIN_PIN_LEN)

    def accept(self):
        if len(self.edit.text()) != ADMIN_PIN_LEN:
            return
        if admin_pin_ok(self.edit.text()):
            super().accept()
            return
        self.error.setText("Wrong password. Try again.")
        self.error.setVisible(True)
        self.edit.clear()
        self.edit.setFocus()


# ---------------------------------------------------------------- bonus stage
class BonusButton(QPushButton):
    """Header, on the home screen: the bonus stage. Locked (lock, "Bonus 3/4") until every word is practised REPS
    times; a click then only says how to unlock it. Unlocked: the yellow "Bonus stage" button."""

    def __init__(self, on_click):
        super().__init__()
        self.setCursor(Qt.PointingHandCursor)
        self.setIconSize(QSize(20, 20))
        self.setMinimumHeight(48)
        self.clicked.connect(on_click)
        self.unlocked = False

    def set_progress(self, done, total, admin=False):
        self.unlocked = admin or done >= total
        if self.unlocked:
            self.setText("Bonus stage")
            self.setIcon(icons.icon("gift", C["ink"], 20))
            tip = "A short conversation: answer your partner in KSL" + (" (open in admin mode)" if admin else "")
        else:
            self.setText(f"Bonus {done}/{total}")
            self.setIcon(icons.icon("lock", C["muted"], 20))
            tip = f"Practise every word {REPS} times to unlock the bonus stage ({done} of {total} done)"
        self.setToolTip(tip)
        self.setAccessibleName(f"{self.text()}. {tip}")
        self.setProperty("kind", "primary" if self.unlocked else "secondary")
        self.style().unpolish(self)
        self.style().polish(self)


def parts_html(parts, done, current=True, pending="#9A94A8"):
    """A user line as rich text: signed parts black, the rest grey; the part being signed now is underlined."""
    import html
    out = []
    for i, p in enumerate(parts):
        colour = C["ink"] if i < done else pending
        deco = "text-decoration: underline;" if current and i == done else ""
        out.append(f'<span style="color:{colour};{deco}">{html.escape(p["ko"])}</span>')
    return " ".join(out)


class Avatar(QWidget):
    """Round-cornered profile picture, drawn in code. kind "partner" = Monolingo, a purple bird mascot on a
    sunny yellow tile (an original character); kind "user" = a friendly head-and-shoulders on purple."""

    def __init__(self, kind, size=52, tooltip=""):
        super().__init__()
        self.kind = kind
        self.setFixedSize(size, size)
        if tooltip:
            self.setToolTip(tooltip)
            self.setAccessibleName(tooltip)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        paint_avatar(p, self.kind, QRectF(self.rect()))


def paint_avatar(p, kind, r):
    s = r.width()
    x0, y0 = r.left(), r.top()
    P = lambda fx, fy: QPointF(x0 + fx * s, y0 + fy * s)          # noqa: E731
    R = lambda fx, fy, fw, fh: QRectF(x0 + fx * s, y0 + fy * s, fw * s, fh * s)   # noqa: E731
    tile = QPainterPath()
    tile.addRoundedRect(r, s * 0.26, s * 0.26)
    p.setClipPath(tile)
    p.setPen(Qt.NoPen)
    if kind == "partner":
        p.fillRect(r, QColor("#FFC93C"))
        purple, light = QColor("#7C3AED"), QColor("#A78BFA")
        p.setBrush(purple)                                      # round body / head
        p.drawEllipse(R(0.10, 0.22, 0.80, 0.86))
        tuft = QPainterPath(P(0.50, 0.25))                     # one curled tuft on top
        tuft.cubicTo(P(0.44, 0.06), P(0.62, 0.02), P(0.62, 0.13))
        tuft.cubicTo(P(0.62, 0.20), P(0.54, 0.20), P(0.56, 0.14))
        p.setPen(QPen(purple, s * 0.07, Qt.SolidLine, Qt.RoundCap))
        p.setBrush(Qt.NoBrush)
        p.drawPath(tuft)
        p.setPen(Qt.NoPen)
        p.setBrush(light)                                       # belly
        p.drawEllipse(R(0.26, 0.70, 0.48, 0.40))
        for cx in (0.34, 0.66):                                 # eyes: white, dark pupil, highlight
            p.setBrush(QColor("#FFFFFF"))
            p.drawEllipse(P(cx, 0.48), s * 0.15, s * 0.16)
            p.setBrush(QColor("#2E2640"))
            p.drawEllipse(P(cx + 0.02, 0.50), s * 0.075, s * 0.09)
            p.setBrush(QColor("#FFFFFF"))
            p.drawEllipse(P(cx + 0.045, 0.465), s * 0.028, s * 0.028)
        p.setBrush(QColor("#FF8FB1"))                           # cheeks
        p.drawEllipse(P(0.20, 0.64), s * 0.06, s * 0.035)
        p.drawEllipse(P(0.80, 0.64), s * 0.06, s * 0.035)
        beak = QPainterPath(P(0.43, 0.61))                     # small round beak
        beak.quadTo(P(0.50, 0.56), P(0.57, 0.61))
        beak.quadTo(P(0.50, 0.74), P(0.43, 0.61))
        p.setBrush(QColor("#FFB22C"))
        p.drawPath(beak)
    else:
        p.fillRect(r, QColor("#7C3AED"))
        p.setBrush(QColor("#FFD66B"))
        p.drawEllipse(R(0.17, 0.70, 0.66, 0.60))               # shoulders
        p.drawEllipse(R(0.30, 0.20, 0.40, 0.42))               # head
        p.setBrush(QColor("#5B21B6"))
        p.drawEllipse(P(0.43, 0.40), s * 0.025, s * 0.035)      # eyes
        p.drawEllipse(P(0.57, 0.40), s * 0.025, s * 0.035)
        p.setPen(QPen(QColor("#5B21B6"), s * 0.025, Qt.SolidLine, Qt.RoundCap))
        p.setBrush(Qt.NoBrush)
        p.drawArc(R(0.43, 0.43, 0.14, 0.09), 200 * 16, 140 * 16)   # smile


class ChatBubble(QWidget):
    """One line of the bonus dialogue, Korean on top and English under it (partner on the left, the user on the
    right, a system tip in the middle as plain text). A user line is built from parts (set_done: black when signed)."""

    MAX_WIDTH = 460

    def __init__(self, who, ko, en="", mine=False, kind=None, parts=None):
        super().__init__()
        self.parts, self.done, self.mine = parts, 0, mine
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        system = kind == "system"
        align = Qt.AlignHCenter if system else Qt.AlignRight if mine else Qt.AlignLeft
        if who:
            lay.addWidget(label(who, 13, 700, "muted"), 0, align)
        self.frame = QFrame()
        self.frame.setObjectName("Bubble")
        inner = QVBoxLayout(self.frame)
        pad_x, pad_y = (4, 2) if system else (18, 12)
        inner.setContentsMargins(pad_x, pad_y, pad_x, pad_y)
        inner.setSpacing(2)
        self.ko = label(ko, 17 if system else 20, 700, "muted" if system else "ink")
        self.en = label(en, 14, 500, "muted") if en else None
        # Fixed sizes from the text itself: a QLabel in a scroll area would be squeezed (and cut) otherwise.
        extra = 2 * pad_x + 2 * 2 + 12
        fk = QFontMetrics(self.ko.font())
        fe = QFontMetrics(self.en.font()) if self.en else None
        width = min(max(fk.horizontalAdvance(ko), fe.horizontalAdvance(en) if fe else 0) + extra, self.MAX_WIDTH)
        height = 2 * pad_y + 2 * 2
        for lab, fm, text in ((self.ko, fk, ko), (self.en, fe, en)):
            if lab is None:
                continue
            lab.setWordWrap(True)
            if system:
                lab.setAlignment(Qt.AlignHCenter)
            h = fm.boundingRect(QRect(0, 0, width - extra, 10000), Qt.TextWordWrap, text).height() + 2
            lab.setFixedSize(width - extra + 12, h)
            inner.addWidget(lab)
            height += h + inner.spacing()
        self.frame.setFixedSize(width, height + 2)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        lay.addWidget(self.frame, 0, align)
        self.set_kind(kind)
        if parts:
            self.ko.setTextFormat(Qt.RichText)
            self.set_done(0)

    def set_kind(self, kind):
        if kind == "system":
            self.frame.setStyleSheet("QFrame#Bubble { background: transparent; border: none; }")
            return
        bg, edge = ((C["ok_soft"], C["ok"]) if kind == "ok" else (C["line"], C["line"]) if kind == "skip"
                    else (C["primary"], C["primary_deep"]) if self.mine else (C["surface"], C["line"]))
        self.frame.setStyleSheet(f"QFrame#Bubble {{ background: {bg}; border: 2px solid {edge}; border-radius: 20px; }}")

    def set_done(self, n, current=True):
        self.done = n
        self.ko.setText(parts_html(self.parts, n, current))

    def part_texts(self):
        """[(text, signed?)] for tests and screen readers."""
        return [(p["ko"], i < self.done) for i, p in enumerate(self.parts or [])]


class TeachCard(QWidget):
    """Bonus stage, a system step: the video that teaches a new word (or "Video coming soon" until it exists)."""

    def __init__(self, sign):
        super().__init__()
        info = TEACH_VIDEOS.get(sign) or {"ko": WORD_BY_KEY[sign]["ko"], "en": WORD_BY_KEY[sign]["label"]}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(label(f"새 단어 · New word:  {info['ko']}  ({info['en']})", 15, 700, "ink"), 0, Qt.AlignHCenter)
        self.video = VideoView()
        self.video.setFixedSize(440, 248)
        self.video.setAccessibleName(f"Video that teaches {info['en']}")
        lay.addWidget(self.video, 0, Qt.AlignHCenter)
        source = label(VIDEO_SOURCE, 12, 500, "muted", True)
        source.setFixedWidth(440)
        lay.addWidget(source, 0, Qt.AlignHCenter)
        self.player = None
        path = info.get("video")
        if path and os.path.exists(os.path.join(ROOT, path)):
            from PySide6.QtMultimedia import QMediaPlayer, QVideoSink
            self.player, self.sink = QMediaPlayer(self), QVideoSink(self)
            self.player.setVideoOutput(self.sink)
            self.sink.videoFrameChanged.connect(lambda f: f.isValid() and self.video.set_frame(f.toImage()))
            self.player.setLoops(QMediaPlayer.Infinite)
            self.player.setSource(QUrl.fromLocalFile(os.path.join(ROOT, path)))
            self.player.play()
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

    def stop(self):
        if self.player is not None:
            self.player.stop()


class Holder(QWidget):
    """A place the shared camera widget can live in (what MainWindow._show_page expects: a .body layout)."""

    def __init__(self, horizontal=False):
        super().__init__()
        self.body = QHBoxLayout(self) if horizontal else QVBoxLayout(self)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(10)


class CameraTurn(QFrame):
    """The user's turn, as a big bubble on the right: the line to sign (grey parts turn black), the camera and the
    coach. When the line is over it is replaced by a normal ChatBubble."""

    def __init__(self, who, line):
        super().__init__()
        self.parts, self.done, self.en = line["parts"], 0, line["en"]
        self.setObjectName("Turn")
        self.setStyleSheet(f"QFrame#Turn {{ background: {C['primary']}; border: 2px solid {C['primary_deep']};"
                           f" border-radius: 24px; }}")
        self.setFixedWidth(760)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 14)
        lay.setSpacing(4)
        self.ko = label("", 22, 800, "ink")
        self.ko.setTextFormat(Qt.RichText)
        lay.addWidget(self.ko)
        lay.addWidget(label(line["en"], 14, 600, "on_primary"))
        self.holder = Holder(horizontal=True)
        lay.addSpacing(6)
        lay.addWidget(self.holder)
        self.set_done(0)

    CAMERA_H = 250

    def attach(self, camera, coach):
        camera.setMinimumHeight(self.CAMERA_H)                 # the whole turn fits the window (restored on close)
        self.holder.setFixedHeight(self.CAMERA_H)
        self.holder.body.addWidget(camera)
        self.holder.body.addWidget(coach)
        camera.show()
        coach.show()

    def set_done(self, n, current=True):
        self.done = n
        self.ko.setText(parts_html(self.parts, n, current, pending="#8A6400"))

    def part_texts(self):
        return [(p["ko"], i < self.done) for i, p in enumerate(self.parts)]


class ChatFeed(QScrollArea):
    """Bonus stage: one chat column. New rows go at the bottom and the view follows, so older lines move up."""

    WIDTH = 860

    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }")
        inner = QWidget()
        outer = QHBoxLayout(inner)
        outer.setContentsMargins(0, 0, 0, 0)
        col = QWidget()
        col.setMaximumWidth(self.WIDTH)
        outer.addStretch(1)
        outer.addWidget(col, 100)
        outer.addStretch(1)
        self.lines = QVBoxLayout(col)
        self.lines.setContentsMargins(8, 8, 8, 24)
        self.lines.setSpacing(16)
        self.lines.setSizeConstraint(QLayout.SetMinimumSize)      # grow past the view (then scroll), never squeeze
        self.lines.addStretch(1)
        self.setWidget(inner)
        self.partner, self.user = "", ""
        self.verticalScrollBar().rangeChanged.connect(lambda _lo, hi: self.verticalScrollBar().setValue(hi))

    def clear(self, partner, user):
        self.partner, self.user = partner, user
        while self.lines.count() > 1:
            item = self.lines.takeAt(1)
            w = item.widget()
            if w:
                for t in w.findChildren(TeachCard):
                    t.stop()
                w.deleteLater()

    def _row(self, content, side):
        """side: "left" (partner avatar), "right" (user avatar) or "center"."""
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(10)
        if side == "left":
            h.addWidget(Avatar("partner", 52, self.partner), 0, Qt.AlignTop)
            h.addWidget(content, 0, Qt.AlignTop)
            h.addStretch(1)
        elif side == "right":
            h.addStretch(1)
            h.addWidget(content, 0, Qt.AlignTop)
            h.addWidget(Avatar("user", 52, self.user), 0, Qt.AlignTop)
        else:
            h.addStretch(1)
            h.addWidget(content)
            h.addStretch(1)
        row.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.lines.addWidget(row)
        return row

    def add(self, who, ko, en="", mine=False, kind=None, parts=None):
        bubble = ChatBubble("" if kind == "system" else who, ko, en, mine, kind, parts)
        self._row(bubble, "center" if kind == "system" else "right" if mine else "left")
        return bubble

    def add_teach(self, sign):
        card = TeachCard(sign)
        self._row(card, "center")
        return card

    def open_turn(self, line):
        turn = CameraTurn(self.user, line)
        turn.row = self._row(turn, "right")
        return turn

    def close_turn(self, turn, kind):
        """Swap the camera bubble for a normal bubble (all parts black when kind is "ok"). Returns the bubble."""
        index = self.lines.indexOf(turn.row)
        bubble = ChatBubble("", " ".join(p["ko"] for p in turn.parts), turn.en, True, kind, turn.parts)
        bubble.set_done(turn.done, current=False)
        turn.row.hide()
        self.lines.removeWidget(turn.row)
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(10)
        h.addStretch(1)
        h.addWidget(bubble, 0, Qt.AlignTop)
        h.addWidget(Avatar("user", 52, self.user), 0, Qt.AlignTop)
        row.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.lines.insertWidget(index, row)
        turn.row.deleteLater()
        return bubble


class DialogueCoach(QFrame):
    """Bonus stage, beside the camera in the user's bubble: what to do now (a narrow, white column).
    Same calls as the word page's CoachBar: show_prepare_line, show_ready_line, show_result."""

    WIDTH = 330

    def __init__(self, on_skip_line):
        super().__init__()
        self.round, self.total = 1, 1
        self.setObjectName("Coach")
        self.setStyleSheet(f"QFrame#Coach {{ background: {C['surface']}; border-radius: 18px; }}")
        self.setFixedWidth(self.WIDTH)
        col = QVBoxLayout(self)
        col.setContentsMargins(16, 14, 16, 14)
        col.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(10)
        self.badge = IconBadge(44)
        top.addWidget(self.badge)
        self.count = label("", 24, 800, "on_primary", align=Qt.AlignCenter)        # countdown circle
        self.count.setFixedSize(44, 44)
        self.count.setStyleSheet(f"background: {C['primary']}; color: {C['on_primary']}; border-radius: 22px;"
                                 f" border: 2px solid {C['primary_deep']};")
        top.addWidget(self.count)
        self.kicker = label("", 12, 700, "muted", True)
        top.addWidget(self.kicker, 1)
        col.addLayout(top)
        col.addSpacing(4)
        self.title = label("", 19, 800, "ink", True)
        col.addWidget(self.title)
        self.text = label("", 14, 500, "ink", True)
        col.addWidget(self.text)
        self.detail = label("", 13, 500, "muted", True)
        col.addWidget(self.detail)
        self.meter = MeterRow()                  # 수어하는 동안 "Hold still" 막대 (CoachBar와 같은 위젯)
        self.meter.setVisible(False)
        col.addWidget(self.meter)
        col.addStretch(1)
        self.skip_btn = button("Skip this line", "secondary", "skip-forward", "Go on to the next line without answering")
        self.skip_btn.clicked.connect(on_skip_line)
        col.addWidget(self.skip_btn, 0, Qt.AlignLeft)

    def _kicker(self, step):
        return f"LINE {min(self.round, self.total)} OF {self.total} · {step}"

    def _set(self, kicker, title, text, detail="", badge=None, count=None, meter=False, buttons=()):
        self.kicker.setText(kicker)
        self.title.setText(title)
        self.text.setText(text)
        self.text.setVisible(bool(text))
        self.detail.setText(detail)
        self.detail.setVisible(bool(detail))
        self.meter.setVisible(meter)
        if badge:
            self.badge.set(*badge)
        self.badge.setVisible(count is None)
        self.count.setVisible(count is not None)
        if count is not None:
            self.count.setText(str(count))
        if "skip" not in buttons and self.skip_btn.hasFocus():
            self.window().setFocus()
        self.skip_btn.setVisible("skip" in buttons)

    def show_result(self, kind, title, text, detail="", buttons=()):
        icon_name, color, bg = RESULT_STYLE[kind]
        self._set(self._kicker("RESULT"), title, text, detail, badge=(icon_name, color, bg), buttons=buttons)

    def show_prepare_line(self, seconds):
        self._set(self._kicker("GET READY"), "Get ready to sign", "Sign the grey words when the count ends.",
                  count=seconds)

    def show_ready_line(self, sign=None, step=1, steps=1):
        """Your turn: sign the underlined grey word. A bonus phrase (BONUS_SIGNS) gets its own text."""
        which = f"Word {step} of {steps}. " if steps > 1 else ""
        if sign in BONUS_SIGNS:
            w = BONUS_SIGNS[sign]
            self._set(self._kicker("NEW PHRASE"), f"Sign “{w['ko']}”",
                      f"{which}Sign name and what in one go, then pause.",
                      "The whole phrase must be recognised.",
                      badge=("star", C["almost"], C["almost_soft"]), buttons=("skip",))
            return
        self._set(self._kicker("YOUR TURN"), f"Sign “{sign_ko(sign)}”" if sign else "Sign your line",
                  f"{which}The grey word turns black when it is right.",
                  badge=("hand", C["almost"], C["almost_soft"]), buttons=("skip",))

    def show_watching(self, still, elapsed, max_sec):
        """수어하는 중: CoachBar.show_watching과 같은 호출 (on_status가 두 화면에 똑같이 부른다)."""
        if not self.meter.isVisible():
            self._set(self._kicker("YOUR TURN"), "I'm watching", "", badge=("hand", C["rec"], C["try_soft"]),
                      meter=True, buttons=("skip",))
        self.meter.set(still, elapsed, max_sec)

    def is_watching(self):
        return self.meter.isVisible()


class BonusPage(QWidget):
    """Bonus stage: a chat with Monolingo. The camera appears inside the user's bubble whenever a sign is needed."""

    def __init__(self, on_home, on_skip_line):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(16)
        top.addSpacing(SHADOW)
        self.title = label("", 28, 800)
        top.addWidget(self.title)
        top.addStretch(1)
        top.addWidget(label("Answer every line in KSL", 16, 700, "muted"))
        self.stars = RoundStars(1)
        top.addWidget(self.stars)
        home = button("Back to main", "secondary", "home", "Leave the bonus stage (Esc)")
        home.clicked.connect(on_home)
        top.addWidget(home)
        top.addSpacing(SHADOW)
        lay.addLayout(top)
        self.chat = ChatFeed()
        lay.addWidget(self.chat, 1)
        self.coach = DialogueCoach(on_skip_line)
        self.parking = Holder()                 # camera + coach between turns (hidden)
        self.parking.hide()
        lay.addWidget(self.parking)
        self.parking.body.addWidget(self.coach)
        self.turn = None

    @property
    def cam_card(self):
        """Where MainWindow puts the camera on this page: the open turn, else the hidden parking spot."""
        return self.turn.holder if self.turn is not None else self.parking

    def start(self, name, script):
        n = sum(line["who"] == "user" for line in script["lines"])
        self.title.setText(f"Bonus stage · Talk with {script['partner']}")
        self.coach.total = n
        self.stars.set_total(n)
        self.turn = None
        self.parking.body.addWidget(self.coach)        # never inside a row that clear() deletes
        self.chat.clear(script["partner"], name)

    def open_turn(self, line, camera):
        self.turn = self.chat.open_turn(line)
        self.turn.attach(camera, self.coach)
        return self.turn

    def close_turn(self, camera, kind):
        if self.turn is None:
            return None
        turn, self.turn = self.turn, None
        camera.setMinimumHeight(CAMERA_MIN_H)
        self.parking.body.addWidget(camera)
        self.parking.body.addWidget(self.coach)
        return self.chat.close_turn(turn, kind)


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
        lay.addWidget(label("Practice progress", 17, 700))
        reset = button("Reset finished words", "secondary", "rotate-ccw",
                       "Forget which words were practised 3 times (locks the bonus stage again)")
        reset.clicked.connect(lambda: (win.reset_progress(), reset.setText("Finished words reset")))
        lay.addWidget(reset, 0, Qt.AlignLeft)
        lay.addSpacing(8)
        lay.addWidget(label("Admin mode", 17, 700))
        self.admin_state = label("", 15, 500, "muted", True)
        lay.addWidget(self.admin_state)
        self.admin_btn = button("", "secondary", "lock")
        self.admin_btn.clicked.connect(self.toggle_admin)
        lay.addWidget(self.admin_btn, 0, Qt.AlignLeft)
        self._show_admin()
        lay.addSpacing(8)
        done = button("Done", "primary")
        done.setDefault(True)
        done.clicked.connect(self.accept)
        lay.addWidget(done, 0, Qt.AlignRight)
        self.refresh()
        QTimer.singleShot(0, done.setFocus)

    def _show_admin(self):
        on = self.win.admin
        self.admin_state.setText("On: the bonus stage is open without finishing every word, and the skip button (K) in the header "
                                 "counts the current sign as recognised." if on else
                                 "Off. Enter the password to open the bonus stage for testing.")
        self.admin_btn.setText("Turn off admin mode" if on else "Admin mode")
        self.admin_btn.setIcon(icons.icon("x" if on else "lock", C["ink"], 20))

    def toggle_admin(self):
        if self.win.admin:
            self.win.set_admin(False)
        elif AdminPinDialog(self).exec() == QDialog.Accepted:
            self.win.set_admin(True)
        self._show_admin()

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
    """Home screen (word cards, ASL step) and the word page (answer video, KSL step) under one header.
    The round for the picked word follows SignPipeline: asl -> guide -> preparing -> ksl -> success;
    on the word page replay_guide goes back to guide for the next of the REPS correct tries."""

    FOOT = {"home": "Keys:  1–4 choose a word   ·   R start over   ·   N next word   ·   S camera settings",
            "word": "Keys:  Esc skip practice   ·   P watch the video again   ·   S camera settings",
            "bonus": "Keys:  Esc back to main   ·   S camera settings"}

    def __init__(self, guides_path=None, phone=False):
        super().__init__()
        from engine import Engine
        from live_demo import MAX_SEC, STILL_SEC
        from PySide6.QtMultimedia import QMediaPlayer, QVideoSink
        self.max_sec, self.still_sec = MAX_SEC, STILL_SEC
        self.setObjectName("Root")
        self.setWindowTitle("Sign Practice")
        self.setMinimumSize(1180, 780)
        self.target = None             # the card the user picked
        self.stage = None              # pipeline state for the current round (None until a word is picked)
        self.gen = 0                   # bumped on every reset; results of older rounds are dropped
        self.guide_gen = None          # round whose answer video is playing as the guide step
        self.guide_info = None         # {"path", "available"} of the current word's video
        self.reps = 0                  # correct KSL tries on the word page
        self.tipped_reps = 0
        self.need = REPS               # how many are needed; a tip on a correct try makes it MAX_REPS, once
        self.pipe_ready, self.pipe_error = False, None
        self.cams, self.cam_src, self.unmirror_on = [], None, False
        self.stats = {"tries": 0, "correct": 0}
        self.settings_dialog = None
        self.showing_result = False

        self.engine = Engine(guides_path)
        self.engine.phone = phone
        self.engine.frame_ready.connect(self.on_frame)
        self.engine.status.connect(self.on_status)
        self.engine.step.connect(self.on_step)
        self.engine.cameras_found.connect(self.on_cameras)
        self.engine.camera_state.connect(self.on_camera_state)
        self.engine.pipeline_ready.connect(self.on_pipeline_ready)
        self.engine.pipeline_error.connect(self.on_pipeline_error)

        # answer video: decoded by Qt Multimedia into a sink, drawn by the word page's VideoView
        self.player = QMediaPlayer(self)
        self.sink = QVideoSink(self)
        self.player.setVideoOutput(self.sink)
        self.sink.videoFrameChanged.connect(self.on_video_frame)
        self.player.mediaStatusChanged.connect(self.on_media_status)
        self.player.errorOccurred.connect(self.on_media_error)
        self._EndOfMedia, self._InvalidMedia = QMediaPlayer.EndOfMedia, QMediaPlayer.InvalidMedia
        self._Playing = QMediaPlayer.PlayingState
        self.popup = None              # the open Skip / Congratulations popup
        self.round_due = False         # the next round was due while a popup was open
        self.progress = load_progress()   # words practised REPS times (saved), and the last bonus name
        self.bonus = None              # bonus dialogue in progress: {"script", "name", "i", "misses"}
        self.bonus_new = False         # the word just finished was the last one: offer the bonus stage
        self.admin = False             # admin mode (Settings, PIN): bonus stage always open; not saved
        self.bonus_new_word = False    # the bonus just finished for the first time: 이름 was added

        root = QVBoxLayout(self)
        root.setContentsMargins(36, 24, 36, 16)
        root.setSpacing(0)
        root.addLayout(self._header())
        root.addSpacing(16)
        self.pages = QStackedWidget()
        self.home = self._home_page()
        self.pages.addWidget(self.home)
        self.word_page = WordPage(self.ask_skip, self.replay_video, self.skip_guide)
        self.coach = self.word_page.coach
        self.video = self.word_page.answer.video
        self.pages.addWidget(self.word_page)
        self.bonus_page = BonusPage(self.go_home, self.skip_line)
        self.pages.addWidget(self.bonus_page)
        root.addWidget(self.pages, 1)
        self._update_bonus_button()
        self.foot = label(self.FOOT["home"].replace("1–4", f"1–{len(self.word_order())}"), 14, 500, "muted")
        root.addWidget(self.foot, 0, Qt.AlignHCenter)

        for n, info in enumerate(WORDS + EXTRA_WORDS, 1):
            QShortcut(QKeySequence(str(n)), self, activated=lambda w=info["word"]: self._home_key(self.pick_key, w))
        QShortcut(QKeySequence("R"), self, activated=lambda: self._home_key(self.try_again))
        QShortcut(QKeySequence("N"), self, activated=lambda: self._home_key(self.next_word))
        QShortcut(QKeySequence("S"), self, activated=self.open_settings)
        QShortcut(QKeySequence("P"), self, activated=self.replay_video)
        QShortcut(QKeySequence("M"), self, activated=self.toggle_sound)
        QShortcut(QKeySequence("K"), self, activated=self.skip_recognition)     # admin mode only
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self.on_escape)
        self.setFocusPolicy(Qt.ClickFocus)
        QTimer.singleShot(0, self.setFocus)            # no focus ring on a control until the user tabs
        self.engine.start()

    # ------------------------------------------------------------ layout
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
        self.bonus_btn = BonusButton(self.start_bonus)
        row.addWidget(self.bonus_btn)

        self.steps = StepBar()
        row.addWidget(self.steps)

        # 관리자 모드에서만 보임: 실시간 시연 중 인식이 안 될 때 지금 단계를 인식된 것으로 넘긴다 (K)
        # 아이콘만: 최소 창 너비에서도 헤더의 단계 표시를 가리지 않게
        self.admin_skip_btn = QToolButton()
        self.admin_skip_btn.setObjectName("IconButton")
        self.admin_skip_btn.setIcon(icons.icon("skip-forward", C["ink"], 24))
        self.admin_skip_btn.setIconSize(QSize(24, 24))
        self.admin_skip_btn.setCursor(Qt.PointingHandCursor)
        self.admin_skip_btn.setToolTip("Admin mode: skip recognition, count the current sign as recognised (K)")
        self.admin_skip_btn.setAccessibleName("Skip recognition")
        self.admin_skip_btn.clicked.connect(self.skip_recognition)
        self.admin_skip_btn.setVisible(False)
        row.addWidget(self.admin_skip_btn)

        self.sound_btn = QToolButton()             # 효과음 · 배경 음악 끄기/켜기 (M)
        self.sound_btn.setObjectName("IconButton")
        self.sound_btn.setIconSize(QSize(24, 24))
        self.sound_btn.setCursor(Qt.PointingHandCursor)
        self.sound_btn.clicked.connect(self.toggle_sound)
        self._update_sound_button()
        row.addWidget(self.sound_btn)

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

    def toggle_sound(self):
        sounds.set_muted(not sounds.is_muted())
        self._update_sound_button()

    def _update_sound_button(self):
        muted = sounds.is_muted()
        self.sound_btn.setIcon(icons.icon("volume-x" if muted else "volume", C["ink"], 24))
        self.sound_btn.setToolTip("Sound & music off — click to turn on (M)" if muted else "Sound & music on — click to turn off (M)")
        self.sound_btn.setAccessibleName("Turn sound on" if muted else "Turn sound off")

    def _home_page(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(label("Choose one of the words below and sign it.", 32, 800, align=Qt.AlignHCenter))
        lay.addWidget(label("Sign it in ASL, watch the Korean sign, then sign it in KSL.", 17, 500,
                            "muted", align=Qt.AlignHCenter))
        lay.addSpacing(16)
        cards = QHBoxLayout()
        cards.setSpacing(12)
        self.cards = {}
        for n, info in enumerate(WORDS + EXTRA_WORDS, 1):
            c = WordCard(info, n)
            c.clicked.connect(lambda _=False, w=info["word"]: self.select_word(w))
            self.cards[info["word"]] = c
            cards.addWidget(c)
        lay.addLayout(cards)
        lay.addSpacing(8)
        for w in self.progress["done"]:
            self.cards[w].set_done(True)
        self._show_extra_words()
        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        self.home_cam = Card(pad=0)
        self.home_cam.body.setContentsMargins(SHADOW + 10, SHADOW + 8, SHADOW + 10, SHADOW + 12)
        self.camera = CameraView(self.rescan, self.open_settings)        # one camera view, moved between pages
        if self.engine.phone:
            self.phone_timer = QTimer(self, interval=80, timeout=self._phone_overlay)
            self.phone_timer.start()
        self.home_cam.body.addWidget(self.camera)
        bottom.addWidget(self.home_cam, 1)
        self.panel = FeedbackPanel(self.try_again, self.next_word)
        bottom.addWidget(self.panel)
        lay.addLayout(bottom, 1)
        return page

    def _show_page(self, name):
        page = {"home": self.home, "word": self.word_page, "bonus": self.bonus_page}[name]
        card = {"home": self.home_cam, "word": self.word_page.cam_card, "bonus": self.bonus_page.cam_card}[name]
        if name != "bonus":
            self.camera.setMinimumHeight(CAMERA_MIN_H)
        if self.camera.parent() is not card:
            card.body.addWidget(self.camera)
        self.bonus_btn.setVisible(name == "home")            # only from the main screen
        if self.pages.currentWidget() is not page:
            self.pages.setCurrentWidget(page)
            self.setFocus()            # don't hand focus (and its ring) to whatever control comes first on the page
        self.foot.setText(self.FOOT[name].replace("1–4", f"1–{len(self.word_order())}"))

    def on_word_page(self):
        return self.pages.currentWidget() is self.word_page

    def on_bonus_page(self):
        return self.pages.currentWidget() is self.bonus_page

    def _home_key(self, fn, *args):
        """1-4, R and N belong to the home screen; on the word page only Skip practice leaves it."""
        if self.pages.currentWidget() is self.home:
            fn(*args)

    def on_escape(self):
        if self.popup is not None:
            return
        if self.on_word_page():
            self.ask_skip()
        else:
            self.go_home()

    def _update_score(self):
        t, c = self.stats["tries"], self.stats["correct"]
        self.score.setText(f"{c} correct" + (f" of {t}" if t else ""))

    # ------------------------------------------------------------ round control
    def _set_stage(self, stage):
        self.stage = stage
        self.camera.stage = stage
        if stage != "success":
            self.camera.notice = None
        self.steps.set_stage(stage)

    def _restart(self):
        """Back to the ASL step: reset the pipeline, stop the answer video, show the home screen."""
        self.gen += 1
        self.engine.request("reset", self.gen)
        self._stop_video()
        self.camera.countdown = None
        self.showing_result = False
        self._set_stage("asl")
        self._show_page("home")

    def word_order(self):
        """The cards on the home screen, in order: WORDS, then 이름 once the bonus stage is finished."""
        return [w["word"] for w in WORDS] + ([w["word"] for w in EXTRA_WORDS] if self.progress["bonus_done"] else [])

    def _show_extra_words(self):
        for w in EXTRA_WORDS:
            self.cards[w["word"]].setVisible(self.progress["bonus_done"])
        if hasattr(self, "foot") and self.pages.currentWidget() is self.home:
            self._show_page("home")                    # the key hint: 1–4 or 1–5

    def pick_key(self, word):
        if word in self.word_order():                  # key 5 does nothing until 이름 is on the screen
            self.select_word(word)

    def select_word(self, word):
        self.target = word
        for w, c in self.cards.items():
            c.setChecked(w == word)
        self.camera.target = word
        self.engine.active = True
        self._restart()
        if self.pipe_error:
            self._show_pipe_error()
        elif word in EXTRA_WORDS_KEYS:                 # no ASL model for it: straight to the answer video
            self.engine.request("start_guide", (self.gen, word))
        else:
            self.panel.show_ready(word)
        self.camera.update()

    def go_home(self):
        """Back to the main screen with nothing picked (Skip practice, Back to main, Esc)."""
        if self.target is None and self.pages.currentWidget() is self.home:
            return
        if self.bonus_page.turn is not None:
            self.bonus_page.close_turn(self.camera, "skip")
        for card in self.bonus_page.chat.findChildren(TeachCard):
            card.stop()
        self.bonus = None
        self.camera.answer_hidden = False
        self._restart()
        self.target = None
        self.engine.active = True
        for c in self.cards.values():
            c.setChecked(False)
        self.camera.target = None
        self._set_stage(None)
        self.camera.stage = "asl"       # keep the existing home layout; recognise without a picked card
        self.panel.show_pick()
        self.camera.update()

    def try_again(self):
        if self.target:
            self.select_word(self.target)

    def next_word(self):
        order = self.word_order()
        start = order.index(self.target) + 1 if self.target else 0
        rest = order[start:] + order[:start]
        pending = [w for w in rest if not self.cards[w].done]
        self.select_word((pending or rest)[0])

    def _open_word_page(self, guide):
        """ASL matched the picked card: the word page, starting at round 1 of REPS."""
        self.guide_info = guide or {}
        self.reps, self.need = 0, REPS
        self.tipped_reps = 0
        self.word_page.set_total(REPS)
        self.word_page.set_word(self.target, bool(self.guide_info.get("available")))
        self._show_page("word")
        self._start_watch()

    def _confirm_recognized(self, result):
        """The pipeline already waits in guide; accepting must not reset it back to ASL."""
        if self.popup is not None or self.settings_dialog is not None:
            return
        word = (result.get("target") or {}).get("label")
        if word not in self.cards:              # 당신: the ASL model knows it, the app does not practise it
            self._restart()                     # the pipeline waits in guide: listen again
            name = WORD_BY_KEY.get(word, {}).get("label", "another word")
            self.panel.show_result("unknown", f"That looked like “{name}”",
                                   "That word isn't practised here. Choose one of the words above and sign it.",
                                   buttons=False)
            return
        gen = self.gen
        self.engine.active = False
        self.camera.stage = "guide"
        self.camera.update()
        self.popup = ConfirmRecognized(self, word)
        try:
            confirmed = self.popup.exec() == QDialog.Accepted
        finally:
            self.popup = None
        if gen != self.gen or self.pages.currentWidget() is not self.home:
            return                      # ignore an answer after the user left this round
        if not confirmed:
            self._restart()             # discard the candidate and any partial segment
            self.engine.active = True
            self.panel.show_pick()
            return
        self.target = self.camera.target = word
        for key, card in self.cards.items():
            card.setChecked(key == word)
        self._set_stage("guide")
        self.engine.active = True
        self._open_word_page(result.get("guide"))

    def _start_watch(self):
        """Guide step of a round: play the answer video from the start (it ends -> countdown -> KSL)."""
        self.showing_result = False
        self.coach.round = self.reps + 1
        if self.guide_info.get("available"):
            self.guide_gen = self.gen
            self.coach.show_guide(self.target, "playing")
            self._play_video()
        else:                                   # no video registered yet: wait for the developer skip button
            self.coach.show_guide(self.target, "missing")

    def _next_round(self, gen):
        """A while after a correct try: watch the video again for the next one (unless the user moved on)."""
        if gen == self.gen and self.stage == "success" and self.reps < self.need and self.on_word_page():
            if self.popup is not None:
                self.round_due = True             # after the popup closes
            else:
                # start_guide works from any pipeline state: after an admin skip during the countdown the
                # pipeline is still "preparing", where replay_guide is refused. Listening resumes here.
                self.engine.active = True
                self.engine.request("start_guide", (gen, self.target))

    def ask_skip(self):
        """'Skip practice' (Esc): are you sure? Yes -> the main screen. Nothing counts while it is open."""
        if not self.on_word_page() or self.popup is not None or self.reps >= self.need:
            return
        active, playing = self.engine.active, self.player.playbackState() == self._Playing
        self.engine.active = False
        if playing:
            self.player.pause()
        self.popup = ConfirmSkip(self, self.target, self.reps, self.need)
        skip = self.popup.exec() == QDialog.Accepted
        self.popup = None
        if skip:
            self.round_due = False
            self.go_home()
            return
        self.engine.active = active
        if playing:
            self.player.play()
        if self.round_due:
            self.round_due = False
            self._next_round(self.gen)

    def _celebrate(self, gen):
        """All tries correct: confetti and congratulations, then (by itself after 4 s) back to the main screen.
        If that was the last of WORDS, the bonus stage is offered there."""
        if gen != self.gen or not self.on_word_page() or self.popup is not None:
            return
        self.engine.active = False
        ko = WORD_BY_KEY[self.target]["ko"]
        self.popup = Celebration(self, f"You finished all {self.need} practices of “{ko}”.")
        self.popup.exec()
        self.popup = None
        if gen != self.gen:
            return
        self.go_home()
        if self.bonus_new:
            self.bonus_new = False
            self.popup = BonusUnlocked(self)
            start = self.popup.exec() == QDialog.Accepted
            self.popup = None
            if start:
                self.start_bonus()

    # ------------------------------------------------------------ practice progress
    def bonus_unlocked(self):
        return self.admin or all(w["word"] in self.progress["done"] for w in WORDS)

    def _update_bonus_button(self):
        self.bonus_btn.set_progress(sum(w["word"] in self.progress["done"] for w in WORDS), len(WORDS), self.admin)

    def set_admin(self, on):
        """Admin mode (this run of the app only): the bonus stage opens without finishing every word."""
        self.admin = bool(on)
        self.admin_skip_btn.setVisible(self.admin)
        self._update_bonus_button()

    def skip_recognition(self):
        """Admin mode (live demo safety net): count the current recognition step as recognised.
        Home with a picked card (ASL step) -> that word's page. Word page countdown / KSL -> a correct try.
        Bonus stage countdown / KSL -> the current part of the line is done. Anywhere else it does nothing."""
        if not self.admin or self.popup is not None or self.settings_dialog is not None or not self.engine.active:
            return
        if self.bonus is not None:
            if self.on_bonus_page() and self.stage in ("preparing", "ksl"):
                sign = self._bonus_sign()
                self._bonus_step({"gen": self.gen, "event": "matched", "state": "success",
                                  "prediction": {"label": sign, "recognized": True}})
        elif self.on_word_page():
            if self.stage in ("preparing", "ksl") and self.reps < self.need:
                self.engine.active = False             # a real result arriving now must not count again
                self.on_step({"gen": self.gen, "event": "matched", "state": "success",
                              "target": {"label": self.target}, "prediction": {}})
        elif self.target is not None and self.stage == "asl" and self.pages.currentWidget() is self.home:
            self.engine.request("start_guide", (self.gen, self.target))   # -> guide_requested -> the word page

    def _mark_done(self, word):
        """A word practised REPS times: remember it (saved), and note when it unlocks the bonus stage."""
        was_unlocked = self.bonus_unlocked()
        self.cards[word].set_done(True)
        if word not in self.progress["done"]:
            self.progress["done"].append(word)
            save_progress(self.progress)
        self.bonus_new = self.bonus_unlocked() and not was_unlocked
        self._update_bonus_button()

    def reset_progress(self):
        self.progress["done"] = []
        self.progress["bonus_done"] = False
        save_progress(self.progress)
        for c in self.cards.values():
            c.set_done(False)
        self._show_extra_words()
        self._update_bonus_button()

    # ------------------------------------------------------------ bonus stage
    def start_bonus(self):
        """Name first, then the dialogue: the partner's line as text, the user answers each one in KSL."""
        if self.popup is not None or self.settings_dialog is not None or self.pages.currentWidget() is not self.home:
            return
        if not self.bonus_unlocked():
            done = sum(w["word"] in self.progress["done"] for w in WORDS)
            self.showing_result = True
            self.panel.show_result("unknown", "Bonus stage is locked",
                                   f"Practise every word {REPS} times to unlock it. {done} of {len(WORDS)} words "
                                   "are done (a check mark on the card).", buttons=False)
            return
        if self.pipe_error:
            self.panel.show_result("unknown", "Recognition isn't available",
                                   "The sign recognisers could not be loaded, so the bonus stage can't start.",
                                   self.pipe_error, buttons=False)
            return
        bonus_error = getattr(self.engine, "bonus_error", None)
        if bonus_error:
            self.panel.show_result("unknown", "The bonus recogniser isn't ready",
                                   "Its reference signs are missing. Run tools/ksl/prepare_reference.py, then restart.",
                                   bonus_error, buttons=False)
            return
        active = self.engine.active
        self.engine.active = False
        self.popup = NameDialog(self, self.progress.get("name", ""))
        ok = self.popup.exec() == QDialog.Accepted
        name = getattr(self.popup, "name", "")
        self.popup = None
        if not ok:
            self.engine.active = active
            return
        try:
            script = load_bonus_script(name)
        except (OSError, ValueError, KeyError) as exc:
            self.engine.active = active
            self.panel.show_result("unknown", "The bonus script couldn't be read", "Check tools/app/bonus_dialogue.json.",
                                   f"{type(exc).__name__}: {exc}", buttons=False)
            return
        self.progress["name"] = name
        save_progress(self.progress)
        self.target = None
        for c in self.cards.values():
            c.setChecked(False)
        self._restart()
        self._set_stage(None)
        self.bonus = {"script": script, "name": name, "i": 0, "part": 0, "misses": 0, "answered": 0, "bubble": None}
        self.bonus_page.start(name, script)
        self.camera.answer_hidden = True
        self._show_page("bonus")
        self.engine.active = True
        self._bonus_line()

    def _bonus_line(self):
        """Show the partner / system lines up to the next user line, then the user line (grey) and its first sign."""
        b = self.bonus
        lines = b["script"]["lines"]
        while b["i"] < len(lines) and lines[b["i"]]["who"] != "user":
            line = lines[b["i"]]
            if line["who"] == "system":
                self.bonus_page.chat.add("", line["ko"], line["en"], kind="system")
                if line.get("teach"):
                    self.bonus_page.chat.add_teach(line["teach"])
            else:
                self.bonus_page.chat.add(b["script"]["partner"], line["ko"], line["en"])
            b["i"] += 1
        if b["i"] >= len(lines):
            self._bonus_finish()
            return
        line = lines[b["i"]]
        b["part"] = 0
        b["bubble"] = self.bonus_page.open_turn(line, self.camera)      # the camera appears in the user's bubble
        self.bonus_page.coach.round = b["answered"] + 1
        self._bonus_part()

    def _bonus_part(self):
        """Listen for the current part's actual sign, including the combined name+what phrase."""
        b = self.bonus
        sign = b["script"]["lines"][b["i"]]["parts"][b["part"]]["sign"]
        listen = sign
        b["misses"] = 0
        b["bubble"].set_done(b["part"])
        self.camera.target = listen
        self.showing_result = False
        self.engine.active = True
        self.engine.request("start_ksl", (self.gen, listen))

    def _bonus_sign(self):
        b = self.bonus
        return b["script"]["lines"][b["i"]]["parts"][b["part"]]["sign"]

    def _bonus_next(self, gen):
        """After a user line: on to the next line (or the end)."""
        if gen != self.gen or self.bonus is None or not self.on_bonus_page():
            return
        turn = self.bonus_page.turn
        if turn is not None:
            if turn.done < len(turn.parts):       # a late timer while the line is not finished: ignore it
                return
            self.bonus["bubble"] = self.bonus_page.close_turn(self.camera, "ok")
        self.bonus["i"] += 1
        self._bonus_line()

    def _bonus_next_part(self, gen):
        if gen != self.gen or self.bonus is None or not self.on_bonus_page():
            return
        self.bonus["part"] += 1
        self._bonus_part()

    def skip_line(self):
        """Skip the rest of the user's line."""
        if self.bonus is None or not self.on_bonus_page() or self.stage not in ("preparing", "ksl"):
            return
        b = self.bonus
        b["bubble"].set_done(b["part"], current=False)
        b["bubble"] = self.bonus_page.close_turn(self.camera, "skip")
        self.gen += 1                              # drop whatever the old line still had in flight
        self.engine.request("reset", self.gen)
        self._bonus_next(self.gen)

    def _bonus_finish(self):
        b = self.bonus
        end = b["script"]["end"]
        if end["ko"] or end["en"]:
            self.bonus_page.chat.add(b["script"]["partner"], end["ko"], end["en"])
        self.engine.active = False
        self.camera.countdown = None
        self.bonus_new_word = not self.progress["bonus_done"]
        if self.bonus_new_word:                    # first time through: 이름 joins the words on the home screen
            self.progress["bonus_done"] = True
            save_progress(self.progress)
            self._show_extra_words()
        self.bonus_page.coach.show_result("ok", "Conversation complete!",
                                          f"You talked with {b['script']['partner']} in Korean Sign Language.")
        gen = self.gen
        QTimer.singleShot(900 if MOTION else 0, lambda: self._bonus_celebrate(gen))

    def _bonus_celebrate(self, gen):
        if gen != self.gen or self.bonus is None or self.popup is not None:
            return
        extra = (" New word unlocked: “이름” (Name) is now on the main screen."
                 if getattr(self, "bonus_new_word", False) else "")
        self.popup = Celebration(self, f"Great job, {self.bonus['name']}! You finished the conversation in KSL."
                                 + extra, seconds=6, title="Bonus complete!")
        self.popup.exec()
        self.popup = None
        if gen == self.gen:
            self.go_home()

    def _bonus_step(self, r):
        """Pipeline results on the bonus page. A part counts when its word is recognised (the form check is for
        practice, so basic words accept form_mismatch here; what_name requires matched). Bonus signs also require a recognised
        matching label; an arbitrary completed movement is never enough. Otherwise retry the same part."""
        ev, state = r["event"], r["state"]
        b = self.bonus
        self._set_stage(state)
        coach = self.bonus_page.coach
        line = b["script"]["lines"][b["i"]]
        sign, steps = self._bonus_sign(), len(line["parts"])
        pred = r.get("prediction") or {}
        seen = pred.get("label")
        background = pred.get("reason") == "background_closer"
        finished = ev in ("matched", "mismatched", "form_mismatch", "unrecognized")
        if ev == "ksl_started":
            self.showing_result = False
            coach.show_ready_line(sign, b["part"] + 1, steps)
        elif finished and (ev in ("matched", "form_mismatch") and pred.get("recognized") and seen == sign
                           and (sign != "what_name" or ev == "matched")):
            self.showing_result = True
            self.engine.active = False             # nothing counts until the next part / line (form_mismatch
            done = b["part"] + 1                   # keeps the pipeline listening)
            if done < steps:
                b["bubble"].set_done(done, current=False)
                coach.show_result("ok", "Good!", f"“{sign_ko(sign)}” done. Next: “{line['parts'][done]['ko']}”.")
                QTimer.singleShot(NEXT_PART_MS, lambda gen=self.gen: self._bonus_next_part(gen))
            else:
                b["bubble"].set_done(done, current=False)
                b["answered"] += 1
                self.bonus_page.stars.set(b["answered"])
                coach.show_result("ok", "Correct!", f"You signed “{line['ko']}”.")
                QTimer.singleShot(NEXT_LINE_MS, lambda gen=self.gen: self._bonus_next(gen))
        elif finished:
            b["misses"] += 1
            self.showing_result = True
            hint = f"Hint: sign “{sign_ko(sign)}”." if b["misses"] >= 2 else \
                "Sign the underlined grey word of your line."
            if both_hands_hint(r):                  # a two-handed sign done with one hand
                coach.show_result("try", *both_hands_hint(r), hint, buttons=("skip",))
            elif background:
                coach.show_result("unknown", "That looked like a preparation movement",
                                  "Lower your hands, then sign the whole word again.", hint, buttons=("skip",))
            elif ev == "form_mismatch":
                hints = fix_hints(r.get("feedback"))
                title, detail = hints[0] if hints else ("Check your hand position", "Keep your wrist in the chest area and try again.")
                coach.show_result("try", title, detail, hint, buttons=("skip",))
            elif ev == "unrecognized" and str(pred.get('reason') or '').startswith('phrase_order_'):
                coach.show_result('try', 'Name first, then what',
                                  'Sign name first, then what. Both parts must be clear and in this order.',
                                  hint, buttons=('skip',))
            elif ev == "unrecognized":
                coach.show_result("unknown", "Hmm, I couldn't tell",
                                  "Lower your hands and sign the word again.", hint, buttons=("skip",))
            else:
                ko = sign_ko(seen) if seen in WORD_BY_KEY or seen in BONUS_SIGNS else "another word"
                coach.show_result("try", "Not that word", f"That looked like “{ko}”. Try this word again.", hint,
                                  buttons=("skip",))
        if state == "preparing":
            secs = max(1, math.ceil(r["remaining_seconds"]))
            self._countdown_sound(secs)
            self.camera.countdown = secs
            coach.show_prepare_line(secs)
        elif self.camera.countdown is not None:
            self._countdown_sound(None)
            self.camera.countdown = None
        self.camera.update()

    # ------------------------------------------------------------ answer video
    def _play_video(self):
        if not self.player.source().isValid():
            self.player.setSource(QUrl.fromLocalFile(self.guide_info["path"]))
        self.player.setPosition(0)
        self.player.play()

    def _stop_video(self):
        self.guide_gen = None
        if self.player.source().isValid():
            self.player.stop()
            self.player.setSource(QUrl())
        self.video.set_state("missing")

    def replay_video(self):
        """'Play again' / 'Watch again' (P). In the KSL step: back to the guide step (the video, then a new
        countdown), so a sign made while watching does not count. In the guide step it counts as watching.
        After the last round it is just for looking again; during the countdown or between rounds it waits."""
        if not self.on_word_page():
            return
        if self.stage == "ksl":
            self.engine.request("replay_guide", self.gen)
            return
        if not (self.guide_info and self.guide_info.get("available")):
            return
        if self.stage == "guide":
            self.guide_gen = self.gen
            self.coach.show_guide(self.target, "playing")
        elif self.stage != "success" or self.reps < self.need:
            return
        self._play_video()

    def skip_guide(self):
        if self.stage == "guide":
            self.engine.request("skip_guide", self.gen)

    def on_video_frame(self, frame):
        if self.on_word_page() and frame.isValid():
            self.video.set_frame(frame.toImage())

    def on_media_status(self, status):
        if status == self._EndOfMedia and self.stage == "guide" and self.guide_gen == self.gen:
            self.engine.request("guide_finished", self.gen)        # played to the end: on to the countdown
        elif status == self._InvalidMedia:
            self.on_media_error()

    def on_media_error(self, *_):
        if not self.on_word_page():
            return
        self.video.set_state("failed")
        if self.stage == "guide" and self.guide_gen == self.gen:
            self.guide_gen = None                                   # a failed video never counts as watched
            self.coach.show_guide(self.target, "failed")

    # ------------------------------------------------------------ settings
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
        free_signing = self.target is None and self.pages.currentWidget() is self.home
        if free_signing:
            self.engine.active = False
            self._restart()             # invalidate an ASL result already in flight before the modal
        self.engine.show_hand_labels = True
        self.settings_dialog = SettingsDialog(self)
        self.settings_dialog.exec()
        self.settings_dialog = None
        self.engine.show_hand_labels = False
        if free_signing:
            self.engine.active = True

    # ------------------------------------------------------------ engine signals
    def _phone_overlay(self):
        camera = self.camera
        text, color = camera._pill_text(english=True)
        signing = camera.ready and camera.stage in ("asl", "ksl")
        self.engine.phone_overlay = {
            "type": "camera", "text": text, "color": color,
            "line": camera.status.get("line") if signing else None,
            "recording": signing and bool(camera.status.get("recording")),
            "countdown": camera.countdown, "notice": camera.notice,
        }

    def on_frame(self, img):
        self.camera.set_image(img)

    def on_status(self, st):
        self.camera.status = st
        if self.bonus is not None and self.on_bonus_page():
            coach = self.bonus_page.coach
            if self.stage == "ksl":
                if st["recording"]:
                    self.showing_result = False
                    coach.show_watching(st["still"] / self.still_sec, st["elapsed"], self.max_sec)
                elif not self.showing_result and coach.is_watching():   # 수어가 끝나면 원래 안내로 (단어 · 몇 번째)
                    b = self.bonus
                    coach.show_ready_line(self._bonus_sign(), b["part"] + 1,
                                          len(b["script"]["lines"][b["i"]]["parts"]))
            return
        if not self.target:
            return
        recording = st["recording"]
        if self.stage == "asl" and not self.on_word_page():
            if recording:
                self.showing_result = False
                self.panel.show_watching(st["still"] / self.still_sec, st["elapsed"], self.max_sec)
            elif not self.showing_result and self.panel.stack.currentWidget() is self.panel.watching:
                self.panel.show_ready(self.target)       # the movement was too short to count: back to the steps
        elif self.stage == "ksl" and self.on_word_page():
            if recording:
                self.showing_result = False
                self.coach.show_watching(st["still"] / self.still_sec, st["elapsed"], self.max_sec)
            elif not self.showing_result and self.coach.is_watching():
                self.coach.show_ready(self.target)

    @staticmethod
    def _detail(r):
        """Score line for an accepted prediction. confidence: the top score of a trained model
        (ASL, KSL). ratio: the DTW distance ratio, for the KSL words the model did not learn."""
        pred = r.get("prediction") or {}
        if not pred.get("recognized"):
            return ""
        if pred.get("language") in ("asl", "ksl") and pred.get("confidence") is not None:
            return f"{pred['language'].upper()} · confidence {pred['confidence']:.0%}"
        if pred.get("language") == "ksl" and pred.get("ratio") is not None:
            return f"KSL · distance ratio {pred['ratio']:.2f} (lower is closer)"
        return ""

    def _count(self, ok, word_done=False):
        self.stats["tries"] += 1
        if ok:
            self.stats["correct"] += 1
        if word_done:
            self._mark_done(self.target)
        self._update_score()
        self.showing_result = True

    def on_step(self, r):
        if r["gen"] != self.gen:
            return                                       # from a round the user already left
        if self.bonus is not None:
            if self.on_bonus_page():
                self._bonus_step(r)
            return
        if self.target is None:
            if (r["event"] == "guide_requested" and self.pages.currentWidget() is self.home
                    and (r.get("prediction") or {}).get("recognized")
                    and (r.get("prediction") or {}).get("language") == "asl"):
                self._confirm_recognized(r)
            return
        ev, state = r["event"], r["state"]
        info = WORD_BY_KEY[self.target]
        if ev == "guide_requested" and r["target"]["label"] != self.target:
            # ASL was recognised, but as another word than the picked card: stay in the ASL step
            seen = WORD_BY_KEY[r["target"]["label"]]["label"]
            detail = self._detail(r)
            self._restart()
            self._count(False)
            self.panel.show_result("try", "Not quite",
                                   f"That looked like “{seen}” in ASL. Let's sign “{info['label']}” again.", detail)
            return
        self._set_stage(state)
        if ev == "guide_requested":
            if self.on_word_page():                 # replay_guide: next round, or "Watch again" after a miss
                self._start_watch()
            else:
                self._open_word_page(r.get("guide"))
        elif ev == "ksl_started":
            self.showing_result = False
            self.coach.show_ready(self.target)
        elif ev == "unrecognized" and state == "asl" and \
                (r.get("prediction") or {}).get("reason") == "background_closer":
            self.showing_result = True                   # raising / lowering the hands only: not counted as a try
            self.panel.show_result("unknown", "That looked like a preparation movement",
                                   f"Lower your hands, then sign the whole “{info['label']}” in ASL again.")
        elif ev == "unrecognized" and state == "asl":
            self._count(False)
            self.panel.show_result("unknown", "Hmm, I couldn't tell",
                                   f"Lower your hands, then sign “{info['label']}” in ASL again. "
                                   "Keep your hands and shoulders in the picture.")
        elif ev in ("unrecognized", "mismatched", "form_mismatch"):
            self._count(False)
            self._show_fix(r)
        elif ev == "matched":
            tip = tip_hint(r)
            if tip and self.tipped_reps >= 2:
                self._set_stage("ksl")
                self._count(False)
                self.coach.show_result("almost", tip[0], tip[1], self._detail(r), buttons=("again",))
                self.camera.update()
                return
            self.reps += 1
            if tip:
                self.tipped_reps += 1
            added = tip is not None and self.need < MAX_REPS
            if added:
                self.need = MAX_REPS
                self.word_page.set_total(self.need)
                self.camera.show_notice("+1 practice added", f"Now sign it correctly {self.need} times")
            done = self.reps >= self.need
            self._count(True, word_done=done)
            self.word_page.stars.set(self.reps)
            detail = "   ·   ".join(t for t in ("1 more practice added" if added else "", self._detail(r)) if t)
            if done:
                self.coach.show_result("ok", f"All {self.need} done. Great job!",
                                       f"Tip: {tip[1]}" if tip else
                                       f"You signed “{info['ko']}” correctly {self.need} times.", detail)
                QTimer.singleShot(TIP_MS if tip else 500 if MOTION else 0,                  # star pops first
                                  lambda gen=self.gen: self._celebrate(gen))
            else:
                self.coach.show_result("ok", f"Correct! {self.reps} of {self.need}",
                                       f"Tip: {tip[1]}" if tip else "Watch the video once more, then sign it again.",
                                       detail)
                QTimer.singleShot(TIP_MS if tip else NEXT_ROUND_MS, lambda gen=self.gen: self._next_round(gen))
        if state == "preparing":
            secs = max(1, math.ceil(r["remaining_seconds"]))
            self._countdown_sound(secs)
            self.camera.countdown = secs
            self.coach.show_prepare(self.target, secs)
        elif self.camera.countdown is not None:
            self._countdown_sound(None)
            self.camera.countdown = None
        self.camera.update()

    def _countdown_sound(self, secs):
        """준비 카운트다운 효과음: 숫자가 바뀔 때 "똑", 끝나고 따라 하기가 시작되면 "띠리링".
        결과는 초당 여러 번 오므로 숫자가 바뀐 순간에만 낸다. secs=None: 카운트다운이 끝남."""
        if secs is None:
            if self.camera.countdown is not None and self.stage == "ksl":
                sounds.play("go")
        elif secs != self.camera.countdown:
            sounds.play("tick")

    def _show_fix(self, r):
        """A KSL try that did not count: what to fix (from the form check), and what the recogniser saw."""
        ev, info = r["event"], WORD_BY_KEY[self.target]
        if (r.get("prediction") or {}).get("reason") == "background_closer" and not both_hands_hint(r):
            self.coach.show_result("unknown", "That looked like a preparation movement",
                                   "Lower your hands, then perform the whole sign again.", buttons=("again",))
            return
        hints = fix_hints(r.get("feedback"))
        title, fix = hints[0] if hints else (None, None)
        detail = [f"Also: {hints[1][0].lower()}"] if len(hints) > 1 else []
        if ev == "form_mismatch":
            kind, text = "almost", f"Right word! {fix}"
        elif ev == "mismatched":
            seen = WORD_BY_KEY.get((r.get("prediction") or {}).get("label"), {}).get("ko", "another word")
            kind, title = "try", title or "Not quite"
            text = f"That looked like “{seen}”. " + (fix or f"Watch again, or sign “{info['ko']}” once more.")
        else:
            kind, title = "unknown", title or "Hmm, I couldn't tell"
            text = fix or "Lower your hands and sign again. Keep your hands and shoulders in the picture."
        if self._detail(r):
            detail.append(self._detail(r))
        self.coach.show_result(kind, title, text, "   ·   ".join(detail), buttons=("again",))

    def on_pipeline_ready(self, error):
        self.pipe_ready, self.pipe_error = error is None, error
        self.camera.ready = self.pipe_ready
        if error and self.target:
            self._show_pipe_error()
        self.camera.update()

    def _show_pipe_error(self):
        self.showing_result = True
        self.panel.show_result("unknown", "Recognition isn't available",
                               "The sign recognisers could not be loaded, so signs can't be checked right now.",
                               self.pipe_error, buttons=False)

    def on_pipeline_error(self, message):
        if self.bonus is not None and self.on_bonus_page():
            self.showing_result = True
            self.bonus_page.coach.show_result("unknown", "Something went wrong",
                                              "Skip this line, or go back to the main screen.", message,
                                              buttons=("skip",))
            return
        if not self.target:
            return
        self.showing_result = True
        if self.on_word_page():
            self.coach.show_result("unknown", "Something went wrong", "Press R to start this word again.", message)
        else:
            self.panel.show_result("unknown", "Something went wrong", "Press “Start over” to try this word again.",
                                   message)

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

    def closeEvent(self, e):
        self._stop_video()
        self.engine.stop()             # the worker finishes its current call, closes the pipeline, then the camera
        super().closeEvent(e)


def main(args):
    if hasattr(Qt, "HighDpiScaleFactorRoundingPolicy"):
        QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    theme.load_fonts()
    app.setFont(font(16, 500))
    app.setStyleSheet(theme.stylesheet())
    sounds.init(app)                          # 효과음: 버튼 클릭 · 카드 호버 · 카운트다운
    win = MainWindow(phone="--phone" in args)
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
