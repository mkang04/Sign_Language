"""Design tokens for the Sign Practice app (claymorphism: chunky rounded cards, soft double shadows, warm accent).

Colour roles are tokens; widgets never use raw hex. Text pairs keep WCAG contrast: body text >= 4.5:1,
large bold text (>= 24 px) >= 3:1. check_contrast() prints every pair so a palette change can be re-verified:
    .venv\\Scripts\\python.exe tools\\app\\theme.py
"""
import ctypes
import os

from PySide6.QtGui import QColor, QFont, QFontDatabase

HERE = os.path.dirname(os.path.abspath(__file__))

C = {
    "bg": "#F5F2EC",            # warm paper
    "surface": "#FFFFFF",
    "surface_alt": "#FBF8F3",
    "ink": "#1F1B2E",           # primary text
    "muted": "#5E5873",         # secondary text (>= 4.5:1 on surface and bg)
    "line": "#E8E2D8",
    "primary": "#FFB22C",       # warm yellow: main action
    "primary_deep": "#E39400",  # its clay edge
    "on_primary": "#1F1B2E",
    "focus": "#2563EB",
    "ok": "#15803D", "ok_soft": "#DCFCE7",
    "try": "#BE123C", "try_soft": "#FFE4E8",
    "almost": "#B45309", "almost_soft": "#FEF3C7",
    "rec": "#E11D48",
    "camera_bg": "#2A2438",
}

# The words to practise, in the order of the first screen (keys 1-4). Colours are large-text safe with their text colour.
WORDS = [
    {"word": "yes", "label": "Correct", "ko": "네", "fill": "#0D9488", "edge": "#0A7068", "text": "#FFFFFF"},
    {"word": "no", "label": "No", "ko": "아니요", "fill": "#E8435E", "edge": "#B92D45", "text": "#FFFFFF"},
    {"word": "hello", "label": "Hello", "ko": "안녕하세요", "fill": "#FFB22C", "edge": "#A86800", "text": "#1F1B2E"},
    {"word": "what", "label": "What", "ko": "무엇", "fill": "#2563EB", "edge": "#1D4ED8", "text": "#FFFFFF"},
]
# Words unlocked later (not counted for the bonus stage): 이름 appears on the home screen after the bonus stage.
EXTRA_WORDS = [
    {"word": "name", "label": "Name", "ko": "이름", "fill": "#EA580C", "edge": "#C2410C", "text": "#FFFFFF"},
]
# Not practised: the hand points of 당신 are tracked too poorly to learn it (2026-12-28). The ASL model still knows the
# word (its ID 4 stays), so the app needs its name when that is what it saw. Move it to WORDS to bring it back.
OFF_WORDS = [
    {"word": "you", "label": "You", "ko": "당신", "fill": "#7C3AED", "edge": "#5B21B6", "text": "#FFFFFF"},
]
WORD_BY_KEY = {w["word"]: w for w in WORDS + EXTRA_WORDS + OFF_WORDS}

RADIUS = {"card": 24, "chip": 14, "button": 16}
SPACE = {"xs": 4, "sm": 8, "md": 16, "lg": 24, "xl": 32, "xxl": 48}
FONT_FAMILY = "Baloo 2"
FALLBACKS = ["Malgun Gothic", "Segoe UI"]   # Hangul and anything Baloo 2 lacks


def load_fonts():
    QFontDatabase.addApplicationFont(os.path.join(HERE, "assets", "Baloo2[wght].ttf"))


def font(px, weight=500):
    f = QFont()
    f.setFamilies([FONT_FAMILY] + FALLBACKS)
    f.setPixelSize(px)
    f.setWeight(QFont.Weight(weight))
    return f


def qc(name, alpha=None):
    c = QColor(C[name] if name in C else name)
    if alpha is not None:
        c.setAlpha(alpha)
    return c


def reduced_motion():
    """Windows 'Show animations in Windows' off -> no UI animation."""
    try:
        value = ctypes.c_bool()
        ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(value), 0)   # SPI_GETCLIENTAREAANIMATION
        return not value.value
    except (AttributeError, OSError):
        return False


def stylesheet():
    return f"""
    QWidget#Root {{ background: {C['bg']}; }}
    QLabel {{ color: {C['ink']}; }}
    QToolTip {{ background: {C['ink']}; color: #FFFFFF; border: none; padding: 6px 10px; border-radius: 8px; }}

    QPushButton {{
        min-height: 48px; padding: 0 22px; border-radius: {RADIUS['button']}px;
        font-family: '{FONT_FAMILY}', 'Malgun Gothic'; font-size: 17px; font-weight: 700;
    }}
    QPushButton[kind="primary"] {{
        background: {C['primary']}; color: {C['on_primary']};
        border: 3px solid {C['primary_deep']}; border-bottom-width: 6px;
    }}
    QPushButton[kind="primary"]:hover {{ background: #FFC24F; }}
    QPushButton[kind="primary"]:pressed {{ border-bottom-width: 3px; padding-top: 3px; }}
    QPushButton[kind="secondary"] {{
        background: {C['surface']}; color: {C['ink']};
        border: 3px solid {C['line']}; border-bottom-width: 6px;
    }}
    QPushButton[kind="secondary"]:hover {{ background: {C['surface_alt']}; }}
    QPushButton[kind="secondary"]:pressed {{ border-bottom-width: 3px; padding-top: 3px; }}
    QPushButton:focus {{ outline: none; border-color: {C['focus']}; }}
    QPushButton:disabled {{ background: {C['line']}; color: {C['muted']}; border-color: {C['line']}; }}

    QPushButton[kind="segment"] {{
        min-height: 40px; min-width: 64px; padding: 0 14px; border-radius: 12px; border: 2px solid transparent;
        background: transparent; color: {C['muted']}; font-size: 16px;
    }}
    QPushButton[kind="segment"]:checked {{ background: {C['surface']}; color: {C['ink']}; border-color: {C['line']}; }}
    QPushButton[kind="segment"]:hover:!checked {{ color: {C['ink']}; }}
    QPushButton[kind="segment"]:focus {{ border-color: {C['focus']}; }}
    QFrame#Segment {{ background: #EFEAE1; border-radius: 16px; }}

    QPushButton[kind="option"] {{
        min-height: 52px; padding: 0 16px; text-align: left; border-radius: 16px; font-size: 16px;
        background: {C['surface']}; color: {C['ink']}; border: 3px solid {C['line']};
    }}
    QPushButton[kind="option"]:checked {{ background: #FFF4DB; border-color: {C['primary_deep']}; }}
    QPushButton[kind="option"]:hover:!checked {{ background: {C['surface_alt']}; }}
    QPushButton[kind="option"]:focus {{ border-color: {C['focus']}; }}
    QPushButton[kind="option"]:disabled {{ background: transparent; color: {C['muted']}; border-style: dashed; }}

    QToolButton#IconButton {{
        min-width: 48px; min-height: 48px; border-radius: 16px; background: {C['surface']};
        border: 3px solid {C['line']}; border-bottom-width: 5px;
    }}
    QToolButton#IconButton:hover {{ background: {C['surface_alt']}; }}
    QToolButton#IconButton:focus {{ border-color: {C['focus']}; }}

    QCheckBox {{ color: {C['ink']}; font-size: 16px; spacing: 12px; min-height: 44px; }}
    QCheckBox::indicator {{ width: 26px; height: 26px; border-radius: 8px; border: 3px solid {C['line']};
                            background: {C['surface']}; }}
    QCheckBox::indicator:checked {{ background: {C['primary']}; border-color: {C['primary_deep']};
                                    image: url({os.path.join(HERE, 'assets', 'check.svg').replace(os.sep, '/')}); }}
    QCheckBox:focus {{ color: {C['focus']}; }}
    QDialog {{ background: {C['bg']}; }}
    """


# ---------------------------------------------------------------- contrast check
def _lum(hex_):
    c = QColor(hex_)
    def ch(v):
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    return 0.2126 * ch(c.red()) + 0.7152 * ch(c.green()) + 0.0722 * ch(c.blue())


def contrast(a, b):
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def check_contrast():
    pairs = [("ink on surface", C["ink"], C["surface"], 4.5), ("muted on surface", C["muted"], C["surface"], 4.5),
             ("muted on bg", C["muted"], C["bg"], 4.5), ("ink on primary", C["on_primary"], C["primary"], 4.5),
             ("ok on ok_soft", C["ok"], C["ok_soft"], 4.5), ("try on try_soft", C["try"], C["try_soft"], 4.5),
             ("almost on almost_soft", C["almost"], C["almost_soft"], 4.5),
             ("white on camera_bg", "#FFFFFF", C["camera_bg"], 4.5)]
    pairs += [(f"{w['label']} card text (large bold)", w["text"], w["fill"], 3.0) for w in WORDS]
    pairs += [(f"{w['label']} card edge vs bg (non-text)", w["edge"], C["bg"], 3.0) for w in WORDS]
    ok = True
    for name, fg, bg, need in pairs:
        r = contrast(fg, bg)
        ok &= r >= need
        print(f"{'OK  ' if r >= need else 'FAIL'} {r:5.2f}:1 (need {need}) {name}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if check_contrast() else 1)
