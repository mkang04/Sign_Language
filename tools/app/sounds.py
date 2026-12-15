"""Sign Practice 효과음(버튼 클릭, 단어 카드 호버, 준비 카운트다운)과 배경 음악.

    import sounds
    sounds.init(app)        # QApplication을 만든 뒤 한 번: 소리를 읽고, 모든 버튼에 클릭음을 단다
    sounds.play("tick")     # click / hover / tick / go

소리 파일은 assets/sounds/*.wav (효과음은 make_sounds.py, 배경 음악 music.wav는 make_music.py로 직접 합성). 파일이 없거나 소리 장치가 없으면 조용히 넘어간다.
끄기/켜기: 헤더의 스피커 버튼 (M) = sounds.set_muted(). 환경 변수 SIGN_APP_MUTE=1이면 꺼진 채로 시작.
"""
import os

from PySide6.QtCore import QEvent, QObject, Qt, QUrl
from PySide6.QtWidgets import QAbstractButton

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "sounds")
VOLUME = {"click": 0.45, "hover": 0.2, "tick": 0.5, "go": 0.55}
MUTED = os.environ.get("SIGN_APP_MUTE") == "1"

MUSIC_VOLUME = 0.16                                  # 배경 음악은 효과음보다 작게 (말·안내 소리를 가리지 않게)

_effects = {}
_music = None
_filter = None


class _ClickSound(QObject):
    """앱 전체 이벤트 필터: 켜져 있는 버튼을 왼쪽 클릭하면 클릭음 (QPushButton, 단어 카드 등 모든 QAbstractButton)."""

    def eventFilter(self, obj, ev):
        if (ev.type() == QEvent.MouseButtonPress and isinstance(obj, QAbstractButton) and obj.isEnabled()
                and ev.button() == Qt.LeftButton):
            play("click")
        return False


def init(app):
    global _filter
    if _filter is not None:
        return
    try:
        from PySide6.QtMultimedia import QSoundEffect
    except ImportError:
        return
    for name, volume in VOLUME.items():
        path = os.path.join(DIR, f"{name}.wav")
        if not os.path.exists(path):
            continue
        e = QSoundEffect(app)
        e.setSource(QUrl.fromLocalFile(path))
        e.setVolume(volume)
        _effects[name] = e
    _filter = _ClickSound(app)
    app.installEventFilter(_filter)
    _load_music(app, QSoundEffect)


def _load_music(app, QSoundEffect):
    global _music
    path = os.path.join(DIR, "music.wav")
    if not os.path.exists(path):
        return
    _music = QSoundEffect(app)
    _music.setSource(QUrl.fromLocalFile(path))
    _music.setVolume(MUSIC_VOLUME)
    _music.setLoopCount(QSoundEffect.Loop.Infinite.value)  # 끝나면 처음부터 (32초 곡이 이음매 없이 반복)
    _music.setMuted(MUTED)
    _music.play()                                    # 아직 읽는 중이면 다 읽은 뒤 재생된다


def is_muted():
    return MUTED


def set_muted(on):
    global MUTED
    MUTED = bool(on)
    if _music is not None:                           # 버튼 하나로 효과음과 배경 음악을 같이 끄고 켠다
        _music.setMuted(MUTED)                       # stop() 뒤 play()는 무한 반복이 다시 안 돌아서, 음만 끈다


def play(name):
    e = _effects.get(name)
    if e is not None and not MUTED:
        e.play()
