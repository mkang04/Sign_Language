"""Sign Practice 효과음 만들기: 짧은 사인파 합성으로 assets/sounds/*.wav를 만든다 (외부 소리 파일 없음).

밝고 통통 튀는 연습 앱 느낌으로 직접 만든 소리다. 다시 만들려면 (소리를 바꾼 뒤):
    .venv\\Scripts\\python.exe tools\\app\\make_sounds.py

    click.wav   버튼 · 카드 누를 때: 위로 휘는 짧은 "뽁"
    hover.wav   단어 카드 위에 마우스를 올릴 때: 아주 작은 "틱"
    tick.wav    준비 카운트다운 숫자가 바뀔 때: 마림바 같은 "똑"
    go.wav      카운트다운이 끝나고 따라 하기 시작: 세 음이 올라가는 "띠리링"
"""
import os
import wave

import numpy as np

RATE = 44100
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "sounds")


def env(n, attack, decay):
    """빠르게 올라갔다가 지수로 줄어드는 음량 곡선 (attack, decay: 초)."""
    t = np.arange(n) / RATE
    a = np.clip(t / attack, 0, 1) if attack > 0 else np.ones(n)
    return a * np.exp(-t / decay)


def tone(f0, f1, dur, attack=0.003, decay=0.05, partials=((1, 1.0),)):
    """f0 -> f1 Hz로 휘는 음 (지수 보간). partials: (배수, 세기)."""
    n = int(dur * RATE)
    f = f0 * (f1 / f0) ** (np.arange(n) / n)
    phase = 2 * np.pi * np.cumsum(f) / RATE
    y = sum(w * np.sin(k * phase) for k, w in partials)
    return y * env(n, attack, decay)


def mix(parts, dur):
    """(시작 초, 소리) 목록을 하나로."""
    y = np.zeros(int(dur * RATE))
    for start, s in parts:
        i = int(start * RATE)
        j = min(len(y), i + len(s))
        y[i:j] += s[:j - i]
    return y


def save(name, y, peak):
    y = y / max(1e-9, np.abs(y).max()) * peak
    fade = int(0.004 * RATE)                         # 끝을 부드럽게 (딸깍 소리 방지)
    y[-fade:] *= np.linspace(1, 0, fade)
    os.makedirs(OUT, exist_ok=True)
    with wave.open(os.path.join(OUT, f"{name}.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((y * 32767).astype("<i2").tobytes())


def main():
    save("click", tone(480, 900, 0.09, decay=0.035, partials=((1, 1.0), (2, 0.25))), 0.8)
    save("hover", tone(1400, 1650, 0.05, attack=0.002, decay=0.012), 0.5)
    marimba = ((1, 1.0), (3.9, 0.35), (9.2, 0.08))
    save("tick", tone(784, 784, 0.16, attack=0.002, decay=0.045, partials=marimba), 0.8)
    bell = ((1, 1.0), (2, 0.3), (3, 0.12))
    notes = [(0.0, 784), (0.07, 1047), (0.14, 1319)]   # 솔 · 도 · 미 (위로 올라가는 세 음)
    save("go", mix([(t, tone(f, f, 0.34, decay=0.09 if i < 2 else 0.16, partials=bell))
                    for i, (t, f) in enumerate(notes)], 0.5), 0.8)
    print("저장:", OUT)


if __name__ == "__main__":
    main()
