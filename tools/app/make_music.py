"""Sign Practice 배경 음악 만들기: 합성으로 assets/sounds/music.wav (77초, 끊김 없이 반복)를 만든다.

퀴즈 게임 대기 화면 분위기(발랄하지만 살짝 긴장되는 일렉트로닉 펑크 BGM)로 직접 작곡한 곡이다.
특정 곡의 멜로디나 편곡을 가져오지 않았다. 다시 만들려면 (음을 바꾼 뒤):
    .venv\\Scripts\\python.exe tools\\app\\make_music.py

    100 BPM, A단조. 32마디 = 4부분 (각 8마디, 약 19초):
      1~2  Am7 Am7 Fmaj7 E7 ×4
      3    Dm7 G7 Cmaj7 Am7 Dm7 G7 Fmaj7 E7
      4    같은 코드, 마림바가 반 마디씩 한 옥타브 위로. 마지막 마디는 드럼을 빼고
           째깍 소리 + 반음씩 올라가는 마림바로 긴장 → 다시 1로
    악기: 16분음표 마림바 · 펑키 베이스(고스트 노트, 옥타브 점프) · 킥/박수/하이햇 · 퀴즈 시계 째깍 (신스 없음)
"""
import os
import wave

import numpy as np

RATE = 24000
BPM = 100                                             # 120은 너무 빨라서 낮춤
STEP = 60 / BPM / 4                                   # 16분음표 (100 BPM이면 0.15초), 한 마디 = 16칸
BAR_STEPS = 16
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "sounds", "music.wav")

# 코드: (베이스 근음 MIDI, 화음 음정)
CHORDS = {"Am7": (33, (0, 3, 7, 10)), "Fmaj7": (29, (0, 4, 7, 11)), "E7": (28, (0, 4, 7, 10)),
          "Dm7": (38, (0, 3, 7, 10)), "G7": (31, (0, 4, 7, 10)), "Cmaj7": (36, (0, 4, 7, 11))}
PART_A = ["Am7", "Am7", "Fmaj7", "E7"] * 2
PART_B = ["Dm7", "G7", "Cmaj7", "Am7", "Dm7", "G7", "Fmaj7", "E7"]
SONG = PART_A + PART_A + PART_B + PART_B                # 32마디

BREAK_BAR = 31                                          # 드럼이 빠지는 마지막 마디

# 마림바: 16칸 중 치는 칸과 화음 안 몇 번째 음인지 (통통 튀는 엇박 무늬)
MARIMBA = [(0, 0), (2, 2), (3, 1), (5, 3), (6, 2), (8, 0), (10, 3), (11, 1), (13, 2), (14, 3)]
# 베이스: (칸, 근음에서 반음, 길이(칸), 세기). 7 = 5도, 12 = 옥타브, "7th" = 코드의 7음
BASS = [(0, 0, 2, 1.0), (3, 0, 1, 0.45), (4, 12, 1, 0.8), (6, 0, 2, 0.95), (8, 7, 1, 0.85),
        (10, "7th", 1, 0.8), (11, 12, 1, 0.7), (13, 7, 1, 0.6), (14, 0, 2, 0.9)]
KICK = [0, 6, 8]
CLAP = [4, 12]
HAT = [0.5, 0.22, 0.8, 0.22]                           # 16분음표마다 세기 (8분 엇박을 세게)


def hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def t_axis(dur):
    return np.arange(int(dur * RATE)) / RATE


def marimba(midi):
    t = t_axis(0.35)
    f = hz(midi)
    return (np.sin(2 * np.pi * f * t) * np.exp(-t / 0.13)
            + 0.35 * np.sin(2 * np.pi * 4 * f * t) * np.exp(-t / 0.018)
            + 0.08 * np.sin(2 * np.pi * 9.2 * f * t) * np.exp(-t / 0.006)) * np.clip(t / 0.0015, 0, 1)


def bass(midi, dur):
    """펑키 베이스: 높은 배음이 먼저 사라지는 퉁김 (필터가 닫히는 느낌)."""
    t = t_axis(dur + 0.04)
    ph = 2 * np.pi * hz(midi) * t
    y = np.sin(ph) + sum(np.sin(k * ph) / k * np.exp(-t * k / 0.09) for k in range(2, 7))
    gate = np.clip((dur + 0.04 - t) / 0.03, 0, 1)
    return y * np.clip(t / 0.003, 0, 1) * np.exp(-t / 0.3) * gate


_rng = np.random.default_rng(11)


def noise(dur, decay, bright):
    n = _rng.standard_normal(int(dur * RATE))
    for _ in range(bright):                            # 차분할수록 고음만 남는다
        n = np.diff(n, prepend=0)
    return n / np.abs(n).max() * np.exp(-t_axis(dur) / decay)


def kick():
    t = t_axis(0.3)
    f = 48 + 110 * np.exp(-t / 0.025)
    return np.sin(2 * np.pi * np.cumsum(f) / RATE) * np.exp(-t / 0.13) + noise(0.3, 0.003, 3) * 0.3


def clap():
    y = np.zeros(int(0.2 * RATE))
    for i, d in enumerate((0, 0.009, 0.018)):        # 손뼉 세 번이 겹친 소리
        j = int(d * RATE)
        y[j:] += noise(0.2, 0.012 if i < 2 else 0.07, 2)[:len(y) - j]
    return y


def tick():
    """퀴즈 시계 째깍."""
    t = t_axis(0.04)
    return (np.sin(2 * np.pi * 2400 * t) + 0.5 * np.sin(2 * np.pi * 3700 * t)) * np.exp(-t / 0.008)


def place(buf, step, s, gain):
    """step(16분음표 칸)에 소리를 더한다. 곡 끝을 넘는 꼬리는 처음으로 감아 이음매 없이 반복되게."""
    i = int(round(step * STEP * RATE)) % len(buf)
    np.add.at(buf, (i + np.arange(len(s))) % len(buf), s * gain)


def voicing(root, intervals):
    """코드 음을 마림바 음역(A3~G5)에 모은다."""
    base = 57 + (root - 57) % 12                       # A3 이상에서 가장 낮은 근음
    return [base + iv for iv in intervals]


def main():
    n = int(len(SONG) * BAR_STEPS * STEP * RATE)
    rest = np.zeros(n)
    hat_c, hat_o, kk, cl, tk = noise(0.05, 0.012, 4), noise(0.25, 0.09, 4), kick(), clap(), tick()
    for b, name in enumerate(SONG):
        s0 = b * BAR_STEPS
        root, iv = CHORDS[name]
        notes = voicing(root, iv)
        brk = b == BREAK_BAR
        for step, k in MARIMBA:                                    # 마림바
            m = notes[k] + (12 if b >= 24 and step >= 8 else 0)    # 4부분은 뒤 반 마디를 한 옥타브 위로
            if brk:
                m = notes[0] + step                                # 마지막 마디: 반음씩 올라가며 긴장
            place(rest, s0 + step, marimba(m), 0.16)
        if brk:
            place(rest, s0, bass(root, 8 * STEP), 0.4)             # 베이스 한 번 길게
        else:
            for step, off, length, vel in BASS:                    # 베이스
                semis = iv[3] if off == "7th" else off
                place(rest, s0 + step, bass(root + semis, length * STEP), 0.42 * vel)
            for step in KICK + ([14] if b % 4 == 3 else []):       # 4마디마다 끝에 킥 하나 더
                place(rest, s0 + step, kk, 0.6)
            for step in CLAP:
                place(rest, s0 + step, cl, 0.22)
            for step in range(16):
                if step == 14 and b % 2 == 1:
                    place(rest, s0 + step, hat_o, 0.12)            # 두 마디마다 열린 하이햇
                elif not (step == 15 and b % 2 == 1):
                    place(rest, s0 + step, hat_c, 0.16 * HAT[step % 4])
        for step in range(0, 16, 2):                               # 퀴즈 시계: 평소엔 아주 작게, 마지막 마디는 크게
            place(rest, s0 + step, tk, (0.12 if brk else 0.035) * (1.3 if step % 4 == 0 else 1))
    y = np.tanh(1.3 * rest / np.abs(rest).max()) / np.tanh(1.3) * 0.7
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with wave.open(OUT, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((y * 32767).astype("<i2").tobytes())
    print("저장:", OUT, f"({len(y) / RATE:.0f}초)")


if __name__ == "__main__":
    main()
