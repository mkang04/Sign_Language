"""카메라 없이 기준 키포인트를 변형하고 원본과 실시간 비교합니다.

실행: .venv/Scripts/python.exe tools/ksl/keypoint_playground.py
손목을 마우스로 끌거나 슬라이더를 조절합니다. 원본 파일은 변경하지 않습니다.
"""

from copy import deepcopy
import json
import math
from pathlib import Path
import time

try:
    from . import evaluate_wrist as ev
except ImportError:
    import evaluate_wrist as ev

WORDS = {"무엇": "what", "안녕하세요": "hello", "예": "yes", "당신": "you", "아니": "no"}
HANDS = {"오른손": "right", "왼손": "left"}
DEFAULT = (0., 0., 1., 0.)


def normalized(frame, point):
    left, right = (ev.pose_point(frame, j) for j in (11, 12))
    if left is None or right is None or point is None:
        return None
    scale = math.dist(left, right)
    if scale < 1:
        return None
    return ((point[0] - (left[0] + right[0]) / 2) / scale,
            (point[1] - (left[1] + right[1]) / 2) / scale)


def deform(record, bounds, transforms):
    """Shift wrist+hand together, scale its trajectory, and bend distal finger chains."""
    result = deepcopy(record)
    anchors = {}
    for frame in result["frames"]:
        if not bounds[0] <= frame["frame"] <= bounds[1]:
            continue
        for hand, (dx, dy, amplitude, bend) in transforms.items():
            wrist = ev.pose_point(frame, ev.WRISTS[hand])
            point = normalized(frame, wrist)
            if point is None:
                continue
            anchor = anchors.setdefault(hand, point)
            left, right = (ev.pose_point(frame, j) for j in (11, 12))
            scale = math.dist(left, right)
            shift = [((point[i] - anchor[i]) * (amplitude - 1) + offset) * scale
                     for i, offset in enumerate((dx, dy))]
            pose = frame["pose"][ev.WRISTS[hand]]
            frame["pose"][ev.WRISTS[hand]] = [pose[0] + shift[0], pose[1] + shift[1], *pose[2:]]
            landmarks = frame.get(f"{hand}_hand")
            if not landmarks:
                continue
            for i, p in enumerate(landmarks):
                if p is not None:
                    landmarks[i] = [p[0] + shift[0], p[1] + shift[1], *p[2:]]
            angle = math.radians(bend)
            for base in (1, 5, 9, 13, 17):
                if len(landmarks) <= base + 3 or landmarks[base + 1] is None:
                    continue
                pivot = landmarks[base + 1]
                for i in (base + 2, base + 3):
                    p = landmarks[i]
                    if p is not None:
                        x, y = p[0] - pivot[0], p[1] - pivot[1]
                        landmarks[i] = [pivot[0] + x * math.cos(angle) - y * math.sin(angle),
                                        pivot[1] + x * math.sin(angle) + y * math.cos(angle), *p[2:]]
    return result


class Playground:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk, self.root = tk, ttk, root
        root.title("수어 키포인트 변형 · 원본 비교")
        root.geometry("1240x860")
        self.playing, self.pending, self.drag = False, None, None
        self.word = tk.StringVar(value="안녕하세요")
        self.signer = tk.StringVar(value="REAL01")
        self.hand = tk.StringVar(value="오른손")
        self.speed = tk.DoubleVar(value=.75)
        top = ttk.Frame(root, padding=8)
        top.pack(fill="x")
        for label, variable, values in (("수어", self.word, list(WORDS)),
                                         ("수어자", self.signer, [f"REAL{i:02}" for i in range(1, 6)]),
                                         ("수정할 손", self.hand, list(HANDS))):
            ttk.Label(top, text=label).pack(side="left", padx=5)
            box = ttk.Combobox(top, textvariable=variable, values=values, state="readonly", width=12)
            box.pack(side="left")
            box.bind("<<ComboboxSelected>>", lambda e, v=variable: self.select_hand() if v is self.hand else self.load())
        ttk.Button(top, text="재생 / 일시정지", command=self.toggle).pack(side="left", padx=12)
        ttk.Button(top, text="변형 초기화", command=self.reset).pack(side="left")
        ttk.Label(top, text="재생 배속").pack(side="left", padx=5)
        tk.Scale(top, variable=self.speed, from_=.25, to=1.5, resolution=.25,
                 orient="horizontal", length=120).pack(side="left")
        body = ttk.Frame(root)
        body.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(body, bg="#191d24", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        panel = ttk.Frame(body, padding=10, width=390)
        panel.pack(side="right", fill="y")
        self.vars = [tk.DoubleVar(value=v) for v in DEFAULT]
        for label, variable, low, high, step in zip(
                ("손 좌우 이동 (어깨너비 · 오른쪽 +)", "손 높이 이동 (어깨너비 · 아래쪽 +)",
                 "손목 이동 경로 배율 (1 = 원본)", "손가락 끝 관절 회전 (도 · 2차원)"),
                self.vars, (-1., -1., 0., -120.), (1., 1., 2., 120.), (.01, .01, .05, 1.)):
            tk.Scale(panel, label=label, variable=variable, from_=low, to=high, resolution=step,
                     orient="horizontal", length=350, command=self.change).pack(fill="x")
        ttk.Label(panel, text="임시 규칙 조절 (선택한 손에 적용)").pack(anchor="w", pady=(12, 2))
        self.limit_vars = [tk.StringVar() for _ in range(4)]
        for label, variable in zip(("관절별 평균 각도 차이 최대(도)", "높이 하한 (어깨 중심 0)",
                                    "높이 상한 (아래쪽 +)", "평균 이동 거리 차이 최대"), self.limit_vars):
            line = ttk.Frame(panel)
            line.pack(fill="x")
            ttk.Label(line, text=label).pack(side="left")
            ttk.Entry(line, textvariable=variable, width=9).pack(side="right")
        ttk.Button(panel, text="규칙 적용 (빈칸은 기준 미설정)", command=self.apply_rules).pack(fill="x", pady=5)
        self.info = tk.StringVar()
        ttk.Label(panel, textvariable=self.info, justify="left", wraplength=350).pack(anchor="w", pady=6)
        ttk.Label(panel, text="하늘색: 원본 / 주황색: 변형\n손목을 끌어서 위치를 바꿀 수도 있어요.\n수치는 전체 평가 구간의 비교 결과예요.\n재생 배속은 보기만 바꾸며 점수는 같아요.\n원본·규칙파일은 변경하지 않아요.",
                  justify="left").pack(anchor="w", pady=6)
        self.frame_var = tk.IntVar(value=0)
        self.scrub = tk.Scale(root, variable=self.frame_var, from_=0, to=1,
                             orient="horizontal", command=lambda _: self.draw(), label="평가 구간 프레임")
        self.scrub.pack(fill="x")
        self.canvas.bind("<Configure>", lambda e: self.draw())
        self.canvas.bind("<ButtonPress-1>", self.start_drag)
        self.canvas.bind("<B1-Motion>", self.move_drag)
        self.canvas.bind("<ButtonRelease-1>", lambda e: setattr(self, "drag", None))
        self.load()
        self.last_time = time.monotonic()
        root.after(20, self.tick)

    def load(self):
        from tkinter import messagebox
        self.playing = False
        try:
            word = WORDS[self.word.get()]
            path, hand = ev.SIGN_PROFILES[word]
            path = path.with_name(path.name.replace("REAL01", self.signer.get()))
            self.reference = ev.read_record(path)
            self.bounds = ev.annotated_reference_range(self.reference)
            if self.bounds is None:
                raise ValueError("동작 구간 자료(data/morpheme)가 필요합니다.")
            source = Path(self.reference["source"])
            annotation = ev.ROOT / "data/morpheme" / Path(*source.parts[2:]).with_name(f"{source.name}_morpheme.json")
            duration = json.loads(annotation.read_text(encoding="utf-8-sig"))["metaData"]["duration"]
            self.fps = self.reference.get("fps") or (max(f["frame"] for f in self.reference["frames"]) + 1) / duration
            self.hands = tuple(ev.WRISTS) if hand == "both" else (hand,)
            self.transforms = {h: DEFAULT for h in ev.WRISTS}
            rules_path = Path(__file__).with_name("rules") / f"{word}.json"
            self.rules = ev.validate_rules(json.loads(rules_path.read_text(encoding="utf-8-sig"))) if rules_path.exists() else {}
            self.indices = [f["frame"] for f in self.reference["frames"] if self.bounds[0] <= f["frame"] <= self.bounds[1]]
            self.scrub.configure(to=len(self.indices) - 1)
            self.frame_var.set(0)
            self.hand.set("오른손")
            self.select_hand()
            self.recompute()
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror("기준 자료를 열 수 없어요", str(exc))

    def select_hand(self):
        hand = HANDS[self.hand.get()]
        for variable, value in zip(self.vars, self.transforms[hand]):
            variable.set(value)
        limits = self.rules.get(hand, {})
        values = (limits.get("shape_joint_error_max", ""), *limits.get("height_range", ("", "")),
                  limits.get("amplitude_error_max", ""))
        for variable, value in zip(self.limit_vars, values):
            variable.set(value)

    def reset(self):
        self.transforms = {h: DEFAULT for h in ev.WRISTS}
        self.select_hand()
        self.recompute()

    def change(self, _=None):
        if not hasattr(self, "reference"):
            return
        self.transforms[HANDS[self.hand.get()]] = tuple(v.get() for v in self.vars)
        if self.pending is not None:
            self.root.after_cancel(self.pending)
        self.pending = self.root.after(70, self.recompute)

    def apply_rules(self):
        from tkinter import messagebox
        try:
            values = [v.get().strip() for v in self.limit_vars]
            limits = {}
            if values[0]:
                limits["shape_joint_error_max"] = float(values[0])
            if values[1] or values[2]:
                limits["height_range"] = [float(values[1]), float(values[2])]
            if values[3]:
                limits["amplitude_error_max"] = float(values[3])
            rules = {**self.rules, HANDS[self.hand.get()]: limits}
            ev.validate_rules(rules)
            self.rules = rules
            self.recompute()
        except ValueError as exc:
            messagebox.showerror("규칙 값을 확인해 주세요", str(exc))

    def recompute(self):
        self.pending = None
        self.modified = deform(self.reference, self.bounds, self.transforms)
        self.original_frames = {f["frame"]: f for f in self.reference["frames"]}
        self.modified_frames = {f["frame"]: f for f in self.modified["frames"]}
        results = ev.compare(self.reference, self.modified, self.hands, self.bounds, self.bounds, dtw=True, rules=self.rules)
        status = {"pass": "범위 내", "fail": "범위 초과", "unconfigured": "기준 미설정", "insufficient_data": "검출 부족"}
        lines = []
        for hand, r in results.items():
            lines.append("[오른손]" if hand == "right" else "[왼손]")
            for key, label in (("position_error", "위치 오차"),
                               ("shape_joint_error_max", "관절별 평균 차이 최대(도)"),
                               ("amplitude_error", "평균 이동 거리 차이")):
                lines.append(f'{label}: {r[key]:.4f}' if key in r else f'{label}: 검출 부족')
            lines.append(" / ".join(f'{label}: {status[r[key + "_status"]]}' for key, label in
                                    (("shape", "모양"), ("height", "높이"), ("amplitude", "이동량"))))
            lines.append("")
        self.info.set("\n".join(lines))
        self.draw()

    def screen(self, point):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.scale = min(w / 4.5, h / 3.8)
        return w / 2 + point[0] * self.scale, h * .35 + point[1] * self.scale

    def draw(self):
        if not hasattr(self, "modified_frames"):
            return
        self.canvas.delete("all")
        index = self.indices[min(self.frame_var.get(), len(self.indices) - 1)]
        self.wrist_pixels = {}
        for frames, color, width in ((self.original_frames, "#63cfff", 4), (self.modified_frames, "#ffac59", 2)):
            frame = frames[index]
            points = {}
            for joint in ev.UPPER_BODY:
                p = normalized(frame, ev.pose_point(frame, joint))
                if p is not None:
                    points[joint] = self.screen(p)
            for hand in ev.WRISTS:
                for j, point in enumerate(frame.get(f"{hand}_hand") or []):
                    p = normalized(frame, point)
                    if p is not None:
                        points[hand, j] = self.screen(p)
            edges = list(ev.UPPER_BODY_EDGES) + [((hand, a), (hand, b)) for hand in ev.WRISTS for a, b in ev.HAND_EDGES]
            for a, b in edges:
                if a in points and b in points:
                    self.canvas.create_line(*points[a], *points[b], fill=color, width=width)
            if frames is self.modified_frames:
                for hand, joint in ev.WRISTS.items():
                    if joint in points:
                        x, y = points[joint]
                        self.wrist_pixels[hand] = (x, y)
                        self.canvas.create_oval(x - 6, y - 6, x + 6, y + 6, outline=color, width=2)
        self.canvas.create_text(15, 15, anchor="nw", fill="white",
                                text=f"원본(하늘색) / 변형(주황색) · 프레임 {index} · 정면 보기\n손목 드래그 · 조절값은 전체 동작 구간에 적용")

    def start_drag(self, event):
        for hand, point in self.wrist_pixels.items():
            if math.dist(point, (event.x, event.y)) <= 22:
                self.hand.set("오른손" if hand == "right" else "왼손")
                self.select_hand()
                self.drag = (event.x, event.y, self.vars[0].get(), self.vars[1].get())
                break

    def move_drag(self, event):
        if self.drag is not None:
            x, y, dx, dy = self.drag
            self.vars[0].set(round(max(-1, min(1, dx + (event.x - x) / self.scale)), 2))
            self.vars[1].set(round(max(-1, min(1, dy + (event.y - y) / self.scale)), 2))
            self.change()

    def toggle(self):
        self.playing = not self.playing
        self.last_time = time.monotonic()

    def tick(self):
        now = time.monotonic()
        if self.playing and now - self.last_time >= 1 / (self.fps * self.speed.get()):
            self.frame_var.set((self.frame_var.get() + 1) % len(self.indices))
            self.draw()
            self.last_time = now
        self.root.after(20, self.tick)


if __name__ == "__main__":
    import tkinter as tk
    root = tk.Tk()
    Playground(root)
    root.mainloop()
