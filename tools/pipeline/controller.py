"""화면·카메라 소유권 없이 인식과 연습 단계를 관리합니다.

모든 호출은 동일 작업 스레드에서 직렬로 실행하세요. GUI 스레드는 반환값만 표시합니다.
"""

from copy import deepcopy
import json
import math
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[2]
GUIDES = Path(__file__).with_name("sign_guides.json")
WORDS = ("hello", "no", "what", "yes", "you")
# Words outside the five shared ones (no ASL model, no form check): what_name = the bonus phrase 이름 무엇,
# name = 이름, a word learnt after finishing the bonus stage (its own recogniser, see _ksl_model).
BONUS_GUIDES = {"what_name": {"id": 5, "korean": "이름 무엇", "video": None},
                "name": {"id": 6, "korean": "이름", "video": "data/kr_temp/kr_name.mp4"}}


class LearnedKSL:
    """A trained KSL model (tools/ksl/cnn_baseline.py, models/<folder>/model.pt) with the result keys of the other
    recognisers. confidence = the model's top score. "Not a sign" gets the reason the ASL model and DTW use for a
    preparation movement; a word below the threshold is only not recognised, so the form check can say what to fix."""

    def __init__(self, folder):
        from tools.ksl import cnn_baseline, recognize_dtw
        self.dtw, self.none, self.threshold = recognize_dtw, cnn_baseline.NONE, cnn_baseline.THRESHOLD
        self.net = cnn_baseline.Recognizer(ROOT / "models" / folder / "model.pt")
        self.words = tuple(w for w in self.net.labels if w != self.none)

    def predict_keypoints(self, record, trimmed=False):
        try:                                             # it learnt right-handed signs only: mirror as DTW does
            mirrored = self.dtw.left_only(self.dtw.sequence(record, None if trimmed else self.dtw.segment(record)))
            raw = self.net.predict_keypoints(self.dtw.mirror_record(record) if mirrored else record, trimmed)
        except ValueError as exc:                        # no shoulders in the clip
            return {"label": None, "recognized": False, "reason": str(exc)}
        if raw["label"] is None:
            return {**raw, "recognized": False}
        score, not_sign = raw["probs"][raw["label"]], raw["label"] == self.none
        recognized = not not_sign and score >= self.threshold
        reason = None if recognized else "background_closer" if not_sign and score >= self.threshold else "low_confidence"
        return {**raw, "confidence": score, "recognized": recognized, "reason": reason, "mirrored": mirrored}


def _segmenter():
    from tools.asl.live_demo import Segmenter
    return Segmenter()


class SignPipeline:
    """process_frame 또는 process_keypoints 중 하나로 프레임을 공급합니다.

    state: asl / guide / preparing / ksl / success / closed.
    now는 time.monotonic()과 같은 초 단위 시계이며 생략하면 내부에서 읽습니다.
    """

    def __init__(self, guides_path=GUIDES, prepare_seconds=3.0, line_ratio=None, form_check=False, ksl_model=None):
        """line_ratio: 손 인식 선을 프레임 높이의 이 비율(0~1, 위에서부터)에 고정합니다. None이면 기존처럼 어깨 기준.
        form_check: True면 KSL 시도를 목표 단어의 정답과 자세(손 보임·높이·움직임 크기)까지 비교합니다
        (tools/ksl/sign_feedback.py). 결과는 feedback에 담기고, 단어가 맞아도 자세가 다르면 form_mismatch입니다.
        ksl_model: 학습한 KSL 모델의 폴더 이름 (models/<폴더>/model.pt). 이 모델이 배운 단어가 목표이면 단어 인식은
        모델이 하고, 자세 비교는 그대로 DTW 정답으로 합니다. 배우지 않은 단어와 None은 DTW로 인식합니다."""
        if type(prepare_seconds) not in (int, float) or not math.isfinite(prepare_seconds) or prepare_seconds < 0:
            raise ValueError("prepare_seconds는 0 이상의 유한한 초여야 합니다.")
        if line_ratio is not None and (type(line_ratio) not in (int, float) or not 0 < line_ratio < 1):
            raise ValueError("line_ratio는 0과 1 사이의 비율이어야 합니다.")
        if type(form_check) is not bool:
            raise ValueError("form_check는 True 또는 False여야 합니다.")
        if ksl_model is not None and not (ROOT / "models" / str(ksl_model) / "model.pt").is_file():
            raise ValueError(f"KSL 모델이 없습니다: models/{ksl_model}/model.pt")
        self.line_ratio, self.form_check, self.ksl_model = line_ratio, form_check, ksl_model
        self.guides = json.loads(Path(guides_path).read_text(encoding="utf-8-sig"))
        if not isinstance(self.guides, dict) or set(self.guides) != set(WORDS):
            raise ValueError("안내 설정에는 5개 공통 단어가 필요합니다.")
        for i, word in enumerate(WORDS):
            entry = self.guides[word]
            if (not isinstance(entry, dict) or type(entry.get("id")) is not int or entry["id"] != i
                    or not isinstance(entry.get("korean"), str) or not entry["korean"].strip()
                    or (entry.get("video") is not None and not isinstance(entry["video"], str))):
                raise ValueError(f"안내 설정을 확인하세요: {word}")
        self.guides.update(deepcopy(BONUS_GUIDES))
        self.prepare_seconds = prepare_seconds
        self._models, self._extractor = {}, None
        self._last_now = None
        self.state = "asl"
        self.reset()

    def _new_segmenter(self):
        seg = _segmenter()
        if self.line_ratio is not None:
            seg.line_frac = self.line_ratio
        return seg

    def _check_open(self):
        if self.state == "closed":
            raise RuntimeError("종료된 파이프라인입니다. 새 인스턴스를 만드세요.")

    def _time(self, now):
        now = time.monotonic() if now is None else now
        if type(now) not in (int, float) or not math.isfinite(now):
            raise ValueError("now는 유한한 초 단위 숫자여야 합니다.")
        if self._last_now is not None and now < self._last_now:
            raise ValueError("시간은 역행할 수 없습니다. 동일한 monotonic 시계를 사용하세요.")
        self._last_now = now
        return now

    def _model(self, name):
        if name not in self._models:
            if name == "asl":
                from tools.asl.infer import Recognizer
                self._models[name] = Recognizer()
            elif name == "ksl_learned":
                self._models[name] = LearnedKSL(self.ksl_model)
            else:
                from tools.ksl.recognize_dtw import DTWRecognizer, WORDS as KSL5
                extra = {"ksl_bonus": ("what_name",), "ksl_name": ("name",)}.get(name, ())
                self._models[name] = DTWRecognizer(words=KSL5 + extra) if extra else DTWRecognizer()
        return self._models[name]

    def _ksl_model(self):
        """DTW for the target (its answers are also what the form check compares with): the five words + the target
        when it is one of BONUS_GUIDES (each extra word gets its own recogniser, so 이름 alone never competes with
        the 이름 무엇 phrase)."""
        label = self.target["label"] if self.target is not None else None
        return self._model({"what_name": "ksl_bonus", "name": "ksl_name"}.get(label, "ksl"))

    def _ksl_recognizer(self):
        """What names the word: the trained model for the words it learnt, DTW for the others (당신, 이름 무엇)."""
        if self.ksl_model is not None and self.target is not None:
            learned = self._model("ksl_learned")
            if self.target["label"] in learned.words:
                return learned
        return self._ksl_model()

    def reset(self):
        """‘처음으로/다음 단어’. 모델은 재사용하고 동작 버퍼는 버립니다."""
        self._check_open()
        self._seg = self._new_segmenter()
        self.state, self.target, self.prediction, self.feedback = "asl", None, None, None
        self.matched, self._deadline, self.last_keypoints = None, None, None
        self.message = "영어 수어를 수행해 주세요."
        return self._snapshot("reset")

    def replay_guide(self):
        """같은 단어를 한 번 더: ksl 또는 success에서 안내(guide) 단계로 돌아갑니다. 대상 단어는 그대로입니다.
        반환되는 guide_requested 이벤트에서 영상을 처음부터 다시 재생하세요(이후 guide_finished/skip_guide는 동일)."""
        self._check_open()
        if self.state not in ("ksl", "success"):
            raise RuntimeError("KSL 단계나 성공 뒤에만 안내 영상으로 돌아갈 수 있습니다.")
        self.prediction, self.matched, self.feedback = None, None, None
        return self._to_guide()

    def keep_listening(self):
        """앱이 이번 성공을 정답으로 세지 않을 때(같은 안내가 반복됨): 틀린 시도 뒤처럼 KSL 단계에 남아 계속 듣습니다."""
        self._check_open()
        if self.state == "success":
            self.state, self.matched = "ksl", False
            self.message = "안내와 같은 한국수어를 수행해 주세요."
        return self._snapshot()

    def start_ksl(self, word, now=None):
        """ASL·안내 영상 없이 바로 KSL: word를 목표로 준비(카운트다운) 단계를 시작합니다. 어느 상태에서든 부를 수
        있고(보너스 대화의 다음 문장), 이전 동작 버퍼는 버립니다. 이후 흐름은 guide_finished 뒤와 같습니다."""
        self._check_open()
        if word not in self.guides:
            raise ValueError(f"알 수 없는 단어입니다: {word}")
        self.target = {"id": self.guides[word]["id"], "label": word, "korean": self.guides[word]["korean"]}
        return self._prepare(now)

    def start_guide(self, word):
        """ASL 없이 안내 영상부터: word를 목표로 guide 단계를 시작합니다 (ASL 모델이 없는 단어, 예: 이름).
        어느 상태에서든 부를 수 있고, 이후 흐름(guide_finished / skip_guide -> 준비 -> KSL)은 ASL 인식 뒤와 같습니다."""
        self._check_open()
        if word not in self.guides:
            raise ValueError(f"알 수 없는 단어입니다: {word}")
        self.target = {"id": self.guides[word]["id"], "label": word, "korean": self.guides[word]["korean"]}
        self.prediction, self.matched, self.feedback = None, None, None
        return self._to_guide()

    def _to_guide(self):
        self.state = "guide"
        self._seg = self._new_segmenter()
        self.message = "한국수어 안내 영상을 봐주세요." if self._guide()["available"] else "안내 영상 미등록 · 개발용 건너뛰기를 사용할 수 있어요."
        return self._snapshot("guide_requested")

    def _guide(self):
        if self.target is None:
            return None
        value = self.guides[self.target["label"]].get("video")
        path = (ROOT / value).resolve() if value else None
        return {"path": str(path) if path else None, "available": bool(path and path.is_file())}

    def _snapshot(self, event=None, remaining=0.):
        return deepcopy({"state": self.state, "event": event, "target": self.target,
                         "prediction": self.prediction, "matched": self.matched, "feedback": self.feedback,
                         "guide": self._guide(), "remaining_seconds": remaining, "message": self.message})

    def guide_finished(self, now=None):
        """GUI가 실제 영상 재생 완료 후 호출합니다. 재생 실패에 호출하지 마세요."""
        self._check_open()
        if self.state != "guide" or not self._guide()["available"]:
            raise RuntimeError("재생 가능한 안내 영상의 대기 단계에서만 호출할 수 있습니다.")
        return self._prepare(now)

    def skip_guide(self, now=None):
        """MP4가 아직 없을 때 사용하는 명시적인 개발용 건너뛰기."""
        self._check_open()
        if self.state != "guide":
            raise RuntimeError("안내 단계에서만 건너뛸 수 있습니다.")
        return self._prepare(now)

    def _prepare(self, now):
        self._ksl_model()  # 모델 로딩이 준비 시간을 소모하지 않도록 먼저 로딩합니다.
        self._ksl_recognizer()
        now = self._time(now)
        self._seg = self._new_segmenter()
        self.state, self.prediction, self.matched, self.feedback = "preparing", None, None, None
        self._deadline = now + self.prepare_seconds
        self.message = "한국수어를 할 준비를 해주세요."
        return self._snapshot("prepare_started", self.prepare_seconds)

    def tick(self, now=None):
        """카메라 프레임이 없을 때도 카운트다운을 진행할 수 있습니다."""
        self._check_open()
        now = self._time(now)
        if self.state == "preparing":
            remaining = max(0., self._deadline - now)
            if remaining > 0:
                return self._snapshot(remaining=remaining)
            from tools.ksl.sign_rules import tune_segmenter
            self.state, self._seg = "ksl", tune_segmenter(self._new_segmenter(), self.target["label"])
            self.message = "안내와 같은 한국수어를 수행해 주세요."
            return self._snapshot("ksl_started")
        return self._snapshot()

    def process_frame(self, bgr, now=None):
        """좌우 보정된 OpenCV BGR 프레임. 카메라/거울 반전은 GUI 쪽에서 관리합니다."""
        result = self.tick(now)
        if self.state not in ("asl", "ksl"):
            return result
        if not hasattr(bgr, "shape") or len(bgr.shape) != 3 or bgr.shape[2] != 3 or min(bgr.shape[:2]) < 1:
            raise ValueError("유효한 OpenCV BGR 프레임이 필요합니다.")
        if self._extractor is None:
            from tools.keypoints import Extractor
            self._extractor = Extractor()
        kp = self._extractor.process(bgr)
        self.last_keypoints = kp
        h, w = bgr.shape[:2]
        return self._push(kp, self._last_now, w, h, result)

    def process_keypoints(self, kp, now=None, width=0, height=0):
        """GUI가 이미 키포인트를 추출한다면 이 경로만 사용합니다(중복 추출 금지)."""
        result = self.tick(now)
        if self.state not in ("asl", "ksl"):
            return result
        if not isinstance(kp, dict) or not all(k in kp for k in ("pose", "left_hand", "right_hand")):
            raise ValueError("pose/left_hand/right_hand가 포함된 키포인트가 필요합니다.")
        self.last_keypoints = kp
        return self._push(kp, self._last_now, width, height, result)

    def _push(self, kp, now, width, height, previous):
        # process_frame와 process_keypoints 모두 불완전한 어깨를 안전하게 처리합니다.
        from tools.ksl.evaluate_wrist import pose_point
        if any(pose_point(kp, j) is None for j in (11, 12)):
            kp = {**kp, "pose": None, "left_hand": None, "right_hand": None}
        segment = self._seg.push(now, kp, height=height or None)
        if segment is None:
            return previous
        from tools.asl.live_demo import to_kp
        record = to_kp(segment["frames"], segment["fps"], width, height)
        language = self.state
        model = self._ksl_recognizer() if language == "ksl" else self._model(language)
        raw = model.predict_keypoints(record, trimmed=True)
        self.prediction = {**raw, "language": language}
        label = raw.get("label")
        accepted = bool(raw.get("recognized")) and label in self.guides
        self.prediction["recognized"] = accepted
        if language == "ksl" and self.form_check:
            # 틀린 단어여도 목표 단어와 비교해서 어디가 다른지 알려 줍니다. None = 어깨가 없어 비교 불가.
            from tools.ksl.sign_feedback import check
            self.feedback = check(self._ksl_model(), record, self.target["label"])
        if not accepted:
            self.matched = None
            if str(raw.get('reason') or '').startswith('phrase_order_'):
                self.message = '이름을 먼저 하고, 그다음 무엇을 이어서 해 주세요. 동작 순서를 확인하지 못했어요.'
                return self._snapshot('unrecognized')
            if raw.get("reason") == "background_closer":
                # 준비 동작으로 보여도, 양손 수어를 한 손으로 했다면 그것부터 알려 줍니다 (한 손 동작은 손 올리기와 비슷).
                both = [i for i in (self.feedback or {}).get("issues", []) if i["code"] == "both_hands"]
                self.feedback = {**self.feedback, "issues": both, "passed": False} if both else None
                if both:
                    from tools.ksl.sign_feedback import message_ko
                    self.message = message_ko(both[0])
                    return self._snapshot("unrecognized")
                self.message = "준비·마무리 동작으로 판단했어요. 손을 내린 뒤 수어를 다시 수행해 주세요."
            else:
                self.message = "인식이 불확실해요. 손을 내린 뒤 다시 시도해 주세요."
            return self._snapshot("unrecognized")
        if language == "asl":
            self.target = {"id": self.guides[label]["id"], "label": label, "korean": self.guides[label]["korean"]}
            return self._to_guide()
        word_ok = label == self.target["label"]
        form_ok = self.feedback is None or self.feedback["passed"]
        self.matched = word_ok and form_ok
        if self.matched:
            self.state = "success"
            self.message = "선택한 단어로 인식됐어요."
            return self._snapshot("matched")
        if word_ok:
            from tools.ksl.sign_feedback import message_ko
            first = next(i for i in self.feedback["issues"] if i["blocking"])
            self.message = f"단어는 맞았지만 자세가 달라요. {message_ko(first)}"
            return self._snapshot("form_mismatch")
        self.message = "다른 단어로 인식됐어요. 손을 내린 뒤 다시 시도해 주세요."
        return self._snapshot("mismatched")

    def close(self):
        """GUI 종료 시 호출. 반복 호출해도 안전합니다."""
        if self.state != "closed":
            if self._extractor is not None:
                self._extractor.close()
                self._extractor = None
            self._models.clear()
            self.state = "closed"
            self._seg = None
            self.last_keypoints = None
            self.message = "종료됐어요."
        return self._snapshot("closed")
