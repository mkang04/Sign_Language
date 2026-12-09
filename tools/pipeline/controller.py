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


def _segmenter():
    from tools.asl.live_demo import Segmenter
    return Segmenter()


class SignPipeline:
    """process_frame 또는 process_keypoints 중 하나로 프레임을 공급합니다.

    state: asl / guide / preparing / ksl / success / closed.
    now는 time.monotonic()과 같은 초 단위 시계이며 생략하면 내부에서 읽습니다.
    """

    def __init__(self, guides_path=GUIDES, prepare_seconds=3.0):
        if type(prepare_seconds) not in (int, float) or not math.isfinite(prepare_seconds) or prepare_seconds < 0:
            raise ValueError("prepare_seconds는 0 이상의 유한한 초여야 합니다.")
        self.guides = json.loads(Path(guides_path).read_text(encoding="utf-8-sig"))
        if not isinstance(self.guides, dict) or set(self.guides) != set(WORDS):
            raise ValueError("안내 설정에는 5개 공통 단어가 필요합니다.")
        for i, word in enumerate(WORDS):
            entry = self.guides[word]
            if (not isinstance(entry, dict) or type(entry.get("id")) is not int or entry["id"] != i
                    or not isinstance(entry.get("korean"), str) or not entry["korean"].strip()
                    or (entry.get("video") is not None and not isinstance(entry["video"], str))):
                raise ValueError(f"안내 설정을 확인하세요: {word}")
        self.prepare_seconds = prepare_seconds
        self._models, self._extractor = {}, None
        self._last_now = None
        self.state = "asl"
        self.reset()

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
            else:
                from tools.ksl.recognize_dtw import DTWRecognizer
                self._models[name] = DTWRecognizer()
        return self._models[name]

    def reset(self):
        """‘처음으로/다음 단어’. 모델은 재사용하고 동작 버퍼는 버립니다."""
        self._check_open()
        self._seg = _segmenter()
        self.state, self.target, self.prediction = "asl", None, None
        self.matched, self._deadline, self.last_keypoints = None, None, None
        self.message = "영어 수어를 수행해 주세요."
        return self._snapshot("reset")

    def _guide(self):
        if self.target is None:
            return None
        value = self.guides[self.target["label"]].get("video")
        path = (ROOT / value).resolve() if value else None
        return {"path": str(path) if path else None, "available": bool(path and path.is_file())}

    def _snapshot(self, event=None, remaining=0.):
        return deepcopy({"state": self.state, "event": event, "target": self.target,
                         "prediction": self.prediction, "matched": self.matched,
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
        self._model("ksl")  # 모델 로딩이 준비 시간을 소모하지 않도록 먼저 로딩합니다.
        now = self._time(now)
        self._seg = _segmenter()
        self.state, self.prediction, self.matched = "preparing", None, None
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
            self.state, self._seg = "ksl", _segmenter()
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
        segment = self._seg.push(now, kp)
        if segment is None:
            return previous
        from tools.asl.live_demo import to_kp
        record = to_kp(segment["frames"], segment["fps"], width, height)
        language = self.state
        raw = self._model(language).predict_keypoints(record, trimmed=True)
        self.prediction = {**raw, "language": language}
        label = raw.get("label")
        accepted = bool(raw.get("recognized")) and label in self.guides
        self.prediction["recognized"] = accepted
        if not accepted:
            self.matched = None
            self.message = "인식이 불확실해요. 손을 내린 뒤 다시 시도해 주세요."
            return self._snapshot("unrecognized")
        if language == "asl":
            self.target = {"id": self.guides[label]["id"], "label": label, "korean": self.guides[label]["korean"]}
            self.state = "guide"
            self._seg = _segmenter()
            self.message = "한국수어 안내 영상을 봐주세요." if self._guide()["available"] else "안내 영상 미등록 · 개발용 건너뛰기를 사용할 수 있어요."
            return self._snapshot("guide_requested")
        self.matched = label == self.target["label"]
        if self.matched:
            self.state = "success"
            self.message = "선택한 단어로 인식됐어요."
            return self._snapshot("matched")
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
