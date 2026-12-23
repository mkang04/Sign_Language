"""폰 시연 서버 테스트. 모델 없이 가짜 파이프라인으로 메시지 변환, 시계, WebSocket 흐름을 확인한다.
    .venv\\Scripts\\python.exe -m unittest tools.phone_demo.test_server
"""
import math
import unittest

import numpy as np
from fastapi.testclient import TestClient

from tools.phone_demo import server


def frame_msg(t=0.0, w=640, h=480, hands=True):
    pose = [[100.0 + i, 200.0 + i, 0.0, 0.9] for i in range(33)]
    hand = [[300.0 + i, 250.0, 0.0] for i in range(21)]
    return {"type": "frame", "t": t, "w": w, "h": h, "pose": pose,
            "lh": hand if hands else None, "rh": hand if hands else None,
            "face": {"61": [310.0, 150.0, 0.0], "152": [300.0, 180.0, 0.0], "291": [290.0, 150.0, 0.0]}}


class FakeSeg:
    still = 0.0

    def line_y(self):
        return 432.0

    def recording(self):
        return False

    def waiting(self):
        return True


class FakePipeline:
    """SignPipeline과 같은 메서드 이름·snapshot 모양. 호출 기록만 남긴다."""

    def __init__(self):
        self.calls, self.state, self.target, self.closed = [], "asl", None, False
        self.guides = {"hello": {"id": 0, "korean": "안녕하세요", "video": "tools/phone_demo/static/index.html"},
                       "no": {"id": 1, "korean": "아니", "video": None}}
        self._seg = FakeSeg()

    def _snap(self, event=None, feedback=None):
        guide = None if self.target is None else {"available": bool(self.guides[self.target["label"]]["video"])}
        return {"state": self.state, "event": event, "target": self.target, "prediction": None, "matched": None,
                "feedback": feedback, "guide": guide, "remaining_seconds": np.float64(0.0), "message": "m"}

    def _model(self, language):
        self.calls.append(("model", language))

    def reset(self):
        self.calls.append(("reset",))
        self.state, self.target = "asl", None
        return self._snap("reset")

    def start_guide(self, word):
        self.calls.append(("start_guide", word))
        self.state, self.target = "guide", {"id": 0, "label": word, "korean": self.guides[word]["korean"]}
        return self._snap("guide_requested")

    def skip_guide(self, now=None):
        if self.state != "guide":
            raise RuntimeError("안내 단계에서만 건너뛸 수 있습니다.")
        self.state = "preparing"
        return self._snap("prepare_started")

    def process_keypoints(self, kp, now=None, width=None, height=None):
        self.calls.append(("frame", now, width, height, kp["left_hand"] is not None))
        issue = {"code": "both_hands", "hand": "left", "value": 0.0, "blocking": True}
        return self._snap("unrecognized", feedback={"passed": False, "issues": [issue], "ratio": float("nan")})

    def tick(self, now=None):
        return self._snap()

    def close(self):
        self.closed = True


class ToKeypointsTest(unittest.TestCase):
    def test_converts_frame(self):
        kp, w, h = server.to_keypoints(frame_msg())
        self.assertEqual((w, h), (640, 480))
        self.assertEqual(len(kp["pose"]), 33)
        self.assertEqual(kp["left_hand"][0], [300.0, 250.0, 0.0, 1.0])
        self.assertIsNone(kp["face"])
        self.assertIsNotNone(kp["face_anchors"])

    def test_bad_shapes_become_none(self):
        msg = frame_msg()
        msg["lh"] = [[1, 2, 3]] * 20                     # 21개가 아님
        msg["rh"] = [[float("nan"), 1, 0]] * 21          # NaN
        msg["pose"] = "x"
        kp, _, _ = server.to_keypoints(msg)
        self.assertIsNone(kp["left_hand"])
        self.assertIsNone(kp["right_hand"])
        self.assertIsNone(kp["pose"])

    def test_no_face(self):
        msg = frame_msg()
        msg["face"] = None
        kp, _, _ = server.to_keypoints(msg)               # 얼굴이 없어도 죽지 않는다
        self.assertIn("face_anchors", kp)


class HelpersTest(unittest.TestCase):
    def test_jsonable(self):
        out = server.jsonable({"a": np.float32(1.5), "b": [float("nan"), np.int64(3)], 1: math.inf})
        self.assertEqual(out, {"a": 1.5, "b": [None, 3], "1": None})

    def test_clock_never_goes_back(self):
        c = server.Clock()
        a = c.frame(10.0)
        b = c.frame(10.5)
        self.assertAlmostEqual(b - a, 0.5, places=6)
        self.assertGreaterEqual(c.frame(9.0), b)          # 폰 시각이 거꾸로 가도
        self.assertGreaterEqual(c.now(), b)


class WebSocketTest(unittest.TestCase):
    def setUp(self):
        self.pipe = FakePipeline()
        self.client = TestClient(server.create_app(lambda: self.pipe))

    def read_result(self, ws):
        while True:
            msg = ws.receive_json()
            if msg["type"] in ("result", "error"):
                return msg

    def test_index_and_static(self):
        with self.client:
            self.assertEqual(self.client.get("/").status_code, 200)
            self.assertEqual(self.client.get("/static/app.js").status_code, 200)

    def test_guide_only_known_words(self):
        with self.client:
            self.assertEqual(self.client.get("/guide/hello").status_code, 200)
            self.assertEqual(self.client.get("/guide/no").status_code, 404)        # 영상 없음
            self.assertEqual(self.client.get("/guide/..%2Fserver.py").status_code, 404)

    def test_flow(self):
        with self.client, self.client.websocket_connect("/ws") as ws:
            self.assertEqual(ws.receive_json()["type"], "status")
            first = self.read_result(ws)
            self.assertEqual((first["state"], first["event"]), ("asl", "reset"))
            self.assertEqual(first["segmenter"]["line_y"], 432.0)
            self.assertIn(("model", "ksl"), self.pipe.calls)                       # 미리 불러옴

            ws.send_json({"type": "command", "name": "start_guide", "word": "hello"})
            r = self.read_result(ws)
            self.assertEqual(r["event"], "guide_requested")
            self.assertEqual(r["guide"], {"available": True, "url": "/guide/hello"})

            ws.send_json({"type": "command", "name": "nope"})
            self.assertEqual(self.read_result(ws)["type"], "error")

            ws.send_json({"type": "command", "name": "skip_guide"})
            self.assertEqual(self.read_result(ws)["event"], "prepare_started")
            ws.send_json({"type": "command", "name": "skip_guide"})              # 잘못된 단계 -> 에러, 연결 유지
            self.assertEqual(self.read_result(ws)["type"], "error")

            ws.send_json(frame_msg(t=1.0))
            r = self.read_result(ws)
            while not r.get("feedback"):
                r = self.read_result(ws)
            issue = r["feedback"]["issues"][0]
            self.assertIn("양손", issue["text"])                                  # message_ko 문구
            self.assertIsNone(r["feedback"]["ratio"])                              # NaN -> null
            frames = [c for c in self.pipe.calls if c[0] == "frame"]
            self.assertEqual(frames[-1][2:], (640, 480, True))

    def test_viewer_sees_phone_without_kicking_it(self):
        with self.client, self.client.websocket_connect("/ws/view") as view:
            self.assertEqual(view.receive_json(), {"type": "phone", "connected": False})
            self.assertEqual(self.client.get("/view").status_code, 200)
            with self.client.websocket_connect("/ws") as phone:
                phone.receive_json()
                self.read_result(phone)
                self.assertEqual(view.receive_json(), {"type": "phone", "connected": True})
                self.assertEqual(self.read_result(view)["event"], "reset")
                phone.send_json(frame_msg(t=1.0))
                got = view.receive_json()
                while got["type"] != "frame":
                    got = view.receive_json()
                self.assertEqual(len(got["rh"]), 21)                               # 좌표가 그대로 전달됨
                phone.send_json({"type": "command", "name": "start_guide", "word": "hello"})
                r = self.read_result(phone)                                        # 앞 프레임의 결과가 먼저 올 수 있음
                while r.get("event") != "guide_requested":
                    r = self.read_result(phone)                                    # 폰 연결 유지
                r = self.read_result(view)
                while r.get("event") != "guide_requested":
                    r = self.read_result(view)
                self.assertEqual(r["guide"]["url"], "/guide/hello")
            msg = view.receive_json()
            while msg["type"] != "phone":
                msg = view.receive_json()
            self.assertFalse(msg["connected"])

    def test_viewer_blocked_through_tunnel(self):
        tunnel = {"cf-connecting-ip": "203.0.113.5"}                               # cloudflared가 붙이는 헤더
        with self.client:
            self.assertEqual(self.client.get("/view", headers=tunnel).status_code, 403)
            with self.assertRaises(Exception):
                with self.client.websocket_connect("/ws/view", headers=tunnel) as ws:
                    ws.receive_json()

    def test_second_device_kicks_first(self):
        with self.client, self.client.websocket_connect("/ws") as first:
            first.receive_json()
            self.read_result(first)
            with self.client.websocket_connect("/ws") as second:
                second.receive_json()
                with self.assertRaises(Exception):
                    while True:
                        first.receive_json()


if __name__ == "__main__":
    unittest.main()
