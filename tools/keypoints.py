"""Shared keypoint extraction (MediaPipe Holistic). Everyone on the team extracts through this module only.

Same function + same versions (requirements.txt) -> identical keypoints for the ASL training data, the inference
code and the user follow-along evaluation. Do not change HOLISTIC_SETTINGS.

    from keypoints import extract_keypoints, save_json
    kp = extract_keypoints("data/video/en_hello/081380748015633-HELLO.mp4")   # video file -> dict
    save_json(kp, "data/keypoint/en_hello/081380748015633-HELLO.json")

    from keypoints import Extractor                                          # webcam / frame by frame
    with Extractor() as ex:
        kp_frame = ex.process(bgr_frame)       # {"pose", "left_hand", "right_hand", "face"}

Output dict (= JSON file):
    {"video": str, "width": int, "height": int, "fps": float, "dominant_hand": "left" | "right",
     "frames": [{"frame": int, "pose": [33 x P] | null, "left_hand": [21 x P] | null,
                 "right_hand": [21 x P] | null, "face": [468 x P] | null}, ...]}
    P = [x_px, y_px, z, visibility]
        x_px, y_px  pixel coords in the original frame (x right, y down), 2 decimals
        z           MediaPipe relative depth (pose: ~hip-centred, hands: wrist-relative, face: face-centred),
                    same scale as normalized x; smaller = closer to the camera. 4 decimals
        visibility  pose only (0..1); 1.0 for hand / face points (MediaPipe gives none)
    left_hand / right_hand = MediaPipe Holistic labels = the person's own left / right hand on an UNMIRRORED
    frame. Do not flip webcam frames before extraction.
    Each new frame also has face_anchors: common XY nose/chin/mouth corners/ears and mouth_center.
    These named anchors correspond to OpenPose's face_anchors; raw face topologies remain different.
"""
import json
import warnings

import cv2
import mediapipe as mp

try:
    from .face_anchors import mediapipe_anchors
except ImportError:
    from face_anchors import mediapipe_anchors

MEDIAPIPE_VERSION = "0.10.21"
HOLISTIC_SETTINGS = dict(            # all values written out so nobody depends on library defaults
    static_image_mode=False,         # video mode: tracking between frames
    model_complexity=2,              # most accurate pose model
    smooth_landmarks=True,
    enable_segmentation=False,
    refine_face_landmarks=False,     # 468 face points (True would add 10 iris points)
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)
PARTS = {"pose": 33, "left_hand": 21, "right_hand": 21, "face": 468}

POSE_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index", "right_index",
    "left_thumb", "right_thumb", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index",
]
HAND_NAMES = [
    "wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip", "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip", "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]

if mp.__version__ != MEDIAPIPE_VERSION:
    warnings.warn(f"mediapipe {mp.__version__} installed, team standard is {MEDIAPIPE_VERSION}: "
                  "keypoints may differ. Install requirements.txt.")


def to_list(landmarks, w, h):
    """MediaPipe 0~1 normalized coords -> [[x_px, y_px, z, visibility], ...] or None if not detected."""
    if landmarks is None:
        return None
    return [[round(lm.x * w, 2), round(lm.y * h, 2), round(lm.z, 4),
             round(lm.visibility, 3) if lm.HasField("visibility") else 1.0]
            for lm in landmarks.landmark]


class Extractor:
    """One Holistic instance = one continuous video. Make a new one per video so tracking never leaks."""

    def __init__(self):
        self.holistic = mp.solutions.holistic.Holistic(**HOLISTIC_SETTINGS)
        self.results = None          # raw MediaPipe results of the last frame (for drawing)

    def process(self, bgr):
        """One BGR frame (as read by OpenCV) -> {"pose", "left_hand", "right_hand", "face"}."""
        h, w = bgr.shape[:2]
        r = self.results = self.holistic.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        frame = {"pose": to_list(r.pose_landmarks, w, h),
                 "left_hand": to_list(r.left_hand_landmarks, w, h),
                 "right_hand": to_list(r.right_hand_landmarks, w, h),
                 "face": to_list(r.face_landmarks, w, h)}
        frame["face_anchors"] = mediapipe_anchors(frame["pose"], frame["face"])
        return frame

    def close(self):
        self.holistic.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def dominant_hand(frames):
    """The hand detected in more frames ("right" on a tie). A first guess only: check it by eye
    (tools/asl/review_hand.py), it is wrong for two-handed signs and for some videos."""
    left = sum(f["left_hand"] is not None for f in frames)
    right = sum(f["right_hand"] is not None for f in frames)
    return "right" if right >= left else "left"


def extract_keypoints(video, on_frame=None):
    """Video file -> keypoint dict (see module docstring). on_frame(i, bgr, results) is called per frame
    with the raw MediaPipe results, e.g. to draw a check video."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = []
    with Extractor() as ex:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            frames.append({"frame": len(frames), **ex.process(img)})
            if on_frame is not None:
                on_frame(len(frames) - 1, img, ex.results)
    cap.release()
    return {"video": video, "width": w, "height": h, "fps": fps,
            "dominant_hand": dominant_hand(frames), "frames": frames}


def save_json(kp, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(kp, f)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
