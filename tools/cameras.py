"""Shared webcam handling for the live tools (tools/ksl/ksl_capture.py, tools/asl/live_demo.py).

find_cameras()      every camera that is connected: number, Windows name, size, live picture yes/no, usable yes/no
default_camera()    the first one with a live picture (any USB / laptop webcam, Iriun, DroidCam, ...)
좌우 보정 (unmirror) setting per camera name, saved in data/camera_settings.json (local to this PC, default off):
    keypoints.py needs the UNMIRRORED image (the person's right hand = MediaPipe "right_hand"). Most webcams send
    that; some (e.g. a phone app) send a mirrored image, which must be flipped back before MediaPipe sees it.
"""
import json
import os
import subprocess
import threading
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAM_SETTINGS = os.path.join(ROOT, "data", "camera_settings.json")   # {camera name: {"unmirror": bool}}


def camera_names():
    """Windows camera names in device order (e.g. ["Iriun Webcam", "j5 WebCam JVCU100"]), [] when unavailable.
    Used as labels and as the key of the 좌우 보정 setting."""
    if os.name != "nt":
        return []
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "Get-PnpDevice -Class Camera,Image -PresentOnly -ErrorAction SilentlyContinue | "
                              "Select-Object -ExpandProperty FriendlyName"],
                             capture_output=True, text=True, timeout=15).stdout
        return [line.strip() for line in out.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def probe_camera(index, width, height, wait=2.5):
    """Opens camera `index` briefly -> None if it gives no image, else {"index", "w", "h", "live"}.
    live = a changing, non-black picture. A virtual camera whose app is not connected (Iriun without the phone)
    opens fine but sends a black or frozen image, so it is not live."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    t0, prev, shape, live = time.time(), None, None, False
    while time.time() - t0 < wait and not live:
        ok, f = cap.read()
        if not ok:
            if shape is None and time.time() - t0 > 1.0:
                break                                    # opens but never delivers a frame
            time.sleep(0.02)
            continue
        shape = f.shape
        small = cv2.cvtColor(cv2.resize(f, (320, 180)), cv2.COLOR_BGR2GRAY).astype(np.int16)
        live = (prev is not None and time.time() - t0 > 0.3 and small.mean() > 8
                and np.abs(small - prev).mean() > 0.2)   # sensor noise alone is enough on a real camera
        prev = small
    cap.release()
    return None if shape is None else {"index": index, "w": shape[1], "h": shape[0], "live": live}


def find_cameras(width=1280, height=720, max_index=6, timeout=6.0):
    """Cameras OpenCV can open (DirectShow index 0..max_index-1), probed in parallel.

    A camera that Windows lists but OpenCV cannot open (in use by another program, USB problem) is kept with
    "ok": False so the user sees it by name instead of it silently missing. Opening such a camera can block for
    ~20 s, so each probe runs in a thread and is given up after `timeout` s.
    Names: Windows device order, assumed to match the DirectShow index order (true for normal webcams; a virtual
    camera that is not a Windows camera device can shift it)."""
    names = camera_names()
    results = {}

    def run(i):
        results[i] = probe_camera(i, width, height)

    threads = {i: threading.Thread(target=run, args=(i,), daemon=True) for i in range(max(max_index, len(names)))}
    for th in threads.values():
        th.start()
    end = time.time() + timeout
    for th in threads.values():
        th.join(max(0.0, end - time.time()))
    cams = []
    for i in sorted(threads):
        c = results.get(i)
        if c:
            c["ok"] = True
        elif i < len(names):                             # listed by Windows but did not open / answer in time
            c = {"index": i, "w": 0, "h": 0, "live": False, "ok": False}
        else:
            continue
        c["name"] = names[i] if i < len(names) else f"카메라 {i}"
        cams.append(c)
    return cams


def camera_key(src, cams):
    """Name the 좌우 보정 setting is stored under: the camera name (stable when indices change), else the source."""
    return next((c["name"] for c in cams if c["index"] == src), str(src))


def load_cam_settings():
    try:
        with open(CAM_SETTINGS, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_cam_settings(settings):
    os.makedirs(os.path.dirname(CAM_SETTINGS), exist_ok=True)
    with open(CAM_SETTINGS, "w", encoding="utf-8") as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)


def default_camera(cams):
    """First camera with a live picture, else the first one that opens, else None."""
    ok = [c for c in cams if c["ok"]]
    return next((c["index"] for c in ok if c["live"]), ok[0]["index"] if ok else None)


def print_cameras(cams):
    if not cams:
        print("연결된 카메라가 없습니다.")
    for c in cams:
        if not c["ok"]:
            print(f"camera {c['index']}: {c['name']}  열 수 없음 (다른 프로그램이 사용 중이거나 USB 연결 문제)")
        else:
            print(f"camera {c['index']}: {c['name']}  {c['w']}x{c['h']}  "
                  + ("화면 있음" if c["live"] else "화면 없음 (검은/정지 화면)"))
