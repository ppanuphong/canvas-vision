"""ตัวติดตามมือด้วย MediaPipe Tasks (HandLandmarker)

คืนตำแหน่งข้อนิ้วเป็นพิกเซล พร้อมสถานะว่านิ้วไหนชูอยู่
โมเดล hand_landmarker.task จะถูกดาวน์โหลดอัตโนมัติในครั้งแรกที่รัน
"""

import os
import urllib.request
from dataclasses import dataclass, field
from math import hypot

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    HandLandmarksConnections,
    RunningMode,
)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "models", "hand_landmarker.task")

WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20

# ข้อกลาง (PIP) ของแต่ละนิ้ว ใช้เทียบว่านิ้วเหยียดหรืองอ
_PIP_IDS = {INDEX_TIP: 6, MIDDLE_TIP: 10, RING_TIP: 14, PINKY_TIP: 18}
_CONNECTIONS = [(c.start, c.end) for c in HandLandmarksConnections.HAND_CONNECTIONS]


@dataclass
class Hand:
    points: list = field(default_factory=list)   # [(x, y), ...] 21 จุด หน่วยพิกเซล
    label: str = "Right"                         # ซ้าย/ขวา จาก MediaPipe
    fingers: list = field(default_factory=list)  # [โป้ง, ชี้, กลาง, นาง, ก้อย] True = ชูขึ้น

    @property
    def index_tip(self):
        return self.points[INDEX_TIP]

    @property
    def middle_tip(self):
        return self.points[MIDDLE_TIP]

    @property
    def is_draw_pose(self):
        """ชูนิ้วชี้นิ้วเดียว = โหมดวาด"""
        return self.fingers[1] and not self.fingers[2]

    @property
    def is_select_pose(self):
        """ชูนิ้วชี้ + นิ้วกลาง = โหมดเลือกเมนู"""
        return self.fingers[1] and self.fingers[2]

    @property
    def pose(self):
        """"draw" | "select" | "idle" """
        if self.is_select_pose:
            return "select"
        return "draw" if self.is_draw_pose else "idle"


class HandTracker:
    def __init__(self, max_hands=1, detection_conf=0.6, tracking_conf=0.5,
                 model_path=None, detect_width=640):
        path = model_path or MODEL_PATH
        self.detect_width = detect_width
        ensure_model(path)
        self.landmarker = HandLandmarker.create_from_options(
            HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=path),
                running_mode=RunningMode.VIDEO,
                num_hands=max_hands,
                min_hand_detection_confidence=detection_conf,
                min_hand_presence_confidence=detection_conf,
                min_tracking_confidence=tracking_conf,
            )
        )
        self._timestamp_ms = 0
        self._last_hands = []

    def process(self, frame_bgr, timestamp_ms=None):
        """ตรวจจับมือในเฟรม (BGR) คืน list ของ Hand (พิกัดอ้างอิงขนาดเฟรมที่ส่งเข้ามา)"""
        h, w = frame_bgr.shape[:2]

        # ย่อภาพก่อนตรวจจับ ลดงานลงมากโดยที่ landmark ยังแม่นพอ
        # (landmark เป็นค่า 0-1 จึงคูณกลับเป็นขนาดเฟรมเดิมได้เลย)
        small = frame_bgr
        if self.detect_width and w > self.detect_width:
            scale = self.detect_width / w
            small = cv2.resize(frame_bgr, (self.detect_width, int(h * scale)),
                               interpolation=cv2.INTER_AREA)

        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode ต้องการ timestamp ที่เพิ่มขึ้นเสมอ
        if timestamp_ms is None or timestamp_ms <= self._timestamp_ms:
            timestamp_ms = self._timestamp_ms + 1
        self._timestamp_ms = timestamp_ms

        result = self.landmarker.detect_for_video(image, timestamp_ms)

        hands = []
        for i, landmarks in enumerate(result.hand_landmarks):
            points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
            label = "Right"
            if result.handedness and i < len(result.handedness):
                label = result.handedness[i][0].category_name
            hands.append(Hand(points=points, label=label, fingers=_fingers_up(points)))

        self._last_hands = hands
        return hands

    def draw_skeleton(self, frame, hands=None, alpha=0.4):
        """วาดโครงกระดูกมือแบบจาง ๆ ทับบนเฟรม"""
        hands = self._last_hands if hands is None else hands
        if not hands:
            return
        overlay = frame.copy()
        for hand in hands:
            pts = hand.points
            for start, end in _CONNECTIONS:
                cv2.line(overlay, pts[start], pts[end], (210, 210, 210), 2, cv2.LINE_AA)
            for i, p in enumerate(pts):
                filled = i in (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
                cv2.circle(overlay, p, 5 if filled else 3, (80, 180, 255), -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, dst=frame)

    def close(self):
        self.landmarker.close()


def ensure_model(path=MODEL_PATH):
    """ดาวน์โหลดโมเดลถ้ายังไม่มีในเครื่อง"""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"กำลังดาวน์โหลดโมเดล hand_landmarker (~7 MB) ไปที่ {path} ...")
    tmp = path + ".part"
    urllib.request.urlretrieve(MODEL_URL, tmp)
    os.replace(tmp, path)
    print("ดาวน์โหลดเสร็จแล้ว")
    return path


def _fingers_up(points):
    """คืน [โป้ง, ชี้, กลาง, นาง, ก้อย] — True เมื่อนิ้วเหยียดออก"""
    wrist = points[WRIST]

    # นิ้วโป้งเหยียดออกด้านข้าง จึงวัดจากระยะห่างจากข้อมือแทนแกน y
    # (ใช้ได้ทั้งมือซ้ายและขวาโดยไม่ต้องเช็ก handedness)
    thumb = _dist(points[THUMB_TIP], wrist) > _dist(points[THUMB_TIP - 1], wrist) * 1.08

    fingers = [thumb]
    for tip in (INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP):
        fingers.append(points[tip][1] < points[_PIP_IDS[tip]][1])
    return fingers


def _dist(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])
