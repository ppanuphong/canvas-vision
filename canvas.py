"""ผืนผ้าใบสำหรับวาด — เก็บเส้นเป็น stroke เพื่อให้ย้อนกลับ (undo) ได้"""

import os
from datetime import datetime

import cv2
import numpy as np


class DrawCanvas:
    """เก็บภาพวาดบนพื้นสีดำ พิกเซลดำ = โปร่งใสตอนนำไปซ้อนบนภาพกล้อง"""

    def __init__(self, width, height, max_undo=40):
        self.width = width
        self.height = height
        self.max_undo = max_undo
        self.image = np.zeros((height, width, 3), np.uint8)
        self.strokes = []          # เส้นที่วาดเสร็จแล้ว
        self._active = None        # เส้นที่กำลังลากอยู่

    # ---------- การวาด ----------

    def start_stroke(self, point, color, thickness, eraser=False):
        self._active = {
            "points": [point],
            "color": (0, 0, 0) if eraser else color,
            # ยางลบต้องกว้างกว่าปากกาเพื่อให้ลบได้ถนัดมือ
            "thickness": thickness * 4 if eraser else thickness,
            "eraser": eraser,
        }

    def extend_stroke(self, point):
        """ลากเส้นต่อจากจุดเดิม คืน False ถ้ายังไม่มีเส้นที่เปิดอยู่"""
        if self._active is None:
            return False
        prev = self._active["points"][-1]
        self._active["points"].append(point)
        cv2.line(self.image, prev, point, self._active["color"],
                 self._active["thickness"], cv2.LINE_AA)
        return True

    def end_stroke(self):
        if self._active is None:
            return
        # เส้นที่เป็นจุดเดียว วาดเป็นวงกลมเพื่อให้แตะแล้วเห็นผล
        if len(self._active["points"]) == 1:
            cv2.circle(self.image, self._active["points"][0], self._active["thickness"] // 2,
                       self._active["color"], -1, cv2.LINE_AA)
        self.strokes.append(self._active)
        if len(self.strokes) > self.max_undo:
            self.strokes.pop(0)
        self._active = None

    @property
    def is_drawing(self):
        return self._active is not None

    # ---------- คำสั่งจัดการ ----------

    def undo(self):
        self.end_stroke()
        if not self.strokes:
            return False
        self.strokes.pop()
        self._redraw()
        return True

    def clear(self):
        self._active = None
        self.strokes.clear()
        self.image[:] = 0

    def _redraw(self):
        self.image[:] = 0
        for stroke in self.strokes:
            pts = stroke["points"]
            if len(pts) == 1:
                cv2.circle(self.image, pts[0], stroke["thickness"] // 2,
                           stroke["color"], -1, cv2.LINE_AA)
                continue
            cv2.polylines(self.image, [np.array(pts, np.int32)], False,
                          stroke["color"], stroke["thickness"], cv2.LINE_AA)

    # ---------- การแสดงผล / บันทึก ----------

    def overlay_on(self, frame):
        """ซ้อนภาพวาดลงบนเฟรมกล้องแบบทึบ (พิกเซลดำถือว่าโปร่งใส)"""
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        _, mask_inv = cv2.threshold(gray, 12, 255, cv2.THRESH_BINARY_INV)
        mask_inv = cv2.cvtColor(mask_inv, cv2.COLOR_GRAY2BGR)
        out = cv2.bitwise_and(frame, mask_inv)
        return cv2.bitwise_or(out, self.image)

    def on_white(self):
        """ภาพวาดล้วน ๆ บนพื้นขาว สำหรับบันทึกเป็นไฟล์"""
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        _, mask_inv = cv2.threshold(gray, 12, 255, cv2.THRESH_BINARY_INV)
        white = np.full_like(self.image, 255)
        art = cv2.bitwise_and(white, cv2.cvtColor(mask_inv, cv2.COLOR_GRAY2BGR))
        return cv2.bitwise_or(art, self.image)

    def save(self, frame=None, out_dir="output"):
        """บันทึกภาพวาด (และภาพรวมกับกล้อง ถ้าส่ง frame มา) คืน path ของไฟล์แรก"""
        os.makedirs(out_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        art_path = os.path.join(out_dir, f"drawing_{stamp}.png")
        cv2.imwrite(art_path, self.on_white())
        if frame is not None:
            cv2.imwrite(os.path.join(out_dir, f"drawing_{stamp}_photo.png"),
                        self.overlay_on(frame))
        return art_path
