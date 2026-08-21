"""DrawVision — วาดรูปกลางอากาศด้วยปลายนิ้ว

ชูนิ้วชี้นิ้วเดียวเพื่อวาด, ชูนิ้วชี้+นิ้วกลางเพื่อเลื่อนเคอร์เซอร์และเลือกเมนูด้านบน
"""

import argparse
import sys
import time
from math import hypot

import cv2

import ui
from canvas import DrawCanvas
from hand_tracker import HandTracker
from smoothing import PointFilter, PoseDebouncer

# --- ค่าปรับความรู้สึกตอนวาด ---
# ค่าจากการวัดจริง: สั่นตอนมือนิ่ง ~1.4px, หน่วงตอนลากเร็ว ~2px
FILTER_MIN_CUTOFF = 0.5   # ต่ำ = นิ่งขึ้นตอนมือเกือบหยุด
FILTER_BETA = 0.08        # สูง = ตามมือได้ไวขึ้นตอนขยับแรง
POSE_FRAMES = 3           # ต้องอ่านท่าเดิมได้กี่เฟรมติดกันจึงยอมเปลี่ยนโหมด
HAND_LOST_GRACE = 0.30    # วินาทีที่ยอมให้ตรวจจับหลุดโดยไม่ตัดเส้น
MIN_MOVE = 2              # ขยับน้อยกว่านี้ (พิกเซล) ถือว่ามือนิ่ง ไม่ต้องลากเส้น
JUMP_LIMIT = 200          # กระโดดเกินนี้ในเฟรมเดียว = เริ่มเส้นใหม่
DETECT_WIDTH = 640        # ความกว้างภาพที่ส่งเข้าโมเดล (ย่อลงเพื่อความเร็ว)
READ_RETRY = 30           # ยอมให้อ่านภาพจากกล้องพลาดติดกันได้กี่เฟรมก่อนเลิก
REOPEN_TRIES = 5          # ถ้ากล้องหยุดส่งภาพ จะลองต่อใหม่กี่ครั้งก่อนยอมแพ้
REOPEN_DELAY = 1.0        # วินาทีที่รอก่อนลองครั้งแรก (ครั้งถัดไปรอเป็นสองเท่า)
WARMUP_READS = 10         # จำนวนครั้งที่ลองอ่านหลังเปิดกล้องใหม่ ก่อนถือว่าไม่สำเร็จ

HELP_AUTO_HIDE = 10       # วินาที ก่อนซ่อนคำแนะนำอัตโนมัติ
WINDOW = "DrawVision - Air Drawing"


class AirDrawApp:
    def __init__(self, cam_index=0, width=1280, height=720, mirror=True, show_skeleton=True):
        self._cam_index = cam_index
        self.cap = _open_camera(cam_index, width, height)
        ok, frame = _first_frame(self.cap)
        if not ok:
            raise RuntimeError(
                "เปิดกล้องได้แต่ไม่ส่งภาพออกมา\n"
                "         ลองปิดแอปอื่นที่ใช้กล้องอยู่ (Zoom, Meet, Photo Booth) แล้วรันใหม่")

        # กล้องมักไม่ให้ความละเอียดตามที่ขอ (เช่นขอ 720p แต่ได้ 1080p)
        # จึงย่อเองให้คงที่ ทั้งเร็วขึ้นและทำให้เลย์เอาต์ UI แน่นอน
        src_h, src_w = frame.shape[:2]
        self.w, self.h = _fit_size(src_w, src_h, width)
        print(f"กล้องส่งภาพ {src_w}x{src_h} -> ใช้งานที่ {self.w}x{self.h}")

        self.tracker = HandTracker(max_hands=1, detect_width=DETECT_WIDTH)
        self.canvas = DrawCanvas(self.w, self.h)
        self.toolbar = ui.Toolbar(self.w)

        self.color = ui.PALETTE[0][1]
        self.size = ui.BRUSH_SIZES[1]
        self.eraser = False
        self.mirror = mirror
        self.show_skeleton = show_skeleton
        self.show_help = True
        self.mode = "no hand"
        # ซ่อนคำแนะนำเองหลังผ่านไปพักหนึ่ง จะได้ไม่บังพื้นที่วาด (กด h เรียกกลับได้)
        self._help_auto_hide_at = time.time() + HELP_AUTO_HIDE

        self._filter = PointFilter(FILTER_MIN_CUTOFF, FILTER_BETA)
        self._pose = PoseDebouncer(POSE_FRAMES)
        self._point = None
        self._prev_pt = None
        self._last_seen = 0.0
        self._toast = None
        self._toast_until = 0.0
        self._fps = 0.0
        self._last_t = time.time()

    # ---------- ลูปหลัก ----------

    def run(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, self.w, self.h)
        reason, misses, frames = "ปิดหน้าต่าง", 0, 0

        while True:
            ok, frame = self.cap.read()
            if not ok:
                # เว็บแคมสะดุดเป็นบางเฟรมเป็นเรื่องปกติ ยอมพลาดได้หลายเฟรมก่อนจะยอมแพ้
                misses += 1
                if misses > READ_RETRY:
                    # กล้องอาจถูกแอปอื่นแย่งไปหรือหลุดชั่วคราว ลองต่อใหม่ก่อนยอมแพ้
                    if not self._reopen_camera():
                        reason = f"กล้องหยุดส่งภาพและต่อใหม่ไม่สำเร็จ (พลาด {misses} เฟรมติด)"
                        break
                    misses = 0
                cv2.waitKey(10)
                continue
            misses = 0
            frames += 1
            frame = self._prepare(frame)

            hands = self.tracker.process(frame)
            self._update(hands[0] if hands else None)

            frame = self._render(frame, hands)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key != 255 and not self._handle_key(key):
                reason = f"กดปุ่ม {chr(key) if 32 <= key < 127 else key} เพื่อออก"
                break
            if _window_closed(WINDOW):
                break

        print(f"ออกจากโปรแกรม: {reason} (เล่นไป {frames} เฟรม)")
        self.canvas.end_stroke()
        if self.canvas.strokes:
            print(f"เซฟงานที่วาดไว้อัตโนมัติ: {self.canvas.save()}")
        self.close()

    def _reopen_camera(self):
        """ปิดแล้วเปิดกล้องใหม่ คืน True ถ้ากลับมาอ่านภาพได้

        รอนานขึ้นเรื่อย ๆ ในแต่ละครั้ง เพราะถ้าสาเหตุคือเครื่อง sleep หรือปิดฝา
        กล้องจะยังไม่พร้อมภายในเสี้ยววินาที และหลังเปิดกล้องใหม่ต้องเผื่อเวลา
        ให้มันเริ่มส่งเฟรมแรกด้วย อ่านพลาดครั้งเดียวยังสรุปไม่ได้ว่าล้มเหลว
        """
        delay = REOPEN_DELAY
        for attempt in range(1, REOPEN_TRIES + 1):
            print(f"กล้องหยุดส่งภาพ — รอ {delay:.0f}s แล้วต่อใหม่ครั้งที่ {attempt}/{REOPEN_TRIES}")
            self.cap.release()
            _wait(delay)
            delay *= 2
            try:
                self.cap = _open_camera(self._cam_index, self.w, self.h)
            except RuntimeError:
                print("   เปิดกล้องไม่ได้ (ยังถูกใช้งานอยู่หรือยังไม่พร้อม)")
                continue
            if _first_frame(self.cap)[0]:
                print(f"   ต่อกล้องใหม่สำเร็จในครั้งที่ {attempt}")
                return True
            print("   เปิดได้แต่ยังไม่ส่งภาพ")
        return False

    def _prepare(self, frame):
        if frame.shape[1] != self.w or frame.shape[0] != self.h:
            frame = cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA)
        return cv2.flip(frame, 1) if self.mirror else frame

    def _update(self, hand):
        now = time.time()

        if hand is None:
            # ตรวจจับหลุดไปไม่กี่เฟรมถือว่ามือยังอยู่ ไม่ตัดเส้นทันที
            if now - self._last_seen > HAND_LOST_GRACE:
                self._stop_drawing()
                self._pose.force("idle")
                self._filter.reset()
                self.toolbar.update(None)
                self._point = None
                self.mode = "no hand"
            return

        self._last_seen = now
        self._point = point = self._filter(hand.index_tip)
        pose = self._pose.update(hand.pose) or "idle"

        if pose == "select":
            self._stop_drawing()
            self.mode = "select"
            chosen = self.toolbar.update(point if self.toolbar.in_bar(point) else None)
            if chosen:
                self._apply(chosen)
            return

        self.toolbar.update(None)

        if pose == "draw" and not self.toolbar.in_bar(point):
            self.mode = "erase" if self.eraser else "draw"
            self._draw_to(point)
            return

        self.mode = "idle"
        self._stop_drawing()

    def _draw_to(self, point):
        # ปลายนิ้วหลุดไปแล้วโผล่ที่อื่น ไม่ควรลากเส้นพาดจอ
        if self._prev_pt is None or _dist(self._prev_pt, point) > JUMP_LIMIT:
            self.canvas.end_stroke()
            self.canvas.start_stroke(point, self.color, self.size, self.eraser)
            self._prev_pt = point
            return
        # ตอนมือนิ่งค่ายังแกว่งอยู่เล็กน้อย ถ้าลากตามทุกครั้งเส้นจะบวมเป็นก้อน
        if _dist(self._prev_pt, point) < MIN_MOVE:
            return
        self.canvas.extend_stroke(point)
        self._prev_pt = point

    def _stop_drawing(self):
        self.canvas.end_stroke()
        self._prev_pt = None

    def _apply(self, button):
        if button.kind == "color":
            self.color, self.eraser = button.value, False
        elif button.kind == "size":
            self.size = button.value
        elif button.value == "eraser":
            self.eraser = not self.eraser
        elif button.value == "undo":
            self._notify("undo" if self.canvas.undo() else "nothing to undo")
        elif button.value == "clear":
            self.canvas.clear()
            self._notify("cleared")
        elif button.value == "save":
            self._save()

    def _render(self, frame, hands):
        if self.show_skeleton and hands:
            self.tracker.draw_skeleton(frame)

        frame = self.canvas.overlay_on(frame)
        self.toolbar.draw(frame, self.color, self.size, self.eraser)

        if self._point is not None and self.mode in ("draw", "erase", "select"):
            ui.draw_cursor(frame, self._point, self.color, self.size,
                           self.mode == "select", self.eraser)

        self._tick_fps()
        toast = self._toast if time.time() < self._toast_until else None
        ui.draw_status(frame, self.toolbar.height, self.color, self.size,
                       self.eraser, self.mode, self._fps, toast)
        if self.show_help:
            if self._help_auto_hide_at and time.time() > self._help_auto_hide_at:
                self.show_help = False
            else:
                ui.draw_help(frame, self.toolbar.height)
        return frame

    # ---------- คีย์ลัด ----------

    def _handle_key(self, key):
        """คืน False เมื่อต้องออกจากโปรแกรม"""
        char = chr(key) if 32 <= key < 127 else ""
        if key == 27 or char == "q":
            return False
        if char == "c":
            self.canvas.clear()
            self._notify("cleared")
        elif char == "u":
            self._notify("undo" if self.canvas.undo() else "nothing to undo")
        elif char == "e":
            self.eraser = not self.eraser
        elif char == "s":
            self._save()
        elif char == "h":
            self.show_help = not self.show_help
            self._help_auto_hide_at = None   # ผู้ใช้สั่งเอง เลิกซ่อนอัตโนมัติ
        elif char == "m":
            self.mirror = not self.mirror
            self._stop_drawing()
            self._filter.reset()
        elif char == "k":
            self.show_skeleton = not self.show_skeleton
        elif char in ("[", "]"):
            sizes = ui.BRUSH_SIZES
            i = sizes.index(self.size) if self.size in sizes else 1
            self.size = sizes[max(0, min(len(sizes) - 1, i + (1 if char == "]" else -1)))]
        elif char in "12345678":
            self.color = ui.PALETTE[int(char) - 1][1]
            self.eraser = False
        return True

    # ---------- ตัวช่วย ----------

    def _save(self):
        ok, frame = self.cap.read()
        path = self.canvas.save(self._prepare(frame) if ok else None)
        self._notify(f"saved {path}")

    def _notify(self, text, seconds=1.8):
        self._toast = text
        self._toast_until = time.time() + seconds

    def _tick_fps(self):
        now = time.time()
        dt = now - self._last_t
        self._last_t = now
        if dt > 0:
            self._fps = self._fps * 0.9 + (1 / dt) * 0.1

    def close(self):
        self.cap.release()
        self.tracker.close()
        cv2.destroyAllWindows()


def _window_closed(name):
    """หน้าต่างถูกปิดไปหรือยัง

    ไม่ใช้ WND_PROP_VISIBLE เพราะบน macOS ค่านี้ตกเป็น 0 เองภายในไม่กี่วินาที
    ทั้งที่หน้าต่างยังเปิดอยู่ ทำให้แอปปิดตัวเอง
    ส่วน getWindowImageRect จะโยน error ก็ต่อเมื่อหน้าต่างถูกทำลายไปแล้วจริง ๆ
    """
    try:
        cv2.getWindowImageRect(name)
        return False
    except cv2.error:
        return True


def _wait(seconds):
    """รอตามเวลาที่กำหนด โดยยังปั๊ม event ให้หน้าต่างไม่ค้าง

    ใช้ time.sleep เป็นตัวจับเวลา ไม่พึ่ง waitKey เพราะบน macOS ตอนไม่มีหน้าต่าง
    waitKey ใช้เวลาต่อครั้งนานผิดปกติ ทำให้รอเกินที่สั่งไปหลายสิบเท่า
    """
    end = time.time() + seconds
    has_window = not _window_closed(WINDOW)
    while True:
        remaining = end - time.time()
        if remaining <= 0:
            return
        if has_window:
            cv2.waitKey(1)
        time.sleep(min(0.03, remaining))


def _fit_size(src_w, src_h, target_w):
    """ขนาดที่ใช้จริง — ย่อลงมาที่ target_w โดยคงอัตราส่วนเดิมของกล้อง"""
    if src_w <= target_w:
        return src_w, src_h
    return target_w, int(round(src_h * target_w / src_w))


def _first_frame(cap, tries=WARMUP_READS):
    """อ่านเฟรมแรกโดยเผื่อเวลาให้กล้องอุ่นเครื่อง

    AVFoundation บน macOS มักเปิดกล้องสำเร็จแต่ยังไม่ส่งเฟรมทันที
    ถ้าตัดสินจากการอ่านครั้งเดียวจะเข้าใจผิดว่ากล้องใช้ไม่ได้
    """
    for i in range(tries):
        ok, frame = cap.read()
        if ok:
            if i:
                print(f"กล้องเริ่มส่งภาพหลังลองอ่าน {i + 1} ครั้ง")
            return True, frame
        _wait(0.2)
    return False, None


def _open_camera(index, width, height):
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        hint = "ลองใช้ --camera 1 ถ้ามีกล้องหลายตัว"
        if sys.platform == "darwin":
            # macOS จะบล็อกกล้องจนกว่าจะอนุญาตให้แอปที่รัน Python (Terminal/VS Code)
            hint = ("บน macOS ต้องเปิดสิทธิ์ที่ System Settings > Privacy & Security > Camera "
                    "ให้กับ Terminal / VS Code ที่ใช้รันก่อน แล้วปิดเปิดแอปนั้นใหม่\n"
                    "         ถ้ามีกล้องหลายตัวให้ลอง --camera 1")
        raise RuntimeError(f"เปิดกล้อง index {index} ไม่ได้\n         {hint}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _dist(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])


def main():
    parser = argparse.ArgumentParser(description="วาดรูปกลางอากาศด้วยปลายนิ้ว")
    parser.add_argument("--camera", type=int, default=0, help="index ของกล้อง (ค่าเริ่มต้น 0)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--no-mirror", action="store_true", help="ไม่กลับภาพซ้ายขวา")
    parser.add_argument("--no-skeleton", action="store_true", help="ไม่แสดงโครงมือ")
    args = parser.parse_args()

    try:
        app = AirDrawApp(args.camera, args.width, args.height,
                         mirror=not args.no_mirror, show_skeleton=not args.no_skeleton)
    except RuntimeError as err:
        print(f"[error] {err}", file=sys.stderr)
        return 1
    try:
        app.run()
    except KeyboardInterrupt:
        app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
