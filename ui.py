"""แถบเครื่องมือด้านบนจอ — เลือกสี ขนาดเส้น และเครื่องมือ ด้วยการชี้ค้างไว้"""

import time

import cv2

# จานสี (BGR)
PALETTE = [
    ("แดง", (60, 60, 235)),
    ("ส้ม", (0, 150, 255)),
    ("เหลือง", (0, 220, 255)),
    ("เขียว", (80, 200, 90)),
    ("ฟ้า", (220, 200, 0)),
    ("น้ำเงิน", (255, 120, 40)),
    ("ม่วง", (200, 60, 150)),
    ("ขาว", (255, 255, 255)),
]

BRUSH_SIZES = [4, 9, 18, 30]
TOOLS = [("ERASE", "eraser"), ("UNDO", "undo"), ("CLEAR", "clear"), ("SAVE", "save")]

DWELL_SECONDS = 0.45          # ต้องชี้ค้างนานเท่านี้ปุ่มจึงทำงาน
# เผื่อขอบให้กดง่ายขึ้น: HIT ใช้ตอนเล็งปุ่ม, STICKY ใช้กับปุ่มที่ค้างอยู่แล้ว
# (นิ้วสั่นหลุดออกนอกปุ่มนิดเดียวไม่ควรทำให้ progress รีเซ็ต)
HIT_MARGIN_X, HIT_MARGIN_Y = 3, 14
STICKY_MARGIN_X, STICKY_MARGIN_Y = 18, 26
_TILE_BG = (46, 42, 38)
_BAR_BG = (28, 26, 24)
_ACTIVE = (255, 255, 255)
_IDLE_EDGE = (90, 84, 78)


class Button:
    def __init__(self, kind, value, label, rect):
        self.kind = kind      # "color" | "size" | "tool"
        self.value = value
        self.label = label
        self.rect = rect      # (x, y, w, h)

    def contains(self, point, mx=0, my=0):
        x, y, w, h = self.rect
        return (x - mx <= point[0] <= x + w + mx) and (y - my <= point[1] <= y + h + my)


class Toolbar:
    def __init__(self, width):
        self.width = width
        self.buttons = []
        self.height = 0
        self._layout(width)
        self._hover = None
        self._hover_since = 0.0

    def _layout(self, width):
        n = len(PALETTE) + len(BRUSH_SIZES) + len(TOOLS)
        pad, gap, group_gap = 16, 8, 26
        # ที่ว่างทั้งหมดลบช่องไฟ แล้วหารเท่า ๆ กันให้ทุกปุ่ม
        avail = width - pad * 2 - gap * (n - 1) - (group_gap - gap) * 2
        tile = max(38, min(78, avail // n))
        total = tile * n + gap * (n - 1) + (group_gap - gap) * 2
        x = (width - total) // 2
        y = 16
        self.height = tile + y * 2 + 6

        self.buttons = []
        for label, color in PALETTE:
            self.buttons.append(Button("color", color, label, (x, y, tile, tile)))
            x += tile + gap
        x += group_gap - gap
        for size in BRUSH_SIZES:
            self.buttons.append(Button("size", size, str(size), (x, y, tile, tile)))
            x += tile + gap
        x += group_gap - gap
        for label, name in TOOLS:
            self.buttons.append(Button("tool", name, label, (x, y, tile, tile)))
            x += tile + gap

    def in_bar(self, point):
        return point is not None and point[1] <= self.height

    def update(self, point):
        """ส่งตำแหน่งปลายนิ้วตอนอยู่โหมดเลือก (หรือ None) — คืนปุ่มที่ถูกเลือกครบเวลา"""
        if point is None:
            self._hover = None
            return None

        hit = self._hit(point)
        now = time.time()
        if hit is not self._hover:
            self._hover = hit
            self._hover_since = now
            return None
        if hit is not None and now - self._hover_since >= DWELL_SECONDS:
            self._hover = None          # เลือกแล้วรีเซ็ต กันการยิงซ้ำ
            return hit
        return None

    def _hit(self, point):
        if self._hover is not None and self._hover.contains(point, STICKY_MARGIN_X,
                                                            STICKY_MARGIN_Y):
            return self._hover
        return next((b for b in self.buttons
                     if b.contains(point, HIT_MARGIN_X, HIT_MARGIN_Y)), None)

    @property
    def hover_progress(self):
        if self._hover is None:
            return 0.0
        return min(1.0, (time.time() - self._hover_since) / DWELL_SECONDS)

    def draw(self, frame, color, size, eraser):
        bar = frame[: self.height].copy()
        cv2.rectangle(bar, (0, 0), (self.width, self.height), _BAR_BG, -1)
        cv2.addWeighted(bar, 0.82, frame[: self.height], 0.18, 0, dst=frame[: self.height])
        cv2.line(frame, (0, self.height), (self.width, self.height), (70, 66, 62), 2)

        for btn in self.buttons:
            active = (
                (btn.kind == "color" and btn.value == color and not eraser)
                or (btn.kind == "size" and btn.value == size)
                or (btn.kind == "tool" and btn.value == "eraser" and eraser)
            )
            self._draw_button(frame, btn, color, active)

        if self._hover is not None:
            self._draw_progress(frame, self._hover, self.hover_progress)

    def _draw_button(self, frame, btn, current_color, active):
        x, y, w, h = btn.rect
        if btn.kind == "color":
            _rounded(frame, btn.rect, btn.value, -1)
        else:
            _rounded(frame, btn.rect, _TILE_BG, -1)

        if btn.kind == "size":
            radius = max(2, min(btn.value, h // 2 - 6) // 2)
            cv2.circle(frame, (x + w // 2, y + h // 2), radius, current_color, -1, cv2.LINE_AA)
        elif btn.kind == "tool":
            scale = w / 150.0
            (tw, th), _ = cv2.getTextSize(btn.label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            cv2.putText(frame, btn.label, (x + (w - tw) // 2, y + (h + th) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, (235, 235, 235), 1, cv2.LINE_AA)

        edge = _ACTIVE if active else _IDLE_EDGE
        _rounded(frame, btn.rect, edge, 3 if active else 1)

    @staticmethod
    def _draw_progress(frame, btn, progress):
        """แถบใต้ปุ่มบอกว่าค้างไว้ครบเวลาหรือยัง"""
        x, y, w, h = btn.rect
        bar_y = y + h + 6
        cv2.line(frame, (x, bar_y), (x + w, bar_y), (70, 70, 70), 4, cv2.LINE_AA)
        if progress > 0:
            cv2.line(frame, (x, bar_y), (x + int(w * progress), bar_y),
                     (120, 255, 120), 4, cv2.LINE_AA)


def _rounded(img, rect, color, thickness, radius=10):
    x, y, w, h = rect
    if thickness < 0:
        cv2.rectangle(img, (x + radius, y), (x + w - radius, y + h), color, -1)
        cv2.rectangle(img, (x, y + radius), (x + w, y + h - radius), color, -1)
        for cx, cy in ((x + radius, y + radius), (x + w - radius, y + radius),
                       (x + radius, y + h - radius), (x + w - radius, y + h - radius)):
            cv2.circle(img, (cx, cy), radius, color, -1, cv2.LINE_AA)
        return
    cv2.line(img, (x + radius, y), (x + w - radius, y), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x + radius, y + h), (x + w - radius, y + h), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x, y + radius), (x, y + h - radius), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x + w, y + radius), (x + w, y + h - radius), color, thickness, cv2.LINE_AA)
    for (cx, cy), ang in (((x + radius, y + radius), 180), ((x + w - radius, y + radius), 270),
                          ((x + w - radius, y + h - radius), 0), ((x + radius, y + h - radius), 90)):
        cv2.ellipse(img, (cx, cy), (radius, radius), ang, 0, 90, color, thickness, cv2.LINE_AA)


def draw_status(frame, top, color, size, eraser, mode, fps, toast=None):
    """แถบสถานะมุมล่างซ้าย: เครื่องมือปัจจุบัน โหมด และ FPS"""
    h, w = frame.shape[:2]
    bx, by, bw, bh = 16, h - 74, 330, 58
    panel = frame[by:by + bh, bx:bx + bw].copy()
    cv2.rectangle(panel, (0, 0), (bw, bh), _BAR_BG, -1)
    cv2.addWeighted(panel, 0.75, frame[by:by + bh, bx:bx + bw], 0.25, 0,
                    dst=frame[by:by + bh, bx:bx + bw])

    swatch = (90, 90, 90) if eraser else color
    cv2.circle(frame, (bx + 32, by + bh // 2), max(4, min(size, 22) // 2 + 4), swatch, -1, cv2.LINE_AA)
    cv2.circle(frame, (bx + 32, by + bh // 2), 20, (150, 150, 150), 1, cv2.LINE_AA)

    tool = "ERASER" if eraser else "PEN"
    cv2.putText(frame, f"{tool}  {size}px", (bx + 62, by + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{mode}   {fps:.0f} fps", (bx + 62, by + 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1, cv2.LINE_AA)

    if toast:
        (tw, _), _ = cv2.getTextSize(toast, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.putText(frame, toast, ((w - tw) // 2, top + 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 255, 160), 2, cv2.LINE_AA)


HELP_LINES = [
    "1 finger (index)      = draw",
    "2 fingers (index+mid) = menu / move cursor",
    "hold on a button ~0.5s to select",
    "",
    "keys:  [ ] size   c clear   u undo   e eraser",
    "       s save     m mirror  h help   q quit",
]


def draw_help(frame, top):
    h, w = frame.shape[:2]
    bw, bh = 470, 26 * len(HELP_LINES) + 32
    bx, by = (w - bw) // 2, top + 56
    panel = frame[by:by + bh, bx:bx + bw].copy()
    cv2.rectangle(panel, (0, 0), (bw, bh), (20, 20, 20), -1)
    cv2.addWeighted(panel, 0.78, frame[by:by + bh, bx:bx + bw], 0.22, 0,
                    dst=frame[by:by + bh, bx:bx + bw])
    for i, line in enumerate(HELP_LINES):
        cv2.putText(frame, line, (bx + 22, by + 34 + i * 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (225, 225, 225), 1, cv2.LINE_AA)


def draw_cursor(frame, point, color, size, selecting, eraser):
    """วาดเคอร์เซอร์ที่ปลายนิ้ว — วงกลมทึบตอนวาด, วงแหวนตอนเลือกเมนู"""
    if point is None:
        return
    r = max(6, size // 2 + 4)
    if selecting:
        cv2.circle(frame, point, 16, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, point, 3, (255, 255, 255), -1, cv2.LINE_AA)
    elif eraser:
        cv2.circle(frame, point, size * 2, (200, 200, 200), 2, cv2.LINE_AA)
    else:
        cv2.circle(frame, point, r, color, -1, cv2.LINE_AA)
        cv2.circle(frame, point, r + 2, (255, 255, 255), 1, cv2.LINE_AA)
