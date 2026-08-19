"""ตัวกรองสัญญาณและตัวกันสัญญาณกระพริบ สำหรับให้การวาดนิ่งและต่อเนื่อง"""

import math
import time


class _LowPass:
    def __init__(self):
        self.value = None

    def apply(self, x, alpha):
        if self.value is None:
            self.value = x
        else:
            self.value = alpha * x + (1 - alpha) * self.value
        return self.value


class OneEuroFilter:
    """ตัวกรอง One Euro — ปรับความแรงตามความเร็วที่มือเคลื่อนที่

    ตอนมือเกือบนิ่งจะกรองหนักเพื่อกันอาการสั่น
    ตอนมือขยับเร็วจะกรองเบาเพื่อไม่ให้เส้นหน่วงตามมือไม่ทัน
    (EMA ค่าคงที่ทำสองอย่างนี้พร้อมกันไม่ได้ ต้องเลือกอย่างใดอย่างหนึ่ง)
    """

    def __init__(self, min_cutoff=1.0, beta=0.02, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x = _LowPass()
        self._dx = _LowPass()
        self._last_time = None
        self._last_x = None

    def reset(self):
        self._x = _LowPass()
        self._dx = _LowPass()
        self._last_time = None
        self._last_x = None

    def __call__(self, x, timestamp=None):
        now = time.time() if timestamp is None else timestamp
        if self._last_time is None:
            self._last_time, self._last_x = now, x
            self._x.apply(x, 1.0)
            return x

        dt = now - self._last_time
        self._last_time = now
        freq = 1.0 / dt if dt > 1e-6 else 120.0

        speed = (x - self._last_x) * freq
        self._last_x = x
        smooth_speed = self._dx.apply(speed, _alpha(self.d_cutoff, freq))

        cutoff = self.min_cutoff + self.beta * abs(smooth_speed)
        return self._x.apply(x, _alpha(cutoff, freq))


def _alpha(cutoff, freq):
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau * freq)


class PointFilter:
    """กรองพิกัด (x, y) ด้วย One Euro แยกแกน"""

    def __init__(self, min_cutoff=1.0, beta=0.02):
        self.fx = OneEuroFilter(min_cutoff, beta)
        self.fy = OneEuroFilter(min_cutoff, beta)

    def reset(self):
        self.fx.reset()
        self.fy.reset()

    def __call__(self, point):
        now = time.time()
        return (int(round(self.fx(point[0], now))), int(round(self.fy(point[1], now))))


class PoseDebouncer:
    """ยอมเปลี่ยนท่ามือก็ต่อเมื่ออ่านได้ค่าเดิมติดกันหลายเฟรม

    โมเดลอาจอ่านนิ้วพลาดเป็นบางเฟรม ถ้าเชื่อทุกเฟรมทันทีเส้นจะขาดเป็นช่วง ๆ
    """

    def __init__(self, frames=3):
        self.frames = frames
        self.stable = None
        self._candidate = None
        self._count = 0

    def update(self, pose):
        if pose == self.stable:
            self._candidate, self._count = None, 0
            return self.stable

        if pose == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = pose, 1

        if self._count >= self.frames:
            self.stable = pose
            self._candidate, self._count = None, 0
        return self.stable

    def force(self, pose):
        self.stable = pose
        self._candidate, self._count = None, 0
