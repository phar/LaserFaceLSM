import numpy as np
from PyQt5 import QtCore
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPainter, QPen, QBrush, QColor, QPolygon
from PyQt5.QtWidgets import QWidget


class Histogram(QWidget):
    """
    Embeddable histogram + draggable black/white level handles.

    Input:
      set_frame(frame): frame is numpy array (H,W) or (H,W,C), any dtype.
    Output:
      levelsChanged(low, high): emitted in ADC counts (ints), default domain 0..4095.
    """
    levelsChanged = QtCore.pyqtSignal(int, int)

    def __init__(self, parent=None, *, adc_bits=12, bins=256):
        super().__init__(parent)
        self.setObjectName("Histogram")
        self.setMinimumHeight(70)
        self.setMaximumHeight(120)

        self.adc_bits = int(adc_bits)
        self.adc_max = (1 << self.adc_bits) - 1
        self.bins = int(bins)

        self._hist = np.zeros(self.bins, dtype=np.float32)
        self._margin = 8
        self._drag = None  # "low" | "high" | None

        self.low = 0
        self.high = self.adc_max

        self._bg = QColor(24, 24, 24)
        self._axes = QColor(120, 120, 120)
        self._bar = QColor(210, 210, 210)
        self._shade = QColor(0, 0, 0, 110)
        self._line = QColor(235, 235, 235)
        self._handle_fill = QColor(235, 235, 235)
        self._handle_edge = QColor(40, 40, 40)

    # -------- public API --------
    def levels(self):
        """Return current (low, high) display levels."""
        return self.low, self.high

    def set_levels(self, low: int, high: int, *, emit=True):
        low = int(np.clip(low, 0, self.adc_max))
        high = int(np.clip(high, 0, self.adc_max))
        if high < low:
            low, high = high, low
        changed = (low != self.low) or (high != self.high)
        self.low, self.high = low, high
        if changed:
            self.update()
            if emit:
                self.levelsChanged.emit(self.low, self.high)

    def set_frame(self, frame, auto=False):
        if frame is None:
            return
        a = np.asarray(frame)
        if a.ndim == 3:
            a = a[..., 0]
        if a.dtype.kind in ("f",):
            v = np.nan_to_num(a, nan=0.0, posinf=float(self.adc_max), neginf=0.0)
            v = np.clip(v, 0.0, float(self.adc_max)).astype(np.float32, copy=False)
        else:
            v = a.astype(np.int32, copy=False)
            v = np.clip(v, 0, self.adc_max)
        h, _ = np.histogram(v.ravel(), bins=self.bins, range=(0, self.adc_max + 1))
        h = h.astype(np.float32)
        if h.max() > 0:
            h /= h.max()
        self._hist = h
        self.update()
        if auto:
            self.auto_levels(v)

    def auto_levels(self, data=None, low_pct=0.5, high_pct=99.5):
        """Set black/white levels from data percentiles. Avoids clipping from
        saturated pixels or dark-subtracted zeros dominating the range."""
        if data is None:
            return
        flat = np.asarray(data).ravel()
        if flat.size == 0:
            return
        lo, hi = np.percentile(flat, [low_pct, high_pct])
        lo = int(max(0, lo))
        hi = int(min(self.adc_max, hi))
        if hi <= lo:
            hi = lo + 1
        self.set_levels(lo, hi)

    # -------- geometry helpers --------
    def _plot_rect(self) -> QtCore.QRect:
        m = self._margin
        return QtCore.QRect(m, m, max(1, self.width() - 2*m), max(1, self.height() - 2*m))

    def _x_from_count(self, c: int) -> int:
        r = self._plot_rect()
        t = c / float(self.adc_max) if self.adc_max else 0.0
        return int(r.left() + t * r.width())

    def _count_from_x(self, x: int) -> int:
        r = self._plot_rect()
        if r.width() <= 0:
            return 0
        t = (x - r.left()) / float(r.width())
        t = float(np.clip(t, 0.0, 1.0))
        return int(round(t * self.adc_max))

    # -------- painting --------
    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)
        p.fillRect(self.rect(), self._bg)
        r = self._plot_rect()
        p.setPen(QPen(self._axes))
        p.drawRect(r)

        n = self._hist.size
        w = r.width()
        h = r.height()
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(self._bar))
        for i in range(n):
            x0 = r.left() + int(i * w / n)
            x1 = r.left() + int((i + 1) * w / n)
            bw = max(1, x1 - x0)
            bh = int(self._hist[i] * (h - 1))
            if bh > 0:
                p.drawRect(QtCore.QRect(x0, r.bottom() - bh, bw, bh))

        xL = self._x_from_count(self.low)
        xH = self._x_from_count(self.high)
        p.setBrush(QBrush(self._shade))
        p.setPen(Qt.NoPen)
        p.drawRect(QtCore.QRect(r.left(), r.top(), max(0, xL - r.left()), r.height()))
        p.drawRect(QtCore.QRect(min(r.right(), xH), r.top(), max(0, r.right() - xH), r.height()))

        p.setPen(QPen(self._line))
        p.drawLine(xL, r.top(), xL, r.bottom())
        p.drawLine(xH, r.top(), xH, r.bottom())

        tri_h = 10
        tri_w = 8
        y0 = r.bottom()

        def tri(x):
            return QPolygon([
                QtCore.QPoint(x, y0),
                QtCore.QPoint(x - tri_w, y0 - tri_h),
                QtCore.QPoint(x + tri_w, y0 - tri_h),
            ])

        p.setBrush(QBrush(self._handle_fill))
        p.setPen(QPen(self._handle_edge))
        p.drawPolygon(tri(xL))
        p.drawPolygon(tri(xH))

    # -------- interaction --------
    def mousePressEvent(self, ev):
        if ev.button() != Qt.LeftButton:
            return
        self._user_dragged = True
        x = ev.pos().x()
        xL = self._x_from_count(self.low)
        xH = self._x_from_count(self.high)
        if abs(x - xL) <= 10:
            self._drag = "low"
        elif abs(x - xH) <= 10:
            self._drag = "high"
        else:
            c = self._count_from_x(x)
            if abs(c - self.low) < abs(c - self.high):
                self._drag = "low"
                self.set_levels(c, self.high)
            else:
                self._drag = "high"
                self.set_levels(self.low, c)

    def mouseMoveEvent(self, ev):
        if not self._drag:
            return
        c = self._count_from_x(ev.pos().x())
        if self._drag == "low":
            self.set_levels(c, self.high)
        else:
            self.set_levels(self.low, c)

    def mouseReleaseEvent(self, ev):
        self._drag = None
