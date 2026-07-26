#!/usr/bin/env python3
"""
Laser Beam Profiler: use the same USB/IR webcam setup as the IR viewer, but as a
2-D beam profiler to help focus and align a laser into the microscope.

Forked from ir_webcam_sensor.py. It reuses that tool's camera plumbing (backend
selection, capture thread, dark-frame subtraction, frame averaging, best-effort
exposure/gain) and replaces the imaging/levels UI with beam-profiling analysis:

- ISO 11146-style D4sigma (second-moment) beam widths, Dx and Dy
- Centroid, elliptical major/minor axes + orientation angle, ellipticity
- Peak, integrated intensity, and a prominent SATURATION warning (a clipped
  sensor makes every width measurement wrong -- this is the #1 profiling gotcha)
- Live X/Y cross-section profiles through the centroid with a Gaussian overlay
- A focus meter: live effective diameter + running minimum, so you can turn the
  focus knob and watch the waist shrink to its minimum
- Alignment aid: centroid offset from frame centre (or a user-set target),
  drawn as a crosshair so you can walk the beam onto the target
- Optional ROI (drag on the image) to isolate the beam from stray reflections
- False-colour display (turbo/jet/etc.) with optional saturated-pixel highlight
- Save annotated snapshot, raw float frame (NPY/TIFF), and a metrics CSV/JSON

Runs two ways (same contract as ir_webcam_sensor.py):
  1. Microscope-GUI script (Scripts menu): the GUI imports this module and calls
     run(ctx), showing the returned widget non-blocking.
  2. Standalone:            python laser_beam_profiler.py
     Headless math self-test: python laser_beam_profiler.py --selftest

Install (standalone):
    python -m pip install pyqt5 opencv-python numpy
    # scipy is optional; used for a least-squares Gaussian width if present.
(The microscope GUI already provides PyQt5.)

SAFETY: a beam profiler stares straight down the beam. Attenuate the laser with
ND filters / a low duty cycle so you stay well under the sensor's damage
threshold, and never let the un-attenuated beam hit the bare sensor. Keep the
image out of saturation for valid measurements anyway.
"""

# Shown in the GUI Scripts menu (read textually by lasergui.py).
MENU_LABEL = "Laser Beam Profiler"

import sys
import json
import time
import threading
from collections import deque
from pathlib import Path

import cv2
import numpy as np

# Shared UVC control helper (wraps the external `uvcc` CLI). It lives next to
# this script; make sure that directory is importable in both the GUI (which
# already adds ./scripts) and standalone runs.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import uvc_control
except Exception:
    uvc_control = None

# scipy is optional. If present we can do a real least-squares Gaussian fit of
# the cross-sections; otherwise we fall back to the moment-based width (which is
# the D4sigma definition anyway, so nothing critical is lost).
try:
    from scipy.optimize import curve_fit
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False

# PyQt5 to match the microscope GUI. The GUI loads scripts in-process, so the Qt
# binding here MUST be the same one the GUI uses (PyQt5). We import it lazily /
# guarded so the pure-math functions (and --selftest) still work on machines
# without PyQt5 installed.
try:
    from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal, QRect, QRectF, QPointF, QSettings
    from PyQt5.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QBrush, QPolygonF
    from PyQt5.QtWidgets import (
        QApplication,
        QWidget,
        QLabel,
        QPushButton,
        QSpinBox,
        QDoubleSpinBox,
        QCheckBox,
        QComboBox,
        QFileDialog,
        QGridLayout,
        QHBoxLayout,
        QVBoxLayout,
        QGroupBox,
        QMessageBox,
    )
    _HAVE_QT = True
except Exception:
    _HAVE_QT = False


# ============================================================================
# Camera backend helpers (forked verbatim from ir_webcam_sensor.py)
# ============================================================================

def default_backend():
    """Pick the backend explicitly instead of letting OpenCV guess."""
    if sys.platform == "darwin" and hasattr(cv2, "CAP_AVFOUNDATION"):
        return cv2.CAP_AVFOUNDATION
    if sys.platform.startswith("linux") and hasattr(cv2, "CAP_V4L2"):
        return cv2.CAP_V4L2
    if sys.platform.startswith("win") and hasattr(cv2, "CAP_DSHOW"):
        return cv2.CAP_DSHOW
    return cv2.CAP_ANY


def backend_name(backend):
    names = {cv2.CAP_ANY: "Auto"}
    if hasattr(cv2, "CAP_AVFOUNDATION"):
        names[cv2.CAP_AVFOUNDATION] = "AVFoundation/macOS"
    if hasattr(cv2, "CAP_DSHOW"):
        names[cv2.CAP_DSHOW] = "DirectShow/Windows"
    if hasattr(cv2, "CAP_V4L2"):
        names[cv2.CAP_V4L2] = "V4L2/Linux"
    return names.get(backend, str(backend))


def is_probably_unsupported_prop(value):
    """OpenCV commonly returns 0.0 for unsupported camera properties."""
    try:
        return (not np.isfinite(float(value))) or abs(float(value)) < 1e-12
    except Exception:
        return True


def property_result_text(prop_label, requested, ok, before, after):
    """Human-readable status for backend-specific camera property writes."""
    if not ok:
        return f"{prop_label} set failed / unsupported"
    if is_probably_unsupported_prop(after):
        return (
            f"{prop_label} may be ignored: OpenCV readback is {after:.3f}. "
            "On macOS/AVFoundation this usually means unsupported, not a real zero."
        )
    if np.isfinite(before) and np.isfinite(after) and abs(after - before) < 1e-9:
        return (
            f"{prop_label} write returned ok, but readback did not change "
            f"({before:.3f} -> {after:.3f}); driver probably ignored it."
        )
    return f"{prop_label} requested {requested:.3f}, readback {after:.3f}"


# ============================================================================
# Pure-math beam analysis (NumPy only -- no Qt, unit-testable headless)
# ============================================================================

def frame_to_gray_float(frame, mode="luma"):
    """Convert a camera frame (BGR or already-gray) to float32 grayscale.

    RGB sum is intentionally not normalized so a still stack could accumulate,
    but for profiling 'luma' or a single channel is usually the right choice.
    """
    if frame.ndim != 3:
        return frame.astype(np.float32)
    b = frame[:, :, 0].astype(np.float32)
    g = frame[:, :, 1].astype(np.float32)
    r = frame[:, :, 2].astype(np.float32)
    if mode == "rgb_sum":
        return r + g + b
    if mode == "rgb_max":
        return np.maximum(np.maximum(r, g), b)
    if mode == "red":
        return r
    if mode == "green":
        return g
    if mode == "blue":
        return b
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)


def saturation_fraction(raw_frame, thresh=254):
    """Fraction of pixels at/above `thresh` on ANY channel of the raw frame.

    Saturation is judged on the raw sensor values, not the processed float,
    because clipping happens in the sensor/ADC before any of our math.
    """
    if raw_frame is None:
        return 0.0, 0
    arr = raw_frame
    if arr.ndim == 3:
        arr = arr.max(axis=2)
    sat = arr >= thresh
    count = int(np.count_nonzero(sat))
    total = int(arr.size) if arr.size else 1
    return count / total, count


def estimate_baseline(img, border_frac=0.05):
    """ISO 11146 baseline estimate from the frame border (assumed beam-free).

    Returns baseline = mean(border) + 3*std(border), a conservative floor that
    keeps read-noise from inflating the second moments. Falls back to the global
    minimum if the border is degenerate.
    """
    h, w = img.shape[:2]
    bh = max(1, int(h * border_frac))
    bw = max(1, int(w * border_frac))
    border = np.concatenate([
        img[:bh, :].ravel(), img[-bh:, :].ravel(),
        img[:, :bw].ravel(), img[:, -bw:].ravel(),
    ])
    border = border[np.isfinite(border)]
    if border.size == 0:
        return float(np.nanmin(img)) if img.size else 0.0
    return float(border.mean() + 3.0 * border.std())


def beam_metrics(img, pixel_um=None, subtract_baseline=True, border_frac=0.05):
    """Compute ISO 11146 D4sigma beam metrics on a float intensity image.

    `img` is a 2-D float array (already dark-subtracted if desired), oriented so
    that img[y, x]. Coordinates in the returned dict are in pixels within `img`
    (the caller adds any ROI origin). If `pixel_um` is given, *_um fields are
    filled in.

    Returns a dict; all width fields are DIAMETERS (D4sigma = 4*sigma).
    """
    out = {
        "valid": False, "baseline": 0.0, "total": 0.0, "peak": 0.0,
        "cx": float("nan"), "cy": float("nan"),
        "sigma_x": float("nan"), "sigma_y": float("nan"), "sigma_xy": float("nan"),
        "d4s_x": float("nan"), "d4s_y": float("nan"),
        "d_major": float("nan"), "d_minor": float("nan"),
        "theta_deg": float("nan"), "ellipticity": float("nan"),
        "d_eff": float("nan"),
    }
    if img is None or img.ndim != 2 or img.size == 0:
        return out

    f = img.astype(np.float64, copy=True)
    baseline = estimate_baseline(f, border_frac) if subtract_baseline else 0.0
    f = f - baseline
    np.clip(f, 0.0, None, out=f)

    total = float(f.sum())
    out["baseline"] = baseline
    out["peak"] = float(f.max()) if f.size else 0.0
    out["total"] = total
    if total <= 0.0:
        return out  # no beam / all background

    h, w = f.shape
    ys = np.arange(h, dtype=np.float64)
    xs = np.arange(w, dtype=np.float64)

    # First moments (centroid).
    col_sum = f.sum(axis=0)          # length w
    row_sum = f.sum(axis=1)          # length h
    cx = float((xs * col_sum).sum() / total)
    cy = float((ys * row_sum).sum() / total)

    # Central second moments.
    dx = xs - cx
    dy = ys - cy
    var_x = float((col_sum * dx * dx).sum() / total)
    var_y = float((row_sum * dy * dy).sum() / total)
    # Cross term needs the 2-D weighting.
    # sigma_xy = sum(f * dx * dy)/total  -> compute via matrix products.
    fx = f * dx[np.newaxis, :]        # weight each column by dx
    var_xy = float((fx * dy[:, np.newaxis]).sum() / total)

    var_x = max(var_x, 0.0)
    var_y = max(var_y, 0.0)
    sigma_x = float(np.sqrt(var_x))
    sigma_y = float(np.sqrt(var_y))

    # Principal axes from the covariance matrix [[var_x, var_xy],[var_xy, var_y]].
    common = 0.5 * (var_x + var_y)
    diff = 0.5 * (var_x - var_y)
    root = float(np.sqrt(max(diff * diff + var_xy * var_xy, 0.0)))
    lam_major = common + root
    lam_minor = max(common - root, 0.0)
    d_major = 4.0 * float(np.sqrt(lam_major))
    d_minor = 4.0 * float(np.sqrt(lam_minor))
    # Orientation of the major axis (radians), measured from +x toward +y.
    theta = 0.5 * float(np.arctan2(2.0 * var_xy, var_x - var_y))

    out.update({
        "valid": True,
        "cx": cx, "cy": cy,
        "sigma_x": sigma_x, "sigma_y": sigma_y, "sigma_xy": float(var_xy),
        "d4s_x": 4.0 * sigma_x, "d4s_y": 4.0 * sigma_y,
        "d_major": d_major, "d_minor": d_minor,
        "theta_deg": float(np.degrees(theta)),
        "ellipticity": (d_minor / d_major) if d_major > 0 else float("nan"),
        "d_eff": 4.0 * float(np.sqrt(sigma_x * sigma_y)),
    })
    if pixel_um and pixel_um > 0:
        for k in ("d4s_x", "d4s_y", "d_major", "d_minor", "d_eff"):
            out[k + "_um"] = out[k] * float(pixel_um)
    return out


def _gaussian(x, amp, mu, sigma, offset):
    return offset + amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def profile_width(profile, use_fit=True):
    """1-D beam analysis of an intensity profile.

    Returns (centroid, sigma, peak, offset). sigma is the second-moment sigma
    (so the 1/e^2 full width = 4*sigma). If use_fit and scipy is available a
    least-squares Gaussian is attempted and, if it succeeds, its parameters are
    used. use_fit=False keeps it cheap (moment-based only).
    """
    p = np.asarray(profile, dtype=np.float64)
    n = p.size
    if n == 0:
        return float("nan"), float("nan"), 0.0, 0.0
    x = np.arange(n, dtype=np.float64)
    offset = float(np.min(p))
    pw = p - offset
    s = float(pw.sum())
    if s <= 0:
        return float("nan"), float("nan"), float(p.max()), offset
    mu = float((x * pw).sum() / s)
    var = float((pw * (x - mu) ** 2).sum() / s)
    sigma = float(np.sqrt(max(var, 1e-12)))
    peak = float(pw.max())

    if use_fit and _HAVE_SCIPY and n >= 5:
        try:
            popt, _ = curve_fit(
                _gaussian, x, p,
                p0=[peak, mu, max(sigma, 1.0), offset],
                maxfev=2000,
            )
            amp, fmu, fsigma, foff = popt
            if np.isfinite(fsigma) and 0 < abs(fsigma) < n:
                return float(fmu), float(abs(fsigma)), float(amp), float(foff)
        except Exception:
            pass
    return mu, sigma, peak, offset


def cross_sections(img, cx, cy, band=2):
    """Extract X and Y intensity profiles through the centroid.

    Averages a small +/-band of rows/cols for SNR. Returns (x_profile,
    y_profile) as 1-D arrays over the full image extent.
    """
    h, w = img.shape[:2]
    xi = int(round(np.clip(cx, 0, w - 1)))
    yi = int(round(np.clip(cy, 0, h - 1)))
    y0, y1 = max(0, yi - band), min(h, yi + band + 1)
    x0, x1 = max(0, xi - band), min(w, xi + band + 1)
    x_profile = img[y0:y1, :].mean(axis=0)
    y_profile = img[:, x0:x1].mean(axis=1)
    return x_profile, y_profile


# ============================================================================
# Qt GUI (only defined when PyQt5 is available)
# ============================================================================

if _HAVE_QT:

    class CaptureThread(QThread):
        """Forked from ir_webcam_sensor.py, but decoupled from the GUI: instead
        of emitting a signal for every frame (which floods the GUI event queue
        and beachballs macOS), it just keeps the most recent frame. A QTimer in
        the widget pulls the latest frame at a bounded rate and drops the rest."""
        status = pyqtSignal(str)

        def __init__(self, camera_index=0, backend=None, width=1280, height=720, fps=30):
            super().__init__()
            self.camera_index = int(camera_index)
            self.backend = default_backend() if backend is None else int(backend)
            self.width = int(width)
            self.height = int(height)
            self.fps = int(fps)
            self.running = False
            self.cap = None
            self._latest = None
            self._lock = threading.Lock()

        def run(self):
            self.running = True
            self.status.emit(
                f"Opening camera {self.camera_index} with {backend_name(self.backend)}"
            )
            self.cap = cv2.VideoCapture(self.camera_index, self.backend)
            if not self.cap.isOpened():
                self.status.emit(
                    f"Failed to open camera {self.camera_index} with {backend_name(self.backend)}"
                )
                self.running = False
                return
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.status.emit(
                f"Opened camera {self.camera_index}: "
                f"{int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
                f"{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ "
                f"{self.cap.get(cv2.CAP_PROP_FPS):.1f} fps"
            )
            while self.running:
                ok, frame = self.cap.read()
                if ok and frame is not None:
                    with self._lock:
                        self._latest = frame
                else:
                    self.status.emit("Frame read failed")
                    time.sleep(0.05)
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.status.emit("Camera stopped")

        def read_latest(self):
            """Return the newest frame and clear it, or None if nothing new
            since the last read (so the GUI never re-processes a stale frame)."""
            with self._lock:
                f = self._latest
                self._latest = None
                return f

        def stop(self):
            self.running = False
            self.wait(1000)

        def get_prop(self, prop):
            return self.cap.get(prop) if self.cap is not None else float("nan")

        def set_prop_verified(self, prop, value):
            if self.cap is None:
                return False, float("nan"), float("nan")
            before = self.cap.get(prop)
            ok = bool(self.cap.set(prop, value))
            time.sleep(0.05)
            after = self.cap.get(prop)
            return ok, before, after


    class AnalysisWorker(QThread):
        """Runs the heavy beam analysis off the GUI thread.

        The GUI submits the latest (ROI) sub-image; the worker computes metrics,
        cross-sections and Gaussian fits and emits the result. submit() keeps
        only the most recent job, so if analysis is slower than the display it
        simply drops intermediate frames instead of backing up. NumPy/OpenCV/
        SciPy release the GIL for the expensive parts, so the GUI stays smooth."""
        result_ready = pyqtSignal(dict)

        def __init__(self):
            super().__init__()
            self._pending = None
            self._lock = threading.Lock()
            self._ev = threading.Event()
            self._running = False

        def submit(self, sub, origin, pixel_um, subtract_baseline, use_fit):
            with self._lock:
                self._pending = (sub, origin, pixel_um, subtract_baseline, use_fit)
            self._ev.set()

        def stop(self):
            self._running = False
            self._ev.set()
            self.wait(1500)

        def run(self):
            self._running = True
            while self._running:
                self._ev.wait(0.25)
                if not self._running:
                    break
                self._ev.clear()
                with self._lock:
                    job = self._pending
                    self._pending = None
                if job is None:
                    continue
                sub, (ox, oy), pum, sub_base, use_fit = job
                try:
                    m = beam_metrics(sub, pixel_um=pum, subtract_baseline=sub_base)
                    res = {"metrics": m, "x_profile": None, "y_profile": None,
                           "x_fit": None, "y_fit": None}
                    if m["valid"]:
                        # Profiles on the sub-image, through its (pre-offset) centroid.
                        xp, yp = cross_sections(sub, m["cx"], m["cy"])
                        res["x_profile"] = xp
                        res["y_profile"] = yp
                        res["x_fit"] = profile_width(xp, use_fit=use_fit)
                        res["y_fit"] = profile_width(yp, use_fit=use_fit)
                        # Offset centroid into full-frame coords for overlay/readout.
                        m["cx"] += ox
                        m["cy"] += oy
                    self.result_ready.emit(res)
                except Exception:
                    # Never let an analysis hiccup kill the worker thread.
                    continue


    class ImageView(QLabel):
        """Displays the beam image (letter-boxed) and paints all overlays.

        Overlays are given in IMAGE pixel coordinates; this widget maps them to
        the on-screen scaled rect so a click-drag ROI stays pixel-accurate.
        """
        roi_changed = pyqtSignal(object)  # QRect (image coords) or None

        def __init__(self):
            super().__init__()
            self.setMinimumSize(640, 480)
            self.setStyleSheet("background: #000;")
            self.setMouseTracking(True)
            self._qimg = None
            self._overlay = {}
            self._scale = 1.0
            self._ox = 0
            self._oy = 0
            self._drag0 = None
            self._drag1 = None

        def set_image(self, qimg):
            self._qimg = qimg
            self.update()

        def set_overlay(self, overlay):
            self._overlay = overlay or {}
            self.update()

        def _recompute_fit(self):
            if self._qimg is None:
                return
            iw, ih = self._qimg.width(), self._qimg.height()
            if iw <= 0 or ih <= 0:
                return
            W, H = self.width(), self.height()
            self._scale = min(W / iw, H / ih)
            self._ox = (W - iw * self._scale) / 2.0
            self._oy = (H - ih * self._scale) / 2.0

        def _to_img(self, pt):
            if self._scale <= 0:
                return 0, 0
            ix = (pt.x() - self._ox) / self._scale
            iy = (pt.y() - self._oy) / self._scale
            return ix, iy

        def _to_screen(self, ix, iy):
            return QPointF(self._ox + ix * self._scale, self._oy + iy * self._scale)

        def mousePressEvent(self, event):
            if self._qimg is not None:
                self._drag0 = event.pos()
                self._drag1 = event.pos()
                self.update()

        def mouseMoveEvent(self, event):
            if self._drag0 is not None:
                self._drag1 = event.pos()
                self.update()

        def mouseReleaseEvent(self, event):
            if self._drag0 is None or self._qimg is None:
                return
            x0, y0 = self._to_img(self._drag0)
            x1, y1 = self._to_img(event.pos())
            self._drag0 = self._drag1 = None
            iw, ih = self._qimg.width(), self._qimg.height()
            rx0, rx1 = sorted((x0, x1))
            ry0, ry1 = sorted((y0, y1))
            rx0 = int(np.clip(rx0, 0, iw - 1)); rx1 = int(np.clip(rx1, 0, iw))
            ry0 = int(np.clip(ry0, 0, ih - 1)); ry1 = int(np.clip(ry1, 0, ih))
            if rx1 - rx0 < 8 or ry1 - ry0 < 8:
                self.roi_changed.emit(None)  # tiny drag = clear ROI
            else:
                self.roi_changed.emit(QRect(rx0, ry0, rx1 - rx0, ry1 - ry0))
            self.update()

        def paintEvent(self, event):
            painter = QPainter(self)
            painter.fillRect(self.rect(), QColor(0, 0, 0))
            if self._qimg is None:
                painter.setPen(QColor(160, 160, 160))
                painter.drawText(self.rect(), Qt.AlignCenter, "No camera")
                return
            self._recompute_fit()
            pix = QPixmap.fromImage(self._qimg)
            target = QRectF(self._ox, self._oy,
                            self._qimg.width() * self._scale,
                            self._qimg.height() * self._scale)
            painter.drawPixmap(target, pix, QRectF(pix.rect()))

            ov = self._overlay
            # Frame centre marker.
            if ov.get("show_center") and "frame_center" in ov:
                fx, fy = ov["frame_center"]
                p = self._to_screen(fx, fy)
                painter.setPen(QPen(QColor(120, 120, 120), 1, Qt.DashLine))
                painter.drawLine(int(p.x()) - 14, int(p.y()), int(p.x()) + 14, int(p.y()))
                painter.drawLine(int(p.x()), int(p.y()) - 14, int(p.x()), int(p.y()) + 14)
            # Target marker (alignment goal).
            if ov.get("target") is not None:
                tx, ty = ov["target"]
                p = self._to_screen(tx, ty)
                painter.setPen(QPen(QColor(255, 90, 90), 2))
                painter.drawEllipse(p, 9, 9)
            # ROI.
            if ov.get("roi") is not None:
                r = ov["roi"]
                tl = self._to_screen(r.x(), r.y())
                painter.setPen(QPen(QColor(90, 200, 255), 1, Qt.DashLine))
                painter.setBrush(Qt.NoBrush)
                painter.drawRect(QRectF(tl.x(), tl.y(),
                                        r.width() * self._scale, r.height() * self._scale))
            # Beam overlays.
            if ov.get("valid"):
                cx, cy = ov["cx"], ov["cy"]
                c = self._to_screen(cx, cy)
                if ov.get("show_centroid"):
                    painter.setPen(QPen(QColor(80, 255, 120), 2))
                    painter.drawLine(int(c.x()) - 18, int(c.y()), int(c.x()) + 18, int(c.y()))
                    painter.drawLine(int(c.x()), int(c.y()) - 18, int(c.x()), int(c.y()) + 18)
                if ov.get("show_ellipse"):
                    painter.save()
                    painter.translate(c)
                    painter.rotate(ov["theta_deg"])
                    painter.setPen(QPen(QColor(255, 220, 80), 2))
                    painter.setBrush(Qt.NoBrush)
                    # D4sigma ellipse: semi-axes = radius = D/2 (screen scaled).
                    a = 0.5 * ov["d_major"] * self._scale
                    b = 0.5 * ov["d_minor"] * self._scale
                    painter.drawEllipse(QPointF(0, 0), a, b)
                    if ov.get("show_axes"):
                        painter.setPen(QPen(QColor(255, 220, 80), 1, Qt.DotLine))
                        painter.drawLine(int(-a), 0, int(a), 0)
                        painter.drawLine(0, int(-b), 0, int(b))
                    painter.restore()
            # Live drag rubber band.
            if self._drag0 is not None and self._drag1 is not None:
                painter.setPen(QPen(QColor(90, 200, 255), 1, Qt.DashLine))
                painter.setBrush(QBrush(QColor(90, 200, 255, 40)))
                painter.drawRect(QRect(self._drag0, self._drag1))


    class ProfileWidget(QWidget):
        """Paints the X (top) and Y (bottom) cross-section profiles with a
        moment/Gaussian overlay and prints the 1/e^2 widths."""
        def __init__(self):
            super().__init__()
            self.setMinimumHeight(200)
            self.x_profile = None
            self.y_profile = None
            self.x_fit = None
            self.y_fit = None
            self.pixel_um = None

        def set_profiles(self, x_profile, y_profile, x_fit=None, y_fit=None, pixel_um=None):
            self.x_profile = x_profile
            self.y_profile = y_profile
            self.x_fit = x_fit
            self.y_fit = y_fit
            self.pixel_um = pixel_um
            self.update()

        def _paint_one(self, painter, rect, profile, fit, color, label):
            painter.fillRect(rect, QColor(20, 20, 20))
            painter.setPen(QColor(90, 90, 90))
            painter.drawRect(rect)
            if profile is None or profile.size < 2:
                return
            p = np.asarray(profile, dtype=np.float64)
            pmin, pmax = float(p.min()), float(p.max())
            span = max(pmax - pmin, 1e-9)
            n = p.size
            # Measured profile (single polyline call).
            painter.setPen(QPen(QColor(*color), 1))
            xs = rect.left() + (np.arange(n) / (n - 1) * (rect.width() - 1))
            ys = rect.bottom() - ((p - pmin) / span * (rect.height() - 4)) - 2
            poly = QPolygonF([QPointF(float(x), float(y)) for x, y in zip(xs, ys)])
            painter.drawPolyline(poly)
            # Gaussian / moment overlay -- fit is precomputed by the worker; we
            # do NOT recompute it here (that used to run scipy on every repaint).
            if fit is not None:
                mu, sigma, peak, offset = fit
                if np.isfinite(mu) and np.isfinite(sigma) and sigma > 0:
                    painter.setPen(QPen(QColor(255, 255, 255, 150), 1, Qt.DashLine))
                    gy = _gaussian(np.arange(n, dtype=np.float64), peak, mu, sigma, offset)
                    gys = rect.bottom() - ((gy - pmin) / span * (rect.height() - 4)) - 2
                    gpoly = QPolygonF([QPointF(float(x), float(y)) for x, y in zip(xs, gys)])
                    painter.drawPolyline(gpoly)
                    width_px = 4.0 * sigma  # 1/e^2 full width
                    txt = f"{label}: 1/e^2 = {width_px:.1f} px"
                    if self.pixel_um:
                        txt += f" ({width_px * self.pixel_um:.1f} um)"
                    painter.setPen(QColor(220, 220, 220))
                    painter.drawText(rect.left() + 6, rect.top() + 14, txt)

        def paintEvent(self, event):
            painter = QPainter(self)
            r = self.rect()
            gap = 6
            half = (r.height() - gap) // 2
            top = QRect(r.left(), r.top(), r.width(), half)
            bot = QRect(r.left(), r.top() + half + gap, r.width(), r.height() - half - gap)
            self._paint_one(painter, top, self.x_profile, self.x_fit, (90, 200, 255), "X")
            self._paint_one(painter, bot, self.y_profile, self.y_fit, (255, 160, 90), "Y")


    class TrendWidget(QWidget):
        """Rolling plot of effective beam diameter -- the focus meter.

        Watch this while turning the focus knob; the waist is where the trace
        bottoms out. The running minimum is marked so you can find best focus."""
        def __init__(self, maxlen=240):
            super().__init__()
            self.setMinimumHeight(90)
            self.data = deque(maxlen=maxlen)
            self.min_val = None

        def add(self, value):
            if value is None or not np.isfinite(value):
                return
            self.data.append(float(value))
            self.min_val = value if self.min_val is None else min(self.min_val, value)
            self.update()

        def reset_min(self):
            self.min_val = min(self.data) if self.data else None
            self.update()

        def paintEvent(self, event):
            painter = QPainter(self)
            r = self.rect()
            painter.fillRect(r, QColor(18, 18, 18))
            painter.setPen(QColor(90, 90, 90))
            painter.drawRect(r)
            if len(self.data) < 2:
                return
            vals = list(self.data)
            lo, hi = min(vals), max(vals)
            span = max(hi - lo, 1e-9)
            n = len(vals)
            painter.setPen(QPen(QColor(120, 230, 150), 1))
            xs = r.left() + (np.arange(n) / (n - 1) * (r.width() - 1))
            ys = r.bottom() - ((np.asarray(vals) - lo) / span * (r.height() - 6)) - 3
            poly = QPolygonF([QPointF(float(x), float(y)) for x, y in zip(xs, ys)])
            painter.drawPolyline(poly)
            painter.setPen(QColor(210, 210, 210))
            cur = vals[-1]
            painter.drawText(r.left() + 6, r.top() + 14,
                             f"eff dia now {cur:.1f}px  min {self.min_val:.1f}px")


    class BeamProfiler(QWidget):
        def __init__(self, ctx=None):
            super().__init__()
            self.ctx = ctx
            self.setWindowTitle("Laser Beam Profiler")

            self.capture = None
            self.latest_raw = None       # raw camera frame (for saturation)
            self.latest_gray = None      # float grayscale, pre-average
            self.latest_avg = None       # float grayscale, post rolling average
            self.dark_frame = None
            self.target = None           # (x, y) alignment target in image coords
            self.last_metrics = {}
            self._uvcc_warned = False    # show the "uvcc not found" popup only once
            self._wh = (0, 0)            # last frame (W, H) for alignment readout

            self.frame_queue = deque()
            self.running_sum = None
            self.avg_shape = None

            # dark-frame capture state
            self.dark_target = 0
            self.dark_count = 0
            self.dark_sum = None

            self.settings = QSettings("MicroscopeIR", "BeamProfiler")

            # Fast display timer: renders the live image at up to ~30 fps. Heavy
            # analysis runs in a separate worker so image refresh (what you watch
            # while tweaking) is never blocked by metrics/plots.
            self.timer = QTimer(self)
            self.timer.setInterval(33)  # ~30 Hz image refresh
            self.timer.timeout.connect(self.tick)

            self.worker = AnalysisWorker()
            self.worker.result_ready.connect(self.on_analysis)

            self.build_ui()

        # ---- UI construction ------------------------------------------------
        def build_ui(self):
            self.view = ImageView()
            self.view.roi_changed.connect(self.on_roi_changed)
            self.roi = None

            self.profiles = ProfileWidget()
            self.trend = TrendWidget()

            self.camera_index = QSpinBox(); self.camera_index.setRange(0, 20)
            self.backend = QComboBox()
            self.backend.addItem("Native default", default_backend())
            if hasattr(cv2, "CAP_AVFOUNDATION"):
                self.backend.addItem("AVFoundation/macOS", cv2.CAP_AVFOUNDATION)
            self.backend.addItem("Auto / slow fallback", cv2.CAP_ANY)
            if hasattr(cv2, "CAP_DSHOW"):
                self.backend.addItem("DirectShow/Windows", cv2.CAP_DSHOW)
            if hasattr(cv2, "CAP_V4L2"):
                self.backend.addItem("V4L2/Linux", cv2.CAP_V4L2)
            self.camera_index.setValue(int(self.settings.value("camera_index", 0)))
            bi = self.backend.findData(int(self.settings.value("backend", default_backend())))
            if bi >= 0:
                self.backend.setCurrentIndex(bi)

            self.open_button = QPushButton("Open"); self.open_button.clicked.connect(self.toggle_camera)

            self.width_spin = QSpinBox(); self.width_spin.setRange(160, 8192)
            self.width_spin.setValue(int(self.settings.value("width", 1280)))
            self.height_spin = QSpinBox(); self.height_spin.setRange(120, 8192)
            self.height_spin.setValue(int(self.settings.value("height", 720)))
            self.fps_spin = QSpinBox(); self.fps_spin.setRange(1, 240)
            self.fps_spin.setValue(int(self.settings.value("fps", 30)))

            self.gray_mode = QComboBox()
            for lbl, key in [("Luma gray", "luma"), ("Max RGB", "rgb_max"),
                             ("Red", "red"), ("Green", "green"), ("Blue", "blue")]:
                self.gray_mode.addItem(lbl, key)
            gi = self.gray_mode.findData(str(self.settings.value("gray_mode", "luma")))
            if gi >= 0:
                self.gray_mode.setCurrentIndex(gi)

            self.avg_frames = QSpinBox(); self.avg_frames.setRange(1, 256)
            self.avg_frames.setValue(int(self.settings.value("avg", 4)))
            self.avg_frames.valueChanged.connect(self.reset_average)
            self.avg_frames.setToolTip("Rolling average stabilises the metrics; 2-8 is usually plenty.")

            self.pixel_um = QDoubleSpinBox(); self.pixel_um.setRange(0.0, 1000.0)
            self.pixel_um.setDecimals(3); self.pixel_um.setSingleStep(0.1)
            self.pixel_um.setValue(float(self.settings.value("pixel_um", 0.0)))
            self.pixel_um.setToolTip("Camera pixel pitch in microns. 0 = report widths in pixels only.")

            self.subtract_baseline = QCheckBox("Baseline subtract"); self.subtract_baseline.setChecked(True)
            self.subtract_baseline.setToolTip("ISO 11146 border-based background removal before moments.")

            self.dark_subtract = QCheckBox("Dark subtract")
            self.dark_subtract.setToolTip("Subtract a captured dark frame (block the beam first).")
            self.capture_dark_button = QPushButton("Capture dark"); self.capture_dark_button.clicked.connect(self.start_capture_dark)
            self.clear_dark_button = QPushButton("Clear dark"); self.clear_dark_button.clicked.connect(self.clear_dark)

            self.colormap = QComboBox()
            self._cmaps = {
                "Grayscale": None,
                "Turbo": getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET),
                "Jet": cv2.COLORMAP_JET,
                "Inferno": getattr(cv2, "COLORMAP_INFERNO", cv2.COLORMAP_HOT),
                "Viridis": getattr(cv2, "COLORMAP_VIRIDIS", cv2.COLORMAP_JET),
            }
            for name in self._cmaps:
                self.colormap.addItem(name)
            self.colormap.setCurrentText(str(self.settings.value("colormap", "Turbo")))

            self.mark_sat = QCheckBox("Mark saturation"); self.mark_sat.setChecked(True)
            self.mark_sat.setToolTip("Paint saturated (clipped) pixels bright magenta.")

            self.gaussian_fit = QCheckBox("Gaussian fit"); self.gaussian_fit.setChecked(False)
            self.gaussian_fit.setToolTip(
                "Least-squares Gaussian width on the cross-sections (needs scipy; "
                "runs in the background). Off = fast moment-based width (D4\u03c3).")

            self.show_centroid = QCheckBox("Centroid"); self.show_centroid.setChecked(True)
            self.show_ellipse = QCheckBox("D4\u03c3 ellipse"); self.show_ellipse.setChecked(True)
            self.show_axes = QCheckBox("Axes"); self.show_axes.setChecked(True)
            self.show_center = QCheckBox("Frame centre"); self.show_center.setChecked(True)

            self.set_target_button = QPushButton("Set target = centroid"); self.set_target_button.clicked.connect(self.set_target)
            self.clear_target_button = QPushButton("Clear target"); self.clear_target_button.clicked.connect(self.clear_target)
            self.clear_roi_button = QPushButton("Clear ROI"); self.clear_roi_button.clicked.connect(lambda: self.on_roi_changed(None))
            self.reset_min_button = QPushButton("Reset focus min"); self.reset_min_button.clicked.connect(self.trend.reset_min)

            self.save_snapshot_button = QPushButton("Save snapshot"); self.save_snapshot_button.clicked.connect(self.save_snapshot)
            self.save_raw_button = QPushButton("Save raw frame"); self.save_raw_button.clicked.connect(self.save_raw)
            self.save_metrics_button = QPushButton("Save metrics"); self.save_metrics_button.clicked.connect(self.save_metrics)

            # Best-effort hardware controls.
            self.exposure = QDoubleSpinBox(); self.exposure.setRange(-100000, 100000)
            self.exposure.setDecimals(3); self.exposure.setValue(-6.0)
            self.set_exposure_button = QPushButton("Set exp"); self.set_exposure_button.clicked.connect(self.set_exposure)
            self.gain = QDoubleSpinBox(); self.gain.setRange(0, 100000); self.gain.setDecimals(3)
            self.set_gain_button = QPushButton("Set gain"); self.set_gain_button.clicked.connect(self.set_gain)
            self.autoexp_off = QPushButton("Auto exp off"); self.autoexp_off.clicked.connect(lambda: self.set_auto_exposure(False))
            self.autoexp_on = QPushButton("Auto exp on"); self.autoexp_on.clicked.connect(lambda: self.set_auto_exposure(True))

            self.sat_label = QLabel("Saturation: --"); self.sat_label.setStyleSheet("font-weight:bold; color:#8f8;")
            self.metrics_label = QLabel("Open a camera to begin."); self.metrics_label.setWordWrap(True)
            self.metrics_label.setStyleSheet("font-family: monospace; color:#ddd;")
            self.align_label = QLabel("Alignment offset: --"); self.align_label.setStyleSheet("color:#ddd;")
            self.status_label = QLabel("Idle"); self.status_label.setStyleSheet("color:#bbb;")

            # ---- layout ----
            cam = QGroupBox("Camera"); cg = QGridLayout(cam)
            cg.addWidget(QLabel("Cam"), 0, 0); cg.addWidget(self.camera_index, 0, 1)
            cg.addWidget(QLabel("Backend"), 0, 2); cg.addWidget(self.backend, 0, 3)
            cg.addWidget(self.open_button, 0, 4)
            cg.addWidget(QLabel("W"), 1, 0); cg.addWidget(self.width_spin, 1, 1)
            cg.addWidget(QLabel("H"), 1, 2); cg.addWidget(self.height_spin, 1, 3)
            cg.addWidget(QLabel("FPS"), 1, 4); cg.addWidget(self.fps_spin, 1, 5)
            cg.addWidget(QLabel("Gray"), 2, 0); cg.addWidget(self.gray_mode, 2, 1)
            cg.addWidget(QLabel("Avg"), 2, 2); cg.addWidget(self.avg_frames, 2, 3)
            cg.addWidget(QLabel("px um"), 2, 4); cg.addWidget(self.pixel_um, 2, 5)

            proc = QGroupBox("Processing"); pg = QGridLayout(proc)
            pg.addWidget(self.subtract_baseline, 0, 0)
            pg.addWidget(self.dark_subtract, 0, 1)
            pg.addWidget(self.capture_dark_button, 0, 2)
            pg.addWidget(self.clear_dark_button, 0, 3)
            pg.addWidget(QLabel("Colormap"), 1, 0); pg.addWidget(self.colormap, 1, 1)
            pg.addWidget(self.mark_sat, 1, 2)
            pg.addWidget(self.clear_roi_button, 1, 3)
            pg.addWidget(self.gaussian_fit, 2, 0)

            ov = QGroupBox("Overlays / alignment"); og = QGridLayout(ov)
            og.addWidget(self.show_centroid, 0, 0); og.addWidget(self.show_ellipse, 0, 1)
            og.addWidget(self.show_axes, 0, 2); og.addWidget(self.show_center, 0, 3)
            og.addWidget(self.set_target_button, 1, 0, 1, 2)
            og.addWidget(self.clear_target_button, 1, 2)
            og.addWidget(self.reset_min_button, 1, 3)

            hw = QGroupBox("Hardware (best effort / often unsupported on macOS)"); hg = QGridLayout(hw)
            hg.addWidget(QLabel("Exp"), 0, 0); hg.addWidget(self.exposure, 0, 1); hg.addWidget(self.set_exposure_button, 0, 2)
            hg.addWidget(QLabel("Gain"), 0, 3); hg.addWidget(self.gain, 0, 4); hg.addWidget(self.set_gain_button, 0, 5)
            hg.addWidget(self.autoexp_off, 1, 0, 1, 2)
            hg.addWidget(self.autoexp_on, 1, 2, 1, 2)

            save = QHBoxLayout()
            save.addWidget(self.save_snapshot_button); save.addWidget(self.save_raw_button); save.addWidget(self.save_metrics_button)

            side = QVBoxLayout()
            side.addWidget(self.sat_label)
            side.addWidget(self.metrics_label)
            side.addWidget(self.align_label)
            side.addWidget(QLabel("Focus meter (effective diameter):"))
            side.addWidget(self.trend)
            side.addWidget(QLabel("Cross-sections through centroid:"))
            side.addWidget(self.profiles)
            side.addWidget(cam)
            side.addWidget(proc)
            side.addWidget(ov)
            side.addWidget(hw)
            side.addLayout(save)
            side.addWidget(self.status_label)
            side.addStretch(1)

            main = QHBoxLayout(self)
            main.addWidget(self.view, stretch=3)
            main.addLayout(side, stretch=2)

        # ---- camera lifecycle ----------------------------------------------
        def toggle_camera(self):
            if self.capture is None:
                self.open_camera()
            else:
                self.close_camera()

        def open_camera(self):
            backend = int(self.backend.currentData())
            ci = int(self.camera_index.value())
            w = int(self.width_spin.value()); h = int(self.height_spin.value()); fps = int(self.fps_spin.value())
            for k, v in [("camera_index", ci), ("backend", backend), ("width", w),
                         ("height", h), ("fps", fps), ("gray_mode", self.gray_mode.currentData()),
                         ("avg", self.avg_frames.value()), ("pixel_um", self.pixel_um.value()),
                         ("colormap", self.colormap.currentText())]:
                self.settings.setValue(k, v)
            self.capture = CaptureThread(ci, backend, w, h, fps)
            self.capture.status.connect(self.set_status)
            self.capture.start()
            if not self.worker.isRunning():
                self.worker.start()
            self.timer.start()
            self.open_button.setText("Stop")
            self.reset_average()

        def close_camera(self):
            self.timer.stop()
            if self.worker.isRunning():
                self.worker.stop()
            if self.capture is not None:
                self.capture.stop()
                self.capture = None
            self.open_button.setText("Open")

        def closeEvent(self, event):
            self.close_camera()
            event.accept()

        def set_status(self, text):
            self.status_label.setText(text)

        # ---- per-frame pipeline --------------------------------------------
        def reset_average(self):
            self.frame_queue.clear()
            self.running_sum = None
            self.avg_shape = None

        def tick(self):
            """Timer-driven: process only the newest frame; drop the rest.

            Because Qt single-threads timer callbacks on the GUI thread, tick()
            never re-enters, so processing time simply lowers the effective rate
            instead of building an unbounded backlog."""
            if self.capture is None:
                return
            frame = self.capture.read_latest()
            if frame is None:
                return  # no new frame since last tick; stay idle
            self.process_frame(frame)

        def process_frame(self, frame):
            self.latest_raw = frame
            gray = frame_to_gray_float(frame, self.gray_mode.currentData())

            # Dark-frame capture (collects N frames, then freezes the mean).
            if self.dark_target > 0:
                if self.dark_sum is None:
                    self.dark_sum = np.zeros_like(gray, dtype=np.float64)
                    self.dark_count = 0
                self.dark_sum += gray
                self.dark_count += 1
                self.set_status(f"Capturing dark {self.dark_count}/{self.dark_target}")
                if self.dark_count >= self.dark_target:
                    self.dark_frame = (self.dark_sum / self.dark_count).astype(np.float32)
                    self.dark_target = 0; self.dark_sum = None
                    self.dark_subtract.setChecked(True)
                    self.set_status("Dark captured; subtraction enabled")
                return

            self.latest_gray = gray

            # Rolling average.
            n = self.avg_frames.value()
            if n <= 1:
                avg = gray
            else:
                if self.avg_shape != gray.shape:
                    self.reset_average(); self.avg_shape = gray.shape
                if self.running_sum is None:
                    self.running_sum = np.zeros_like(gray, dtype=np.float32)
                self.frame_queue.append(gray)
                self.running_sum += gray
                while len(self.frame_queue) > n:
                    self.running_sum -= self.frame_queue.popleft()
                avg = self.running_sum / max(1, len(self.frame_queue))

            self.latest_avg = avg
            self.render_and_submit()

        def render_and_submit(self):
            """Fast path (GUI thread): render the live image now and hand the
            analysis to the background worker. Image refresh is decoupled from
            the slower metrics/plots so manual tweaking stays responsive."""
            if self.latest_avg is None:
                return
            img = self.latest_avg.astype(np.float32).copy()
            if self.dark_subtract.isChecked() and self.dark_frame is not None and self.dark_frame.shape == img.shape:
                img = np.clip(img - self.dark_frame, 0.0, None)
            H, W = img.shape
            self._wh = (W, H)

            # Saturation is cheap and matters while tweaking exposure -> fast path.
            sat_frac, sat_count = saturation_fraction(self.latest_raw)
            if sat_frac > 0.0002:
                self.sat_label.setText(f"SATURATED: {sat_frac*100:.2f}% ({sat_count} px) -- widths INVALID, reduce exposure/ND")
                self.sat_label.setStyleSheet("font-weight:bold; color:#f55;")
            else:
                self.sat_label.setText("Saturation: OK (no clipped pixels)")
                self.sat_label.setStyleSheet("font-weight:bold; color:#8f8;")

            # Render immediately using the most recent metrics for the overlay
            # (overlay may lag one analysis cycle; the image itself is live).
            self.render_display(img, self.last_metrics, W, H, sat_count > 0)

            # Hand the (ROI) sub-image to the worker; it coalesces / drops frames.
            if self.roi is not None:
                x0, y0 = self.roi.x(), self.roi.y()
                sub = img[y0:y0 + self.roi.height(), x0:x0 + self.roi.width()].copy()
            else:
                x0, y0 = 0, 0
                sub = img
            self.worker.submit(
                sub, (x0, y0), self.pixel_um.value() or None,
                self.subtract_baseline.isChecked(), self.gaussian_fit.isChecked(),
            )

        def on_analysis(self, res):
            """Slow path (GUI thread, fired by the worker): update metrics text,
            cross-section plots, focus trend, and cache metrics for the overlay."""
            m = res.get("metrics", {})
            self.last_metrics = m
            W, H = self._wh
            self.update_metrics_text(m, W, H)
            if m.get("valid"):
                self.profiles.set_profiles(
                    res.get("x_profile"), res.get("y_profile"),
                    res.get("x_fit"), res.get("y_fit"),
                    self.pixel_um.value() or None,
                )
                self.trend.add(m["d_eff"])

        def update_metrics_text(self, m, W, H):
            if not m.get("valid"):
                self.metrics_label.setText("No beam detected (all background). Uncap the beam or lower baseline.")
                self.align_label.setText("Alignment offset: --")
                return
            pum = self.pixel_um.value()
            def um(v):
                return f" / {v*pum:.1f}um" if pum else ""
            lines = [
                f"centroid   : ({m['cx']:.1f}, {m['cy']:.1f}) px",
                f"D4s X / Y  : {m['d4s_x']:.1f}{um(m['d4s_x'])}  /  {m['d4s_y']:.1f}{um(m['d4s_y'])} px",
                f"major/minor: {m['d_major']:.1f}{um(m['d_major'])}  /  {m['d_minor']:.1f}{um(m['d_minor'])} px",
                f"eff dia    : {m['d_eff']:.1f}{um(m['d_eff'])} px",
                f"ellipticity: {m['ellipticity']:.3f}   angle: {m['theta_deg']:+.1f} deg",
                f"peak/total : {m['peak']:.1f} / {m['total']:.3e}  baseline {m['baseline']:.2f}",
            ]
            self.metrics_label.setText("\n".join(lines))
            # Alignment offset vs target (or frame centre).
            if self.target is not None:
                tx, ty = self.target; ref = "target"
            else:
                tx, ty = W / 2.0, H / 2.0; ref = "centre"
            ddx, ddy = m["cx"] - tx, m["cy"] - ty
            dist = float(np.hypot(ddx, ddy))
            atxt = f"Offset from {ref}: dx {ddx:+.1f}, dy {ddy:+.1f} px (|{dist:.1f}|)"
            if pum:
                atxt += f"  = ({ddx*pum:+.1f}, {ddy*pum:+.1f}) um"
            self.align_label.setText(atxt)

        def render_display(self, img, m, W, H, has_sat):
            # Normalise for display (percentile stretch; independent of metrics).
            finite = img[np.isfinite(img)]
            if finite.size:
                hi = float(np.percentile(finite, 99.9))
            else:
                hi = 1.0
            hi = max(hi, 1e-6)
            disp = np.clip(img / hi, 0.0, 1.0)
            disp8 = (disp * 255.0).astype(np.uint8)

            cmap = self._cmaps.get(self.colormap.currentText())
            if cmap is None:
                rgb = cv2.cvtColor(disp8, cv2.COLOR_GRAY2RGB)
            else:
                bgr = cv2.applyColorMap(disp8, cmap)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            # Highlight saturated raw pixels in magenta.
            if self.mark_sat.isChecked() and self.latest_raw is not None:
                raw = self.latest_raw
                rawmax = raw.max(axis=2) if raw.ndim == 3 else raw
                if rawmax.shape == rgb.shape[:2]:
                    mask = rawmax >= 254
                    rgb[mask] = (255, 0, 255)

            rgb = np.ascontiguousarray(rgb)
            qimg = QImage(rgb.data, W, H, rgb.strides[0], QImage.Format_RGB888).copy()
            self.view.set_image(qimg)

            overlay = {
                "valid": m.get("valid", False),
                "show_centroid": self.show_centroid.isChecked(),
                "show_ellipse": self.show_ellipse.isChecked(),
                "show_axes": self.show_axes.isChecked(),
                "show_center": self.show_center.isChecked(),
                "frame_center": (W / 2.0, H / 2.0),
                "target": self.target,
                "roi": self.roi,
            }
            if m.get("valid"):
                overlay.update({
                    "cx": m["cx"], "cy": m["cy"],
                    "d_major": m["d_major"], "d_minor": m["d_minor"],
                    "theta_deg": m["theta_deg"],
                })
            self.view.set_overlay(overlay)

        # ---- ROI / target / dark -------------------------------------------
        def on_roi_changed(self, rect):
            self.roi = rect
            if rect is None:
                self.set_status("ROI cleared (full frame)")
            else:
                self.set_status(f"ROI = {rect.width()}x{rect.height()} at ({rect.x()},{rect.y()})")

        def set_target(self):
            m = self.last_metrics
            if m.get("valid"):
                self.target = (m["cx"], m["cy"])
                self.set_status(f"Alignment target set at ({m['cx']:.1f}, {m['cy']:.1f})")

        def clear_target(self):
            self.target = None
            self.set_status("Alignment target cleared (using frame centre)")

        def start_capture_dark(self):
            if self.capture is None:
                self.set_status("Open a camera before capturing a dark frame")
                return
            self.dark_target = max(8, int(self.avg_frames.value()) * 4)
            self.dark_count = 0; self.dark_sum = None
            self.set_status(f"Capturing {self.dark_target}-frame dark: block the beam now")

        def clear_dark(self):
            self.dark_frame = None
            self.dark_subtract.setChecked(False)
            self.set_status("Dark frame cleared")

        # ---- saving ---------------------------------------------------------
        def save_snapshot(self):
            if self.view._qimg is None:
                return
            path, _ = QFileDialog.getSaveFileName(
                self, "Save annotated snapshot",
                str(Path.home() / "beam_snapshot.png"), "PNG (*.png);;All Files (*)")
            if not path:
                return
            pix = QPixmap(self.view.size())
            self.view.render(pix)
            pix.save(path)
            self.set_status(f"Saved {path}")

        def save_raw(self):
            if self.latest_avg is None:
                return
            path, _ = QFileDialog.getSaveFileName(
                self, "Save raw float frame",
                str(Path.home() / "beam_raw.tiff"),
                "TIFF (*.tif *.tiff);;NumPy (*.npy);;All Files (*)")
            if not path:
                return
            raw = self.latest_avg.astype(np.float32)
            if Path(path).suffix.lower() == ".npy":
                np.save(path, raw)
            else:
                mx = float(np.nanmax(raw)) if raw.size else 0.0
                if mx <= 255.0:
                    out16 = np.round(np.clip(raw, 0, 255) * 257.0).astype(np.uint16)
                else:
                    out16 = np.round(np.clip(raw, 0, 65535)).astype(np.uint16)
                cv2.imwrite(path, out16)
            self.set_status(f"Saved raw {path}")

        def save_metrics(self):
            m = self.last_metrics
            if not m:
                return
            path, _ = QFileDialog.getSaveFileName(
                self, "Save metrics",
                str(Path.home() / "beam_metrics.json"),
                "JSON (*.json);;CSV (*.csv);;All Files (*)")
            if not path:
                return
            data = dict(m); data["pixel_um"] = self.pixel_um.value(); data["timestamp"] = time.time()
            if Path(path).suffix.lower() == ".csv":
                keys = list(data.keys())
                with open(path, "w") as fh:
                    fh.write(",".join(keys) + "\n")
                    fh.write(",".join(str(data[k]) for k in keys) + "\n")
            else:
                with open(path, "w") as fh:
                    json.dump(data, fh, indent=2)
            self.set_status(f"Saved metrics {path}")

        # ---- best-effort hardware (via uvcc; OpenCV can't on macOS) ---------
        def _uvcc_ready(self):
            """True if uvcc is usable. Otherwise show the install popup once and
            return False so the caller can fall back / abort."""
            if uvc_control is not None and uvc_control.available():
                return True
            if not self._uvcc_warned:
                self._uvcc_warned = True
                hint = uvc_control.INSTALL_HINT if uvc_control is not None else (
                    "The UVC control helper (uvc_control.py) is missing from the "
                    "scripts folder, so exposure/gain/auto-exposure cannot be set.")
                QMessageBox.warning(self, "uvcc not found", hint)
            return False

        def set_exposure(self):
            v = float(self.exposure.value())
            if self._uvcc_ready():
                try:
                    uvc_control.set_exposure(v)
                    self.set_status(f"uvcc: exposure set to {int(round(v))}")
                except uvc_control.UvccError as e:
                    self.set_status(f"uvcc exposure error: {e}")
                return
            # Fallback: OpenCV (works on Linux/V4L2; usually a no-op on macOS).
            if self.capture is not None:
                ok, before, after = self.capture.set_prop_verified(cv2.CAP_PROP_EXPOSURE, v)
                self.set_status(property_result_text("Exposure", v, ok, before, after))

        def set_gain(self):
            v = float(self.gain.value())
            if self._uvcc_ready():
                try:
                    uvc_control.set_gain(v)
                    self.set_status(f"uvcc: gain set to {int(round(v))}")
                except uvc_control.UvccError as e:
                    self.set_status(f"uvcc gain error: {e}")
                return
            if self.capture is not None:
                ok, before, after = self.capture.set_prop_verified(cv2.CAP_PROP_GAIN, v)
                self.set_status(property_result_text("Gain", v, ok, before, after))

        def set_auto_exposure(self, enabled):
            if not self._uvcc_ready():
                self.set_status("Auto-exposure needs uvcc (not installed) - see popup.")
                return
            try:
                mode = uvc_control.set_auto_exposure(enabled)
                self.set_status(
                    f"uvcc: auto-exposure {'ON (auto)' if enabled else 'OFF (manual)'} "
                    f"[mode={mode}]"
                )
            except uvc_control.UvccError as e:
                self.set_status(f"uvcc auto-exposure error: {e}")


    def run(ctx):
        """Microscope-GUI entry point.

        The GUI calls this and shows the returned widget non-blocking; it manages
        lifetime and keeps a reference. We must NOT create a QApplication or call
        exec_() here -- one is already running. Return a top-level window.
        """
        viewer = BeamProfiler(ctx=ctx)
        viewer.resize(1400, 860)
        return viewer


# ============================================================================
# Headless self-test (no Qt/camera required)
# ============================================================================

def _synth_beam(w, h, cx, cy, sx, sy, theta_deg=0.0, amp=200.0, baseline=8.0):
    """Render a rotated elliptical Gaussian for testing the metrics."""
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    t = np.radians(theta_deg)
    xr = (xs - cx) * np.cos(t) + (ys - cy) * np.sin(t)
    yr = -(xs - cx) * np.sin(t) + (ys - cy) * np.cos(t)
    g = amp * np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2))
    return (g + baseline).astype(np.float32)


def _selftest():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")

    print("Beam metrics self-test")
    # 1) Round beam, known centroid & sigma.
    w, h, cx, cy, sx, sy = 640, 480, 300.0, 220.0, 30.0, 30.0
    img = _synth_beam(w, h, cx, cy, sx, sy, amp=200, baseline=6)
    m = beam_metrics(img, pixel_um=5.0)
    check("valid", m["valid"])
    check("centroid x", abs(m["cx"] - cx) < 1.0, f"({m['cx']:.2f} vs {cx})")
    check("centroid y", abs(m["cy"] - cy) < 1.0, f"({m['cy']:.2f} vs {cy})")
    check("D4s_x ~= 4*sigma", abs(m["d4s_x"] - 4 * sx) < 0.15 * 4 * sx, f"({m['d4s_x']:.1f} vs {4*sx})")
    check("D4s_y ~= 4*sigma", abs(m["d4s_y"] - 4 * sy) < 0.15 * 4 * sy, f"({m['d4s_y']:.1f} vs {4*sy})")
    check("round ellipticity ~1", m["ellipticity"] > 0.9, f"({m['ellipticity']:.3f})")
    check("micron scaling", abs(m["d4s_x_um"] - m["d4s_x"] * 5.0) < 1e-6)

    # 2) Elliptical beam -> ellipticity < 1, widths ordered.
    img2 = _synth_beam(w, h, cx, cy, 50.0, 20.0, theta_deg=0.0, amp=180, baseline=5)
    m2 = beam_metrics(img2)
    check("elliptical major>minor", m2["d_major"] > m2["d_minor"], f"({m2['d_major']:.1f}>{m2['d_minor']:.1f})")
    check("elliptical ellipticity<1", m2["ellipticity"] < 0.6, f"({m2['ellipticity']:.3f})")
    check("major axis ~ horizontal", abs(((m2["theta_deg"] + 90) % 180) - 90) < 12, f"(theta={m2['theta_deg']:.1f})")

    # 3) Rotated beam -> angle recovered (~30 deg, modulo 180).
    img3 = _synth_beam(w, h, cx, cy, 55.0, 22.0, theta_deg=30.0)
    m3 = beam_metrics(img3)
    ang_err = abs(((m3["theta_deg"] - 30 + 90) % 180) - 90)
    check("rotation angle ~30deg", ang_err < 10, f"(theta={m3['theta_deg']:.1f}, err={ang_err:.1f})")

    # 4) Saturation detection.
    raw = np.zeros((100, 100, 3), dtype=np.uint8)
    raw[40:60, 40:60] = 255
    frac, cnt = saturation_fraction(raw)
    check("saturation count", cnt == 400, f"({cnt})")
    check("saturation frac", abs(frac - 400 / 10000) < 1e-9, f"({frac:.4f})")

    # 5) Cross-section 1/e^2 width recovers 4*sigma.
    xp, yp = cross_sections(img, m["cx"], m["cy"])
    _, sig_x, _, _ = profile_width(xp)
    check("profile 1/e^2 X ~ 4*sigma", abs(4 * sig_x - 4 * sx) < 0.2 * 4 * sx, f"(4sig={4*sig_x:.1f} vs {4*sx})")

    # 6) No-beam frame -> not valid.
    flat = (np.ones((50, 50), np.float32) * 10.0)
    check("flat frame -> invalid", not beam_metrics(flat)["valid"])

    print(f"\nSELFTEST {'PASSED' if ok else 'FAILED'} (scipy fit: {'on' if _HAVE_SCIPY else 'off'})")
    return 0 if ok else 1


def main(argv=None):
    """Standalone entry point:
        python laser_beam_profiler.py            # launch the GUI
        python laser_beam_profiler.py --selftest # run headless math tests
    """
    argv = list(sys.argv if argv is None else argv)
    if "--selftest" in argv:
        sys.exit(_selftest())
    if not _HAVE_QT:
        print("PyQt5 is not available; cannot launch the GUI.\n"
              "Install it (python -m pip install pyqt5 opencv-python numpy) or run "
              "with --selftest to exercise the analysis math headlessly.", file=sys.stderr)
        sys.exit(1)
    app = QApplication.instance() or QApplication(sys.argv)
    viewer = BeamProfiler()
    viewer.resize(1400, 860)
    viewer.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
