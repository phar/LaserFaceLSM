#!/usr/bin/env python3
"""
Microscope IR viewer: use a USB/webcam as an imaging sensor.

Runs two ways:
  1. As a microscope-GUI script (Scripts menu). The GUI imports this module and
     calls run(ctx); it shows the returned widget non-blocking.
  2. Standalone:  python ir_webcam_sensor.py

Features:
- Live camera view
- Manual black/white level control
- Interactive histogram black/white handles
- Gamma
- Temporal frame averaging (live rolling + explicit N-frame still stack)
- Optional invert / equalize / CLAHE
- Best-effort exposure/gain read/write
- Snapshot save + raw 16-bit TIFF/NPY stack save
- Dark-frame capture/subtraction
- RGB-sum grayscale extraction, mean/sum stacking without 8-bit rollover

Install (standalone):
    python -m pip install pyqt5 opencv-python numpy
(The microscope GUI already provides PyQt5.)
"""

# Shown in the GUI Scripts menu (read textually by lasergui.py).
MENU_LABEL = "IR Webcam Sensor"

import sys
import time
from collections import deque
from pathlib import Path


import cv2
import numpy as np

# Shared UVC control helper (wraps the external `uvcc` CLI for exposure/gain/
# auto-exposure on macOS, where OpenCV cannot). Lives next to this script.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import uvc_control
except Exception:
    uvc_control = None

# PyQt5 to match the microscope GUI. The GUI loads scripts in-process, so the
# Qt binding here MUST be the same one the GUI uses (PyQt5). Do not use PyQt6.
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QRect, QSettings
from PyQt5.QtGui import QImage, QPixmap, QPainter, QColor, QPen
from PyQt5.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QPushButton,
    QSpinBox,
    QDoubleSpinBox,
    QSlider,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QVBoxLayout,
    QGroupBox,
    QMessageBox,
)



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
    names = {
        cv2.CAP_ANY: "Auto",
    }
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


class CaptureThread(QThread):
    frame_ready = pyqtSignal(np.ndarray)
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

    def run(self):
        self.running = True
        self.status.emit(
            f"Opening camera {self.camera_index} with {backend_name(self.backend)}"
        )

        # On macOS this avoids OpenCV's slow CAP_ANY backend search.
        self.cap = cv2.VideoCapture(self.camera_index, self.backend)

        if not self.cap.isOpened():
            self.status.emit(
                f"Failed to open camera {self.camera_index} with {backend_name(self.backend)}"
            )
            self.running = False
            return

        # Best-effort fixed format. Some AVFoundation/UVC drivers ignore one or more
        # of these, but setting them early prevents extra negotiation on many cameras.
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
                self.frame_ready.emit(frame)
            else:
                self.status.emit("Frame read failed")
                time.sleep(0.05)

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        self.status.emit("Camera stopped")

    def stop(self):
        self.running = False
        self.wait(1000)

    def set_prop(self, prop, value):
        if self.cap is not None:
            return self.cap.set(prop, value)
        return False

    def get_prop(self, prop):
        if self.cap is not None:
            return self.cap.get(prop)
        return float("nan")

    def set_prop_verified(self, prop, value):
        if self.cap is None:
            return False, float("nan"), float("nan")
        before = self.cap.get(prop)
        ok = bool(self.cap.set(prop, value))
        time.sleep(0.05)
        after = self.cap.get(prop)
        return ok, before, after


class HistogramWidget(QWidget):
    levels_changed = pyqtSignal(int, int)

    def __init__(self):
        super().__init__()
        self.hist = np.zeros(256, dtype=np.float32)
        self.hist_min = 0.0
        self.hist_max = 255.0
        self.black = 0
        self.white = 255
        self.dragging = None
        self.setMinimumHeight(140)
        self.setMouseTracking(True)

    def set_histogram(self, hist, value_min=0.0, value_max=255.0):
        if hist is None:
            return
        self.hist = np.asarray(hist, dtype=np.float32)
        self.hist_min = float(value_min)
        self.hist_max = float(max(value_max, value_min + 1.0))
        self.update()

    def set_levels(self, black, white):
        self.black = int(np.clip(black, 0, 65534))
        self.white = int(np.clip(white, 1, 65535))
        if self.white <= self.black:
            self.white = min(65535, self.black + 1)
        self.update()

    def value_from_x(self, x):
        w = max(1, self.width() - 1)
        frac = float(np.clip(x / w, 0.0, 1.0))
        value = self.hist_min + frac * (self.hist_max - self.hist_min)
        return int(np.clip(round(value), 0, 65535))

    def x_from_value(self, v):
        w = max(1, self.width() - 1)
        denom = max(1e-9, self.hist_max - self.hist_min)
        frac = (float(v) - self.hist_min) / denom
        return int(np.clip(frac, 0.0, 1.0) * w)

    def mousePressEvent(self, event):
        v = self.value_from_x(event.x())
        if abs(v - self.black) <= abs(v - self.white):
            self.dragging = "black"
        else:
            self.dragging = "white"
        self.update_drag(v)

    def mouseMoveEvent(self, event):
        if self.dragging is not None:
            self.update_drag(self.value_from_x(event.x()))

    def mouseReleaseEvent(self, event):
        self.dragging = None

    def update_drag(self, v):
        if self.dragging == "black":
            self.black = int(np.clip(v, 0, self.white - 1))
        elif self.dragging == "white":
            self.white = int(np.clip(v, self.black + 1, 65535))
        self.levels_changed.emit(self.black, self.white)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        rect = self.rect()
        painter.fillRect(rect, QColor(18, 18, 18))

        margin = 6
        plot = QRect(
            rect.left() + margin,
            rect.top() + margin,
            rect.width() - 2 * margin,
            rect.height() - 2 * margin,
        )

        painter.fillRect(plot, QColor(28, 28, 28))

        h = self.hist.copy()
        if h.max() > 0:
            # Log scale makes weak tails visible.
            h = np.log1p(h)
            h /= h.max()

        painter.setPen(QPen(QColor(150, 150, 150), 1))
        for i in range(256):
            x = plot.left() + int((i / 255.0) * (plot.width() - 1))
            y0 = plot.bottom()
            y1 = plot.bottom() - int(h[i] * plot.height())
            painter.drawLine(x, y0, x, y1)

        # Darken clipped regions.
        bx = plot.left() + self.x_from_value(self.black) * plot.width() // max(1, self.width() - 1)
        wx = plot.left() + self.x_from_value(self.white) * plot.width() // max(1, self.width() - 1)

        painter.fillRect(plot.left(), plot.top(), max(0, bx - plot.left()), plot.height(), QColor(0, 0, 0, 90))
        painter.fillRect(wx, plot.top(), max(0, plot.right() - wx), plot.height(), QColor(255, 255, 255, 35))

        painter.setPen(QPen(QColor(80, 180, 255), 2))
        painter.drawLine(bx, plot.top(), bx, plot.bottom())

        painter.setPen(QPen(QColor(255, 220, 80), 2))
        painter.drawLine(wx, plot.top(), wx, plot.bottom())

        painter.setPen(QPen(QColor(210, 210, 210), 1))
        painter.drawText(plot.left() + 4, plot.top() + 16, f"B {self.black}")
        painter.drawText(plot.right() - 46, plot.top() + 16, f"W {self.white}")


class MicroscopeViewer(QWidget):
    def __init__(self, ctx=None):
        super().__init__()
        # ctx is provided when launched from the microscope GUI (ScriptContext:
        # .app, .main_window, .config, .devices). None when run standalone.
        self.ctx = ctx
        self.setWindowTitle("Microscope IR Viewer")

        self.capture = None
        self.latest_raw = None
        self.latest_avg = None
        self.latest_display = None

        self.frame_queue = deque()
        self.running_sum = None
        self.avg_shape = None

        # Explicit still-frame averaging. This is separate from the live rolling
        # average control: it collects exactly N incoming frames, freezes the
        # averaged result, and lets you save the processed or raw average.
        self.capture_avg_target = 0
        self.capture_avg_count = 0
        self.capture_avg_sum = None
        self.capture_avg_mode = None
        self.latest_capture_avg = None
        self.dark_frame = None
        self._uvcc_warned = False  # show the "uvcc not found" popup only once

        self.settings = QSettings("MicroscopeIR", "Viewer")

        self.build_ui()

    def build_ui(self):
        self.image_label = QLabel("No camera")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(800, 600)
        self.image_label.setStyleSheet("background: #111; color: #aaa;")

        self.histogram = HistogramWidget()
        self.histogram.levels_changed.connect(self.set_levels_from_hist)

        self.camera_index = QSpinBox()
        self.camera_index.setRange(0, 20)
        self.camera_index.setValue(0)

        # Default to the native backend. On macOS, AVFoundation is much faster
        # than CAP_ANY because OpenCV does not probe every backend first.
        self.backend = QComboBox()
        self.backend.addItem("Native default", default_backend())
        if hasattr(cv2, "CAP_AVFOUNDATION"):
            self.backend.addItem("AVFoundation/macOS", cv2.CAP_AVFOUNDATION)
        self.backend.addItem("Auto / slow fallback", cv2.CAP_ANY)
        if hasattr(cv2, "CAP_DSHOW"):
            self.backend.addItem("DirectShow/Windows", cv2.CAP_DSHOW)
        if hasattr(cv2, "CAP_V4L2"):
            self.backend.addItem("V4L2/Linux", cv2.CAP_V4L2)

        saved_camera = int(self.settings.value("camera_index", 0))
        saved_backend = int(self.settings.value("backend", default_backend()))
        self.camera_index.setValue(saved_camera)
        idx = self.backend.findData(saved_backend)
        if idx >= 0:
            self.backend.setCurrentIndex(idx)

        self.open_button = QPushButton("Open")
        self.open_button.clicked.connect(self.toggle_camera)

        self.save_button = QPushButton("Save snapshot")
        self.save_button.clicked.connect(self.save_snapshot)

        self.status_label = QLabel("Idle")

        self.width_spin = QSpinBox()
        self.width_spin.setRange(160, 8192)
        self.width_spin.setValue(int(self.settings.value("width", 1280)))

        self.height_spin = QSpinBox()
        self.height_spin.setRange(120, 8192)
        self.height_spin.setValue(int(self.settings.value("height", 720)))

        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(1, 240)
        self.fps_spin.setValue(int(self.settings.value("fps", 30)))

        self.gray_mode = QComboBox()
        self.gray_mode.addItem("Luma gray", "luma")
        self.gray_mode.addItem("RGB sum", "rgb_sum")
        self.gray_mode.addItem("Max RGB", "rgb_max")
        self.gray_mode.addItem("Red channel", "red")
        self.gray_mode.addItem("Green channel", "green")
        self.gray_mode.addItem("Blue channel", "blue")
        self.gray_mode.setToolTip(
            "RGB sum uses R+G+B as a wider grayscale signal. It helps only if the camera supplies real RGB variation."
        )
        saved_gray_mode = str(self.settings.value("gray_mode", "luma"))
        idx = self.gray_mode.findData(saved_gray_mode)
        if idx >= 0:
            self.gray_mode.setCurrentIndex(idx)
        self.gray_mode.currentIndexChanged.connect(self.on_gray_mode_changed)

        self.black_slider = self.make_slider(0, 65534, 0, self.level_controls_changed)
        self.white_slider = self.make_slider(1, 65535, 255, self.level_controls_changed)

        self.black_spin = QSpinBox()
        self.black_spin.setRange(0, 65534)
        self.black_spin.setValue(0)
        self.black_spin.valueChanged.connect(self.level_spins_changed)

        self.white_spin = QSpinBox()
        self.white_spin.setRange(1, 65535)
        self.white_spin.setValue(255)
        self.white_spin.valueChanged.connect(self.level_spins_changed)

        self.gamma = QDoubleSpinBox()
        self.gamma.setRange(0.10, 5.00)
        self.gamma.setSingleStep(0.05)
        self.gamma.setValue(1.00)
        self.gamma.valueChanged.connect(self.reprocess)

        self.software_gain = QDoubleSpinBox()
        self.software_gain.setRange(0.10, 64.00)
        self.software_gain.setDecimals(2)
        self.software_gain.setSingleStep(0.25)
        self.software_gain.setValue(1.00)
        self.software_gain.setToolTip(
            "Display-only gain. Use this when macOS/OpenCV cannot control hardware gain."
        )
        self.software_gain.valueChanged.connect(self.reprocess)

        self.avg_frames = QSpinBox()
        self.avg_frames.setRange(1, 256)
        self.avg_frames.setValue(1)
        self.avg_frames.valueChanged.connect(self.reset_average)

        self.capture_avg_frames = QSpinBox()
        self.capture_avg_frames.setRange(1, 4096)
        self.capture_avg_frames.setValue(64)
        self.capture_avg_frames.setToolTip(
            "Collect this many raw frames, then freeze the mean or sum result."
        )

        self.still_stack_mode = QComboBox()
        self.still_stack_mode.addItem("Mean", "mean")
        self.still_stack_mode.addItem("Sum", "sum")
        self.still_stack_mode.setToolTip(
            "Mean improves SNR without changing scale. Sum keeps the full accumulated signal for faint-feature viewing/saving."
        )

        self.capture_avg_button = QPushButton("Capture N-frame stack")
        self.capture_avg_button.clicked.connect(self.start_capture_average)

        self.freeze_display = QCheckBox("Freeze display")
        self.freeze_display.setToolTip(
            "Hold the current averaged image on screen while the camera keeps running."
        )

        self.save_raw_avg_button = QPushButton("Save raw stack TIFF/NPY")
        self.save_raw_avg_button.clicked.connect(self.save_raw_average)

        self.capture_dark_button = QPushButton("Capture dark")
        self.capture_dark_button.setToolTip(
            "Block the light / turn LED off, then capture an averaged dark frame. Uses Still avg frames."
        )
        self.capture_dark_button.clicked.connect(self.start_capture_dark)

        self.dark_subtract = QCheckBox("Dark subtract")
        self.dark_subtract.setToolTip("Subtract captured dark frame before display processing.")
        self.dark_subtract.stateChanged.connect(self.reprocess)

        self.clear_dark_button = QPushButton("Clear dark")
        self.clear_dark_button.clicked.connect(self.clear_dark)

        self.auto_levels_button = QPushButton("Auto levels")
        self.auto_levels_button.clicked.connect(self.auto_levels)

        self.reset_levels_button = QPushButton("Reset levels")
        self.reset_levels_button.clicked.connect(self.reset_levels)

        self.invert = QCheckBox("Invert")
        self.invert.stateChanged.connect(self.reprocess)

        self.equalize = QCheckBox("Equalize display")
        self.equalize.setToolTip("Global histogram equalization. Aggressive; mainly for hunting faint structure.")
        self.equalize.stateChanged.connect(self.reprocess)

        self.clahe = QCheckBox("CLAHE")
        self.clahe.setToolTip(
            "Local contrast enhancement. Usually gentler than global equalize for faint die features."
        )
        self.clahe.stateChanged.connect(self.reprocess)

        self.exposure = QDoubleSpinBox()
        self.exposure.setRange(-100000.0, 100000.0)
        self.exposure.setDecimals(3)
        self.exposure.setSingleStep(1.0)
        self.exposure.setValue(-6.0)

        self.gain = QDoubleSpinBox()
        self.gain.setRange(0.0, 100000.0)
        self.gain.setDecimals(3)
        self.gain.setSingleStep(1.0)
        self.gain.setValue(0.0)

        self.set_exposure_button = QPushButton("Set exposure")
        self.set_exposure_button.clicked.connect(self.set_exposure)

        self.read_exposure_button = QPushButton("Read exposure/gain")
        self.read_exposure_button.clicked.connect(self.read_exposure_gain)

        self.set_gain_button = QPushButton("Set gain")
        self.set_gain_button.clicked.connect(self.set_gain)

        self.auto_exposure_off = QPushButton("Auto exposure off")
        self.auto_exposure_off.clicked.connect(lambda: self.set_auto_exposure(False))

        self.auto_exposure_on = QPushButton("Auto exposure on")
        self.auto_exposure_on.clicked.connect(lambda: self.set_auto_exposure(True))

        self.camera_control_note = QLabel(
            "macOS/OpenCV often cannot control UVC exposure/gain. A 0.000 readback usually means unsupported/hidden, not actual zero. Use hardware/vendor/UVC controls for real exposure; use Software gain/Average for display."
        )
        self.camera_control_note.setWordWrap(True)
        self.camera_control_note.setStyleSheet("color: #bbb;")

        controls = QGroupBox("Controls")
        grid = QGridLayout(controls)

        row = 0
        grid.addWidget(QLabel("Camera"), row, 0)
        grid.addWidget(self.camera_index, row, 1)
        grid.addWidget(QLabel("Backend"), row, 2)
        grid.addWidget(self.backend, row, 3)
        grid.addWidget(self.open_button, row, 4)
        grid.addWidget(self.save_button, row, 5)

        row += 1
        grid.addWidget(QLabel("Width"), row, 0)
        grid.addWidget(self.width_spin, row, 1)
        grid.addWidget(QLabel("Height"), row, 2)
        grid.addWidget(self.height_spin, row, 3)
        grid.addWidget(QLabel("FPS"), row, 4)
        grid.addWidget(self.fps_spin, row, 5)

        row += 1
        grid.addWidget(QLabel("Gray source"), row, 0)
        grid.addWidget(self.gray_mode, row, 1, 1, 2)

        row += 1
        grid.addWidget(QLabel("Black"), row, 0)
        grid.addWidget(self.black_slider, row, 1, 1, 3)
        grid.addWidget(self.black_spin, row, 4)

        row += 1
        grid.addWidget(QLabel("White"), row, 0)
        grid.addWidget(self.white_slider, row, 1, 1, 3)
        grid.addWidget(self.white_spin, row, 4)

        row += 1
        grid.addWidget(QLabel("Gamma"), row, 0)
        grid.addWidget(self.gamma, row, 1)
        grid.addWidget(QLabel("Software gain"), row, 2)
        grid.addWidget(self.software_gain, row, 3)
        grid.addWidget(self.auto_levels_button, row, 4)
        grid.addWidget(self.reset_levels_button, row, 5)

        row += 1
        grid.addWidget(QLabel("Live rolling avg"), row, 0)
        grid.addWidget(self.avg_frames, row, 1)
        grid.addWidget(QLabel("Still frames"), row, 2)
        grid.addWidget(self.capture_avg_frames, row, 3)
        grid.addWidget(self.still_stack_mode, row, 4)
        grid.addWidget(self.capture_avg_button, row, 5)

        row += 1
        grid.addWidget(self.freeze_display, row, 0)
        grid.addWidget(self.save_raw_avg_button, row, 1, 1, 2)

        row += 1
        grid.addWidget(self.capture_dark_button, row, 0)
        grid.addWidget(self.dark_subtract, row, 1)
        grid.addWidget(self.clear_dark_button, row, 2)

        row += 1
        grid.addWidget(self.invert, row, 0)
        grid.addWidget(self.equalize, row, 1)
        grid.addWidget(self.clahe, row, 2)

        exposure_box = QGroupBox("Hardware camera controls - best effort / often unsupported on macOS")
        exp_grid = QGridLayout(exposure_box)

        exp_grid.addWidget(QLabel("Exposure"), 0, 0)
        exp_grid.addWidget(self.exposure, 0, 1)
        exp_grid.addWidget(self.set_exposure_button, 0, 2)
        exp_grid.addWidget(self.read_exposure_button, 0, 3)

        exp_grid.addWidget(QLabel("Gain"), 1, 0)
        exp_grid.addWidget(self.gain, 1, 1)
        exp_grid.addWidget(self.set_gain_button, 1, 2)

        exp_grid.addWidget(self.auto_exposure_off, 2, 0, 1, 2)
        exp_grid.addWidget(self.auto_exposure_on, 2, 2, 1, 2)
        exp_grid.addWidget(self.camera_control_note, 3, 0, 1, 4)

        side = QVBoxLayout()
        side.addWidget(self.histogram)
        side.addWidget(controls)
        side.addWidget(exposure_box)
        side.addWidget(self.status_label)
        side.addStretch(1)

        main = QHBoxLayout(self)
        main.addWidget(self.image_label, stretch=4)
        main.addLayout(side, stretch=2)

    def make_slider(self, lo, hi, value, callback):
        s = QSlider(Qt.Horizontal)
        s.setRange(lo, hi)
        s.setValue(value)
        s.valueChanged.connect(callback)
        return s

    def toggle_camera(self):
        if self.capture is None:
            self.open_camera()
        else:
            self.close_camera()

    def open_camera(self):
        backend = int(self.backend.currentData())
        camera_index = int(self.camera_index.value())
        width = int(self.width_spin.value())
        height = int(self.height_spin.value())
        fps = int(self.fps_spin.value())

        self.settings.setValue("camera_index", camera_index)
        self.settings.setValue("backend", backend)
        self.settings.setValue("width", width)
        self.settings.setValue("height", height)
        self.settings.setValue("fps", fps)
        self.settings.setValue("gray_mode", self.gray_mode.currentData())

        self.capture = CaptureThread(camera_index, backend, width, height, fps)
        self.capture.frame_ready.connect(self.on_frame)
        self.capture.status.connect(self.set_status)
        self.capture.start()
        self.open_button.setText("Stop")
        self.reset_average()

    def close_camera(self):
        if self.capture is not None:
            self.capture.stop()
            self.capture = None
        self.open_button.setText("Open")

    def closeEvent(self, event):
        self.close_camera()
        event.accept()

    def set_status(self, text):
        self.status_label.setText(text)

    def frame_to_gray_float(self, frame):
        """Convert the incoming camera frame to a float grayscale image.

        RGB sum is intentionally not normalized to 0..255. For an 8-bit BGR frame,
        it produces a 0..765 value so a still-frame sum can accumulate without
        rolling over.
        """
        if frame.ndim != 3:
            return frame.astype(np.float32)

        mode = self.gray_mode.currentData() if hasattr(self, "gray_mode") else "luma"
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

    def on_gray_mode_changed(self):
        self.settings.setValue("gray_mode", self.gray_mode.currentData())
        self.reset_average()
        self.set_status(f"Gray source: {self.gray_mode.currentText()}")

    def on_frame(self, frame):
        self.latest_raw = frame
        gray = self.frame_to_gray_float(frame)

        if self.capture_avg_target > 0:
            if self.capture_avg_sum is None:
                self.capture_avg_sum = np.zeros_like(gray, dtype=np.float64)
                self.capture_avg_count = 0

            self.capture_avg_sum += gray.astype(np.float64)
            self.capture_avg_count += 1

            mode_label = "dark" if self.capture_avg_mode == "dark" else self.still_stack_mode.currentText().lower()
            self.set_status(
                f"Capturing {mode_label}: {self.capture_avg_count}/{self.capture_avg_target}"
            )

            if self.capture_avg_count >= self.capture_avg_target:
                n_captured = self.capture_avg_count
                mode = self.capture_avg_mode
                stack_mode = self.still_stack_mode.currentData() if hasattr(self, "still_stack_mode") else "mean"
                if mode == "dark" or stack_mode == "mean":
                    captured = (self.capture_avg_sum / float(max(1, self.capture_avg_count))).astype(np.float32)
                    stack_label = "mean"
                else:
                    captured = self.capture_avg_sum.astype(np.float32)
                    stack_label = "sum"

                self.capture_avg_target = 0
                self.capture_avg_count = 0
                self.capture_avg_sum = None
                self.capture_avg_mode = None
                self.capture_avg_button.setEnabled(True)
                self.capture_dark_button.setEnabled(True)

                if mode == "dark":
                    self.dark_frame = captured.copy()
                    self.dark_subtract.setChecked(True)
                    self.reprocess()
                    self.set_status(f"Captured {n_captured}-frame dark mean; dark subtraction enabled")
                    return

                self.latest_capture_avg = captured.copy()
                self.latest_avg = captured
                self.freeze_display.setChecked(True)
                self.auto_levels()
                self.reprocess()
                max_value = float(np.nanmax(captured)) if captured.size else 0.0
                self.set_status(
                    f"Captured {n_captured}-frame {stack_label}; display frozen; max={max_value:.1f}"
                )
                return

            # Keep live display updating while the still/dark average is collecting.

        if self.freeze_display.isChecked():
            return

        n = self.avg_frames.value()
        if n <= 1:
            avg = gray
        else:
            if self.avg_shape != gray.shape:
                self.reset_average()
                self.avg_shape = gray.shape

            if self.running_sum is None:
                self.running_sum = np.zeros_like(gray, dtype=np.float32)

            self.frame_queue.append(gray)
            self.running_sum += gray

            while len(self.frame_queue) > n:
                old = self.frame_queue.popleft()
                self.running_sum -= old

            avg = self.running_sum / max(1, len(self.frame_queue))

        self.latest_avg = avg
        self.reprocess()

    def get_display_base_image(self):
        if self.latest_avg is None:
            return None

        img = self.latest_avg.astype(np.float32).copy()

        if self.dark_subtract.isChecked():
            if self.dark_frame is None:
                self.set_status("Dark subtract enabled, but no dark frame captured")
            elif self.dark_frame.shape != img.shape:
                self.set_status("Dark frame shape does not match current camera frame; capture dark again")
            else:
                img = img - self.dark_frame

        # Keep values wider than 8-bit here. Summed stacks and RGB-sum grayscale
        # can legitimately exceed 255; black/white/gamma do the display mapping.
        img = np.maximum(img, 0.0)
        img *= float(self.software_gain.value())
        return img

    def reprocess(self):
        if self.latest_avg is None:
            return

        img = self.get_display_base_image()
        if img is None:
            return

        finite = img[np.isfinite(img)]
        if finite.size:
            hist_hi = float(max(255.0, self.white_slider.value(), np.percentile(finite, 99.9)))
        else:
            hist_hi = 255.0
        hist_hi = min(65535.0, max(1.0, hist_hi))
        hist, _ = np.histogram(np.clip(img, 0, hist_hi), bins=256, range=(0, hist_hi))
        self.histogram.set_histogram(hist, 0.0, hist_hi)

        black = self.black_slider.value()
        white = self.white_slider.value()
        if white <= black:
            white = black + 1

        x = (img - black) / float(white - black)
        x = np.clip(x, 0.0, 1.0)

        g = self.gamma.value()
        x = np.power(x, 1.0 / max(0.01, g))

        out = (x * 255.0).astype(np.uint8)

        if self.equalize.isChecked():
            out = cv2.equalizeHist(out)

        if self.clahe.isChecked():
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            out = clahe.apply(out)

        if self.invert.isChecked():
            out = 255 - out

        self.latest_display = out
        self.show_image(out)

    def show_image(self, gray8):
        h, w = gray8.shape
        qimg = QImage(gray8.data, w, h, gray8.strides[0], QImage.Format_Grayscale8)
        pix = QPixmap.fromImage(qimg.copy())

        scaled = pix.scaled(
            self.image_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.image_label.setPixmap(scaled)

    def resizeEvent(self, event):
        if self.latest_display is not None:
            self.show_image(self.latest_display)
        super().resizeEvent(event)

    def level_controls_changed(self):
        black = self.black_slider.value()
        white = self.white_slider.value()

        if white <= black:
            if self.sender() == self.black_slider:
                white = min(65535, black + 1)
                self.white_slider.blockSignals(True)
                self.white_slider.setValue(white)
                self.white_slider.blockSignals(False)
            else:
                black = max(0, white - 1)
                self.black_slider.blockSignals(True)
                self.black_slider.setValue(black)
                self.black_slider.blockSignals(False)

        self.black_spin.blockSignals(True)
        self.white_spin.blockSignals(True)
        self.black_spin.setValue(black)
        self.white_spin.setValue(white)
        self.black_spin.blockSignals(False)
        self.white_spin.blockSignals(False)

        self.histogram.set_levels(black, white)
        self.reprocess()

    def level_spins_changed(self):
        black = self.black_spin.value()
        white = self.white_spin.value()

        if white <= black:
            white = min(65535, black + 1)

        self.black_slider.blockSignals(True)
        self.white_slider.blockSignals(True)
        self.black_slider.setValue(black)
        self.white_slider.setValue(white)
        self.black_slider.blockSignals(False)
        self.white_slider.blockSignals(False)

        self.histogram.set_levels(black, white)
        self.reprocess()

    def set_levels_from_hist(self, black, white):
        self.black_slider.blockSignals(True)
        self.white_slider.blockSignals(True)
        self.black_spin.blockSignals(True)
        self.white_spin.blockSignals(True)

        self.black_slider.setValue(black)
        self.white_slider.setValue(white)
        self.black_spin.setValue(black)
        self.white_spin.setValue(white)

        self.black_slider.blockSignals(False)
        self.white_slider.blockSignals(False)
        self.black_spin.blockSignals(False)
        self.white_spin.blockSignals(False)

        self.reprocess()

    def reset_levels(self):
        self.black_slider.setValue(0)
        self.white_slider.setValue(255)
        self.gamma.setValue(1.0)
        self.software_gain.setValue(1.0)
        self.histogram.set_levels(0, 255)
        self.reprocess()

    def auto_levels(self):
        if self.latest_avg is None:
            return

        img = self.get_display_base_image()
        if img is None:
            return
        img = img[np.isfinite(img)]
        if img.size == 0:
            return

        # Conservative percentile stretch. Good for weak IR contrast and summed stacks.
        lo = int(np.percentile(img, 0.5))
        hi = int(np.percentile(img, 99.5))

        if hi <= lo:
            lo, hi = 0, 255

        lo = int(np.clip(lo, 0, 65534))
        hi = int(np.clip(hi, lo + 1, 65535))

        self.black_slider.setValue(lo)
        self.white_slider.setValue(hi)

    def reset_average(self):
        self.frame_queue.clear()
        self.running_sum = None
        self.avg_shape = None

    def start_capture_average(self):
        if self.capture is None:
            self.set_status("Open a camera before capturing an average")
            return

        self.capture_avg_target = int(self.capture_avg_frames.value())
        self.capture_avg_count = 0
        self.capture_avg_sum = None
        self.capture_avg_mode = "still"
        self.latest_capture_avg = None
        self.freeze_display.setChecked(False)
        self.capture_avg_button.setEnabled(False)
        self.capture_dark_button.setEnabled(False)
        self.set_status(
            f"Capturing {self.capture_avg_target}-frame {self.still_stack_mode.currentText().lower()} stack"
        )

    def start_capture_dark(self):
        if self.capture is None:
            self.set_status("Open a camera before capturing a dark frame")
            return

        self.capture_avg_target = int(self.capture_avg_frames.value())
        self.capture_avg_count = 0
        self.capture_avg_sum = None
        self.capture_avg_mode = "dark"
        self.capture_avg_button.setEnabled(False)
        self.capture_dark_button.setEnabled(False)
        self.set_status(
            f"Capturing {self.capture_avg_target}-frame dark: block light or turn LED off"
        )

    def clear_dark(self):
        self.dark_frame = None
        self.dark_subtract.setChecked(False)
        self.reprocess()
        self.set_status("Cleared dark frame")

    def save_raw_average(self):
        if self.latest_capture_avg is None:
            self.set_status("No captured raw average to save")
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save raw stack frame",
            str(Path.home() / "microscope_ir_raw_stack.tiff"),
            "TIFF Images (*.tif *.tiff);;NumPy Array (*.npy);;PNG Images (*.png);;All Files (*)",
        )

        if not path:
            return

        raw = self.latest_capture_avg.astype(np.float32)
        suffix = Path(path).suffix.lower()
        if suffix == ".npy":
            np.save(path, raw)
            self.set_status(f"Saved raw float stack {path}")
            return

        max_raw = float(np.nanmax(raw)) if raw.size else 0.0
        if max_raw <= 255.0:
            # Expand ordinary 8-bit-scale mean frames to 16-bit for TIFF/PNG.
            out16 = np.round(np.clip(raw, 0, 255) * 257.0).astype(np.uint16)
        else:
            # Summed stacks are already wider than 8-bit. Preserve direct counts up to 16-bit.
            out16 = np.round(np.clip(raw, 0, 65535)).astype(np.uint16)
        cv2.imwrite(path, out16)

        extra = " clipped to 16-bit" if max_raw > 65535.0 else ""
        self.set_status(f"Saved raw stack {path}{extra}")

    def save_snapshot(self):
        if self.latest_display is None:
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save snapshot",
            str(Path.home() / "microscope_ir_snapshot.png"),
            "PNG Images (*.png);;TIFF Images (*.tif *.tiff);;All Files (*)",
        )

        if path:
            cv2.imwrite(path, self.latest_display)
            self.set_status(f"Saved {path}")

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
        value = float(self.exposure.value())
        if self._uvcc_ready():
            try:
                uvc_control.set_exposure(value)
                self.set_status(f"uvcc: exposure set to {int(round(value))}")
            except uvc_control.UvccError as e:
                self.set_status(f"uvcc exposure error: {e}")
            return
        # Fallback: OpenCV (works on Linux/V4L2; usually a no-op on macOS).
        if self.capture is not None:
            ok, before, after = self.capture.set_prop_verified(cv2.CAP_PROP_EXPOSURE, value)
            self.set_status(property_result_text("Exposure", value, ok, before, after))

    def set_gain(self):
        value = float(self.gain.value())
        if self._uvcc_ready():
            try:
                uvc_control.set_gain(value)
                self.set_status(f"uvcc: gain set to {int(round(value))}")
            except uvc_control.UvccError as e:
                self.set_status(f"uvcc gain error: {e}")
            return
        if self.capture is not None:
            ok, before, after = self.capture.set_prop_verified(cv2.CAP_PROP_GAIN, value)
            self.set_status(property_result_text("Gain", value, ok, before, after))

    def read_exposure_gain(self):
        if self.capture is None:
            return

        exp = self.capture.get_prop(cv2.CAP_PROP_EXPOSURE)
        gain = self.capture.get_prop(cv2.CAP_PROP_GAIN)

        exp_supported = not is_probably_unsupported_prop(exp)
        gain_supported = not is_probably_unsupported_prop(gain)

        if exp_supported:
            self.exposure.setValue(float(exp))
        if gain_supported:
            self.gain.setValue(float(gain))

        if not exp_supported and not gain_supported:
            self.set_status(
                "Exposure/Gain readback = 0/0 or NaN. Treat as unsupported by this "
                "OpenCV/macOS backend; use external UVC/vendor control for hardware exposure."
            )
        else:
            self.set_status(
                f"Exposure={exp:.3f} ({'ok' if exp_supported else 'unsupported'}), "
                f"Gain={gain:.3f} ({'ok' if gain_supported else 'unsupported'})"
            )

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

    The GUI calls this and shows the returned widget non-blocking (it manages
    lifetime via WA_DeleteOnClose and keeps a reference). We must NOT create a
    QApplication or call exec_() here -- one is already running. Return the
    viewer as a top-level window (no Qt parent) so it opens in its own window.
    """
    viewer = MicroscopeViewer(ctx=ctx)
    viewer.resize(1300, 760)
    return viewer


def main():
    """Standalone entry point:  python ir_webcam_sensor.py"""
    app = QApplication.instance() or QApplication(sys.argv)
    viewer = MicroscopeViewer()
    viewer.resize(1300, 760)
    viewer.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
