#!/usr/bin/env python3
import sys
import struct
import os
import cv2
import math

import numpy as np
from serial.tools import list_ports
import importlib
from PyQt5 import QtCore, QtWidgets
from PyQt5.QtCore import pyqtSignal, QThread
import traceback
import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.widgets import RectangleSelector
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
import matplotlib.font_manager as fm
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from laser_imaging import *
from laser_mechanics import *
from laser_thermal import *
from dataclasses import dataclass
from guiprogress import *
from myutils import *
from histogram import Histogram
from multiturn_dial import MultiTurnDial
from frame_grabber import FrameGrabber


# ---------------------------------------------------------------------------
# ADC channel labels — resolved PER CONNECTED BOARD.
# Keyed by PHYSICAL ADC channel index (0=A0, 1=A1, 2=A2). The SCAN:CHAN bitmask
# (bit i = channel i), the driver's _last_frames dict keys, and the display-mode
# combo index are ALL keyed by this same physical index on every board — ONLY the
# human-readable label differs between boards.
#
# Gen1 and Gen2 wire the channels differently, and the GUI must serve both:
#   Gen1 (legacy fw + wiring): A0=Return, A1=Transmit, A2=Lock-in
#   Gen2 (current wiring):     A0=Return, A1=Lock-in,  A2=Transmit
# Labels are chosen from *IDN? at connect time. A firmware self-report
# (CHAN:NAMES? -> "Return,Lock-in,Transmit") overrides everything if present,
# so a future gen2 rewiring only needs a firmware string change, not a GUI edit.
CHANNEL_LABELS_GEN1 = {0: "Return", 1: "Transmit", 2: "Lock-in"}
CHANNEL_LABELS_GEN2 = {0: "Return", 1: "Lock-in", 2: "Transmit"}
CHANNEL_LABELS_DEFAULT = CHANNEL_LABELS_GEN1  # safe default before a board is known


def resolve_channel_labels(idn="", names_reply=None):
    """Pick the physical-channel->label map for the connected board.
    Priority: firmware CHAN:NAMES? self-report > *IDN? generation > default."""
    if names_reply and isinstance(names_reply, str):
        s = names_reply.strip()
        # accept "CHAN:NAMES Return,Lock-in,Transmit" or a bare CSV
        if ":" in s and "," in s.split(":", 1)[1]:
            s = s.split(":", 1)[1]
        parts = [p.strip() for p in s.split(",") if p.strip()]
        if len(parts) >= 3:
            return {i: parts[i] for i in range(3)}
    if "Gen2" in (idn or ""):
        return dict(CHANNEL_LABELS_GEN2)
    return dict(CHANNEL_LABELS_DEFAULT)


def chan_label(labels, i):
    """Human-readable label for physical ADC channel i, e.g. 'A0 — Return'."""
    return f"A{i} — {labels.get(i, f'Ch{i}')}"


@dataclass
class ScriptContext:
    app: QtWidgets.QApplication
    main_window: QtWidgets.QMainWindow
    config: dict
    devices: dict  # put galvo/mech/etc here



# FrameGrabber moved to frame_grabber.py

# Histogram moved to histogram.py
# MultiTurnDial moved to multiturn_dial.py


class MplCanvas(FigureCanvas):
	def __init__(self, parent=None):
		fig = Figure()
		self.ax = fig.add_subplot(111)
		super().__init__(fig)
		self.setParent(parent)
		fig.tight_layout()


class _LaserFBPoller(QtCore.QThread):
    """Background thread: polls laser current feedback + fault state every 2s
    without blocking the UI.

    Emits updated(dict) with shape:
      { 1: {"fb": mA_or_None, "fault": bool}, 2: {...}, 3: {...}, 4: {...} }
    """
    updated = QtCore.pyqtSignal(dict)

    def __init__(self, driver):
        super().__init__()
        self.driver = driver
        self._running = False
        self._paused = False

    def run(self):
        self._running = True
        while self._running:
            if not self._paused and self.driver and self.driver.is_connected():
                data = {}
                for ch in range(1, 5):
                    fb = None
                    fault = False
                    try:
                        r = self.driver.send_cmd(f"LASER:CH{ch}:FB?", True)
                        fb = float(r.strip())
                    except Exception:
                        pass
                    try:
                        # Firmware ≥ 7.1: FAULT? returns "1" when the open-diode
                        # detector has auto-disabled the channel since the last
                        # re-enable. Older firmware returns "ERR" — treat that
                        # as "no fault".
                        r = self.driver.send_cmd(f"LASER:CH{ch}:FAULT?", True)
                        fault = r.strip() == "1"
                    except Exception:
                        pass
                    data[ch] = {"fb": fb, "fault": fault}
                if data:
                    self.updated.emit(data)
            self.msleep(2000)

    def pause(self):
        self._paused = True

    def resume(self):
        self._paused = False

    def stop(self):
        self._running = False
        self.wait(3000)


class ScaleBarOverlay:
    """Manages a scale bar + metadata text overlay on a matplotlib axes.
    All artists are drawn in axes data coordinates so they scale with zoom.
    The overlay is hidden by default; call set_visible(True) to show it.
    """

    # Round bar length to one of these nice values (µm)
    _NICE_UM = [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000]

    def __init__(self, ax):
        self._ax = ax
        self._bar = None       # AnchoredSizeBar artist
        self._txt = None       # AnchoredText artist (bottom-right)
        self._visible = False
        self._um_per_px = None
        self._label_extra = ""
        self._overlay_text = "OpenLSM Laser Face"

    # ------------------------------------------------------------------
    def set_calibration(self, um_per_px: float, label_extra: str = ""):
        self._um_per_px = um_per_px
        self._label_extra = label_extra
        self._rebuild()

    def set_overlay_text(self, text: str):
        self._overlay_text = text or "OpenLSM Laser Face"
        self._rebuild_text()

    def set_visible(self, visible: bool):
        self._visible = visible
        if self._bar is not None:
            self._bar.set_visible(visible)
        if self._txt is not None:
            self._txt.set_visible(visible)
        self._ax.figure.canvas.draw_idle()

    def update_extent(self, w: int, h: int):
        """Call when image extent changes (new scan size) so bar stays proportional."""
        self._rebuild()

    def _rebuild(self):
        """Remove old bar and create a new one sized for the current image extent."""
        if self._bar is not None:
            try:
                self._bar.remove()
            except Exception:
                pass
            self._bar = None

        if self._um_per_px is None:
            return

        # Determine image width in data coords from the actual image extent
        # Fall back to xlim only if no image is displayed yet
        images = self._ax.get_images()
        if images:
            ext = images[-1].get_extent()  # (xmin, xmax, ymin, ymax)
            img_w_px = max(ext[1] - ext[0], 1)
        else:
            xlim = self._ax.get_xlim()
            img_w_px = max(xlim[1] - xlim[0], 1)
            if img_w_px <= 1:
                return  # no image yet, skip
        img_w_um = img_w_px * self._um_per_px

        # Pick a nice bar length ~15% of image width
        target_um = img_w_um * 0.15
        bar_um = min(self._NICE_UM, key=lambda v: abs(v - target_um))
        bar_px = bar_um / self._um_per_px  # bar length in data (pixel) units

        label = f"{bar_um} µm"
        if self._label_extra:
            label += f"  [{self._label_extra}]"

        fontprops = fm.FontProperties(size=11, weight='bold')
        self._bar = AnchoredSizeBar(
            self._ax.transData,
            bar_px,
            label,
            loc='lower left',
            pad=0.5,
            color='white',
            frameon=True,
            size_vertical=max(img_w_px * 0.008, 1),
            fontproperties=fontprops,
            label_top=False,
        )
        self._bar.patch.set_facecolor('black')
        self._bar.patch.set_alpha(1.0)
        self._bar.set_visible(self._visible)
        self._ax.add_artist(self._bar)
        self._rebuild_text()
        self._ax.figure.canvas.draw_idle()

    def _rebuild_text(self):
        from matplotlib.offsetbox import AnchoredText
        if self._txt is not None:
            try:
                self._txt.remove()
            except Exception:
                pass
            self._txt = None
        fontprops = fm.FontProperties(size=10)
        self._txt = AnchoredText(
            self._overlay_text,
            loc='lower right',
            pad=0.4,
            prop={'size': 10},
            frameon=True,
        )
        self._txt.patch.set_facecolor('black')
        self._txt.patch.set_alpha(1.0)
        # Find the actual Text object and set its color
        import matplotlib.text as _mtext
        def _find_text(a):
            if isinstance(a, _mtext.Text): return a
            try:
                for c in a.get_children():
                    r = _find_text(c)
                    if r: return r
            except Exception: pass
            return None
        t = _find_text(self._txt)
        if t: t.set_color('white')
        self._txt.set_visible(self._visible)
        self._ax.add_artist(self._txt)
        self._ax.figure.canvas.draw_idle()


class MicroscopeViewer(QtWidgets.QMainWindow):
    roi_select = QtCore.pyqtSignal(int, int, int, int, int, tuple)      # (#frame, centerx, centery, width, height,dwell)
    roi_deselect = QtCore.pyqtSignal()      # ()
    def __init__(self, parent=None):
        self.config = {
            "DWELL_OPTIONS":(1, 2, 5, 10, 15, 20, 25, 30, 50, 75, 100, 150, 200, 500),
            "PITCH_OPTIONS":((("very slow",(1,1)), ("slow",(2,2)), ("slowish",(5,5)), ("",(10,10)), ("",(15,15)), ("",(20,20)), ("",(25,25)), ("",(30,30)))),
            "AVERAGE_FRAMES":1,
            "AVERAGE_FRAMES_OPTIONS":[1,2,4,8,16,32,64,128,256,420],
            "GRAPH_COLORMAP":"gray",
            "DIAL_JOG_DIST":10,
            "DIAL_JOG_FINE": 1,
            "DIAL_JOG_COARSE": 10,
            "CAPTURE_OUTPUT_DIR":os.path.join(os.getcwd(), "captures")
        }

        super().__init__(parent)
        self.galvo = GalvoOptics(None)
        self.mech = MicroscopeMechanics(None,baud=115200)
        self.laser = LaserThermalDriver(None,baud=500000)
        self.disp_frame = None     # current displayed composite
        self._dark_offset = 0.0    # mean ADC value with beam off
        self._dark_sigma  = 0.0    # noise std-dev of dark frame
        self._dark_k      = 3.0    # noise floor multiplier (black_level = offset + k*sigma)
        self._prev_rows_filled = 0
        self.mode = None
        self._progress = None
        self.worker = None
        self.im = None
        self.colorbar = None
        self._overlay = None          # ScaleBarOverlay — created after canvas
        # Load calibrations from optics.conf (stored separately from galvo params)
        try:
            import json as _json
            with open("optics.conf") as _f:
                _oc = _json.load(_f)
            self._calibrations = _oc.get("CALIBRATIONS", {})
            self._active_objective = _oc.get("ACTIVE_OBJECTIVE", "")
            # Also load any GUI settings stored in optics.conf
            if "GRAPH_COLORMAP" in _oc:
                self.config["GRAPH_COLORMAP"] = _oc["GRAPH_COLORMAP"]
            if "DIAL_JOG_FINE" in _oc:
                self.config["DIAL_JOG_FINE"] = _oc["DIAL_JOG_FINE"]
            if "DIAL_JOG_COARSE" in _oc:
                self.config["DIAL_JOG_COARSE"] = _oc["DIAL_JOG_COARSE"]
        except Exception:
            self._calibrations = {}
            self._active_objective = ""
        self.colormap = self.config["GRAPH_COLORMAP"]
        self.dwell = self.galvo.default_params["DWELL"]
        self.pitch = self.galvo.default_params["PITCH"]
        self.integ_mode = self.galvo.default_params["INTEGRATION_MODE"]
        self.frame_count = self.config["AVERAGE_FRAMES"]
        self.last_w = None
        self.last_h = None

        self.roi = None
        self.param_update_timer = QtCore.QTimer(self)
        self.param_update_timer.setSingleShot(True)
        self.param_update_timer.timeout.connect(self._push_scan_params_debounced)

        self._setup_ui()
        self._setup_connections()
        # Apply persisted calibration to overlay now that both exist
        if self._active_objective and self._active_objective in self._calibrations:
            if self._overlay:
                self._overlay.set_calibration(
                    self._calibrations[self._active_objective], self._active_objective)
        self.roi_box_px = (0,0,0,0)
        self.mode_single.setChecked(True)

        self.cur_xmin= 0
        self.cur_ymin= 0

        self.setWindowTitle("Laser Face")

        self.refresh_devices()
        # Second refresh after 4s — catches Arduino boards that need boot time
        QtCore.QTimer.singleShot(4000, self.refresh_devices)

        
    # ----- UI -----
    def _setup_ui(self):


        self.menubar = self.menuBar()

        # File menu
        file_menu = self.menubar.addMenu("File")

        self.settingsmenu = self.menubar.addMenu("Scan Settings")

        act_save = QAction("Save frame…", self)
        act_save.setShortcut("Ctrl+S")
        act_save.triggered.connect(self.save_scan)

        act_clip = QAction("Copy Frame to Clipboard", self)
        act_clip.setShortcut("Ctrl+C")
        act_clip.triggered.connect(self.copy_current_frame_to_clipboard)

        act_debug = QAction("Set Debug Mode", self)
        act_debug.setCheckable(True)
        act_debug.toggled.connect(self._set_debug)

        act_exit = QAction("Exit", self)
        act_exit.setShortcut("Ctrl+Q")
        act_exit.triggered.connect(self.close)

        file_menu.addAction(act_save)
        file_menu.addAction(act_clip)
        file_menu.addSeparator()

        act_dark = QAction("Capture Dark Frame", self)
        act_dark.setToolTip("Scan with beam off to measure ADC baseline offset")
        act_dark.triggered.connect(self.capture_dark_frame)
        file_menu.addAction(act_dark)

        act_clear_dark = QAction("Clear Dark Frame", self)
        act_clear_dark.triggered.connect(self.clear_dark_frame)
        file_menu.addAction(act_clear_dark)

        file_menu.addSeparator()

        self._act_auto_levels = QAction("Auto Levels", self, checkable=True)
        self._act_auto_levels.setChecked(True)
        self._act_auto_levels.setToolTip("Auto-stretch histogram to data percentiles each frame")
        self._act_auto_levels.toggled.connect(self._on_auto_levels_toggled)
        file_menu.addAction(self._act_auto_levels)
        self._auto_levels = True

        file_menu.addSeparator()
        file_menu.addAction(act_debug)
        file_menu.addSeparator()
        file_menu.addAction(act_exit)

        # View menu — scale bar overlay
        view_menu = self.menubar.addMenu("View")
        self._act_overlay = QAction("Show Scale Bar", self, checkable=True)
        self._act_overlay.setChecked(False)
        self._act_overlay.toggled.connect(self._toggle_overlay)
        view_menu.addAction(self._act_overlay)
        view_menu.addSeparator()
        self._cal_menu = view_menu.addMenu("Active Calibration")
        self._refresh_cal_menu()
        act_measure = QAction("Measure Distance (click 2 points)", self, checkable=True)
        act_measure.setChecked(False)
        act_measure.toggled.connect(self._toggle_measure_mode)
        view_menu.addAction(act_measure)
        self._act_measure = act_measure
        view_menu.addSeparator()
        act_overlay_text = QAction("Set Overlay Text…", self)
        act_overlay_text.triggered.connect(self._set_overlay_text_dialog)
        view_menu.addAction(act_overlay_text)
        view_menu.addSeparator()
        # Colormap submenu (moved from Scan Settings)
        graph_colormap_view = view_menu.addMenu("Colormap")
        self.colormap_group = QActionGroup(self)
        self.colormap_group.setExclusive(True)
        self._colormap_actions = []
        for i in plt.colormaps():
            a = QAction(f"{i}", self, checkable=True)
            a.setData(i)
            self.colormap_group.addAction(a)
            graph_colormap_view.addAction(a)
            a.triggered.connect(lambda _=False, v=i: self._set_graph_colormap(v))
            self._colormap_actions.append(a)
            if i == self.colormap:
                self._colormap_actions[-1].setChecked(True)
        self._act_measure = act_measure
        self._measure_pts = []
        self._measure_artists = []
        


        scripts_menu = self.menuBar().addMenu("Scripts")

        # Built-in analysis tools (access live frame directly)
        act_tilt = QAction("Analyze Sample Tilt", self)
        act_tilt.triggered.connect(self._analyze_tilt)
        scripts_menu.addAction(act_tilt)
        scripts_menu.addSeparator()

        self._script_actions = []

        scripts_dir = os.path.abspath("./scripts")

        for name in sorted(os.listdir(scripts_dir)):
            path = os.path.join(scripts_dir, name)
            if not os.path.isfile(path):
                continue
            if name.startswith("."):
                continue

            # Look for MENU_LABEL in the script file for a descriptive name
            menu_label = name
            try:
                with open(path, "r") as sf:
                    for line in sf:
                        stripped = line.strip()
                        if stripped.startswith("MENU_LABEL"):
                            menu_label = stripped.split("=", 1)[1].strip().strip("\"'")
                            break
            except:
                pass

            a = QAction(menu_label, self)
            a.setData(path)                      # store full path
            a.triggered.connect(self._run_script_from_action)
            scripts_menu.addAction(a)
            self._script_actions.append(a)



        tb = self.addToolBar("Devices")
        tb.setMovable(False)

        tb.addWidget(QtWidgets.QLabel("Optics:"))
        self.optics_combo = QtWidgets.QComboBox()
        self.optics_combo.setMinimumWidth(240)
        tb.addWidget(self.optics_combo)

        self.optics_connect = QtWidgets.QToolButton()
        self.optics_connect.setCheckable(True)
        self.optics_connect.toggled.connect(self._on_optics_toggle)
        tb.addWidget(self.optics_connect)

        tb.addSeparator()

        tb.addWidget(QtWidgets.QLabel("Mechanics:"))
        self.mech_combo = QtWidgets.QComboBox()
        self.mech_combo.setMinimumWidth(240)
        tb.addWidget(self.mech_combo)

        self.mech_connect = QtWidgets.QToolButton()
        self.mech_connect.setCheckable(True)
        self.mech_connect.toggled.connect(self._on_mech_toggle)
        tb.addWidget(self.mech_connect)

        tb.addSeparator()

        tb.addWidget(QtWidgets.QLabel("Lasers:"))
        self.lasers_combo = QtWidgets.QComboBox()
        self.lasers_combo.setMinimumWidth(240)
        tb.addWidget(self.lasers_combo)

        self.laser_connect = QtWidgets.QToolButton()
        self.laser_connect.setCheckable(True)
        self.laser_connect.toggled.connect(self._on_laser_toggle)
        tb.addWidget(self.laser_connect)



        tb.addSeparator()

        self.refresh_btn = QtWidgets.QToolButton()
        self.refresh_btn.setText("Refresh Port list")
        self.refresh_btn.clicked.connect(self.refresh_devices)
        tb.addWidget(self.refresh_btn)

        self.status = QtWidgets.QLabel("")
        self.statusBar().addPermanentWidget(self.status)



        # Dwell menu (mutually exclusive radio actions)
        integration_menu = self.settingsmenu.addMenu("Integration Mode")

        self.integration_group = QActionGroup(self)
        self.integration_group.setExclusive(True)

        self._integration_actions = []
        a = QAction("Sum", self, checkable=True)
        a.setData("SUM")
        self.integration_group.addAction(a)
        integration_menu.addAction(a)
        a.triggered.connect(lambda _=False, v="SUM": self._set_integ(v))
        self._integration_actions.append(a)
                    
        a = QAction("Mean", self, checkable=True)
        a.setData("MEAN")
        self.integration_group.addAction(a)
        integration_menu.addAction(a)
        a.triggered.connect(lambda _=False, v="MEAN": self._set_integ(v))
        self._integration_actions.append(a)

        self._integration_actions[1].setChecked(True)


        average_menu = self.settingsmenu.addMenu("Average Frames")
        self.average_group = QActionGroup(self)
        self.average_group.setExclusive(True)
        self._averageframe_actions = []
        for i in self.config["AVERAGE_FRAMES_OPTIONS"]:
            a = QAction(f"Average {i} frames", self, checkable=True)
            a.setData(i)              # store dwell in microseconds
            self.average_group.addAction(a)
            average_menu.addAction(a)
            a.triggered.connect(lambda _=False, v=i: self._set_frame_average(v))
            self._averageframe_actions.append(a)

                
        if self.config["AVERAGE_FRAMES"] not in self.config["AVERAGE_FRAMES_OPTIONS"]:
            a = QAction(f"Average {self.config.get('AVERAGE_FRAMES')} frames", self, checkable=True)
            a.setData(self.config["AVERAGE_FRAMES"])              # store dwell in microseconds
            self.average_group.addAction(a)
            average_menu.addAction(a)
            a.triggered.connect(lambda _=False, v=self.config["AVERAGE_FRAMES"]: self._set_frame_average(v))
            self._averageframe_actions.append(a)
        
        self._averageframe_actions[0].setChecked(True)

        # Dwell menu (mutually exclusive radio actions)
        dwell_menu = self.settingsmenu.addMenu("Dwell")

        self.dwell_group = QActionGroup(self)
        self.dwell_group.setExclusive(True)

        def make_dwell_action(label, value_us):
            a = QAction(label, self, checkable=True)
            a.setData(value_us)              # store dwell in microseconds
            self.dwell_group.addAction(a)
            dwell_menu.addAction(a)
            a.triggered.connect(lambda _=False, v=value_us: self._set_dwell(v)) #fixme
            return a

        self._dwell_actions = []

        #default action suggestes by the driver
        self._dwell_actions.append(make_dwell_action(f"{self.galvo.default_params.get('DWELL')} µs (Default)", self.galvo.default_params["DWELL"]))
        self._dwell_actions[0].setChecked(True)
        
        # create dwell options 1–30 µs
        for us in self.config["DWELL_OPTIONS"]:
            self._dwell_actions.append(make_dwell_action(f"{us} µs", us))
            
            
        # resolution menu
        pixel_pitch_menu  = self.settingsmenu.addMenu("Scan Pixel Pitch")

        self.pixel_pitch_group = QActionGroup(self)
        self.pixel_pitch_group.setExclusive(True)

        self._pitch_actions = []

        def make_pixel_pitch_action(label, pitch_xy):
            a = QAction(label, self, checkable=True)
            a.setData(tuple(pitch_xy))  # (xstep, ystep)
            self.pixel_pitch_group.addAction(a)
            pixel_pitch_menu.addAction(a)
            a.triggered.connect(lambda _=False, v=tuple(pitch_xy): self._set_pitch(v))
            self._pitch_actions.append(a)
            return a

        # build all actions first
        default_pitch = tuple(self.galvo.default_params["PITCH"])
        make_pixel_pitch_action(f"1:{default_pitch[0]}x1:{default_pitch[1]} pixels (default)", default_pitch)

        # ... add other pitch actions here with make_pixel_pitch_action(...)

        # then pick default via sync (forces exclusivity)
        self._sync_pitch_menu(default_pitch)
        
        # create dwell options 1–30 µs

        for (label,pitch) in self.config["PITCH_OPTIONS"]:
            self._pitch_actions.append(make_pixel_pitch_action(f"1:{pitch[0]}x1:{pitch[1]} pixels {label}", pitch))

        # Scan presets: bundle XSIZE, YSIZE, and PITCH together
        preset_menu = self.settingsmenu.addMenu("Scan Presets")
        xsz = int(self.galvo.default_params.get("XSIZE", 5000))
        ysz = int(self.galvo.default_params.get("YSIZE", 5000))
        scan_presets = [
            ("Fast Preview (pitch 20)",  xsz, ysz, (20, 20)),
            ("Medium (pitch 10)",        xsz, ysz, (10, 10)),
            ("Fine (pitch 5)",           xsz, ysz, (5,  5)),
            ("High Res (pitch 2)",       xsz, ysz, (2,  2)),
            ("Max Res (pitch 1)",        xsz, ysz, (1,  1)),
        ]
        for (label, xs, ys, pitch) in scan_presets:
            a = QAction(label, self)
            a.triggered.connect(lambda _=False, xs=xs, ys=ys, p=pitch: self._apply_scan_preset(xs, ys, p))
            preset_menu.addAction(a)

        self.settingsmenu.addSeparator()
        act_jog_steps = QAction("Set Jog Step Sizes…", self)
        act_jog_steps.triggered.connect(self._set_jog_steps_dialog)
        self.settingsmenu.addAction(act_jog_steps)


        central = QtWidgets.QWidget()
        self.setCentralWidget(central)

        # Keyboard shortcuts for mini keyboard (focus knob)
        self._focus_coarse = True
        # Install app-wide event filter to catch keys regardless of focus
        QtWidgets.QApplication.instance().installEventFilter(self)
        # Ensure main window can receive keyboard focus
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setFocus()

        # Mode controls
        self.mode_button_group = QButtonGroup()
        self.mode_single = QtWidgets.QRadioButton("Single mode")
        self.mode_continuous = QtWidgets.QRadioButton("Continuous mode")

        self.scan_button = QtWidgets.QPushButton("Scan now")
        self.cont_toggle = QtWidgets.QPushButton("Continuous")
        self.cont_toggle.setCheckable(True)
        self.abort_button = QtWidgets.QPushButton("Abort")
        self.abort_button.setEnabled(False)

        self.reset_button = QtWidgets.QPushButton("Reset to Default Params")
        self.arm_button = QtWidgets.QPushButton("ARM Lasers")
        self.arm_button.setCheckable(True)
        self.arm_button.setChecked(False)
        self.arm_button.toggled.connect(self.on_arm_toggled)

        form = QtWidgets.QFormLayout()

        scan_group = QtWidgets.QGroupBox("Scan mode")
        mode_layout = QtWidgets.QVBoxLayout(scan_group)

        mode_layout.addWidget(self.mode_single)
        mode_layout.addWidget(self.mode_continuous)

        self.mode_button_group.addButton(self.mode_single, 0)
        self.mode_button_group.addButton(self.mode_continuous, 1)


        btn_layout = QtWidgets.QHBoxLayout()
        btn_layout.addWidget(self.scan_button)
        btn_layout.addWidget(self.cont_toggle)
        btn_layout.addWidget(self.abort_button)

        left_layout = QtWidgets.QVBoxLayout()

        left_layout.addWidget(scan_group)
        left_layout.addLayout(mode_layout)
        left_layout.addLayout(btn_layout)
        left_layout.addWidget(self.reset_button)
        left_layout.addWidget(self.arm_button)
        left_layout.addStretch()



        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(4)

        # header
        layout.addWidget(QLabel("Laser"),   0, 0, alignment=Qt.AlignLeft)
        layout.addWidget(QLabel("Enable"),  0, 1, alignment=Qt.AlignLeft)
        layout.addWidget(QLabel("Current"), 0, 2, alignment=Qt.AlignLeft)

        self.enable_buttons = {}  # ch -> QPushButton
        self.current_labels = {}  # ch -> QLabel
        self.channel_name_labels = {}  # ch -> QLabel (channel name, refreshable)

        for ch in range(1, 5):
            row = ch
            ma_key = f"CH{ch}_MA"
            en_key = f"CH{ch}_EN"
#            lbl_name = QLabel(f"CH{ch}")
            lbl_name = QLabel(self.laser.default_params[f"CH{ch}_LABEL"])
            layout.addWidget(lbl_name, row, 0, alignment=Qt.AlignLeft)
            self.channel_name_labels[ch] = lbl_name

            btn = QPushButton("Off")
            btn.setCheckable(True)
            btn.setChecked(False)
            layout.addWidget(btn, row, 1, alignment=Qt.AlignLeft)

            lbl_ma = QLabel("0.00 mA")

            # connect the button click to a handler, capture ch
            btn.clicked.connect(lambda checked, c=ch: self.on_enable_button_clicked(c, checked))

            layout.addWidget(lbl_ma, row, 2, alignment=Qt.AlignLeft)

            self.enable_buttons[ch] = btn
            self.current_labels[ch] = lbl_ma

            left_layout.addLayout(layout)

            ma = float(self.laser.params.get(ma_key, 0.0))
            en = bool(self.laser.params.get(en_key, 0))
            self.set_laser_current_ma(ch, ma)




        # Center: plot
        self.canvas = MplCanvas()
        self.canvas.ax.set_axis_off()

        self.canvas.ax.set_axis_off()
        self.canvas.ax.set_position([0, 0, 1, 1])          # axes = full figure

        self.canvas.figure.subplots_adjust(
            left=0, right=1, bottom=0, top=1, wspace=0, hspace=0
        )

        # optional: prevent tight_layout from reintroducing padding
        self.canvas.figure.set_tight_layout(False)

        self.canvas.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        self.canvas.setFixedSize(1000, 1000)   # display size
        self.canvas.figure.set_dpi(100)
        self.canvas.figure.set_size_inches(8, 8, forward=True)  # 800x800 at 100 dpi
        self.canvas.draw_idle()

        self.selector = RectangleSelector(
            self.canvas.ax,
            self.on_select_rect,
            button=[1],
            useblit=True,           # fast rubber-band drawing
            interactive=True,       # show/allow resize handles after selection
            drag_from_anywhere=True,
            spancoords="data",    # optional but usually what you want for ROI
            props=dict(
                facecolor="none",
                edgecolor="red",
                linewidth=1,
                linestyle="--",
                alpha=1.0,
            ),
            handle_props=dict(
                marker="s",
                markersize=3,
                markerfacecolor="red",
                markeredgecolor="black",
                alpha=1.0,
            ),
        )
        
        self.attach_roi_context_menu(self.canvas, self.selector)
        
        self._roi_active = False
        self.canvas.mpl_connect("button_press_event", self._on_canvas_click)

        # make sure it's actually enabled
        self.selector.set_active(True)

        # Scale bar overlay (hidden by default)
        self._overlay = ScaleBarOverlay(self.canvas.ax)
        
        # Right: laser and polarization controls
        right_layout = QtWidgets.QVBoxLayout()


        def make_slider():
            s = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            s.setRange(0, 1000)
            s.setValue(500)
            return s

        self.pol1_slider = make_slider()
        self.pol2_slider = make_slider()
        self.lambda2_slider = make_slider()
        self.lambda4_slider = make_slider()

        self.pol1_slider.setRange(self.mech.limits["SERVO1"][0], self.mech.limits["SERVO1"][1])
        self.pol2_slider.setRange(self.mech.limits["SERVO2"][0], self.mech.limits["SERVO2"][1])
        self.lambda2_slider.setRange(self.mech.limits["SERVO3"][0], self.mech.limits["SERVO3"][1])
        self.lambda4_slider.setRange(self.mech.limits["SERVO4"][0], self.mech.limits["SERVO4"][1])
        
        self.pol1_slider.setValue(self.mech.params["SERVO1"])
        self.pol2_slider.setValue(self.mech.params["SERVO2"])
        self.lambda2_slider.setValue(self.mech.params["SERVO3"])
        self.lambda4_slider.setValue(self.mech.params["SERVO4"])


        self.statusbar = self.statusBar()
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFixedWidth(160)
        self.progress.setTextVisible(False)

        self.statusbar.addPermanentWidget(self.progress)

        self.power_label = QtWidgets.QLabel("Power: —")
        self.power_label.setFixedWidth(120)
        self.statusbar.addPermanentWidget(self.power_label)

        self._power_timer = QtCore.QTimer(self)
        self._power_timer.timeout.connect(self._poll_power)
        self._power_timer.start(500)

        # Background thread for laser current feedback (non-blocking)
        self._laser_fb_thread = _LaserFBPoller(self.laser)
        self._laser_fb_thread.updated.connect(self._update_laser_fb_labels)
        self._laser_fb_thread.start()

        def add_labeled_slider(layout, label_text, slider):
            layout.addWidget(QtWidgets.QLabel(label_text))
            layout.addWidget(slider)


        right_layout.addWidget(QtWidgets.QLabel("Polarization / waveplates"))
        add_labeled_slider(right_layout, "pol1", self.pol1_slider)
        add_labeled_slider(right_layout, "pol2", self.pol2_slider)
        add_labeled_slider(right_layout, "λ/2", self.lambda2_slider)
        add_labeled_slider(right_layout, "λ/4", self.lambda4_slider)

        # Modulator (AD9833) controls
        right_layout.addWidget(QtWidgets.QLabel("Modulator (Lock-in)"))

        self.mod_enable = QtWidgets.QCheckBox("Enable Modulation")
        self.mod_enable.setChecked(bool(self.galvo.params.get("MOD_EN", 0)))
        right_layout.addWidget(self.mod_enable)

        mod_freq_row = QtWidgets.QHBoxLayout()
        mod_freq_row.addWidget(QtWidgets.QLabel("Freq (Hz):"))
        self.mod_freq_spin = QtWidgets.QSpinBox()
        self.mod_freq_spin.setRange(0, 1_000_000)
        self.mod_freq_spin.setValue(int(self.galvo.params.get("MOD_FREQ", 4000)))
        self.mod_freq_spin.setSingleStep(100)
        self.mod_freq_spin.setAccelerated(True)
        self.mod_freq_spin.setKeyboardTracking(False)
        mod_freq_row.addWidget(self.mod_freq_spin)
        right_layout.addLayout(mod_freq_row)

        mod_wave_row = QtWidgets.QHBoxLayout()
        mod_wave_row.addWidget(QtWidgets.QLabel("Waveform:"))
        self.mod_wave_combo = QtWidgets.QComboBox()
        self.mod_wave_combo.addItems(["SQUARE1", "SQUARE2", "SINE", "TRIANGLE"])
        cur_wave = self.galvo.params.get("MOD_WAVE", "SQUARE1")
        idx = self.mod_wave_combo.findText(cur_wave)
        if idx >= 0:
            self.mod_wave_combo.setCurrentIndex(idx)
        mod_wave_row.addWidget(self.mod_wave_combo)
        right_layout.addLayout(mod_wave_row)

        # Lock-in dwell sync
        lockin_row = QtWidgets.QHBoxLayout()
        self.lockin_dwell_lock = QtWidgets.QCheckBox("Lock dwell to mod freq")
        self.lockin_dwell_lock.setToolTip(
            "When checked, dwell time is automatically set to an integer\n"
            "number of modulation periods (required for lock-in imaging)")
        lockin_row.addWidget(self.lockin_dwell_lock)
        self.lockin_cycles_spin = QtWidgets.QSpinBox()
        self.lockin_cycles_spin.setRange(1, 100)
        self.lockin_cycles_spin.setValue(4)
        self.lockin_cycles_spin.setPrefix("× ")
        self.lockin_cycles_spin.setSuffix(" cycles")
        self.lockin_cycles_spin.setToolTip("Number of full modulation cycles per pixel")
        lockin_row.addWidget(self.lockin_cycles_spin)
        self.lockin_dwell_label = QtWidgets.QLabel("")
        lockin_row.addWidget(self.lockin_dwell_label)
        right_layout.addLayout(lockin_row)

        # ADC channel selection
        right_layout.addWidget(QtWidgets.QLabel("Scan Channels"))
        chan_mask = int(self.galvo.params.get("SCAN_CHANNELS", 1))
        # Per-board labels; refreshed from the device on connect (_refresh_channel_labels).
        self._chan_labels = dict(CHANNEL_LABELS_DEFAULT)
        self.ch0_check = QtWidgets.QCheckBox(chan_label(self._chan_labels, 0))
        self.ch1_check = QtWidgets.QCheckBox(chan_label(self._chan_labels, 1))
        self.ch2_check = QtWidgets.QCheckBox(chan_label(self._chan_labels, 2))
        self.ch0_check.setChecked(bool(chan_mask & 1))
        self.ch1_check.setChecked(bool(chan_mask & 2))
        self.ch2_check.setChecked(bool(chan_mask & 4))
        right_layout.addWidget(self.ch0_check)
        right_layout.addWidget(self.ch1_check)
        right_layout.addWidget(self.ch2_check)

        # Line settle control
        settle_row = QtWidgets.QHBoxLayout()
        settle_row.addWidget(QtWidgets.QLabel("Line settle:"))
        self.line_settle_spin = QtWidgets.QSpinBox()
        self.line_settle_spin.setRange(1, 128)
        self.line_settle_spin.setValue(70)
        self.line_settle_spin.setToolTip("Dwell periods to wait (no sampling) at start of each scan line — fixes left-edge galvo settling artifact")
        self.line_settle_spin.valueChanged.connect(self._on_line_settle_changed)
        settle_row.addWidget(self.line_settle_spin)
        right_layout.addLayout(settle_row)

        # Display mode
        disp_row = QtWidgets.QHBoxLayout()
        disp_row.addWidget(QtWidgets.QLabel("Display:"))
        self.display_mode = QtWidgets.QComboBox()
        self.display_mode.addItems([chan_label(self._chan_labels, 0), chan_label(self._chan_labels, 1), chan_label(self._chan_labels, 2), "Difference (N - N-1)"])
        disp_row.addWidget(self.display_mode)
        right_layout.addLayout(disp_row)

        self.focus_label2 = QtWidgets.QLabel("Manual Focus")

        self.dial = MultiTurnDial()
        self.focus_pos = QtWidgets.QLabel("Position")
        self.focus_label = QtWidgets.QLabel("0")

        self.jog_up = QtWidgets.QPushButton("Jog UP")
        self.jog_down = QtWidgets.QPushButton("jog Down")

        self.focus_label3 = QtWidgets.QLabel("tilt uniformity")
        self.focus_score = QtWidgets.QLabel("—")


        self.histogram = Histogram(adc_bits=16);
        
        self.dial.valueExtendedChanged.connect(self.focus_label.setNum)
        self.dial.valueExtendedChanged.connect(self.on_dial)

        right_layout.addWidget(self.focus_label2)
        right_layout.addWidget(self.dial)
        right_layout.addWidget(self.focus_pos)
        right_layout.addWidget(self.focus_label)
        right_layout.addWidget(self.jog_up)
        right_layout.addWidget(self.jog_down)
        right_layout.addWidget(self.focus_label3)
        right_layout.addWidget(self.focus_score)
        right_layout.addWidget(self.histogram)

        self.histogram.levelsChanged.connect(self.on_levels_change)

        right_layout.addStretch()

        main_layout = QtWidgets.QHBoxLayout()
        main_layout.addLayout(left_layout, stretch=0)
        main_layout.addWidget(self.canvas, stretch=1)
        main_layout.addLayout(right_layout, stretch=0)

        central.setLayout(main_layout)


    def set_laser_enabled(self, ch: int, enabled: bool):
        """Programmatically set enabled state for channel ch (1..4)."""
        enabled = bool(enabled)

        # cache in params
        if hasattr(self, "laser") and hasattr(self.laser, "params"):
            self.laser.params[f"CH{ch}_EN"] = int(enabled)

        # push to device if connected
        if hasattr(self, "laser") and self.laser.is_connected():
            self.laser.send_cmd(f"LASER:CH{ch}:EN {1 if enabled else 0}", expect_reply=False)

        # update GUI button
        if ch in self.enable_buttons:
            btn = self.enable_buttons[ch]
            btn.blockSignals(True)
            btn.setChecked(enabled)
            btn.setText("On" if enabled else "Off")
            # Clear fault styling immediately on any explicit enable/disable —
            # don't make the user wait 2s for the next FB poll to refresh it.
            if getattr(btn, "_in_fault", False):
                btn.setStyleSheet("")
                btn.setToolTip("")
                btn._in_fault = False
                if hasattr(self, "_fault_announced_for_ch"):
                    self._fault_announced_for_ch.pop(ch, None)
            btn.blockSignals(False)
            
    def refresh_laser_channel_labels(self):
        """Reload channel names and default mA from config file after settings change."""
        from scripts.laser_config import load_config
        cfg = load_config()
        self.laser.default_params.update(cfg)
        for ch in range(1, 5):
            lbl = self.channel_name_labels.get(ch)
            if lbl:
                lbl.setText(cfg.get(f"CH{ch}_LABEL", f"CH{ch}"))

    def _update_laser_fb_labels(self, data: dict):
        """Update main window current labels with measured feedback values and
        surface any open-diode faults the firmware has latched."""
        for ch, info in data.items():
            # Accept both old (float) and new (dict) shapes for safety.
            if isinstance(info, dict):
                ma = info.get("fb")
                fault = bool(info.get("fault", False))
            else:
                ma = info
                fault = False

            lbl = self.current_labels.get(ch)
            if lbl and ma is not None:
                lbl.setText(f"{ma:.1f} mA")

            btn = self.enable_buttons.get(ch)
            if btn is None:
                continue

            if fault:
                # Firmware auto-disabled this channel (open diode detected).
                # Reflect that in the button: un-check, red, obvious call to
                # action. Use blockSignals so we don't fire a fake "click"
                # while programmatically setChecked(False).
                if btn.isChecked() or not getattr(btn, "_in_fault", False):
                    btn.blockSignals(True)
                    btn.setChecked(False)
                    btn.blockSignals(False)
                btn.setText("⚠ FAULT — Re-enable")
                btn.setToolTip(
                    "Firmware detected no current flowing with this channel "
                    "enabled (open diode or disconnected cable) and disabled "
                    "it to protect the laser.\n\n"
                    "Click to re-enable — this will ramp from 0 mA."
                )
                btn.setStyleSheet(
                    "QPushButton { background-color: #a02020; color: white; "
                    "font-weight: bold; border: 1px solid #600; }"
                    "QPushButton:hover { background-color: #c03030; }"
                )
                btn._in_fault = True
                # Also surface on the status bar so a blinking-light type alert
                # is visible even if the user is scrolled away from the laser
                # panel. Don't spam if we've already announced this.
                if not getattr(self, "_fault_announced_for_ch", {}).get(ch):
                    self._set_status(f"⚠ Laser CH{ch}: auto-disabled (open diode)")
                    if not hasattr(self, "_fault_announced_for_ch"):
                        self._fault_announced_for_ch = {}
                    self._fault_announced_for_ch[ch] = True
            else:
                # Healthy: clear fault styling if it was previously set.
                if getattr(btn, "_in_fault", False):
                    btn.setStyleSheet("")
                    btn.setText("On" if btn.isChecked() else "Off")
                    btn.setToolTip("")
                    btn._in_fault = False
                    if hasattr(self, "_fault_announced_for_ch"):
                        self._fault_announced_for_ch.pop(ch, None)

    def set_laser_current_ma(self, ch: int, ma: float):
        # clamp in GUI if you want, or just trust caller
        ma = float(ma)
        self.laser.params[f"CH{ch}_MA"] = ma

        # Send to hardware (no reply expected, it prints "OK")
        self.laser.send_cmd(f"LASER:CH{ch}:MA {ma:.3f}", expect_reply=False)

        # Update label
        lbl = self.current_labels.get(ch)
        if lbl is not None:
            lbl.setText(f"{ma:.2f} mA")
            
    def on_arm_toggled(self, checked: bool):
        # Don’t throw if not connected; just ignore
        if not self.laser.is_connected():
            # force UI back to safe state if needed
            if checked:
                self.arm_button.blockSignals(True)
                self.arm_button.setChecked(False)
                self.arm_button.blockSignals(False)
            return

        if checked:
            # ARM 1: global gate on, but firmware clears EN flags
            self.laser.send_cmd("LASER:ARM 1", expect_reply=False)

            # reflect that: all channels start disabled
            for ch in self.enable_buttons:
                self.set_laser_enabled(ch, False)

            self.arm_button.setText("ARMED")
        else:
            # ARM 0: global gate off, firmware forceOutputsOff()
            self.laser.send_cmd("LASER:ARM 0", expect_reply=False)

            # mirror that in UI
            for ch in self.enable_buttons:
                self.set_laser_enabled(ch, False)

            self.arm_button.setText("ARM Lasers")
            
    def on_levels_change(self, low, high):
        if self.im is None:
            return
        # If user manually dragged histogram, disable auto-levels
        if getattr(self.histogram, '_user_dragged', False):
            self._auto_levels = False
            self._act_auto_levels.setChecked(False)
            self.histogram._user_dragged = False
        self.im.set_clim(vmin=low, vmax=high)
        self.canvas.draw_idle()

    def _on_auto_levels_toggled(self, v):
        self._auto_levels = v
        if v and self.disp_frame is not None:
            self.histogram.set_frame(self.disp_frame, auto=True)

    def attach_roi_context_menu(self, canvas, selector: "RectangleSelector"):
        self._roi_selector = selector  # keep reference

        def on_mpl_button(event):
            # right-click in the axes that owns the selector
            if event.button != 3:
                return
            if event.inaxes != self._roi_selector.ax:
                return

            menu = QtWidgets.QMenu(canvas)

            # "Point galvos here" — only in single mode, only when galvo connected and frame exists
            click_x, click_y = event.xdata, event.ydata
            can_point = (self.mode_single.isChecked() and
                         self.galvo.is_connected() and
                         self.last_w is not None and
                         click_x is not None)
            act_point = menu.addAction("Point galvos here")
            act_point.setEnabled(bool(can_point))
            menu.addSeparator()
            act_enable = menu.addAction("Enable ROI" if not self._roi_selector.active else "Disable ROI")
            act_clear  = menu.addAction("Clear ROI")
            menu.addSeparator()
            act_copy   = menu.addAction("Copy ROI (x0,y0,x1,y1)")
            act_full   = menu.addAction("Set ROI to full frame")

            chosen = menu.exec_(QCursor.pos())
            if chosen is None:
                return

            if chosen == act_point and can_point:
                # Convert image pixel coords to galvo DAC coords
                W, H = int(self.last_w), int(self.last_h)
                xstep = int(self.pitch[0])
                ystep = int(self.pitch[1])
                xcenter = self.galvo.params["XCENTER"]
                ycenter = self.galvo.params["YCENTER"]
                span_x = (W - 1) * xstep
                span_y = (H - 1) * ystep
                base_xmin = xcenter - (span_x // 2)
                base_ymin = ycenter - (span_y // 2)
                gx = int(base_xmin + click_x * xstep)
                gy = int(base_ymin + click_y * ystep)
                gx = max(0, min(65535, gx))
                gy = max(0, min(65535, gy))
                self.galvo.set_xy(gx, gy)
                self._set_status(f"Galvo → ({gx}, {gy})")

            elif chosen == act_enable:
                self._roi_selector.set_active(not self._roi_selector.active)

            elif chosen == act_clear:
                self._clear_roi()

            elif chosen == act_copy:
                try:
                    x0, x1, y0, y1 = self._roi_selector.extents  # note order from mpl
                    txt = f"{x0:.2f},{y0:.2f},{x1:.2f},{y1:.2f}"
                except Exception:
                    txt = ""
                QtWidgets.QApplication.clipboard().setText(txt)

            elif chosen == act_full:
                if self.roi is not None:
                    self.galvo.params["XCENTER"] = self.roi["XCENTER"]
                    self.galvo.params["YCENTER"] = self.roi["YCENTER"]
                    self.galvo.params["XSIZE"] = self.roi["XSIZE"]
                    self.galvo.params["YSIZE"] = self.roi["YSIZE"]
                    self.galvo.params["PITCH"] = self.roi["PITCH"]
                    self.galvo.params["DWELL"] = self.roi["DWELL"]
                    self.pitch = self.roi["PITCH"]
                    self.dwell = self.roi["DWELL"]
                    self.galvo.set_parameters()
                    self._clear_roi()
                    self.start_single_scan()

                canvas.draw_idle()
     # connect once
        self._roi_ctx_cid = canvas.mpl_connect("button_press_event", on_mpl_button)

    def  _set_frame_average(self, framecount):
        self.frame_count = framecount
        if self.worker:
            self.worker.set_average(self.frame_count)

    def _set_graph_colormap(self, colormap):
        self.colormap = colormap
        # Persist to optics.conf
        try:
            import json
            with open("optics.conf") as f: oc = json.load(f)
            oc["GRAPH_COLORMAP"] = colormap
            with open("optics.conf", "w") as f: json.dump(oc, f, indent=2)
        except Exception:
            pass
        if self.im is not None:
            self.im.set_cmap(colormap)
            self.canvas.draw_idle()
        elif self.disp_frame is not None:
            self.im = self.canvas.ax.imshow(
                self.disp_frame,
                origin="lower",
                interpolation="nearest",
                cmap=self.colormap,
                extent=(0, self.last_w, 0, self.last_h),
                aspect="equal"
            )
            self.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Scale bar overlay
    # ------------------------------------------------------------------
    def _toggle_overlay(self, checked: bool):
        if self._overlay:
            self._overlay.set_visible(checked)

    def _set_calibration_dialog(self):
        """Dialog to set or select µm/pixel calibration for the current objective."""
        from PyQt5.QtWidgets import QDialog, QFormLayout, QLineEdit, QDialogButtonBox, QComboBox

        dlg = QDialog(self)
        dlg.setWindowTitle("Set Scale Calibration")
        form = QFormLayout(dlg)

        # Dropdown of saved calibrations
        combo = QComboBox()
        combo.addItem("— new —")
        for name in sorted(self._calibrations.keys()):
            combo.addItem(f"{name}  ({self._calibrations[name]} µm/px)", name)
        # Select current if saved
        for i in range(combo.count()):
            if combo.itemData(i) == self._active_objective:
                combo.setCurrentIndex(i)
                break
        form.addRow("Saved calibrations:", combo)

        obj_edit = QLineEdit(self._active_objective)
        form.addRow("Objective / label:", obj_edit)

        cur = self._calibrations.get(self._active_objective, "")
        um_edit = QLineEdit(str(cur) if cur else "")
        um_edit.setPlaceholderText("e.g. 0.5  (µm per image pixel)")
        form.addRow("µm per pixel:", um_edit)

        # When user picks a saved calibration, fill in the fields
        def _on_combo(idx):
            name = combo.itemData(idx)
            if name:
                obj_edit.setText(name)
                um_edit.setText(str(self._calibrations[name]))
        combo.currentIndexChanged.connect(_on_combo)

        hint = QLabel("Tip: measure edge-to-edge on 250 lpi Ronchi ruling (101.6 µm pitch).\n"
                      "Count pixels between lines, divide 101.6 by that count.")
        hint.setWordWrap(True)
        form.addRow(hint)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)

        if dlg.exec_() != QDialog.Accepted:
            return

        obj_name = obj_edit.text().strip()
        try:
            um_per_px = float(um_edit.text().strip())
        except ValueError:
            QMessageBox.warning(self, "Invalid", "Enter a numeric µm/pixel value.")
            return

        self._calibrations[obj_name] = um_per_px
        self._active_objective = obj_name

        # Persist to optics.conf
        self.config["CALIBRATIONS"] = self._calibrations
        self.config["ACTIVE_OBJECTIVE"] = obj_name
        try:
            import json
            with open("optics.conf", "w") as f:
                json.dump(self.config, f, indent=2)
        except Exception as e:
            QMessageBox.warning(self, "Save failed", str(e))

        # Update overlay
        if self._overlay:
            self._overlay.set_calibration(um_per_px, obj_name)

    def _refresh_cal_menu(self):
        """Rebuild the Active Calibration submenu from stored calibrations."""
        self._cal_menu.clear()
        if not self._calibrations:
            a = QAction("(none — use Measure tool to calibrate)", self)
            a.setEnabled(False)
            self._cal_menu.addAction(a)
            return
        grp = QActionGroup(self)
        grp.setExclusive(True)
        for name in sorted(self._calibrations):
            um = self._calibrations[name]
            a = QAction(f"{name}  ({um:.4f} µm/px)", self, checkable=True)
            a.setChecked(name == self._active_objective)
            a.setData(name)
            a.triggered.connect(lambda checked, n=name: self._select_calibration(n))
            grp.addAction(a)
            self._cal_menu.addAction(a)

    def _select_calibration(self, name: str):
        self._active_objective = name
        self.config["ACTIVE_OBJECTIVE"] = name
        try:
            import json
            with open("optics.conf", "w") as f:
                json.dump(self.config, f, indent=2)
        except Exception:
            pass
        if self._overlay:
            um_per_px = self._calibrations[name]
            self._overlay.set_calibration(um_per_px, name)
        self._set_status(f"Calibration: {name}  ({self._calibrations[name]:.4f} µm/px)")

    def _set_overlay_text_dialog(self):
        from PyQt5.QtWidgets import QInputDialog
        current = getattr(self._overlay, '_overlay_text', 'OpenLSM Laser Face') if self._overlay else 'OpenLSM Laser Face'
        text, ok = QInputDialog.getText(self, "Overlay Text", "Text shown in bottom-right corner:", text=current)
        if ok and self._overlay:
            self._overlay.set_overlay_text(text.strip())

    def _toggle_measure_mode(self, checked: bool):
        if checked:
            self.selector.set_active(False)
            self._measure_pts = []
            self._clear_measure_artists()
            self._set_status("Measure: click first point on image")
        else:
            self.selector.set_active(True)
            self._clear_measure_artists()
            self._set_status("")

    def _clear_measure_artists(self):
        for a in self._measure_artists:
            try:
                a.remove()
            except Exception:
                pass
        self._measure_artists = []
        self.canvas.draw_idle()

    def _handle_measure_click(self, event):
        """Called from _on_canvas_click when measure mode is active."""
        if event.inaxes != self.canvas.ax or event.xdata is None:
            return
        x, y = event.xdata, event.ydata
        self._measure_pts.append((x, y))

        # Draw a crosshair dot at the click point
        dot, = self.canvas.ax.plot(x, y, '+', color='yellow', markersize=12, markeredgewidth=1.5)
        self._measure_artists.append(dot)
        self.canvas.draw_idle()

        if len(self._measure_pts) == 1:
            self._set_status("Measure: click second point")

        elif len(self._measure_pts) == 2:
            x0, y0 = self._measure_pts[0]
            x1, y1 = self._measure_pts[1]
            dist_px = math.hypot(x1 - x0, y1 - y0)

            # Draw line between points
            line, = self.canvas.ax.plot([x0, x1], [y0, y1], '-', color='yellow', linewidth=1.5)
            self._measure_artists.append(line)

            # Build result text
            um_per_px = self._calibrations.get(self._active_objective)
            if um_per_px:
                dist_um = dist_px * um_per_px
                if dist_um >= 1000:
                    dist_str = f"{dist_um/1000:.3f} mm  ({dist_px:.1f} px)"
                else:
                    dist_str = f"{dist_um:.2f} µm  ({dist_px:.1f} px)"
            else:
                dist_str = f"{dist_px:.1f} px  (no calibration)"

            # Label at midpoint
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            txt = self.canvas.ax.text(mx, my, dist_str, color='yellow',
                                      fontsize=10, fontweight='bold',
                                      ha='center', va='bottom',
                                      bbox=dict(facecolor='black', alpha=0.7, pad=2))
            self._measure_artists.append(txt)
            self.canvas.draw_idle()

            self._set_status(f"Distance: {dist_str}  — click to measure again or uncheck Measure")
            self._measure_pts = []  # reset for next measurement

            # Offer to calibrate from this measurement
            if not um_per_px:
                reply = QMessageBox.question(self, "Calibrate from measurement",
                    f"Measured {dist_px:.1f} pixels.\nEnter known physical distance to set calibration?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
                if reply == QMessageBox.Yes:
                    self._calibrate_from_pixels(dist_px)
            else:
                reply = QMessageBox.question(self, "Update calibration",
                    f"Measured {dist_str}.\nEnter known physical distance to update calibration?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
                if reply == QMessageBox.Yes:
                    self._calibrate_from_pixels(dist_px)

    def _calibrate_from_pixels(self, dist_px: float):
        """Ask user for the known physical distance and compute µm/pixel."""
        from PyQt5.QtWidgets import QInputDialog
        text, ok = QInputDialog.getText(self, "Known distance",
            f"Measured {dist_px:.1f} pixels.\n"
            f"Enter known physical distance (e.g. '101.6 um', '0.1016 mm', '101.6'):\n"
            f"(bare number assumed µm)")
        if not ok or not text.strip():
            return
        text = text.strip().replace(',', '.')
        # strip unit suffixes case-insensitively, handle µ and u
        import re as _re
        try:
            m = _re.match(r'^\s*([\d.]+)\s*(mm|um|µm|μm)?\s*$', text, _re.IGNORECASE)
            if not m:
                raise ValueError
            val = float(m.group(1))
            unit = (m.group(2) or '').lower().replace('μ','µ')
            if unit == 'mm':
                known_um = val * 1000
            else:
                known_um = val  # um, µm, or bare number — all treated as µm
        except (ValueError, AttributeError):
            QMessageBox.warning(self, "Invalid", "Could not parse distance. Enter a number, e.g. 101.6 or 0.1016mm")
            return

        um_per_px = known_um / dist_px

        # Build default label including current pitch so calibrations are pitch-specific
        pitch = self.pitch
        pitch_str = f"{pitch[0]}" if isinstance(pitch, (list, tuple)) else str(pitch)
        base_obj = self._active_objective.split(" @")[0] if self._active_objective else ""
        default_label = f"{base_obj} @{pitch_str}step" if base_obj else f"@{pitch_str}step"

        # Get/confirm objective name
        from PyQt5.QtWidgets import QInputDialog
        obj_name, ok = QInputDialog.getText(self, "Objective label",
            f"Calibration: {um_per_px:.4f} µm/px\nObjective / label:",
            text=default_label)
        if not ok:
            return
        obj_name = obj_name.strip() or "default"

        self._calibrations[obj_name] = um_per_px
        self._active_objective = obj_name
        self.config["CALIBRATIONS"] = self._calibrations
        self.config["ACTIVE_OBJECTIVE"] = obj_name
        try:
            import json
            with open("optics.conf", "w") as f:
                json.dump(self.config, f, indent=2)
        except Exception as e:
            QMessageBox.warning(self, "Save failed", str(e))

        if self._overlay:
            self._overlay.set_calibration(um_per_px, obj_name)
        self._refresh_cal_menu()
        self._set_status(f"Calibration set: {um_per_px:.4f} µm/px  [{obj_name}]")

    def _apply_overlay_calibration(self):
        """Apply stored calibration to overlay (called after image extent changes)."""
        if self._overlay and self._active_objective:
            um_per_px = self._calibrations.get(self._active_objective)
            if um_per_px:
                self._overlay.set_calibration(um_per_px, self._active_objective)

    def _analyze_tilt(self):
        """Analyze sample tilt from current frame sharpness map."""
        if self.disp_frame is None:
            QMessageBox.warning(self, "No frame", "Capture a frame first.")
            return
        import sys, numpy as np
        sys.path.insert(0, os.path.abspath("./scripts"))
        from tilt_analysis import analyze_tilt_frame, tenengrad

        frame = self.disp_frame
        grid = 8
        h, w = frame.shape[:2]
        th, tw = h // grid, w // grid
        scores = np.zeros((grid, grid))
        for row in range(grid):
            for col in range(grid):
                roi = frame[row*th:(row+1)*th, col*tw:(col+1)*tw].astype(np.float32)
                scores[row, col] = tenengrad(roi)

        result = analyze_tilt_frame(frame)

        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Tilt Analysis")
        dlg.resize(700, 520)
        layout = QtWidgets.QVBoxLayout(dlg)

        # Heatmap
        try:
            from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
            from matplotlib.figure import Figure
            fig = Figure(figsize=(5, 3.5), tight_layout=True)
            ax = fig.add_subplot(111)
            im = ax.imshow(scores, cmap='RdYlGn', aspect='auto', interpolation='nearest')
            fig.colorbar(im, ax=ax, label='Sharpness')
            ax.set_title('Sharpness map (green=sharp, red=soft)')
            ax.set_xlabel('X tile'); ax.set_ylabel('Y tile')
            for row in range(grid):
                for col in range(grid):
                    ax.text(col, row, f'{scores[row,col]:.0f}',
                            ha='center', va='center', fontsize=6, color='black')
            canvas = FigureCanvasQTAgg(fig)
            canvas.setFixedHeight(280)
            layout.addWidget(canvas)
        except Exception as e:
            layout.addWidget(QtWidgets.QLabel(f"(heatmap unavailable: {e})"))

        txt = QtWidgets.QPlainTextEdit(result)
        txt.setReadOnly(True)
        txt.setFixedHeight(160)
        txt.setFont(QtWidgets.QApplication.font())
        layout.addWidget(txt)
        btn = QtWidgets.QPushButton("Close")
        btn.clicked.connect(dlg.accept)
        layout.addWidget(btn)
        dlg.exec_()

    def capture_dark_frame(self):
        """Send DARK:AUTO — firmware parks beam, samples all 3 ADC channels, sets offsets."""
        from PyQt5.QtWidgets import QMessageBox
        if not self.galvo.isconnected:
            QMessageBox.warning(self, "Dark Frame", "Galvo not connected.")
            return
        # Don't disarm laser — just let firmware park beam outside optical path.
        # Disarming caused issues: 1064nm detector picks up ambient IR when laser off,
        # giving a higher "dark" reading than actual scanning baseline.
        reply = self.galvo.send_cmd("DARK:AUTO", expect_reply=True)  # returns "DARK:OFFSET ch0 ch1 ch2"

        try:
            parts = (reply or "").strip().split()
            offsets = [int(p) for p in parts[1:4]]
            self._dark_offset = float(offsets[0])
            warn = ""
            if offsets[0] > 400:  # >10% of 12-bit range suggests park position isn't dark
                warn = f"\n\n⚠️  A0 offset {offsets[0]} is high — park position may not be dark.\nConsider adjusting PARK:XY or checking beam path."
            QMessageBox.information(self, "Dark Frame Captured",
                f"Per-channel offsets set in firmware:\n"
                f"  {chan_label(self._chan_labels, 0)}: {offsets[0]} ADC\n"
                f"  {chan_label(self._chan_labels, 1)}: {offsets[1]} ADC\n"
                f"  {chan_label(self._chan_labels, 2)}: {offsets[2]} ADC{warn}")
        except Exception:
            QMessageBox.warning(self, "Dark Frame Failed",
                f"Could not parse reply: {reply!r}\n\nCheck firmware version supports DARK:AUTO.")

    def clear_dark_frame(self):
        self._dark_offset = 0.0
        self._dark_sigma  = 0.0
        if self.galvo.isconnected:
            self.galvo.send_cmd("DARK:OFFSET 0")

    def copy_current_frame_to_clipboard(self):
        buf = self.canvas.buffer_rgba()
        w, h = self.canvas.get_width_height()
        img = QImage(buf, w, h, QImage.Format_RGBA8888)
        QtWidgets.QApplication.clipboard().setImage(img)

    def _set_debug(self, status):
        self.galvo.debug = bool(status)
        self.mech.debug = bool(status)


    def _set_status(self, status):
        self.statusbar.showMessage(status)
        
    def start_capture(self):
        QtCore.QMetaObject.invokeMethod(self.grabber, "start", QtCore.Qt.QueuedConnection)

    @QtCore.pyqtSlot()
    def _show_progress(self):
        if self._progress is None:
            self._progress = ProgressPopup(self, title="Capturing Frame")
            self._progress.cancelled.connect(self.abort_scan)
            self._progress.show()

    @QtCore.pyqtSlot(float)
    def _on_progress(self, p):
        if self._progress is not None:
            self._progress.set_percent(p)
        self.progress.setValue(int(p))

    def _on_frame_done(self):
        """Called when a frame completes — reset progress bar."""
        self.progress.setValue(0)

    def _refresh_channel_labels(self):
        """Re-resolve ADC channel labels for the connected board and update the UI.
        Only label text changes — physical-channel indexing (mask bits, frame keys,
        display index) is identical across boards. Safe if the device doesn't
        support CHAN:NAMES? (falls back to *IDN?-based mapping)."""
        if self.galvo is None:
            return
        idn = getattr(self.galvo, "ident", "") or ""
        names = None
        try:
            r = self.galvo.send_cmd("CHAN:NAMES?", expect_reply=True)
            names = r if isinstance(r, str) else None
        except Exception:
            names = None  # unsupported / timeout -> IDN-based fallback
        self._chan_labels = resolve_channel_labels(idn, names)
        self.ch0_check.setText(chan_label(self._chan_labels, 0))
        self.ch1_check.setText(chan_label(self._chan_labels, 1))
        self.ch2_check.setText(chan_label(self._chan_labels, 2))
        idx = self.display_mode.currentIndex()
        self.display_mode.blockSignals(True)
        self.display_mode.clear()
        self.display_mode.addItems([
            chan_label(self._chan_labels, 0),
            chan_label(self._chan_labels, 1),
            chan_label(self._chan_labels, 2),
            "Difference (N - N-1)",
        ])
        self.display_mode.setCurrentIndex(idx if 0 <= idx < 4 else 0)
        self.display_mode.blockSignals(False)

    def _on_optics_toggle(self, checked):
        if self.galvo is None:
            self._sync_connect_ui()
            self._set_status("Optics device not set")
            return

        if checked:
            dev = self.optics_combo.currentData()
            if dev is None:
                self._sync_connect_ui()
                self._set_status("Optics: no device selected")
                return
            try:
                self.galvo.reconnect(dev)
                # Park beam immediately on connect — safe for biological samples
                self.galvo.send_cmd("PARK")
                self._refresh_channel_labels()  # pick A0/A1/A2 labels for this board
                self._set_status(f"Optics connected: {dev}")
            except Exception as e:
                self._set_status(f"Optics connect error: {e}")
        else:
            try:
                if hasattr(self.galvo, "close"):
                    self.galvo.close()
                self._set_status("Optics disconnected")
            except Exception as e:
                self._set_status(f"Optics disconnect error: {e}")

        self._sync_connect_ui()
        
    def _on_laser_toggle(self, checked):
        if self.laser is None:
            self._sync_connect_ui()
            self._set_status("Lasers device not set")
            return

        if checked:
            dev = self.lasers_combo.currentData()
            if dev is None:
                self._sync_connect_ui()
                self._set_status("Lasers: no device selected")
                return
            try:
                # Pause FB poller during connect to avoid serial contention
                if hasattr(self, '_laser_fb_thread'):
                    self._laser_fb_thread.pause()
                import time; time.sleep(0.5)  # let poller finish any in-flight command
                self.laser.reconnect(dev)
                time.sleep(0.3)  # let device settle after reconnect
                if hasattr(self.laser, "set_parameters"):
                    self.laser.set_parameters()
                if hasattr(self, '_laser_fb_thread'):
                    self._laser_fb_thread.resume()
                self._set_status(f"Lasers connected: {dev}")
            except Exception as e:
                self._set_status(f"Lasers connect error: {e}")
        else:
            try:
                if hasattr(self.laser, "close"):
                    self.laser.close()
                # Disarm and disable all channels on disconnect
                self.arm_button.setChecked(False)
                for ch in range(1, 5):
                    self.set_laser_enabled(ch, False)
                self._set_status("Lasers disconnected")
            except Exception as e:
                self._set_status(f"Lasers disconnect error: {e}")

        self._sync_connect_ui()
        
    def _on_mech_toggle(self, checked):
        if self.mech is None:
            self._sync_connect_ui()
            self._set_status("Mechanics device not set")
            return

        if checked:
            dev = self.mech_combo.currentData()
            if dev is None:
                self._sync_connect_ui()
                self._set_status("Mechanics: no device selected")
                return
            try:
                self.mech.reconnect(dev)
                # Apply saved servo config (labels, limits, defaults)
                try:
                    from scripts.servo_config import apply_config_to_mech
                    apply_config_to_mech(self.mech)
                except Exception:
                    pass
                if hasattr(self.mech, "set_parameters"):
                    self.mech.set_parameters()
                self._set_status(f"Mechanics connected: {dev}")
            except Exception as e:
                self._set_status(f"Mechanics connect error: {e}")
        else:
            try:
                if hasattr(self.mech, "close"):
                    self.mech.close()
                self._set_status("Mechanics disconnected")
            except Exception as e:
                self._set_status(f"Mechanics disconnect error: {e}")

        self._sync_connect_ui()

    def _setup_connections(self):
        self.mode_button_group.idToggled.connect(self._on_scan_mode_changed)
        self.scan_button.clicked.connect(self.start_single_scan)
        self.cont_toggle.toggled.connect(self.toggle_continuous)
        self.abort_button.clicked.connect(self.abort_scan)
        self.reset_button.clicked.connect(self.reset_defaults)

        self.jog_up.clicked.connect(self._on_jog_up)
        self.jog_down.clicked.connect(self._on_jog_down)

        self.pol1_slider.valueChanged.connect(lambda v: self.on_param_slider("SERVO1", v))
        self.pol2_slider.valueChanged.connect(lambda v: self.on_param_slider("SERVO2", v))
        self.lambda2_slider.valueChanged.connect(lambda v: self.on_param_slider("SERVO3", v))
        self.lambda4_slider.valueChanged.connect(lambda v: self.on_param_slider("SERVO4", v))

        self.mod_enable.toggled.connect(self._on_mod_enable)
        self.mod_freq_spin.valueChanged.connect(self._on_mod_freq)
        self.mod_wave_combo.currentTextChanged.connect(self._on_mod_wave)

        self.lockin_dwell_lock.toggled.connect(self._on_lockin_dwell_lock)
        self.lockin_cycles_spin.valueChanged.connect(self._on_lockin_dwell_lock)

        self.ch0_check.toggled.connect(self._on_scan_channels_changed)
        self.ch1_check.toggled.connect(self._on_scan_channels_changed)
        self.ch2_check.toggled.connect(self._on_scan_channels_changed)

        self.display_mode.currentIndexChanged.connect(self._on_display_mode_changed)

        self.roi_select.connect(self.on_roi_selection)
        self.roi_deselect.connect(self.on_roi_deselection)

    def _run_script_from_action(self):
        a = self.sender()
        if a is None:
            return
        path = a.data()
        self._run_script(path)               # your actual handler


    def _run_script(self, path: str):
        path = os.path.abspath(path)
        if not os.path.isfile(path):
            self.statusBar().showMessage(f"Script not found: {path}", 5000)
            return

        # unique module name per script path to avoid collisions
        mod_name = "user_script_" + hex(abs(hash(path)))[2:]
        try:
            spec = importlib.util.spec_from_file_location(mod_name, path)
            if spec is None or spec.loader is None:
                raise RuntimeError("Failed to create import spec")

            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            ctx = ScriptContext(
                app=QtWidgets.QApplication.instance(),
                main_window=self,
                config=getattr(self, "config", {}),
                devices={
                    "galvo": getattr(self, "galvo", None),
                    "mech": getattr(self, "mech", None),
                    "laser": getattr(self, "laser", None),
                },
            )

            # contract: script defines run(ctx) -> QWidget/QDialog (or None)
            if not hasattr(mod, "run"):
                raise RuntimeError("Script must define: run(ctx)")

            w = mod.run(ctx)

            # non-blocking GUI: show(), never exec_()
            if isinstance(w, QtWidgets.QDialog):
                w.setModal(False)
                w.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)
                # Refresh laser channel labels when any dialog closes (catches laser_config)
                if hasattr(self, 'refresh_laser_channel_labels'):
                    w.finished.connect(lambda _: self.refresh_laser_channel_labels())
                w.show()
            elif isinstance(w, QtWidgets.QWidget):
                w.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)
                w.show()
            elif w is None:
                pass
            else:
                raise RuntimeError("run(ctx) must return QWidget/QDialog or None")

            # keep references so dialogs/windows don’t get GC’d
            if not hasattr(self, "_open_script_windows"):
                self._open_script_windows = []
            if isinstance(w, QtWidgets.QWidget):
                self._open_script_windows.append(w)
                w.destroyed.connect(lambda *_: self._open_script_windows.remove(w))

            self.statusBar().showMessage(f"Ran: {os.path.basename(path)}", 2000)

        except Exception:
            tb = traceback.format_exc()
            QtWidgets.QMessageBox.warning(self, "Script Crashed",
                f"The script has crashed:\n\n{os.path.basename(path)}\n\n{tb[-500:]}")
            self.statusBar().showMessage("Script crashed (see dialog)", 5000)

    def _set_integ(self, integ_mode):
        self.integ_mode = integ_mode
        self.galvo.params["INTEGRATION_MODE"] = integ_mode
        self.galvo.set_parameters()
        
    def _set_dwell(self, dwell):
        self.dwell = dwell
        if self.worker:
            if self.roi is not None:
                self.roi["DWELL"] = dwell
            self.worker.set_dwell(dwell)


    def _set_pitch(self, pitch_xy):
        self.pitch = pitch_xy
        self.galvo.params["PITCH"] = pitch_xy
        if self.worker:
            self.worker.set_pitch(pitch_xy)

    def _apply_scan_preset(self, xsize, ysize, pitch_xy):
        """Apply a scan preset: set XSIZE, YSIZE, and PITCH together."""
        self.galvo.params["XSIZE"] = xsize
        self.galvo.params["YSIZE"] = ysize
        self._set_pitch(pitch_xy)
        self._sync_pitch_menu(pitch_xy)
        self.galvo.set_parameters()
        self._set_status(f"Preset: {xsize}×{ysize} area, pitch {pitch_xy[0]}")
        self._restart_continuous_if_running()

    def _restart_continuous_if_running(self):
        """If continuous scan is running, stop it and restart with current params."""
        if self.mode_continuous.isChecked() and self.cont_toggle.isChecked():
            self.cont_toggle.setChecked(False)   # stops worker
            QtCore.QTimer.singleShot(300, lambda: self.cont_toggle.setChecked(True))  # restart after brief pause



    def refresh_devices(self):
        o_prev = self.optics_combo.currentData()
        m_prev = self.mech_combo.currentData()

        self._fill_combo(self.optics_combo, self.list_optics_devices(), o_prev)
        self._fill_combo(self.mech_combo, self.list_mechanics_devices(), m_prev)
        self._fill_combo(self.lasers_combo, self.list_laser_devices(), m_prev)

        self._sync_connect_ui()

    def _sync_connect_ui(self):
        # Optics
        oc = bool(self.galvo and self.galvo.is_connected())
        self.optics_connect.blockSignals(True)
        self.optics_connect.setChecked(oc)
        self.optics_connect.blockSignals(False)
        self.optics_connect.setText("Connected" if oc else "Connect")
        self.optics_combo.setEnabled(not oc)

        # Mechanics
        mc = bool(self.mech and self.mech.is_connected())
        self.mech_connect.blockSignals(True)
        self.mech_connect.setChecked(mc)
        self.mech_connect.blockSignals(False)
        self.mech_connect.setText("Connected" if mc else "Connect")
        self.mech_combo.setEnabled(not mc)

        # laser
        lc = bool(self.laser and self.laser.is_connected())
        self.laser_connect.blockSignals(True)
        self.laser_connect.setChecked(lc)
        self.laser_connect.blockSignals(False)
        self.laser_connect.setText("Connected" if lc else "Connect")
        self.lasers_combo.setEnabled(not lc)

    def _fill_combo(self, combo, items, prev_data):
        combo.blockSignals(True)
        combo.clear()
        for label, data in items:
            combo.addItem(label, userData=data)
        if prev_data is not None:
            for i in range(combo.count()):
                if combo.itemData(i) == prev_data:
                    combo.setCurrentIndex(i)
                    break
        combo.blockSignals(False)

    # ---- enumeration (replace with your existing ports()) ----
    def list_laser_devices(self):
        if self.laser is None:
            return [("No devices", None)]
        ports = self.laser.ports()
        if not ports:
            return [("No devices", None)]
        out = []
        for p in ports:
            dev = p.device
            idn = getattr(p, 'idn', None)
            import re
            m = re.search(r'\(([^)]+)\)', idn or '')
            version = f" [{m.group(1)}]" if m else ""
            out.append((f"{dev}{version}", dev))
        return out


    def list_optics_devices(self):
        if self.galvo is None:
            return [("No devices", None)]
        ports = self.galvo.ports()
        if not ports:
            return [("No devices", None)]
        out = []
        for p in ports:
            dev = p.device
            idn = getattr(p, 'idn', None)
            # Extract parenthesized version info from IDN e.g. "Galvo Optics 1.0 (dark-offset)"
            import re
            m = re.search(r'\(([^)]+)\)', idn or '')
            version = f" [{m.group(1)}]" if m else ""
            out.append((f"{dev}{version}", dev))
        return out

    def list_mechanics_devices(self):
        if self.mech is None:
            return [("No devices", None)]
        if hasattr(self.mech, "ports"):
            ports = self.mech.ports()
        elif self.galvo is not None:
            ports = self.galvo.ports()
        else:
            ports = []
        if not ports:
            return [("No devices", None)]
        out = []
        for p in ports:
            dev = p.device
            idn = getattr(p, 'idn', None)
            import re
            m = re.search(r'\(([^)]+)\)', idn or '')
            version = f" [{m.group(1)}]" if m else ""
            out.append((f"{dev}{version}", dev))
        return out

    # ----- Scan parameter updates -----
    def on_scan_param_changed(self, _value):
        if self.galvo.is_connected() == False:
            return
        self.param_update_timer.start(150)

    def _push_scan_params_debounced(self):
        if self.galvo.is_connected() == False:
            return
        try:
            self.apply_parameters()
        except Exception as e:
            self._set_status(f"Param update error: {e}")


    def apply_parameters(self):
        if self.galvo.is_connected() == False:
            self._set_status("No serial port connected")
            return
    #		self.galvo.params["XSTEP"] =  self.pitch[0]
    #		self.galvo.params["YSTEP"] =  self.pitch[1]
        self.galvo.params["PITCH"] = self.pitch
        self.galvo.params["DWELL"] =  self.dwell
        self.galvo.params["INTEGRATION_MODE"] = self.integ_mode
        self.galvo.set_parameters()

    def _on_jog_up(self):
        if self.mech and self.mech.is_connected():
            try:
                self.mech.params["FOCUS"] = self.mech.params.get("FOCUS", 0) + self.config["DIAL_JOG_DIST"]
                self.mech.set_parameters()
                self.dial.jogExtended(+self.config["DIAL_JOG_DIST"])
            except Exception as e:
                self._set_status(f"Jog error: {e}")
        else:
            self.dial.jogExtended(+self.config["DIAL_JOG_DIST"])

    def _on_jog_down(self):
        if self.mech and self.mech.is_connected():
            try:
                self.mech.params["FOCUS"] = self.mech.params.get("FOCUS", 0) - self.config["DIAL_JOG_DIST"]
                self.mech.set_parameters()
                self.dial.jogExtended(-self.config["DIAL_JOG_DIST"])
            except Exception as e:
                self._set_status(f"Jog error: {e}")
        else:
            self.dial.jogExtended(-self.config["DIAL_JOG_DIST"])

    def _set_jog_steps_dialog(self):
        from PyQt5.QtWidgets import QDialog, QFormLayout, QSpinBox, QDialogButtonBox
        dlg = QDialog(self)
        dlg.setWindowTitle("Jog Step Sizes")
        form = QFormLayout(dlg)
        fine_spin = QSpinBox(); fine_spin.setRange(1, 1000); fine_spin.setValue(self.config.get("DIAL_JOG_FINE", 1))
        coarse_spin = QSpinBox(); coarse_spin.setRange(1, 10000); coarse_spin.setValue(self.config.get("DIAL_JOG_COARSE", 10))
        form.addRow("Fine steps per tick:", fine_spin)
        form.addRow("Coarse steps per tick:", coarse_spin)
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(dlg.accept); btns.rejected.connect(dlg.reject)
        form.addRow(btns)
        if dlg.exec_() != QDialog.Accepted:
            return
        self.config["DIAL_JOG_FINE"] = fine_spin.value()
        self.config["DIAL_JOG_COARSE"] = coarse_spin.value()
        # Update current dist to match current mode
        if self._focus_coarse:
            self.config["DIAL_JOG_DIST"] = coarse_spin.value()
        else:
            self.config["DIAL_JOG_DIST"] = fine_spin.value()
        # Persist to optics.conf
        try:
            import json
            with open("optics.conf") as f: oc = json.load(f)
            oc["DIAL_JOG_FINE"] = fine_spin.value()
            oc["DIAL_JOG_COARSE"] = coarse_spin.value()
            with open("optics.conf", "w") as f: json.dump(oc, f, indent=2)
        except Exception as e:
            QMessageBox.warning(self, "Save failed", str(e))

    def _toggle_focus_step(self):
        fine = self.config.get("DIAL_JOG_FINE", 1)
        coarse = self.config.get("DIAL_JOG_COARSE", 10)
        if self._focus_coarse:
            self.config["DIAL_JOG_DIST"] = fine
            self._focus_coarse = False
            self._set_status(f"Focus: FINE ({fine} step{'s' if fine != 1 else ''})")
        else:
            self.config["DIAL_JOG_DIST"] = coarse
            self._focus_coarse = True
            self._set_status(f"Focus: COARSE ({coarse} steps)")

    def _kb_single_scan(self):
        self._set_status("Keyboard: single scan triggered")
        self.start_single_scan()

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.KeyPress:
            key = event.key()
            mod = event.modifiers()
            if key == QtCore.Qt.Key_BracketRight:
                self._on_jog_up(); return True
            elif key == QtCore.Qt.Key_BracketLeft:
                self._on_jog_down(); return True
            elif key == QtCore.Qt.Key_Backslash or key == QtCore.Qt.Key_Slash:
                self._toggle_focus_step(); return True
            elif key == QtCore.Qt.Key_G and (mod & QtCore.Qt.ControlModifier or mod & QtCore.Qt.MetaModifier):
                self._set_status("Ctrl+G"); return True
            elif key == QtCore.Qt.Key_H and (mod & QtCore.Qt.ControlModifier or mod & QtCore.Qt.MetaModifier):
                self._kb_single_scan(); return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event):
        key = event.key()
        mod = event.modifiers()
        if key == QtCore.Qt.Key_BracketRight:
            self._on_jog_up()
        elif key == QtCore.Qt.Key_BracketLeft:
            self._on_jog_down()
        elif key == QtCore.Qt.Key_Slash:
            self._toggle_focus_step()
        elif key == QtCore.Qt.Key_F and mod & QtCore.Qt.ControlModifier:
            self._kb_single_scan()
        elif key == QtCore.Qt.Key_G and mod & QtCore.Qt.ControlModifier:
            self._set_status("Ctrl+G")
        elif key == QtCore.Qt.Key_H and mod & QtCore.Qt.ControlModifier:
            self._set_status("Ctrl+H")
        else:
            super().keyPressEvent(event)

    def reset_defaults(self):
        self.galvo.reset_default_params()
        self.laser.reset_default_params()
        self.mech.reset_default_params()
        self.galvo.set_parameters()
        self.mech.set_parameters()
        self.laser.set_parameters()
        self.roi = None

        if self.worker is not None:
            self.worker.stop()

        if self.galvo.is_connected() == False:
            self._set_status("Defaults set (no serial)")
            return
        try:
            self.apply_parameters()
            self._set_status("Defaults applied")
        except Exception as e:
            self._set_status(f"Error applying defaults: {e}")

        self.start_single_scan();

    # ----- Abort -----
    def abort_scan(self):
        if self.galvo.is_connected():
            self.galvo.abort()

        if self.worker is not None:
            self.worker.stop()
        self.abort_button.setEnabled(False)
        self._set_status("Abort requested")

    # ----- Single scan -----
    def start_single_scan(self):
        if self.galvo.is_connected() == False:
            self._set_status("No serial port connected")
            return
            
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(2000)
            
        self.apply_parameters()

        self._set_status("Single scan: running")
        self.abort_button.setEnabled(True)

        callback_list = {"incrementalReady":self.on_incremental_frame,
                            "frameReady":self.on_full_frame,
                            "roiReady":self.on_roi_frame,
                            "error":self.on_worker_error,
                            "progressbar_start":self._show_progress,
                            "finished":self.on_worker_finished_single,
                            "progressbar_progress":self._on_progress,
                            "roi":self.roi,
                            "roi_target":self.roi_box_px,
                            "pitch":self.pitch,
                            "dwell":self.dwell,
                            "average_count":self.frame_count
                            }
                            
        self.capture_single_with_callbacks(callback_list)

    def capture_single_with_callbacks(self, cb):
        self.worker = FrameGrabber(self.galvo, mode="single", args=())

        if cb["incrementalReady"] is not None:
            self.worker.incrementalReady.connect(cb["incrementalReady"])
        if cb["frameReady"] is not None:
            self.worker.frameReady.connect(cb["frameReady"])
        if cb["error"] is not None:
            self.worker.error.connect(cb["error"])
        if cb["finished"] is not None:
            self.worker.finished.connect(cb["finished"])
    #		self.worker.finished.connect(self._on_done, QtCore.Qt.QueuedConnection)
        if cb["progressbar_start"] is not None:
            self.worker.want_ui.connect(cb["progressbar_start"], QtCore.Qt.QueuedConnection)
        if cb["progressbar_progress"] is not None:
            self.worker.progress.connect(cb["progressbar_progress"], QtCore.Qt.QueuedConnection)
        if cb["roiReady"] is not None:
            self.worker.roiReady.connect(cb["roiReady"])
        if cb["roi"] is not None:
            self.worker.set_roi(cb["roi"],cb["roi_target"])
        if cb["pitch"] is not None:
            self.worker.set_pitch(cb["pitch"])
        if cb["dwell"] is not None:
            self.worker.set_dwell(cb["dwell"])
        if cb["average_count"] is not None:
            self.worker.set_average(cb["average_count"])
        self.worker.start()


    def on_worker_finished_single(self):
        self.worker = None
        self.abort_button.setEnabled(False)
        self._set_status("Idle")
        if self._progress is not None:
            self._progress.set_complete()
            self._progress = None


    # ----- Continuous mode -----
    def _on_scan_mode_changed(self, mode_id, checked):
        if not checked:
            return
        # mode_id is 0..3 depending on which is active
        print("scan mode =", mode_id)
        if mode_id == 0:#single
            if self.worker is not None:
                self.worker.stop()
            if self.cont_toggle.isChecked():
                self.cont_toggle.setChecked(False)
            self.scan_button.setEnabled(True)
            self.cont_toggle.setEnabled(False)
            
            if self.galvo.is_connected():
                self.galvo.beam_align_mode("OFF")
            self._set_status("Single mode")

            
        elif mode_id == 1:#continuous
            if self.worker is not None:
                self.worker.stop()
            self.scan_button.setEnabled(False)
            self.cont_toggle.setEnabled(True)
            if self.galvo.is_connected():
                self.galvo.beam_align_mode("OFF")
            self._set_status("Continuous mode")

        elif mode_id == 2:#fixed — removed, kept for button group compatibility
            pass

    def toggle_continuous(self, checked: bool):
        if not self.mode_continuous.isChecked():
            self.cont_toggle.blockSignals(True)
            self.cont_toggle.setChecked(False)
            self.cont_toggle.blockSignals(False)
            return

        if self.galvo.is_connected() == False:
            self._set_status("No serial port connected")
            self.cont_toggle.blockSignals(True)
            self.cont_toggle.setChecked(False)
            self.cont_toggle.blockSignals(False)
            return

        if checked:
            if self.worker is not None:
                self.cont_toggle.setChecked(False)
                return

            self.apply_parameters()
            self._set_status("Continuous: running")
            self.abort_button.setEnabled(True)
            
            self.worker = FrameGrabber(self.galvo, mode="continuous",args=())
            self.worker.frameReady.connect(self.on_full_frame)
            self.worker.roiReady.connect(self.on_roi_frame)
            self.worker.incrementalReady.connect(self.on_incremental_frame)
            self.worker.error.connect(self.on_worker_error)
            self.worker.finished.connect(self.on_worker_finished_continuous)
            if self.roi:
                self.worker.set_roi(self.roi,self.roi_box_px)
            self.worker.set_average(self.frame_count)
            self.worker.start()
        else:
            if self.worker is not None:
                self.worker.stop()

            self._set_status("Stopping continuous...")

    def on_worker_finished_continuous(self):
        self.worker = None
        self.abort_button.setEnabled(False)
        self._set_status("Idle")
        if self.cont_toggle.isChecked():
            self.cont_toggle.setChecked(False)


    def on_incremental_frame(self, frame, w, h, rows_filled):
        pass


    def on_full_frame(self, frame, w, h):
        self.progress.setValue(0)  # reset progress bar on frame complete
        frame = np.asarray(frame)
        self.last_w = w
        self.last_h = h

        # store multi-channel data if available
        if hasattr(self.galvo, '_last_frames'):
            self._channel_frames = dict(self.galvo._last_frames)
        else:
            self._channel_frames = {0: frame.copy()}

        # compute difference
        prev = getattr(self, '_prev_frame', None)
        self._prev_frame = frame.copy()

        mode = self.display_mode.currentIndex()
        if mode == 3:  # Difference
            if prev is not None and prev.shape == frame.shape:
                diff = frame.astype(np.float32) - prev.astype(np.float32)
                self.disp_frame = diff
            else:
                self.disp_frame = frame.copy()
        elif mode in (0, 1, 2) and mode in self._channel_frames:
            self.disp_frame = self._channel_frames[mode].copy()
        else:
            self.disp_frame = frame.copy()

        # auto-select diverging colormap for difference/lock-in
        if mode in (2, 3):
            if self.colormap not in ("RdBu_r", "seismic", "coolwarm", "bwr"):
                self._pre_lockin_colormap = self.colormap
                self.colormap = "RdBu_r"
        else:
            if hasattr(self, '_pre_lockin_colormap'):
                self.colormap = self._pre_lockin_colormap

        # force imshow to reinit if colormap changed
        if self.im is not None and self.im.get_cmap().name != self.colormap:
            self.im = None

        self.on_frame_ready_autofocus(frame, w, h)
        self._update_image(self.disp_frame, w, h, title_suffix="complete")
        self.histogram.set_frame(self.disp_frame, auto=getattr(self, '_auto_levels', True))

    def _resample_nn(self, src, out_h, out_w):
        # nearest-neighbor resample src -> (out_h, out_w)
        src = np.asarray(src)
        sh, sw = src.shape[:2]
        if sh == out_h and sw == out_w:
            return src
        ys = (np.linspace(0, sh - 1, out_h)).astype(np.int32)
        xs = (np.linspace(0, sw - 1, out_w)).astype(np.int32)
        return src[ys[:, None], xs[None, :]]

    def on_roi_frame(self, roi_frame, roi_w, roi_h, target):
        if getattr(self, "disp_frame", None) is None:
            return
        if not target or len(target) != 4:
            return
        if getattr(self, "roi_box_px", None) is None or not self.roi_box_px:
            return

        ix0, ix1, iy0, iy1 = target
        # clamp in case
        H, W = self.disp_frame.shape[:2]
        ix0 = max(0, min(W, ix0)); ix1 = max(0, min(W, ix1))
        iy0 = max(0, min(H, iy0)); iy1 = max(0, min(H, iy1))
        if ix1 <= ix0 or iy1 <= iy0:
            return

        target_h = iy1 - iy0
        target_w = ix1 - ix0

        roi_frame = np.asarray(roi_frame)
        # normalize incoming shape: allow (roi_h, roi_w) or any 2D
        patch = self._resample_nn(roi_frame, target_h, target_w)

        # splice into display buffer
        self.disp_frame[iy0:iy1, ix0:ix1] = patch
        print(f"[ROI splice] target={target} patch={patch.shape} disp={self.disp_frame.shape}")
        self._update_image(self.disp_frame, self.last_w, self.last_h, title_suffix="ROI")


    def on_frame_ready_autofocus(self, frame, w=None, h=None):
        """
        Frame-ready callback.
        Computes adaptive Tenengrad threshold + score from the incoming frame.
        Stores results on self:
            self.af_threshold
            self.af_score
        """

        if frame is None:
            return

        frame = np.asarray(frame)
        if frame.ndim != 2:
            return  # ignore non-grayscale

        # Initialize storage on first call
        # Compute tilt uniformity from 8x8 sharpness grid
        try:
            h, w = frame.shape[:2]
            grid = 8
            th, tw = h // grid, w // grid
            if th >= 4 and tw >= 4:
                scores = np.zeros((grid, grid))
                for row in range(grid):
                    for col in range(grid):
                        roi = frame[row*th:(row+1)*th, col*tw:(col+1)*tw].astype(np.float32)
                        gx = np.diff(roi, axis=1)
                        gy = np.diff(roi, axis=0)
                        scores[row, col] = float((gx[:-1,:]**2 + gy[:,:-1]**2).mean())
                uniformity = max(0.0, 1.0 - (scores.std() / (scores.mean() + 1e-6)))
                rows_idx, cols_idx = np.mgrid[0:grid, 0:grid]
                A = np.column_stack([cols_idx.ravel(), rows_idx.ravel(), np.ones(grid*grid)])
                res, _, _, _ = np.linalg.lstsq(A, scores.ravel(), rcond=None)
                dx, dy = res[0], res[1]
                total = np.sqrt(dx**2 + dy**2) + 1e-6
                self.focus_score.setText(
                    f"flat: {uniformity*100:.0f}%\n"
                    f"X: {abs(dx)/total*100:.0f}%\n"
                    f"Y: {abs(dy)/total*100:.0f}%"
                )
        except Exception:
            pass


            
    def _update_image(self, frame, w, h, title_suffix=""):
        if frame is None:
            return
        frame = np.asarray(frame)

        if self.im is None:
            self.im = self.canvas.ax.imshow(
                frame,
                origin="lower",
                interpolation="nearest",
                cmap=self.colormap,
                extent=(0, w, 0, h),
                aspect="equal"
            )
        else:
            self.im.set_data(frame)
            self.im.set_extent((0, w, 0, h))

        # symmetric clim for difference/lock-in display
        mode = self.display_mode.currentIndex()
        if mode in (2, 3) and frame.dtype.kind == 'f':
            vmax = max(abs(float(np.nanmin(frame))), abs(float(np.nanmax(frame))), 1.0)
            self.im.set_clim(vmin=-vmax, vmax=vmax)

        self._apply_overlay_calibration()
        self.canvas.draw_idle()



    def _on_canvas_click(self, event):
        if event.button != 1:  # only left-click matters
            return

        # Measure mode takes priority over ROI
        if getattr(self, '_act_measure', None) and self._act_measure.isChecked():
            self._handle_measure_click(event)
            return

        if not self._roi_active:
            return

        # event.inaxes is None if click was outside plot
        if event.inaxes != self.canvas.ax:
            self._clear_roi()
            return

        # If click is inside axes but NOT inside rectangle, clear
        if self.selector.extents is None:
            return

        x0, x1, y0, y1 = self.selector.extents  # in data coords

        x = event.xdata
        y = event.ydata

        if x is None or y is None:
            self._clear_roi()
            return

        if not (x0 <= x <= x1 and y0 <= y <= y1):
            self._clear_roi()



    def _clear_roi(self):
        if self.worker:
            self.worker.clear_roi()
        self._sync_pitch_menu(getattr(self, '_step_before_roi', self.pitch))

        try:
            self._roi_selector.extents = (0, 0, 0, 0)
        except Exception:
            pass
        try:
            if getattr(self._roi_selector, "_selection_artist", None):
                self._roi_selector._selection_artist.set_visible(False)
        except Exception:
            pass
        self.canvas.draw_idle()

        self.roi_deselect.emit()
        self._roi_active = False
        self.roi = None
        self.roi_box_px = ()
            
    def on_select_rect(self, eclick, erelease):
        if self.disp_frame is None or self.last_w is None or self.last_h is None:
            return
        if eclick.xdata is None or erelease.xdata is None:
            return
        if eclick.ydata is None or erelease.ydata is None:
            return

        self._roi_active = True

        x0, y0 = float(eclick.xdata), float(eclick.ydata)
        x1, y1 = float(erelease.xdata), float(erelease.ydata)
        if abs(x1 - x0) < 1 or abs(y1 - y0) < 1:
            return

        W = int(self.last_w)
        H = int(self.last_h)

        # Pixel box in DISPLAY GRID, with EXCLUSIVE upper bounds for slicing
        ix0 = int(math.floor(min(x0, x1)))
        ix1 = int(math.ceil (max(x0, x1)))
        iy0 = int(math.floor(min(y0, y1)))
        iy1 = int(math.ceil (max(y0, y1)))

        # Clamp to [0..W] / [0..H] because ix1/iy1 are exclusive
        ix0 = max(0, min(W, ix0))
        ix1 = max(0, min(W, ix1))
        iy0 = max(0, min(H, iy0))
        iy1 = max(0, min(H, iy1))

        if ix1 <= ix0 or iy1 <= iy0:
            return

        self.roi_box_px = (ix0, ix1, iy0, iy1)

        # Use the ACTUAL rendered frame span, not x_size_spin/y_size_spin.
        # If your device treats "center" as the center pixel of the (W,H) grid:

        xcenter = self.galvo.params["XCENTER"]
        ycenter = self.galvo.params["YCENTER"]
        xstep   = int(self.pitch[0])
        ystep   = int(self.pitch[1])

        # Physical span covered by the displayed grid (W pixels spaced by xstep):
        span_x = (W - 1) * xstep
        span_y = (H - 1) * ystep

        base_xmin = xcenter - (span_x // 2)
        base_ymin = ycenter - (span_y // 2)

        roi_xmin = base_xmin + ix0 * xstep
        roi_xmax = base_xmin + (ix1 - 1) * xstep
        roi_ymin = base_ymin + iy0 * ystep
        roi_ymax = base_ymin + (iy1 - 1) * ystep

        roi_xsize = max(xstep, roi_xmax - roi_xmin + xstep)
        roi_ysize = max(ystep, roi_ymax - roi_ymin + ystep)
        roi_xc    = roi_xmin + roi_xsize // 2
        roi_yc    = roi_ymin + roi_ysize // 2

        self.roi_select.emit(roi_xc, roi_yc, roi_xsize, roi_ysize, self.dwell, self.roi_box_px)
        self.canvas.draw_idle()

        
    def on_roi_deselection(self,):
        self._set_status(
            f"ROI deselect"
        )

    def on_roi_selection(self,cx,cy,w,h,d,box):
        self._set_status(
            f"ROI set Xc={cx} Xs={w} "
            f"Yc={cy} Ys={h}"
        )
        self.roi = {"XCENTER": cx, "YCENTER": cy, "XSIZE": w, "YSIZE": h,"PITCH": self.pitch, "DWELL": d} #fix step
        self._step_before_roi = self.pitch

        if self.worker:
            self.worker.set_roi(self.roi, box)
        self.canvas.draw_idle()

    def on_param_slider(self, name: str, value: int):
        if self.mech.is_connected() is False:
            return
        try:
            self.mech.params[name] = value
            self.mech.set_parameters()
        except Exception as e:
            self._set_status(f"{name} error: {e}")

    def on_dial(self, value: int):
        if self.mech.is_connected() is False:
            return
        try:
            self.mech.params["FOCUS"] = value
            self.mech.set_parameters()
        except Exception as e:
            self._set_status(f"error: {e}")

    def _poll_power(self):
        if not self.galvo.is_connected() or self.worker is not None:
            return
        try:
            val = self.galvo.read_power()
            self.power_label.setText(f"Power: {val}")
        except Exception:
            pass

    def _on_mod_enable(self, checked):
        if not self.galvo.is_connected():
            return
        try:
            self.galvo.set_mod_enabled(checked)
        except Exception as e:
            self._set_status(f"Mod enable error: {e}")

    def _on_mod_freq(self, hz):
        if not self.galvo.is_connected():
            return
        try:
            self.galvo.set_mod_freq(hz)
        except Exception as e:
            self._set_status(f"Mod freq error: {e}")
        if self.lockin_dwell_lock.isChecked():
            self._apply_lockin_dwell()

    def _on_lockin_dwell_lock(self, *args):
        locked = self.lockin_dwell_lock.isChecked()
        # Disable the dwell menu when locked
        for a in self._dwell_actions:
            a.setEnabled(not locked)
        if locked:
            self._apply_lockin_dwell()
        else:
            self.lockin_dwell_label.setText("")

    def _apply_lockin_dwell(self):
        freq = self.mod_freq_spin.value()
        cycles = self.lockin_cycles_spin.value()
        if freq <= 0:
            self.lockin_dwell_label.setText("(freq=0)")
            return
        period_us = 1_000_000.0 / freq
        dwell_us = int(round(period_us * cycles))
        if dwell_us < 1:
            dwell_us = 1
        self._set_dwell(dwell_us)
        self.lockin_dwell_label.setText(f"→ {dwell_us} µs")
        self._set_status(f"Lock-in dwell: {cycles}× {period_us:.1f}µs = {dwell_us} µs")

    def _on_mod_wave(self, wave):
        if not self.galvo.is_connected():
            return
        try:
            self.galvo.set_mod_wave(wave)
        except Exception as e:
            self._set_status(f"Mod wave error: {e}")

    def _on_line_settle_changed(self, value: int):
        if self.galvo.is_connected():
            try:
                self.galvo.set_line_settle(value)
            except Exception as e:
                self._set_status(f"Line settle error: {e}")

    def _on_scan_channels_changed(self):
        mask = 0
        if self.ch0_check.isChecked(): mask |= 1
        if self.ch1_check.isChecked(): mask |= 2
        if self.ch2_check.isChecked(): mask |= 4
        if mask == 0:
            # don't allow zero channels, force A0 back on
            self.ch0_check.blockSignals(True)
            self.ch0_check.setChecked(True)
            self.ch0_check.blockSignals(False)
            mask = 1
        self.galvo.params["SCAN_CHANNELS"] = mask
        if self.galvo.is_connected():
            try:
                self.galvo.set_scan_channels(mask)
            except Exception as e:
                self._set_status(f"Scan channel error: {e}")

    def _on_display_mode_changed(self, idx):
        if self.disp_frame is None or not self.last_w or not self.last_h:
            return
        channels = getattr(self, '_channel_frames', {})
        prev = getattr(self, '_prev_frame', None)

        if idx == 3 and prev is not None:
            primary = channels.get(0, self.disp_frame)
            if prev.shape == primary.shape:
                self.disp_frame = primary.astype(np.float32) - prev.astype(np.float32)
        elif idx in channels:
            self.disp_frame = channels[idx].copy()

        if idx in (2, 3):
            if self.colormap not in ("RdBu_r", "seismic", "coolwarm", "bwr"):
                self._pre_lockin_colormap = self.colormap
                self.colormap = "RdBu_r"
        else:
            if hasattr(self, '_pre_lockin_colormap'):
                self.colormap = self._pre_lockin_colormap

        if self.im is not None and self.im.get_cmap().name != self.colormap:
            self.im = None
        self._update_image(self.disp_frame, self.last_w, self.last_h)
        self.histogram.set_frame(self.disp_frame)

    def on_enable_button_clicked(self, ch: int, checked: bool):
        # If not armed, don’t allow enabling; snap back to Off
        if not self.arm_button.isChecked():
            self.set_laser_enabled(ch, False)
            return
        
        # Normal path: ARM is already 1, just toggle that channel
        self.set_laser_enabled(ch, checked)

    # ----- Save scan -----
    def save_scan(self):
        if self.disp_frame is None:
            self._set_status("No frame to save")
            return

        # merge params
        meta = dict(self.galvo.params)
        meta.update(self.mech.params)
        #merge status
        if self.mech.is_connected():
            meta.update(self.mech.get_status().to_dict())

        capture_dir = self.config["CAPTURE_OUTPUT_DIR"]
        os.makedirs(capture_dir, exist_ok=True)

        from datetime import datetime
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_path = os.path.join(capture_dir, f"scan_{ts}.png")

        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save current scan",
            default_path,
            "PNG image (*.png);;NumPy array (*.npy);;All Files (*)",
        )
        if not path:
            return

        try:
            root, ext = os.path.splitext(path)
            ext = ext.lower() or ".png"
            if not path.lower().endswith(ext):
                path = root + ext
            vmin, vmax = self.histogram.levels() if ext != ".npy" else (None, None)
            cmap = self.colormap if ext != ".npy" else None

            overlay_visible = (self._overlay is not None and
                               self._act_overlay.isChecked() and
                               ext != ".npy")

            if overlay_visible:
                # Save the figure directly so the scale bar is included
                self.canvas.figure.savefig(path, dpi=150, bbox_inches='tight',
                                           facecolor='black')
                self._set_status(f"Saved {path} (with scale bar)")
            else:
                save_scan(self.disp_frame, path, meta, vmin=vmin, vmax=vmax, colormap=cmap)
                self._set_status(f"Saved {path} (metadata embedded)")

        except Exception as e:
            self._set_status(f"Save error: {e}")
    # ----- Error and shutdown -----
    def on_worker_error(self, msg: str):
        self._set_status(f"Error: {msg}")
        print(msg)
        
    def _sync_pitch_menu(self, pitch_xy):
        pitch_xy = tuple(pitch_xy)
        for a in self.pixel_pitch_group.actions():
            a.blockSignals(True)
            a.setChecked(False)
            a.blockSignals(False)
        for a in self.pixel_pitch_group.actions():
            if tuple(a.data()) == pitch_xy:
                a.blockSignals(True)
                a.setChecked(True)
                a.blockSignals(False)
                break
                
    def closeEvent(self, event):
        # Offer to save current servo positions as defaults
        if self.mech.is_connected():
            reply = QtWidgets.QMessageBox.question(
                self, "Save servo positions",
                "Save current servo positions as defaults?",
                QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.No,
            )
            if reply == QtWidgets.QMessageBox.StandardButton.Yes:
                try:
                    import json
                    conf_path = getattr(self.mech, "config_file", "mech.conf")
                    with open(conf_path, "w") as f:
                        json.dump(self.mech.params, f)
                except Exception as e:
                    QtWidgets.QMessageBox.warning(self, "Save failed", str(e))

        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(3000)  # wait up to 3s for thread to finish
        if self.galvo.is_connected():
            self.galvo.abort()
            try:
                self.galvo.send_cmd("DDS:OFF", expect_reply=False)
            except:
                pass
            self.galvo.close()
        if self.mech.is_connected():
            self.mech.close()
        if self.laser.is_connected():
            try:
                # Disable all channels and disarm before closing
                for ch in range(1, 5):
                    self.laser.send_cmd(f"LASER:CH{ch}:EN 0", expect_reply=False)
                self.laser.send_cmd("LASER:ARM 0", expect_reply=False)
            except:
                pass
            self.laser.close()
        event.accept()


# ----------------- Entry point -----------------
def main():
    app = QtWidgets.QApplication(sys.argv)
    win = MicroscopeViewer()
    win.resize(1400, 800)
    win.show()

    # Install global exception hook AFTER startup so init errors propagate normally
    def _global_exception_hook(exc_type, exc_value, exc_tb):
        tb_str = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        QtWidgets.QMessageBox.warning(None, "Script Crashed",
            f"A script has crashed:\n\n{tb_str[-500:]}")
    sys.excepthook = _global_exception_hook

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
