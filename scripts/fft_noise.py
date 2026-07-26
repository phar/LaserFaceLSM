#!/usr/bin/env python3
"""
fft_noise.py — Characterize raster-scan noise. Blunt verdict, not astrology.

MENU_LABEL = "FFT Noise Analysis"

Decomposes noise into three transforms:
  * 2D FFT(frame - mean)          - spatial periodic pickup / aliasing
  * FFT(row_means)                - row-to-row offset (horizontal banding)
  * FFT(col_means)                - col-to-col offset (vertical banding / streaking)

With multi-frame capture, also separates:
  * Temporal noise  (per-pixel std across frames)  — averages as 1/sqrt(N)
  * Fixed-pattern   (spatial std of the mean frame) — never averages
  * Consecutive-frame-diff noise / sqrt(2) vs temporal std — flags low-freq
    drift between frames if they disagree.

Emits a verdict string + a JSON-style summary dict via the status text.

Standalone:
    python3 fft_noise.py frame.npy              # single frame
    python3 fft_noise.py stack.npz              # dict with 'frames' key, or the first array
    python3 fft_noise.py f1.npy f2.npy f3.npy   # multi
"""

MENU_LABEL = "FFT Noise Analysis"

import sys
import os
import json
import numpy as np

from PyQt5 import QtCore, QtWidgets

from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavigationToolbar,
)
from matplotlib.figure import Figure


# ============================================================================
# Pure-numpy analysis. No Qt, no matplotlib. Runnable in isolation.
# ============================================================================

_WINDOWS = {
    "none":      lambda n: np.ones(n, dtype=np.float32),
    "hann":      lambda n: np.hanning(n).astype(np.float32),
    "hamming":   lambda n: np.hamming(n).astype(np.float32),
    "blackman":  lambda n: np.blackman(n).astype(np.float32),
}


def _as_2d_float(frame: np.ndarray) -> np.ndarray:
    a = np.asarray(frame)
    if a.ndim == 3:
        a = a[..., 0]
    return a.astype(np.float32, copy=False)


def _radial_average(img2d: np.ndarray) -> np.ndarray:
    h, w = img2d.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    y, x = np.indices(img2d.shape)
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(np.int32)
    max_r = min(h, w) // 2
    mask = r <= max_r
    tbin = np.bincount(r[mask].ravel(), weights=img2d[mask].ravel())
    nr = np.maximum(np.bincount(r[mask].ravel()), 1)
    return tbin / nr


def _find_peaks_2d(mag_shifted: np.ndarray, n: int, dc_radius: int = 3):
    """Top-N peaks in a centered magnitude spectrum, excl. DC disc."""
    h, w = mag_shifted.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    y, x = np.indices(mag_shifted.shape)
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    work = mag_shifted.copy()
    work[r < dc_radius] = -np.inf
    suppress_r = max(2, min(h, w) // 64)
    peaks = []
    for _ in range(n):
        idx = int(np.argmax(work))
        if not np.isfinite(work.flat[idx]):
            break
        py, px = np.unravel_index(idx, work.shape)
        mag = float(work[py, px])
        fy = (py - cy) / h
        fx = (px - cx) / w
        freq = float(np.hypot(fy, fx))
        period = (1.0 / freq) if freq > 0 else float("inf")
        peaks.append({
            "axis": "2d",
            "fx_cpp": float(fx), "fy_cpp": float(fy),
            "freq_cpp": freq, "period_px": period,
            "magnitude": mag,
            "row": int(py), "col": int(px),
        })
        rr = np.sqrt((x - px) ** 2 + (y - py) ** 2)
        work[rr < suppress_r] = -np.inf
        mpx = (w - 1) - px
        mpy = (h - 1) - py
        rr2 = np.sqrt((x - mpx) ** 2 + (y - mpy) ** 2)
        work[rr2 < suppress_r] = -np.inf
    return peaks


def _find_peaks_1d(psd: np.ndarray, axis_label: str, n: int, dc_skip: int = 2,
                   sample_period_s: float = None):
    """Top-N peaks in a one-sided 1D PSD. Returns list of dicts with
    axis, bin, freq_cpp, period_px, relative_db, freq_hz (if sample_period_s)."""
    if psd.size <= dc_skip + 1:
        return []
    work = psd.astype(np.float64).copy()
    work[:dc_skip] = -np.inf
    median = float(np.median(psd[dc_skip:])) if psd.size > dc_skip else 1e-12
    median = max(median, 1e-12)

    peaks = []
    suppress = max(1, psd.size // 64)
    N_bins = 2 * (psd.size - 1)   # matches original time-domain length
    for _ in range(n):
        idx = int(np.argmax(work))
        if not np.isfinite(work[idx]):
            break
        mag = float(work[idx])
        freq_cpp = idx / N_bins if N_bins > 0 else 0.0     # cycles per sample
        period_samp = (1.0 / freq_cpp) if freq_cpp > 0 else float("inf")
        rel_db = 10.0 * np.log10(mag / median) if mag > 0 else -np.inf
        peak = {
            "axis": axis_label,
            "bin": int(idx),
            "freq_cpp": float(freq_cpp),
            "period_px": float(period_samp),    # "px" is just samples here
            "magnitude": mag,
            "relative_db": float(rel_db),
        }
        if sample_period_s is not None and sample_period_s > 0:
            # One "sample" in this sequence spans sample_period_s seconds.
            peak["freq_hz"] = float(freq_cpp / sample_period_s)
            peak["period_s"] = (1.0 / peak["freq_hz"]) if peak["freq_hz"] > 0 else float("inf")
        peaks.append(peak)
        lo = max(0, idx - suppress)
        hi = min(psd.size, idx + suppress + 1)
        work[lo:hi] = -np.inf
    return peaks


def _windowed_1d_psd(sequence: np.ndarray, window: str) -> np.ndarray:
    """One-sided PSD of a 1D sequence, DC-subtracted, windowed."""
    x = np.asarray(sequence, dtype=np.float64) - np.mean(sequence)
    win = _WINDOWS.get(window, _WINDOWS["hann"])(x.size)
    win /= np.sqrt(np.mean(win ** 2)) if np.any(win) else 1.0
    X = np.fft.rfft(x * win)
    return (X.real ** 2 + X.imag ** 2)


def _row_time_s(w: int, dwell_s: float, flyback_s: float = 0.0) -> float:
    """Seconds per row: W pixels × dwell + flyback overhead."""
    return float(w) * float(dwell_s) + float(flyback_s)


def analyze_single(frame: np.ndarray, *, window: str = "hann",
                   dc_subtract: bool = True, n_peaks: int = 5,
                   scan_params: dict = None) -> dict:
    """
    Single-frame analysis.

    scan_params (optional) converts FFT bins to physical frequencies:
      dwell_s:    seconds per pixel along the fast (x) axis
      flyback_s:  seconds of row overhead (galvo flyback), default 0
      px_um_x / px_um_y:  pixel size in micrometers (optional, for µm FFT labels)
    """
    img = _as_2d_float(frame)
    h, w = img.shape

    # Physical time per fast-axis sample and per slow-axis sample (one row).
    dwell_s   = (scan_params or {}).get("dwell_s")
    flyback_s = (scan_params or {}).get("flyback_s", 0.0)
    row_time_s = _row_time_s(w, dwell_s, flyback_s) if dwell_s else None

    # --- 2D FFT ---
    work = img - img.mean() if dc_subtract else img.copy()
    wy = _WINDOWS.get(window, _WINDOWS["hann"])(h)
    wx = _WINDOWS.get(window, _WINDOWS["hann"])(w)
    win2d = np.outer(wy, wx).astype(np.float32)
    win2d /= np.sqrt((win2d ** 2).mean()) if np.any(win2d) else 1.0
    F = np.fft.fftshift(np.fft.fft2(work * win2d))
    psd_2d = (F.real ** 2 + F.imag ** 2).astype(np.float32)
    mag_2d = np.sqrt(psd_2d)
    spec_2d_log = np.log10(mag_2d + 1.0)

    # --- Row-mean / col-mean 1D FFTs ---
    row_means = img.mean(axis=1)   # length h  — one value per row (sample spacing = row_time_s)
    col_means = img.mean(axis=0)   # length w  — one value per col (sample spacing = dwell_s if phase-locked)
    row_mean_psd = _windowed_1d_psd(row_means, window)
    col_mean_psd = _windowed_1d_psd(col_means, window)

    # --- Radial PSD ---
    radial = _radial_average(psd_2d)

    # --- Peaks with physical Hz when we have dwell/row_time ---
    peaks_2d = _find_peaks_2d(mag_2d, n_peaks)
    if dwell_s:
        for p in peaks_2d:
            # The same temporal noise at f_Hz shows up at:
            #   fast-axis: period_px_x × dwell_s per cycle  → f_fast_hz
            #   slow-axis: period_px_y × row_time_s per cycle → f_slow_hz
            fx = p["fx_cpp"]; fy = p["fy_cpp"]
            p["fast_axis_hz"] = float(abs(fx) / dwell_s) if dwell_s > 0 else None
            p["slow_axis_hz"] = float(abs(fy) / row_time_s) if row_time_s > 0 else None

    peaks_row = _find_peaks_1d(row_mean_psd, "row_mean", n_peaks,
                               sample_period_s=row_time_s)
    peaks_col = _find_peaks_1d(col_mean_psd, "col_mean", n_peaks,
                               sample_period_s=dwell_s)

    # --- Stats ---
    total_var = float(img.var()) + 1e-12
    row_mean_var = float(np.var(row_means))
    col_mean_var = float(np.var(col_means))

    stats = {
        "mean":   float(img.mean()),
        "std":    float(img.std()),
        "min":    float(img.min()),
        "max":    float(img.max()),
        "median": float(np.median(img)),
        "rms_noise_adu": float(img.std()),
        "row_banding_ratio": row_mean_var / total_var,
        "col_banding_ratio": col_mean_var / total_var,
    }
    if dwell_s:
        stats["dwell_us"] = dwell_s * 1e6
        stats["row_time_ms"] = row_time_s * 1e3
        stats["row_rate_hz"] = 1.0 / row_time_s if row_time_s > 0 else None
        stats["frame_rate_hz"] = 1.0 / (h * row_time_s) if (h * row_time_s) > 0 else None

    return {
        "shape": (h, w),
        "spectrum_2d_log": spec_2d_log,
        "row_mean_psd": row_mean_psd,
        "col_mean_psd": col_mean_psd,
        "radial_psd":  radial,
        "peaks_2d":    peaks_2d,
        "peaks_row":   peaks_row,
        "peaks_col":   peaks_col,
        "stats":       stats,
        "scan_params": scan_params,
    }


def analyze_stack(frames, *, window: str = "hann",
                  dc_subtract: bool = True, n_peaks: int = 5,
                  scan_params: dict = None) -> dict:
    """Multi-frame analysis. frames: list of 2D arrays, all same shape."""
    if len(frames) == 0:
        raise ValueError("analyze_stack got empty list")

    stack = np.stack([_as_2d_float(f) for f in frames], axis=0)  # (N, H, W)
    N = stack.shape[0]

    temporal_std_map = stack.std(axis=0, ddof=1 if N > 1 else 0).astype(np.float32)
    temporal_std_rms = float(np.sqrt(np.mean(temporal_std_map ** 2)))

    mean_frame = stack.mean(axis=0)
    fixed_pattern_rms = float(np.std(mean_frame))

    single = analyze_single(mean_frame, window=window,
                            dc_subtract=dc_subtract, n_peaks=n_peaks,
                            scan_params=scan_params)

    diff_rms_over_sqrt2 = None
    if N >= 2:
        diffs = np.diff(stack, axis=0)
        diff_stds = diffs.reshape(N - 1, -1).std(axis=1)
        diff_rms_over_sqrt2 = float(diff_stds.mean() / np.sqrt(2.0))

    ideal_noise_in_mean = temporal_std_rms / np.sqrt(max(N, 1))
    residual_in_mean = fixed_pattern_rms
    averaging_efficiency = (ideal_noise_in_mean / residual_in_mean) if residual_in_mean > 0 else float("inf")

    multi = {
        "N": int(N),
        "temporal_std_rms":     temporal_std_rms,
        "fixed_pattern_rms":    fixed_pattern_rms,
        "diff_rms_over_sqrt2":  diff_rms_over_sqrt2,
        "averaging_efficiency": float(averaging_efficiency),
        "ideal_noise_in_mean":  float(ideal_noise_in_mean),
        "temporal_std_map":     temporal_std_map,
        "mean_frame":           mean_frame,
    }
    single["multi"] = multi
    return single


def _mains_match(freq_hz: float, tolerance: float = 0.08) -> str:
    """Return a short tag if freq_hz is near a common pickup line. Tolerance
    is fractional (0.08 = ±8%)."""
    if freq_hz is None or not np.isfinite(freq_hz) or freq_hz <= 0:
        return ""
    for name, f in (("60 Hz", 60.0), ("120 Hz", 120.0), ("180 Hz", 180.0),
                    ("50 Hz", 50.0), ("100 Hz", 100.0), ("150 Hz", 150.0)):
        if abs(freq_hz - f) / f < tolerance:
            return name
    return ""


def classify_noise(result: dict) -> str:
    """Return a blunt verdict string based on analyze output."""
    s = result["stats"]
    row_ratio = s.get("row_banding_ratio", 0.0)
    col_ratio = s.get("col_banding_ratio", 0.0)

    verdicts = []

    # Banding direction
    if row_ratio > 0.05 and row_ratio > 3 * col_ratio:
        verdicts.append(f"Row-to-row banding dominates (row ratio {row_ratio:.2f} "
                        f"vs col {col_ratio:.2f}) — line-correlated offset "
                        f"or timing noise.")
    elif col_ratio > 0.05 and col_ratio > 3 * row_ratio:
        verdicts.append(f"Col-to-col banding dominates (col ratio {col_ratio:.2f} "
                        f"vs row {row_ratio:.2f}) — slow-axis drift or "
                        f"column-offset structure.")
    elif row_ratio > 0.05 and col_ratio > 0.05:
        verdicts.append(f"Both row ({row_ratio:.2f}) and column ({col_ratio:.2f}) "
                        f"banding present.")

    # Strong 1D peaks (>15 dB above median) — call out mains if matched
    top_row = max((p["relative_db"] for p in result["peaks_row"]), default=-np.inf)
    top_col = max((p["relative_db"] for p in result["peaks_col"]), default=-np.inf)
    if top_row > 15:
        rp = result["peaks_row"][0]
        hz = rp.get("freq_hz")
        mains = _mains_match(hz) if hz else ""
        hz_txt = f" = {hz:.1f} Hz" if hz else ""
        mains_txt = f"  ⚠ matches {mains} pickup" if mains else ""
        verdicts.append(f"Strong row-mean peak: period≈{rp['period_px']:.1f} rows "
                        f"({rp['relative_db']:.1f} dB){hz_txt}{mains_txt}.")
    if top_col > 15:
        cp = result["peaks_col"][0]
        hz = cp.get("freq_hz")
        mains = _mains_match(hz) if hz else ""
        hz_txt = f" = {hz:.1f} Hz" if hz else ""
        mains_txt = f"  ⚠ matches {mains} pickup" if mains else ""
        verdicts.append(f"Strong col-mean peak: period≈{cp['period_px']:.1f} cols "
                        f"({cp['relative_db']:.1f} dB){hz_txt}{mains_txt}.")

    # 2D peak consistency check: temporal noise at f_Hz should produce
    # consistent fast_axis_hz and slow_axis_hz readings.
    for p in result["peaks_2d"][:2]:
        ff = p.get("fast_axis_hz")
        fs = p.get("slow_axis_hz")
        if ff and fs and ff > 0 and fs > 0:
            mains = _mains_match(ff) or _mains_match(fs)
            if mains and abs(ff - fs) / max(ff, fs) < 0.15:
                verdicts.append(f"2D peak consistent with {mains} temporal pickup "
                                f"(fast-axis {ff:.0f} Hz, slow-axis {fs:.0f} Hz).")

    # Multi-frame hints
    m = result.get("multi")
    if m:
        eff = m["averaging_efficiency"]
        tstd = m["temporal_std_rms"]
        fpn = m["fixed_pattern_rms"]
        if eff < 0.5:
            verdicts.append(f"Averaging not reducing noise like 1/sqrt(N) "
                            f"(efficiency {eff:.2f}). Deterministic or correlated "
                            f"noise floor remains — look at fixed-pattern or "
                            f"frame-locked pickup.")
        elif eff < 0.9:
            verdicts.append(f"Partial averaging gain (efficiency {eff:.2f}) — "
                            f"mixed random + fixed-pattern.")
        if fpn > tstd:
            verdicts.append(f"Fixed-pattern RMS ({fpn:.2f}) > temporal RMS "
                            f"({tstd:.2f}) — offset/gain calibration or dark-frame "
                            f"subtraction would help more than averaging.")
        d = m["diff_rms_over_sqrt2"]
        if d is not None and tstd > 0:
            ratio = d / tstd
            if ratio > 1.3:
                verdicts.append(f"Consecutive-diff RMS/sqrt(2) = {d:.2f} vs temporal "
                                f"std {tstd:.2f} (ratio {ratio:.2f}). "
                                f"Low-frequency drift between frames.")

    if not verdicts:
        verdicts.append("Dominant random temporal noise. No strong banding or "
                        "periodic pickup detected.")
    return " ".join(verdicts)


def summary_dict(result: dict) -> dict:
    """Blunt JSON-style summary, per the other agent's suggestion."""
    s = result["stats"]
    all_peaks = (
        [{"axis": "row_mean", "bin": p["bin"], "relative_db": round(p["relative_db"], 2)}
            for p in result["peaks_row"]]
        + [{"axis": "col_mean", "bin": p["bin"], "relative_db": round(p["relative_db"], 2)}
            for p in result["peaks_col"]]
        + [{"axis": "2d", "x_bin": p["col"], "y_bin": p["row"],
            "relative_db": round(10 * np.log10(max(p["magnitude"], 1e-12) /
                                               max(np.median([q["magnitude"] for q in result["peaks_2d"]] or [1e-12]), 1e-12)), 2)}
            for p in result["peaks_2d"]]
    )
    all_peaks.sort(key=lambda p: -p.get("relative_db", -999))

    out = {
        "rms_noise_adu":       round(s["rms_noise_adu"], 3),
        "row_banding_ratio":   round(s["row_banding_ratio"], 4),
        "column_banding_ratio": round(s["col_banding_ratio"], 4),
        "dominant_fft_peaks":  all_peaks[:5],
    }
    m = result.get("multi")
    if m:
        out.update({
            "frames_averaged":      m["N"],
            "temporal_noise_rms":   round(m["temporal_std_rms"], 3),
            "fixed_pattern_rms":    round(m["fixed_pattern_rms"], 3),
            "averaging_efficiency": round(m["averaging_efficiency"], 3),
            "diff_rms_over_sqrt2":  (round(m["diff_rms_over_sqrt2"], 3)
                                     if m["diff_rms_over_sqrt2"] is not None else None),
        })
    out["likely_noise_type"] = classify_noise(result)
    return out


# ============================================================================
# Qt UI
# ============================================================================

class _CaptureChain(QtCore.QObject):
    """Chains N single captures; emits done(list_of_frames) when complete.

    Defensive against the main window's capture_single_with_callbacks, which
    unconditionally replaces self.worker and doesn't wait() on the previous
    one. We explicitly wait for any running worker before (and after) each
    capture so we never drop a still-running QThread.
    """
    done = QtCore.pyqtSignal(list)
    error = QtCore.pyqtSignal(str)
    progress = QtCore.pyqtSignal(int, int)  # i, total

    def __init__(self, parent_window, n, parent=None):
        super().__init__(parent)    # parented to dialog → tied to its lifetime
        self.parent_window = parent_window
        self.n = int(n)
        self.frames = []
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def start(self):
        self._next()

    def _wait_for_idle(self, timeout_ms=5000):
        """Block briefly for any existing worker to finish."""
        w = getattr(self.parent_window, "worker", None)
        if w is None:
            return
        try:
            if hasattr(w, "isRunning") and w.isRunning():
                # Don't stop it — it might be someone else's legitimate work.
                # Just wait for it to finish naturally.
                w.wait(timeout_ms)
        except Exception:
            pass

    def _next(self):
        if self._cancelled:
            return
        i = len(self.frames)
        if i >= self.n:
            self.done.emit(self.frames)
            return

        # Make sure no prior worker is still running before we kick a new one.
        self._wait_for_idle()
        if self._cancelled:
            return

        self.progress.emit(i + 1, self.n)
        callback_list = {
            "incrementalReady": None,
            "frameReady": self._on_frame,
            "roiReady": None,
            "error": self._on_err,
            "progressbar_start": getattr(self.parent_window, "_show_progress", None),
            "finished": None,
            "progressbar_progress": getattr(self.parent_window, "_on_progress", None),
            "roi": None,
            "roi_target": None,
            "pitch": None,
            "dwell": None,
            "average_count": None,
        }
        try:
            self.parent_window.capture_single_with_callbacks(callback_list)
        except KeyError as e:
            self.error.emit(f"main app's capture dispatcher is missing key {e}. "
                            f"Restart the GUI if you recently edited plugins.")
        except Exception as e:
            self.error.emit(f"capture_single failed: {e}")

    def _on_frame(self, frame, h, w):
        if self._cancelled:
            return
        try:
            self.frames.append(_as_2d_float(frame))
        except Exception as e:
            self.error.emit(f"frame parse: {e}")
            return
        # Wait for the worker to fully finish before kicking the next capture,
        # otherwise the main window's next self.worker = FrameGrabber(...) will
        # drop a still-running QThread and Qt will abort.
        self._wait_for_idle()
        # Use QTimer.singleShot to return control to the event loop first.
        QtCore.QTimer.singleShot(0, self._next)

    def _on_err(self, msg):
        self.error.emit(str(msg))


class FFTNoiseDialog(QtWidgets.QDialog):
    def __init__(self, ctx):
        super().__init__(ctx.main_window if ctx else None)
        self.ctx = ctx
        self.parent_window = ctx.main_window if ctx else None

        self.setWindowTitle("FFT Noise Analysis")
        self.resize(1150, 850)

        self._last_frames = None      # list of frames (len >=1)
        self._last_result = None
        self._chain = None
        # Assume DWELL in the params dict is microseconds per pixel.
        # DWELL_OPTIONS goes (1..500) which lines up with typical galvo dwell.
        self._dwell_unit_to_s = 1e-6

        root = QtWidgets.QVBoxLayout(self)

        # -- Top controls (row 1)
        ctrl = QtWidgets.QHBoxLayout()
        root.addLayout(ctrl)

        self.btn_cap1 = QtWidgets.QPushButton("Capture 1")
        self.btn_cap1.clicked.connect(lambda: self._start_capture(1))
        ctrl.addWidget(self.btn_cap1)

        ctrl.addWidget(QtWidgets.QLabel("N:"))
        self.spin_n = QtWidgets.QSpinBox()
        self.spin_n.setRange(2, 100)
        self.spin_n.setValue(10)
        ctrl.addWidget(self.spin_n)

        self.btn_capN = QtWidgets.QPushButton("Capture N")
        self.btn_capN.clicked.connect(lambda: self._start_capture(self.spin_n.value()))
        ctrl.addWidget(self.btn_capN)

        self.btn_reanalyze = QtWidgets.QPushButton("Re-analyze")
        self.btn_reanalyze.clicked.connect(self._analyze_and_draw)
        self.btn_reanalyze.setEnabled(False)
        ctrl.addWidget(self.btn_reanalyze)

        self.btn_load = QtWidgets.QPushButton("Load…")
        self.btn_load.clicked.connect(self.on_load)
        ctrl.addWidget(self.btn_load)

        self.btn_save = QtWidgets.QPushButton("Save stack .npz")
        self.btn_save.clicked.connect(self.on_save)
        self.btn_save.setEnabled(False)
        ctrl.addWidget(self.btn_save)

        ctrl.addSpacing(16)
        ctrl.addWidget(QtWidgets.QLabel("Window:"))
        self.cmb_window = QtWidgets.QComboBox()
        self.cmb_window.addItems(["hann", "hamming", "blackman", "none"])
        self.cmb_window.currentIndexChanged.connect(self._on_opt)
        ctrl.addWidget(self.cmb_window)

        self.chk_dc = QtWidgets.QCheckBox("Subtract DC")
        self.chk_dc.setChecked(True)
        self.chk_dc.stateChanged.connect(self._on_opt)
        ctrl.addWidget(self.chk_dc)

        ctrl.addWidget(QtWidgets.QLabel("Peaks:"))
        self.spin_peaks = QtWidgets.QSpinBox()
        self.spin_peaks.setRange(1, 20)
        self.spin_peaks.setValue(5)
        self.spin_peaks.valueChanged.connect(self._on_opt)
        ctrl.addWidget(self.spin_peaks)

        ctrl.addStretch()
        self.btn_close = QtWidgets.QPushButton("Close")
        self.btn_close.clicked.connect(self.close)
        ctrl.addWidget(self.btn_close)

        # -- Controls row 2: scan params (auto-filled from galvo, overridable)
        pctrl = QtWidgets.QHBoxLayout()
        root.addLayout(pctrl)

        pctrl.addWidget(QtWidgets.QLabel("DWELL (µs):"))
        self.spin_dwell = QtWidgets.QDoubleSpinBox()
        self.spin_dwell.setRange(0.0, 1e6)
        self.spin_dwell.setDecimals(2)
        self.spin_dwell.setSingleStep(1.0)
        self.spin_dwell.setToolTip("Time per pixel on the fast axis. Auto-loaded "
                                   "from galvo params; override if needed.")
        self.spin_dwell.valueChanged.connect(self._on_opt)
        pctrl.addWidget(self.spin_dwell)

        pctrl.addWidget(QtWidgets.QLabel("Flyback (µs):"))
        self.spin_flyback = QtWidgets.QDoubleSpinBox()
        self.spin_flyback.setRange(0.0, 1e6)
        self.spin_flyback.setDecimals(2)
        self.spin_flyback.setValue(0.0)
        self.spin_flyback.setToolTip("Row-to-row overhead (galvo return time). "
                                     "Leave 0 if unknown; adds directly to T_row.")
        self.spin_flyback.valueChanged.connect(self._on_opt)
        pctrl.addWidget(self.spin_flyback)

        self.btn_sync_params = QtWidgets.QPushButton("Sync from galvo")
        self.btn_sync_params.setToolTip("Re-read DWELL from self.galvo.params")
        self.btn_sync_params.clicked.connect(self._sync_scan_params)
        pctrl.addWidget(self.btn_sync_params)

        self.lbl_scaninfo = QtWidgets.QLabel("T_row: —    row rate: —    frame rate: —")
        self.lbl_scaninfo.setStyleSheet("QLabel { color: #9cc; }")
        pctrl.addWidget(self.lbl_scaninfo)
        pctrl.addStretch()

        # -- Verdict banner
        self.lbl_verdict = QtWidgets.QLabel("Verdict: —")
        self.lbl_verdict.setWordWrap(True)
        self.lbl_verdict.setStyleSheet(
            "QLabel { background: #1d1d1d; color: #f0c674; padding: 6px; "
            "border: 1px solid #444; font-weight: bold; }"
        )
        root.addWidget(self.lbl_verdict)

        # -- Plots
        self.fig = Figure(figsize=(10, 6), tight_layout=True)
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, self)
        root.addWidget(self.toolbar)
        root.addWidget(self.canvas, stretch=1)

        self.ax_2d = self.fig.add_subplot(2, 2, 1)
        self.ax_radial = self.fig.add_subplot(2, 2, 2)
        self.ax_row = self.fig.add_subplot(2, 2, 3)
        self.ax_col = self.fig.add_subplot(2, 2, 4)
        self._blank()

        # -- Stats text
        self.txt = QtWidgets.QPlainTextEdit()
        self.txt.setReadOnly(True)
        self.txt.setMaximumHeight(200)
        self.txt.setStyleSheet("font-family: Menlo, Consolas, monospace;")
        root.addWidget(self.txt)

        self._set_status("Ready. Click Capture 1 or Capture N.")
        # Try to auto-pull DWELL from the galvo on startup
        self._sync_scan_params(silent=True)

    # -- scan params
    def _sync_scan_params(self, silent=False):
        """Pull DWELL from self.galvo.params if available."""
        galvo = getattr(self.ctx, "devices", {}).get("galvo") if self.ctx else None
        if galvo is not None and hasattr(galvo, "params"):
            try:
                dw = galvo.params.get("DWELL", None)
                if dw is not None:
                    self.spin_dwell.setValue(float(dw))
                    if not silent:
                        self._set_status(f"Loaded DWELL={dw} µs from galvo.params")
                    self._update_scaninfo()
                    return
            except Exception:
                pass
        if not silent:
            self._set_status("Could not read DWELL from galvo; enter manually.")
        self._update_scaninfo()

    def _current_scan_params(self):
        """Returns scan_params dict or None if DWELL not set."""
        dwell_us = self.spin_dwell.value()
        if dwell_us <= 0:
            return None
        fly_us = self.spin_flyback.value()
        return {
            "dwell_s": dwell_us * self._dwell_unit_to_s,
            "flyback_s": fly_us * self._dwell_unit_to_s,
        }

    def _update_scaninfo(self):
        sp = self._current_scan_params()
        if not sp:
            self.lbl_scaninfo.setText("T_row: —    row rate: —    frame rate: —  "
                                      "(set DWELL for Hz labels)")
            return
        # Use last frame dims if we have them, else a sample 512x512
        if self._last_frames:
            h, w = self._last_frames[0].shape
        else:
            h, w = 512, 512
        t_row = _row_time_s(w, sp["dwell_s"], sp["flyback_s"])
        row_rate = 1.0 / t_row if t_row > 0 else 0
        frame_rate = row_rate / h
        self.lbl_scaninfo.setText(
            f"T_row: {t_row*1e3:.3f} ms  row rate: {row_rate:.1f} Hz  "
            f"frame rate: {frame_rate:.2f} Hz  ({w}×{h})"
        )

    # -- helpers
    def closeEvent(self, ev):
        # Cancel any in-flight capture chain. Don't kill the underlying
        # FrameGrabber (it belongs to the main window); just stop accepting
        # its callbacks and let it finish on its own.
        if self._chain is not None:
            try:
                self._chain.cancel()
            except Exception:
                pass
        # Also give any running worker a moment to finish so we don't leave
        # the main window holding a dying QThread.
        try:
            w = getattr(self.parent_window, "worker", None)
            if w is not None and hasattr(w, "isRunning") and w.isRunning():
                w.wait(2000)
        except Exception:
            pass
        super().closeEvent(ev)

    def _set_status(self, msg):
        self.txt.setPlainText(msg)

    def _blank(self):
        for ax, t in [(self.ax_2d, "2D log|FFT|"),
                      (self.ax_radial, "Radial PSD"),
                      (self.ax_row, "FFT(row means) — row-to-row banding"),
                      (self.ax_col, "FFT(col means) — col-to-col banding")]:
            ax.clear()
            ax.set_title(t, fontsize=10)
        self.canvas.draw_idle()

    def _on_opt(self, *_):
        if self._last_frames is not None:
            self._analyze_and_draw()

    # -- capture
    def _start_capture(self, n):
        if not self.parent_window or not hasattr(self.parent_window, "capture_single_with_callbacks"):
            self._set_status("No main window capture API available.")
            return
        self.btn_cap1.setEnabled(False)
        self.btn_capN.setEnabled(False)
        self._set_status(f"Capturing {n} frame{'s' if n > 1 else ''}…")

        self._chain = _CaptureChain(self.parent_window, n, parent=self)
        self._chain.progress.connect(
            lambda i, t: self._set_status(f"Capturing frame {i}/{t}…"))
        self._chain.error.connect(self._on_capture_error)
        self._chain.done.connect(self._on_capture_done)
        self._chain.start()

    def _on_capture_error(self, msg):
        self.btn_cap1.setEnabled(True)
        self.btn_capN.setEnabled(True)
        self._set_status(f"Capture error: {msg}")

    def _on_capture_done(self, frames):
        self.btn_cap1.setEnabled(True)
        self.btn_capN.setEnabled(True)
        # Tell main window we're done so its bookkeeping stays consistent
        hook = getattr(self.parent_window, "on_worker_finished_single", None)
        if callable(hook):
            try: hook()
            except Exception: pass
        self._last_frames = list(frames)
        self._set_status(f"Captured {len(frames)} frame(s) "
                         f"{frames[0].shape if frames else ''}. Analyzing…")
        self._analyze_and_draw()

    # -- load/save
    def on_load(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load frame(s)", "",
            "NumPy frame or stack (*.npy *.npz)")
        if not path:
            return
        try:
            if path.endswith(".npz"):
                z = np.load(path)
                key = "frames" if "frames" in z.files else z.files[0]
                arr = z[key]
            else:
                arr = np.load(path)
        except Exception as e:
            self._set_status(f"Load failed: {e}")
            return
        if arr.ndim == 2:
            self._last_frames = [_as_2d_float(arr)]
        elif arr.ndim == 3:
            # (N,H,W) stack
            self._last_frames = [_as_2d_float(arr[i]) for i in range(arr.shape[0])]
        else:
            self._set_status(f"Unsupported shape: {arr.shape}")
            return
        self._set_status(f"Loaded {len(self._last_frames)} frame(s) from {path}")
        self._analyze_and_draw()

    def on_save(self):
        if not self._last_frames:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save stack", "frames.npz", "NumPy archives (*.npz)")
        if not path:
            return
        try:
            np.savez_compressed(path, frames=np.stack(self._last_frames))
            self._set_status(f"Saved {path}")
        except Exception as e:
            self._set_status(f"Save failed: {e}")

    # -- analysis + drawing
    def _analyze_and_draw(self):
        if not self._last_frames:
            return
        sp = self._current_scan_params()
        try:
            if len(self._last_frames) == 1:
                result = analyze_single(
                    self._last_frames[0],
                    window=self.cmb_window.currentText(),
                    dc_subtract=self.chk_dc.isChecked(),
                    n_peaks=self.spin_peaks.value(),
                    scan_params=sp)
            else:
                result = analyze_stack(
                    self._last_frames,
                    window=self.cmb_window.currentText(),
                    dc_subtract=self.chk_dc.isChecked(),
                    n_peaks=self.spin_peaks.value(),
                    scan_params=sp)
        except Exception as e:
            self._set_status(f"Analysis failed: {e}")
            return

        self._last_result = result
        self._update_scaninfo()
        self._draw(result)
        self._update_verdict(result)
        self._write_stats(result)
        self.btn_reanalyze.setEnabled(True)
        self.btn_save.setEnabled(True)

    def _draw(self, result):
        sp = result.get("scan_params")
        h, w = result["shape"]
        dwell_s = sp.get("dwell_s") if sp else None
        row_time_s = _row_time_s(w, dwell_s, sp.get("flyback_s", 0.0)) if dwell_s else None

        # 2D log|FFT|
        self.ax_2d.clear()
        spec = result["spectrum_2d_log"]
        self.ax_2d.imshow(spec, origin="lower", cmap="magma", aspect="auto")
        self.ax_2d.set_title("2D log|FFT| (centered)", fontsize=10)
        self.ax_2d.set_xlabel("u (col freq bin)")
        self.ax_2d.set_ylabel("v (row freq bin)")
        for p in result["peaks_2d"]:
            self.ax_2d.plot(p["col"], p["row"], marker="o", mfc="none",
                            mec="cyan", ms=10, mew=1.2)

        # Radial PSD
        self.ax_radial.clear()
        rp = result["radial_psd"]
        if rp.size > 1:
            f = np.arange(rp.size) / max(h, w)
            self.ax_radial.loglog(f[1:], np.maximum(rp[1:], 1e-12))
            self.ax_radial.set_xlabel("radial freq (cycles/pixel)")
            self.ax_radial.set_ylabel("PSD")
            self.ax_radial.grid(True, which="both", alpha=0.3)
        self.ax_radial.set_title("Radial PSD", fontsize=10)

        # Row-mean FFT — x-axis in Hz if we have row_time_s
        self.ax_row.clear()
        rmp = result["row_mean_psd"]
        if rmp.size > 1:
            bins = np.arange(rmp.size)
            if row_time_s:
                # bin k → f_hz = k / (H * T_row)
                f = bins / (h * row_time_s)
                xlabel = "frequency (Hz) — along slow axis"
            else:
                f = bins / (2 * (rmp.size - 1))
                xlabel = "cycles/row (across rows)"
            self.ax_row.semilogy(f, np.maximum(rmp, 1e-12))
            for p in result["peaks_row"][:3]:
                fx = p.get("freq_hz") if row_time_s else p["freq_cpp"]
                self.ax_row.axvline(fx, color="cyan", linestyle="--",
                                    linewidth=0.8, alpha=0.7)
            # Mains reference lines
            if row_time_s:
                for mf, col in [(60, "#ff5555"), (50, "#ff8855"),
                                (120, "#cc3333"), (100, "#cc5533")]:
                    if mf < f.max():
                        self.ax_row.axvline(mf, color=col, linestyle=":",
                                            linewidth=0.7, alpha=0.6,
                                            label=f"{mf} Hz")
                self.ax_row.legend(fontsize=7, loc="upper right")
            self.ax_row.set_xlabel(xlabel)
        self.ax_row.set_title("FFT(row means) — row-to-row banding", fontsize=10)
        self.ax_row.set_ylabel("PSD")
        self.ax_row.grid(True, which="both", alpha=0.3)

        # Col-mean FFT — x-axis in Hz if we have dwell_s
        self.ax_col.clear()
        cmp_ = result["col_mean_psd"]
        if cmp_.size > 1:
            bins = np.arange(cmp_.size)
            if dwell_s:
                f = bins / (w * dwell_s)
                xlabel = "frequency (Hz) — along fast axis"
            else:
                f = bins / (2 * (cmp_.size - 1))
                xlabel = "cycles/col (across cols)"
            self.ax_col.semilogy(f, np.maximum(cmp_, 1e-12))
            for p in result["peaks_col"][:3]:
                fx = p.get("freq_hz") if dwell_s else p["freq_cpp"]
                self.ax_col.axvline(fx, color="cyan", linestyle="--",
                                    linewidth=0.8, alpha=0.7)
            if dwell_s:
                for mf, col in [(60, "#ff5555"), (50, "#ff8855"),
                                (120, "#cc3333"), (100, "#cc5533")]:
                    if mf < f.max():
                        self.ax_col.axvline(mf, color=col, linestyle=":",
                                            linewidth=0.7, alpha=0.6,
                                            label=f"{mf} Hz")
                self.ax_col.legend(fontsize=7, loc="upper right")
            self.ax_col.set_xlabel(xlabel)
        self.ax_col.set_title("FFT(col means) — col-to-col banding", fontsize=10)
        self.ax_col.set_ylabel("PSD")
        self.ax_col.grid(True, which="both", alpha=0.3)

        self.canvas.draw_idle()

    def _update_verdict(self, result):
        v = classify_noise(result)
        self.lbl_verdict.setText(f"Verdict: {v}")

    def _write_stats(self, result):
        s = result["stats"]
        h, w = result["shape"]
        lines = [
            f"Frame:   {w} x {h}",
            f"Mean:    {s['mean']:.2f}    Median: {s['median']:.2f}",
            f"Std:     {s['std']:.3f}    Min: {s['min']:.2f}    Max: {s['max']:.2f}",
            f"Row banding ratio: {s['row_banding_ratio']:.4f}    "
            f"Col banding ratio: {s['col_banding_ratio']:.4f}",
        ]
        if "row_rate_hz" in s:
            lines.append(
                f"Scan: DWELL={s['dwell_us']:.2f} µs  "
                f"T_row={s['row_time_ms']:.3f} ms  "
                f"row rate={s['row_rate_hz']:.1f} Hz  "
                f"frame rate={s['frame_rate_hz']:.2f} Hz"
            )
        m = result.get("multi")
        if m:
            lines.append("")
            lines.append(f"Frames averaged:       {m['N']}")
            lines.append(f"Temporal noise RMS:    {m['temporal_std_rms']:.3f}  "
                         f"(averages as 1/sqrt(N))")
            lines.append(f"Fixed-pattern RMS:     {m['fixed_pattern_rms']:.3f}  "
                         f"(doesn't average)")
            if m['diff_rms_over_sqrt2'] is not None:
                lines.append(f"Diff-RMS / sqrt(2):    {m['diff_rms_over_sqrt2']:.3f}  "
                             f"(should ≈ temporal RMS if purely random)")
            lines.append(f"Averaging efficiency:  {m['averaging_efficiency']:.2f}  "
                         f"(1.0 = ideal sqrt(N); <1 = deterministic floor)")

        lines.append("")
        lines.append("Top peaks:")

        def _fmt_1d(p, unit):
            hz = p.get("freq_hz")
            mains = _mains_match(hz) if hz else ""
            tag = f"  ⚠{mains}" if mains else ""
            hz_txt = f"  {hz:7.1f} Hz" if hz else ""
            return (f"  {p['axis']:9s} bin={p['bin']:4d}  "
                    f"period≈{p['period_px']:7.2f} {unit}  "
                    f"{p['relative_db']:+6.1f} dB{hz_txt}{tag}")

        shown = 0
        for p in result["peaks_row"]:
            lines.append(_fmt_1d(p, "rows"))
            shown += 1
            if shown >= 3: break
        shown = 0
        for p in result["peaks_col"]:
            lines.append(_fmt_1d(p, "cols"))
            shown += 1
            if shown >= 3: break
        for i, p in enumerate(result["peaks_2d"][:3], 1):
            ff = p.get("fast_axis_hz")
            fs = p.get("slow_axis_hz")
            hz_txt = ""
            if ff is not None and fs is not None:
                mf = _mains_match(ff) or _mains_match(fs)
                tag = f"  ⚠{mf}" if mf else ""
                hz_txt = (f"  fast={ff:.1f} Hz slow={fs:.1f} Hz"
                          f"  consistency={'OK' if (ff and fs and abs(ff-fs)/max(ff,fs) < 0.15) else 'mismatch'}"
                          f"{tag}")
            lines.append(f"  2d {i}       (fx,fy)=({p['fx_cpp']:+.4f},"
                         f"{p['fy_cpp']:+.4f})  |f|={p['freq_cpp']:.4f}  "
                         f"period≈{p['period_px']:.2f} px{hz_txt}")

        lines.append("")
        lines.append("Summary JSON:")
        lines.append(json.dumps(summary_dict(result), indent=2))
        self.txt.setPlainText("\n".join(lines))


# ============================================================================
# Plugin entry
# ============================================================================

def run(ctx):
    return FFTNoiseDialog(ctx)


# ============================================================================
# Standalone
# ============================================================================

def _standalone(argv):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv)

    class _StubCtx:
        main_window = None
        devices = {}
        config = {}

    dlg = FFTNoiseDialog(_StubCtx())
    dlg.btn_cap1.setEnabled(False)
    dlg.btn_capN.setEnabled(False)
    dlg.btn_cap1.setToolTip("No main window in standalone mode")
    dlg.btn_capN.setToolTip("No main window in standalone mode")

    args = [a for a in argv[1:] if os.path.exists(a)]
    frames = []
    for a in args:
        if a.endswith(".npz"):
            z = np.load(a)
            key = "frames" if "frames" in z.files else z.files[0]
            arr = z[key]
            if arr.ndim == 3:
                for i in range(arr.shape[0]):
                    frames.append(_as_2d_float(arr[i]))
            else:
                frames.append(_as_2d_float(arr))
        else:
            arr = np.load(a)
            if arr.ndim == 3:
                for i in range(arr.shape[0]):
                    frames.append(_as_2d_float(arr[i]))
            else:
                frames.append(_as_2d_float(arr))
    if frames:
        dlg._last_frames = frames
        dlg._set_status(f"Loaded {len(frames)} frame(s) from {len(args)} file(s)")
        dlg._analyze_and_draw()

    dlg.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    _standalone(sys.argv)
