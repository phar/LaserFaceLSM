# ./scripts/edf_gui.py
#
# PyQt5 plugin: generate an Enhanced Depth of Focus (EDF) image from a Z-stack.
# UPDATED:
# - No stack.txt
# - Per-slice metadata is embedded in each PNG (key "microscope_meta" by default)
# - Z ordering comes from a metadata field (default "FOCUS")
#
# Dependencies:
#   pip install numpy imageio scikit-image tifffile pillow
# Optional (only if you enable alignment/blend smoothing):
#   pip install scipy
#
# EDF strategy:
#   - Load slices (sorted by Z)
#   - Optional alignment (translation via phase correlation)
#   - Sharpness per slice (|Laplacian|)
#   - Winner-take-all per pixel
#   - Save EDF + optional depth maps (index and Z)

MENU_LABEL = "Z-Stack → EDF Image"

import os
import json
import traceback
from dataclasses import dataclass
from typing import List, Optional, Tuple
from PIL import Image

import numpy as np
from PyQt5 import QtCore, QtWidgets


# ------------------------- slice discovery from per-image metadata -------------------------

@dataclass
class SliceMeta:
    path: str
    z: float


def _read_png_meta_json(png_path: str, meta_key: str) -> dict:
    with Image.open(png_path) as im:
        info = getattr(im, "info", {}) or {}
        raw = info.get(meta_key)
    if raw is None:
        raise KeyError(f"Missing PNG metadata key '{meta_key}'")
    if not isinstance(raw, str):
        raise TypeError(f"Metadata '{meta_key}' is not text")
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise TypeError(f"Metadata '{meta_key}' JSON is not an object")
    return obj


def _extract_z(meta: dict, z_field: str) -> float:
    if z_field in meta:
        return float(meta[z_field])
    for v in meta.values():  # optional 1-level nested fallback
        if isinstance(v, dict) and z_field in v:
            return float(v[z_field])
    raise KeyError(f"Z field '{z_field}' not found in metadata")


def discover_slices_from_dir(
    stack_dir: str,
    meta_key: str,
    z_field: str,
    exts: Tuple[str, ...] = (".png",),
) -> List[SliceMeta]:
    paths = [
        os.path.join(stack_dir, n)
        for n in os.listdir(stack_dir)
        if os.path.isfile(os.path.join(stack_dir, n)) and os.path.splitext(n)[1].lower() in exts
    ]
    if not paths:
        raise RuntimeError(f"No images found in {stack_dir} (exts={exts})")

    metas: List[SliceMeta] = []
    errors: List[str] = []
    for p in sorted(paths):
        try:
            md = _read_png_meta_json(p, meta_key=meta_key)
            z = _extract_z(md, z_field=z_field)
            metas.append(SliceMeta(path=p, z=z))
        except Exception as e:
            errors.append(f"{os.path.basename(p)}: {e}")

    if len(metas) < 2:
        msg = "Found <2 usable slices.\n" + ("\n".join(errors[:40]) if errors else "")
        raise RuntimeError(msg)

    metas.sort(key=lambda s: s.z)
    return metas


def estimate_spacing_from_z(zs: np.ndarray) -> float:
    if zs.size < 2:
        raise ValueError("Need >=2 slices to compute spacing.")
    dz = np.diff(zs)
    dz = dz[np.isfinite(dz)]
    dz = dz[np.abs(dz) > 0]
    if dz.size == 0:
        raise ValueError("Z positions are all identical; cannot compute spacing.")
    return float(np.median(dz))


# ------------------------- EDF core -------------------------

def load_volume(paths_sorted: List[str]) -> np.ndarray:
    import imageio.v3 as iio
    vol = []
    for p in paths_sorted:
        arr = iio.imread(p)
        if arr.ndim == 3:
            arr = arr[..., 0]
        vol.append(arr)
    return np.stack(vol, axis=0)  # (z,y,x)


def _to_float01(im: np.ndarray) -> np.ndarray:
    im = im.astype(np.float32, copy=False)
    mn = float(np.min(im))
    mx = float(np.max(im))
    if mx <= mn:
        return np.zeros_like(im, dtype=np.float32)
    return (im - mn) / (mx - mn)


def align_translation(vol: np.ndarray) -> np.ndarray:
    """
    Align each slice to the first slice using phase correlation (translation only).
    Requires: scikit-image
    """
    from skimage.registration import phase_cross_correlation
    from skimage.transform import warp, AffineTransform

    ref = _to_float01(vol[0])
    out = np.empty_like(vol)
    out[0] = vol[0]
    for i in range(1, vol.shape[0]):
        mov = _to_float01(vol[i])
        shift, _, _ = phase_cross_correlation(ref, mov, upsample_factor=10)
        tform = AffineTransform(translation=(-shift[1], -shift[0]))  # (x,y)
        warped = warp(vol[i].astype(np.float32), tform.inverse, preserve_range=True)
        out[i] = warped.astype(vol.dtype, copy=False)
    return out


def laplacian_sharpness(vol_f: np.ndarray, preblur_sigma: float) -> np.ndarray:
    """
    Sharpness volume via |Laplacian| per slice.
    preblur_sigma: 0 disables preblur.
    """
    from skimage.filters import laplace, gaussian

    sharp = np.empty_like(vol_f, dtype=np.float32)
    for i in range(vol_f.shape[0]):
        im = vol_f[i]
        if preblur_sigma and preblur_sigma > 0:
            im = gaussian(im, sigma=float(preblur_sigma), preserve_range=True)
        lap = laplace(im, ksize=3)
        sharp[i] = np.abs(lap).astype(np.float32, copy=False)
    return sharp


def edf_winner_take_all(
    vol: np.ndarray,
    sharp: np.ndarray,
    blend_radius: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    winners = np.argmax(sharp, axis=0).astype(np.uint16)

    if blend_radius and blend_radius > 0:
        # proxy smoothing; requires scipy
        from scipy.ndimage import median_filter
        winners = median_filter(winners, size=(blend_radius * 2 + 1))

    z, y, x = vol.shape
    flat_w = winners.ravel()
    vflat = vol.reshape(z, -1)
    chosen = vflat[flat_w, np.arange(flat_w.size)]
    edf = chosen.reshape(y, x)
    return edf, winners


def normalize_to_uint16(im: np.ndarray) -> np.ndarray:
    imf = im.astype(np.float32, copy=False)
    mn = float(np.min(imf))
    mx = float(np.max(imf))
    if mx <= mn:
        return np.zeros(im.shape, dtype=np.uint16)
    out = (imf - mn) / (mx - mn)
    return np.clip(out * 65535.0, 0, 65535).astype(np.uint16)


def save_image(path: str, im: np.ndarray):
    import imageio.v3 as iio
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    iio.imwrite(path, im)


# ------------------------- worker -------------------------

class EDFWorker(QtCore.QThread):
    progress = QtCore.pyqtSignal(int, str)
    done = QtCore.pyqtSignal(dict)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, params: dict, parent=None):
        super().__init__(parent)
        self.params = params

    def run(self):
        try:
            stack_dir = self.params["stack_dir"]

            self.progress.emit(0, "Reading per-image metadata")
            metas = discover_slices_from_dir(
                stack_dir=stack_dir,
                meta_key=self.params["meta_key"],
                z_field=self.params["z_field"],
                exts=self.params["exts"],
            )

            zs = np.array([m.z for m in metas], dtype=np.float64)
            dz_est = estimate_spacing_from_z(zs)

            self.progress.emit(10, f"Loading {len(metas)} slices")
            paths = [m.path for m in metas]
            vol = load_volume(paths)

            if self.params["align"]:
                self.progress.emit(25, "Aligning (translation)")
                vol = align_translation(vol)

            self.progress.emit(45, "Computing sharpness")
            vol_f = vol.astype(np.float32, copy=False)
            sharp = laplacian_sharpness(vol_f, preblur_sigma=float(self.params["preblur_sigma"]))

            self.progress.emit(70, "Compositing EDF")
            edf, depth_idx = edf_winner_take_all(
                vol=vol,
                sharp=sharp,
                blend_radius=int(self.params["blend_radius"]),
            )

            depth_z = zs[depth_idx.astype(np.int32)]

            out_edf = self.params["out_edf"]
            out_depth = self.params["out_depth"]
            out_depthz = self.params["out_depthz"]

            if self.params["edf_uint16"]:
                save_image(out_edf, normalize_to_uint16(edf))
            else:
                save_image(out_edf, edf)

            if out_depth:
                save_image(out_depth, depth_idx.astype(np.uint16))
            if out_depthz:
                if self.params["depthz_uint16"]:
                    save_image(out_depthz, normalize_to_uint16(depth_z))
                else:
                    save_image(out_depthz, depth_z.astype(np.float32))

            self.progress.emit(100, "Done")
            self.done.emit({
                "slices": int(len(metas)),
                "z_field": self.params["z_field"],
                "meta_key": self.params["meta_key"],
                "z_range": (float(zs[0]), float(zs[-1])),
                "dz_est": float(dz_est),
                "volume_shape": tuple(int(x) for x in vol.shape),
                "out_edf": out_edf,
                "out_depth": out_depth,
                "out_depthz": out_depthz,
            })
        except Exception:
            self.failed.emit(traceback.format_exc())


# ------------------------- GUI -------------------------

class EDFDialog(QtWidgets.QDialog):
    def __init__(self, ctx):
        super().__init__(ctx.main_window)
        self.ctx = ctx
        self.parent = ctx.main_window
        self.setWindowTitle("Z-Stack → Enhanced Depth of Focus (EDF)")
        self.resize(780, 500)

        root = QtWidgets.QVBoxLayout(self)
        grid = QtWidgets.QGridLayout()
        root.addLayout(grid)

        r = 0
        grid.addWidget(QtWidgets.QLabel("Stack directory"), r, 0)
        self.ed_dir = QtWidgets.QLineEdit()
        self.btn_dir = QtWidgets.QPushButton("Browse…")
        self.btn_dir.clicked.connect(self.on_browse_dir)
        grid.addWidget(self.ed_dir, r, 1)
        grid.addWidget(self.btn_dir, r, 2)

        r += 1
        grid.addWidget(QtWidgets.QLabel("Output EDF image"), r, 0)
        self.ed_out_edf = QtWidgets.QLineEdit()
        self.btn_out_edf = QtWidgets.QPushButton("Save As…")
        self.btn_out_edf.clicked.connect(self.on_save_edf)
        grid.addWidget(self.ed_out_edf, r, 1)
        grid.addWidget(self.btn_out_edf, r, 2)

        r += 1
        self.ck_depth = QtWidgets.QCheckBox("Also save depth maps (index + Z)")
        self.ck_depth.setChecked(True)
        grid.addWidget(self.ck_depth, r, 1, 1, 2)

        r += 1
        grid.addWidget(QtWidgets.QLabel("PNG meta key"), r, 0)
        self.ed_meta_key = QtWidgets.QLineEdit("microscope_meta")
        grid.addWidget(self.ed_meta_key, r, 1, 1, 2)

        r += 1
        grid.addWidget(QtWidgets.QLabel("Z field"), r, 0)
        self.ed_z_field = QtWidgets.QLineEdit("FOCUS")
        grid.addWidget(self.ed_z_field, r, 1, 1, 2)

        # options
        r += 1
        self.ck_align = QtWidgets.QCheckBox("Align slices (translation) [needs scikit-image]")
        self.ck_align.setChecked(False)
        grid.addWidget(self.ck_align, r, 1, 1, 2)

        r += 1
        grid.addWidget(QtWidgets.QLabel("Preblur σ"), r, 0)
        self.sp_preblur = QtWidgets.QDoubleSpinBox()
        self.sp_preblur.setDecimals(3)
        self.sp_preblur.setRange(0.0, 50.0)
        self.sp_preblur.setValue(0.0)
        self.sp_preblur.setToolTip("0 disables. Small values (0.5-1.5) reduce salt noise before Laplacian.")
        grid.addWidget(self.sp_preblur, r, 1, 1, 2)

        r += 1
        grid.addWidget(QtWidgets.QLabel("Blend radius"), r, 0)
        self.sp_blend = QtWidgets.QSpinBox()
        self.sp_blend.setRange(0, 25)
        self.sp_blend.setValue(0)
        self.sp_blend.setToolTip("0 = crisp selection. >0 smooths depth flicker (needs scipy).")
        grid.addWidget(self.sp_blend, r, 1, 1, 2)

        r += 1
        self.ck_edf16 = QtWidgets.QCheckBox("Normalize EDF to uint16")
        self.ck_edf16.setChecked(True)
        grid.addWidget(self.ck_edf16, r, 1, 1, 2)

        r += 1
        self.ck_depthz16 = QtWidgets.QCheckBox("Normalize depth-Z map to uint16")
        self.ck_depthz16.setChecked(True)
        grid.addWidget(self.ck_depthz16, r, 1, 1, 2)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        root.addWidget(self.log, 1)

        btn_row = QtWidgets.QHBoxLayout()
        root.addLayout(btn_row)

        self.btn_scan = QtWidgets.QPushButton("Scan + Estimate dz")
        self.btn_scan.clicked.connect(self.on_scan)
        btn_row.addWidget(self.btn_scan)

        btn_row.addStretch(1)

        self.btn_build = QtWidgets.QPushButton("Build EDF")
        self.btn_build.clicked.connect(self.on_build)
        btn_row.addWidget(self.btn_build)

        self.btn_close = QtWidgets.QPushButton("Close")
        self.btn_close.clicked.connect(self.close)
        btn_row.addWidget(self.btn_close)

        self.worker: Optional[EDFWorker] = None

    def _append(self, s: str):
        self.log.appendPlainText(s)

    def on_browse_dir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Z-stack directory", self.ed_dir.text() or os.getcwd())
        if d:
            self.ed_dir.setText(d)
            if not self.ed_out_edf.text().strip():
                self.ed_out_edf.setText(os.path.join(d, "edf.tif"))

    def on_save_edf(self):
        start = self.ed_dir.text().strip() or os.getcwd()
        p, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save EDF image",
            start,
            "TIFF (*.tif *.tiff);;PNG (*.png);;All Files (*)"
        )
        if p:
            self.ed_out_edf.setText(p)

    def _collect_params(self) -> dict:
        stack_dir = self.ed_dir.text().strip()
        out_edf = self.ed_out_edf.text().strip()

        if not stack_dir:
            raise RuntimeError("Stack directory is empty.")
        if not out_edf:
            raise RuntimeError("Output EDF path is empty.")
        if not os.path.isdir(stack_dir):
            raise RuntimeError(f"Not a directory: {stack_dir}")

        base_dir = os.path.dirname(out_edf) or stack_dir
        base_name, _ = os.path.splitext(os.path.basename(out_edf))

        out_depth = ""
        out_depthz = ""
        if self.ck_depth.isChecked():
            out_depth = os.path.join(base_dir, f"{base_name}_depth_index.tif")
            out_depthz = os.path.join(base_dir, f"{base_name}_depth_z.tif")

        return {
            "stack_dir": stack_dir,
            "out_edf": out_edf,
            "out_depth": out_depth,
            "out_depthz": out_depthz,
            "meta_key": (self.ed_meta_key.text().strip() or "microscope_meta"),
            "z_field": (self.ed_z_field.text().strip() or "FOCUS"),
            "exts": (".png",),
            "align": bool(self.ck_align.isChecked()),
            "preblur_sigma": float(self.sp_preblur.value()),
            "blend_radius": int(self.sp_blend.value()),
            "edf_uint16": bool(self.ck_edf16.isChecked()),
            "depthz_uint16": bool(self.ck_depthz16.isChecked()),
        }

    def on_scan(self):
        try:
            params = self._collect_params()
            metas = discover_slices_from_dir(
                stack_dir=params["stack_dir"],
                meta_key=params["meta_key"],
                z_field=params["z_field"],
                exts=params["exts"],
            )
            zs = np.array([m.z for m in metas], dtype=np.float64)
            dz = estimate_spacing_from_z(zs)
            self._append(f"Usable slices: {len(metas)}")
            self._append(f"Z field: {params['z_field']}   Meta key: {params['meta_key']}")
            self._append(f"Z range: {zs[0]:.6g} .. {zs[-1]:.6g}")
            self._append(f"Estimated dz (median): {dz:.6g}")
            self._append(f"First: {os.path.basename(metas[0].path)}")
            self._append(f"Last:  {os.path.basename(metas[-1].path)}")
        except Exception:
            self._append(traceback.format_exc())

    def on_build(self):
        if self.worker and self.worker.isRunning():
            return
        try:
            params = self._collect_params()
        except Exception:
            self._append(traceback.format_exc())
            return

        self.btn_build.setEnabled(False)
        self._append("Starting EDF build…")

        self.worker = EDFWorker(params, parent=self)
        self.worker.progress.connect(lambda p, m: self._append(f"[{p:3d}%] {m}"))
        self.worker.done.connect(self._on_done)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def _on_done(self, info: dict):
        self._append("Done.")
        self._append(f"EDF: {info.get('out_edf')}")
        if info.get("out_depth"):
            self._append(f"Depth index: {info.get('out_depth')}")
        if info.get("out_depthz"):
            self._append(f"Depth Z: {info.get('out_depthz')}")
        self._append(f"Slices: {info.get('slices')}  Volume: {info.get('volume_shape')}")
        zr = info.get("z_range")
        if zr:
            self._append(f"Z range: {zr[0]:.6g} .. {zr[1]:.6g}  dz est: {info.get('dz_est'):.6g}")
        self.btn_build.setEnabled(True)

    def _on_failed(self, err: str):
        self._append("Failed:")
        self._append(err)
        self.btn_build.setEnabled(True)


def run(ctx):
    return EDFDialog(ctx)
