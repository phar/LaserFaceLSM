# ./scripts/zstack_to_stl_gui.py
#
# PyQt5 plugin: build an STL surface from a confocal Z-stack directory.
# UPDATED:
# - No stack.txt
# - Per-slice metadata is embedded in each image (PNG iTXt/tEXt key: "microscope_meta")
# - Z ordering comes from a metadata field (default: "FOCUS")
#
# Dependencies:
#   pip install numpy imageio scikit-image trimesh tifffile scipy pillow
#
# Metadata expectations (per image):
#   PNG text chunk key "microscope_meta" contains JSON (dict/list/str/int/float only)
#   Your dict contains merged params like:
#     {"XCENTER":..., "XSIZE":..., "DWELL":..., "INTEGRATION_MODE":..., "LASER":..., "FOCUS":..., "SERVO1":...}
#   Z field is configurable (default "FOCUS")

MENU_LABEL = "Z-Stack → STL Mesh"

import os
import json
import traceback
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from PyQt5 import QtCore, QtWidgets


# ------------------------- metadata + slice discovery -------------------------

@dataclass
class SliceMeta:
    path: str
    z: float


def _read_png_meta_json(png_path: str, meta_key: str) -> dict:
    """
    Reads PNG text chunks via Pillow and returns decoded JSON dict from meta_key.
    """
    from PIL import Image

    with Image.open(png_path) as im:
        info = getattr(im, "info", {}) or {}
        raw = info.get(meta_key)

    if raw is None:
        raise KeyError(f"Missing PNG metadata key '{meta_key}' in {os.path.basename(png_path)}")

    if not isinstance(raw, str):
        # Pillow should hand back str for text chunks; if not, fail hard
        raise TypeError(f"Metadata '{meta_key}' is not text in {os.path.basename(png_path)}")

    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise TypeError(f"Metadata '{meta_key}' JSON is not an object in {os.path.basename(png_path)}")
    return obj


def _extract_z(meta: dict, z_field: str) -> float:
    """
    Z source:
      - direct meta[z_field]
      - supports nested "MECH": {"FOCUS":...} etc if you later decide to nest
    """
    if z_field in meta:
        return float(meta[z_field])

    # simple 1-level nesting fallback (optional)
    for v in meta.values():
        if isinstance(v, dict) and z_field in v:
            return float(v[z_field])

    raise KeyError(f"Z field '{z_field}' not found in metadata")


def discover_slices_from_dir(
    stack_dir: str,
    meta_key: str,
    z_field: str,
    exts: Tuple[str, ...] = (".png",),
) -> List[SliceMeta]:
    paths: List[str] = []
    for name in os.listdir(stack_dir):
        p = os.path.join(stack_dir, name)
        if os.path.isfile(p) and os.path.splitext(name)[1].lower() in exts:
            paths.append(p)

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


# ------------------------- volume + mesh build -------------------------

def load_volume(paths_sorted: List[str]) -> np.ndarray:
    import imageio.v3 as iio

    vol = []
    for p in paths_sorted:
        arr = iio.imread(p)
        if arr.ndim == 3:
            arr = arr[..., 0]
        vol.append(arr)
    return np.stack(vol, axis=0)  # (z,y,x)


def compute_threshold(vol_f: np.ndarray, mode: str, manual_value: float) -> float:
    from skimage.filters import threshold_otsu

    if mode == "otsu":
        flat = vol_f.ravel()
        if flat.size > 5_000_000:
            idx = np.linspace(0, flat.size - 1, 5_000_000, dtype=np.int64)
            sample = flat[idx]
        else:
            sample = flat
        return float(threshold_otsu(sample))
    return float(manual_value)


def build_mesh_to_stl(
    vol: np.ndarray,
    out_stl: str,
    z_spacing: float,
    xy_spacing: float,
    threshold_mode: str,
    manual_threshold: float,
    denoise_sigma: float,
    min_object_vox: int,
    fill_holes: bool,
    step_size: int,
):
    from skimage.filters import gaussian
    from skimage.morphology import remove_small_objects
    from skimage.measure import marching_cubes
    import trimesh

    vol_f = vol.astype(np.float32, copy=False)

    if denoise_sigma and denoise_sigma > 0:
        out = np.empty_like(vol_f)
        for i in range(vol_f.shape[0]):
            out[i] = gaussian(vol_f[i], sigma=denoise_sigma, preserve_range=True)
        vol_f = out

    t = compute_threshold(vol_f, threshold_mode, manual_threshold)
    mask = (vol_f >= t)

    if min_object_vox and min_object_vox > 0:
        mask = remove_small_objects(mask, min_size=int(min_object_vox))

    if fill_holes:
        try:
            from scipy.ndimage import binary_fill_holes
            mask = binary_fill_holes(mask)
        except Exception:
            pass

    spacing = (float(z_spacing), float(xy_spacing), float(xy_spacing))  # (z,y,x)
    verts, faces, _, _ = marching_cubes(
        mask.astype(np.uint8),
        level=0.5,
        spacing=spacing,
        step_size=int(max(1, step_size)),
        allow_degenerate=False,
    )

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    mesh.remove_degenerate_faces()
    mesh.remove_duplicate_faces()
    mesh.remove_unreferenced_vertices()
    mesh.export(out_stl)

    return {
        "threshold": t,
        "mask_voxels": int(mask.sum()),
        "verts": int(len(verts)),
        "faces": int(len(faces)),
    }


# ------------------------- worker thread -------------------------

class BuildWorker(QtCore.QThread):
    progress = QtCore.pyqtSignal(int, str)
    done = QtCore.pyqtSignal(dict)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, params: dict, parent=None):
        super().__init__(parent)
        self.params = params
        self._cancel = False

    def cancel(self):
        self._cancel = True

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
            z_est = estimate_spacing_from_z(zs)

            z_spacing = float(self.params["z_spacing"])
            if self.params["z_spacing_mode"] == "auto":
                z_spacing = z_est

            self.progress.emit(10, f"Loading {len(metas)} slices")
            paths = [m.path for m in metas]
            vol = load_volume(paths)

            self.progress.emit(35, f"Meshing volume {vol.shape}")
            stats = build_mesh_to_stl(
                vol=vol,
                out_stl=self.params["out_stl"],
                z_spacing=z_spacing,
                xy_spacing=float(self.params["xy_spacing"]),
                threshold_mode=self.params["threshold_mode"],
                manual_threshold=float(self.params["manual_threshold"]),
                denoise_sigma=float(self.params["denoise_sigma"]),
                min_object_vox=int(self.params["min_object_vox"]),
                fill_holes=bool(self.params["fill_holes"]),
                step_size=int(self.params["step_size"]),
            )

            stats.update({
                "slices": int(len(metas)),
                "volume_shape": tuple(int(x) for x in vol.shape),
                "z_spacing_used": float(z_spacing),
                "z_spacing_est": float(z_est),
                "z_field": self.params["z_field"],
                "meta_key": self.params["meta_key"],
                "z_range": (float(zs[0]), float(zs[-1])),
                "out_stl": self.params["out_stl"],
            })

            self.progress.emit(100, "Done")
            self.done.emit(stats)
        except Exception:
            self.failed.emit(traceback.format_exc())


# ------------------------- GUI dialog -------------------------

class ZStackToSTLDialog(QtWidgets.QDialog):
    def __init__(self, ctx):
        super().__init__(ctx.main_window)
        self.ctx = ctx
        self.parent = ctx.main_window

        self.setWindowTitle("Z-Stack → STL Surface")
        self.resize(760, 460)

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
        grid.addWidget(QtWidgets.QLabel("Output STL"), r, 0)
        self.ed_out = QtWidgets.QLineEdit()
        self.btn_out = QtWidgets.QPushButton("Save As…")
        self.btn_out.clicked.connect(self.on_save_stl)
        grid.addWidget(self.ed_out, r, 1)
        grid.addWidget(self.btn_out, r, 2)

        r += 1
        grid.addWidget(QtWidgets.QLabel("PNG meta key"), r, 0)
        self.ed_meta_key = QtWidgets.QLineEdit("microscope_meta")
        self.ed_meta_key.setToolTip("PNG iTXt/tEXt key holding JSON")
        grid.addWidget(self.ed_meta_key, r, 1, 1, 2)

        r += 1
        grid.addWidget(QtWidgets.QLabel("Z field"), r, 0)
        self.ed_z_field = QtWidgets.QLineEdit("FOCUS")
        self.ed_z_field.setToolTip("Metadata field used to order slices and estimate dz")
        grid.addWidget(self.ed_z_field, r, 1, 1, 2)

        r += 1
        grid.addWidget(QtWidgets.QLabel("File types"), r, 0)
        self.cb_ext = QtWidgets.QComboBox()
        self.cb_ext.addItems([".png (only)"])
        grid.addWidget(self.cb_ext, r, 1, 1, 2)

        # --- spacing ---
        r += 1
        grid.addWidget(QtWidgets.QLabel("Z spacing"), r, 0)
        rowz = QtWidgets.QHBoxLayout()
        self.cb_zmode = QtWidgets.QComboBox()
        self.cb_zmode.addItems(["auto (from metadata)", "manual"])
        self.cb_zmode.currentIndexChanged.connect(self._sync_enabled)
        self.sp_z = QtWidgets.QDoubleSpinBox()
        self.sp_z.setDecimals(6)
        self.sp_z.setRange(1e-9, 1e9)
        self.sp_z.setValue(1.0)
        self.sp_z.setSuffix("  (your Z units)")
        rowz.addWidget(self.cb_zmode)
        rowz.addWidget(self.sp_z, 1)
        grid.addLayout(rowz, r, 1, 1, 2)

        r += 1
        grid.addWidget(QtWidgets.QLabel("XY pixel size"), r, 0)
        self.sp_xy = QtWidgets.QDoubleSpinBox()
        self.sp_xy.setDecimals(6)
        self.sp_xy.setRange(1e-9, 1e9)
        self.sp_xy.setValue(1.0)
        self.sp_xy.setSuffix("  (units / pixel)")
        grid.addWidget(self.sp_xy, r, 1, 1, 2)

        # --- thresholding ---
        r += 1
        grid.addWidget(QtWidgets.QLabel("Threshold"), r, 0)
        rowt = QtWidgets.QHBoxLayout()
        self.cb_thresh = QtWidgets.QComboBox()
        self.cb_thresh.addItems(["otsu", "manual"])
        self.cb_thresh.currentIndexChanged.connect(self._sync_enabled)
        self.sp_thresh = QtWidgets.QDoubleSpinBox()
        self.sp_thresh.setDecimals(6)
        self.sp_thresh.setRange(-1e12, 1e12)
        self.sp_thresh.setValue(0.0)
        rowt.addWidget(self.cb_thresh)
        rowt.addWidget(self.sp_thresh, 1)
        grid.addLayout(rowt, r, 1, 1, 2)

        # --- cleanup knobs ---
        r += 1
        grid.addWidget(QtWidgets.QLabel("Denoise σ"), r, 0)
        self.sp_sigma = QtWidgets.QDoubleSpinBox()
        self.sp_sigma.setDecimals(3)
        self.sp_sigma.setRange(0.0, 1000.0)
        self.sp_sigma.setValue(0.0)
        grid.addWidget(self.sp_sigma, r, 1, 1, 2)

        r += 1
        grid.addWidget(QtWidgets.QLabel("Remove objects < vox"), r, 0)
        self.sp_minvox = QtWidgets.QSpinBox()
        self.sp_minvox.setRange(0, 10**9)
        self.sp_minvox.setValue(0)
        grid.addWidget(self.sp_minvox, r, 1, 1, 2)

        r += 1
        self.ck_fill = QtWidgets.QCheckBox("Fill holes (3D)")
        grid.addWidget(self.ck_fill, r, 1, 1, 2)

        r += 1
        grid.addWidget(QtWidgets.QLabel("Marching cubes step"), r, 0)
        self.sp_step = QtWidgets.QSpinBox()
        self.sp_step.setRange(1, 8)
        self.sp_step.setValue(1)
        grid.addWidget(self.sp_step, r, 1, 1, 2)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        root.addWidget(self.log, 1)

        btn_row = QtWidgets.QHBoxLayout()
        root.addLayout(btn_row)

        self.btn_preview = QtWidgets.QPushButton("Scan + Estimate dz")
        self.btn_preview.clicked.connect(self.on_scan_only)
        btn_row.addWidget(self.btn_preview)

        btn_row.addStretch(1)

        self.btn_build = QtWidgets.QPushButton("Build STL")
        self.btn_build.clicked.connect(self.on_build)
        btn_row.addWidget(self.btn_build)

        self.btn_cancel = QtWidgets.QPushButton("Cancel Build")
        self.btn_cancel.clicked.connect(self.on_cancel_build)
        self.btn_cancel.setEnabled(False)
        btn_row.addWidget(self.btn_cancel)

        self.btn_close = QtWidgets.QPushButton("Close")
        self.btn_close.clicked.connect(self.close)
        btn_row.addWidget(self.btn_close)

        self.worker: Optional[BuildWorker] = None
        self._sync_enabled()

    def _sync_enabled(self):
        self.sp_z.setEnabled(self.cb_zmode.currentIndex() == 1)
        self.sp_thresh.setEnabled(self.cb_thresh.currentText() == "manual")

    def _append(self, s: str):
        self.log.appendPlainText(s)

    def on_browse_dir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Z-stack directory", self.ed_dir.text() or os.getcwd())
        if d:
            self.ed_dir.setText(d)
            if not self.ed_out.text().strip():
                self.ed_out.setText(os.path.join(d, "surface.stl"))

    def on_save_stl(self):
        start = self.ed_dir.text().strip() or os.getcwd()
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save STL", start, "STL Files (*.stl)")
        if p:
            if not p.lower().endswith(".stl"):
                p += ".stl"
            self.ed_out.setText(p)

    def _collect_params(self) -> dict:
        stack_dir = self.ed_dir.text().strip()
        out_stl = self.ed_out.text().strip()
        if not stack_dir:
            raise RuntimeError("Stack directory is empty.")
        if not out_stl:
            raise RuntimeError("Output STL path is empty.")
        if not os.path.isdir(stack_dir):
            raise RuntimeError(f"Not a directory: {stack_dir}")

        z_mode = "auto" if self.cb_zmode.currentIndex() == 0 else "manual"
        thresh_mode = self.cb_thresh.currentText()

        exts = (".png",)  # keep strict until you embed metadata in other formats

        return {
            "stack_dir": stack_dir,
            "out_stl": out_stl,
            "meta_key": self.ed_meta_key.text().strip() or "microscope_meta",
            "z_field": self.ed_z_field.text().strip() or "FOCUS",
            "exts": exts,
            "z_spacing_mode": z_mode,
            "z_spacing": float(self.sp_z.value()),
            "xy_spacing": float(self.sp_xy.value()),
            "threshold_mode": thresh_mode,
            "manual_threshold": float(self.sp_thresh.value()),
            "denoise_sigma": float(self.sp_sigma.value()),
            "min_object_vox": int(self.sp_minvox.value()),
            "fill_holes": bool(self.ck_fill.isChecked()),
            "step_size": int(self.sp_step.value()),
        }

    def on_scan_only(self):
        try:
            params = self._collect_params()
            metas = discover_slices_from_dir(
                stack_dir=params["stack_dir"],
                meta_key=params["meta_key"],
                z_field=params["z_field"],
                exts=params["exts"],
            )
            zs = np.array([m.z for m in metas], dtype=np.float64)
            z_est = estimate_spacing_from_z(zs)

            self._append(f"Usable slices: {len(metas)}")
            self._append(f"Z field: {params['z_field']}   Meta key: {params['meta_key']}")
            self._append(f"Z range: {zs[0]:.6g} .. {zs[-1]:.6g}")
            self._append(f"Estimated dz (median): {z_est:.6g}")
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
        self.btn_cancel.setEnabled(True)
        self._append("Starting build…")

        self.worker = BuildWorker(params, parent=self)
        self.worker.progress.connect(self._on_progress)
        self.worker.done.connect(self._on_done)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def on_cancel_build(self):
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self._append("Cancel requested (best-effort).")

    def _on_progress(self, pct: int, msg: str):
        self._append(f"[{pct:3d}%] {msg}")

    def _on_done(self, stats: dict):
        self._append("Build complete.")
        self._append(f"Output: {stats.get('out_stl')}")
        self._append(f"Slices: {stats.get('slices')}  Volume: {stats.get('volume_shape')}")
        zr = stats.get("z_range")
        if zr:
            self._append(f"Z range: {zr[0]:.6g} .. {zr[1]:.6g}  (field={stats.get('z_field')})")
        self._append(f"dz est: {stats.get('z_spacing_est'):.6g}  dz used: {stats.get('z_spacing_used'):.6g}")
        self._append(f"Threshold: {stats.get('threshold'):.6g}")
        self._append(f"Mask voxels: {stats.get('mask_voxels')}")
        self._append(f"Mesh: {stats.get('verts')} verts, {stats.get('faces')} faces")
        self.btn_build.setEnabled(True)
        self.btn_cancel.setEnabled(False)

    def _on_failed(self, err: str):
        self._append("Build failed:")
        self._append(err)
        self.btn_build.setEnabled(True)
        self.btn_cancel.setEnabled(False)


def run(ctx):
    return ZStackToSTLDialog(ctx)
