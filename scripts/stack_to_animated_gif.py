# ./scripts/zstack_gif_export.py
#
# Plugin: open a capture directory, group frames by metadata key from embedded PNG metadata,
# order frames within each group, and export animated GIFs.
#
# Assumptions:
# - Your save_scan(frame, path, meta) writes metadata into PNG (tEXt/iTXt or similar),
#   and myutils exposes a reader:
#       load_png_metadata(path) -> dict
#   If you don't have that yet, stub it with whatever you already use to read metadata back.
#
# Dependencies:
# - Pillow: pip install pillow
#
MENU_LABEL = "Stack → Animated GIF"

from PyQt5 import QtCore, QtWidgets
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional
import os
import re
import sys
import subprocess

from PIL import Image

# your utils (must provide load_png_metadata)
from myutils import load_png_metadata


# ---------- helpers ----------
def open_in_file_manager(path: str) -> None:
    path = os.path.abspath(path)
    if sys.platform.startswith("darwin"):
        subprocess.Popen(["open", path])
    elif os.name == "nt":
        os.startfile(path)  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["xdg-open", path])


def clamp_int(v: Any, default: int = 0) -> int:
    try:
        return int(v)
    except Exception:
        return default


def parse_float(v: Any) -> Optional[float]:
    try:
        return float(v)
    except Exception:
        return None


def natural_key(s: str) -> List[Any]:
    # sorts "10" after "2"
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def meta_value_to_label(v: Any) -> str:
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(str(x) for x in v) + "]"
    return str(v)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


# ---------- core gif build ----------
@dataclass
class FrameRec:
    path: str
    meta: Dict[str, Any]


def list_pngs(root: str) -> List[str]:
    out: List[str] = []
    for name in os.listdir(root):
        p = os.path.join(root, name)
        if os.path.isfile(p) and name.lower().endswith(".png"):
            out.append(p)
    out.sort(key=lambda x: natural_key(os.path.basename(x)))
    return out


def load_frames(root: str) -> List[FrameRec]:
    frames: List[FrameRec] = []
    for p in list_pngs(root):
        try:
            meta = load_png_metadata(p) or {}
        except Exception:
            meta = {}
        frames.append(FrameRec(path=p, meta=meta))
    return frames


def sort_frames(frames: List[FrameRec], primary_key: str) -> List[FrameRec]:
    # Order within a group. Prefer Z-ish keys if present, then timestamp/filename.
    def z_score(m: Dict[str, Any]) -> Tuple[int, int, int, str]:
        # priority: try ext/rawn/stp/FOCUS/TGTZ
        ext = clamp_int(m.get("ext"), 0)
        rawn = clamp_int(m.get("rawn"), 0)
        stp = clamp_int(m.get("stp"), 0)
        tgtz = clamp_int(m.get("TGTZ", m.get("raw_tgtn", 0)), 0)
        return (ext, rawn, stp, tgtz, "")

    # If the primary key looks like a position key, sort by it.
    if primary_key.lower() in ("ext", "rawn", "rawl", "stp", "focus", "tgtz", "raw_tgtn"):
        def key_fn(fr: FrameRec):
            v = fr.meta.get(primary_key)
            fv = parse_float(v)
            if fv is None:
                fv = float(clamp_int(v, 0))
            return (fv, natural_key(os.path.basename(fr.path)))
        return sorted(frames, key=key_fn)

    # Otherwise: stable ordering by best-effort Z score then filename.
    return sorted(frames, key=lambda fr: (z_score(fr.meta), natural_key(os.path.basename(fr.path))))


def group_by_key(frames: List[FrameRec], group_key: str) -> Dict[str, List[FrameRec]]:
    groups: Dict[str, List[FrameRec]] = {}
    for fr in frames:
        v = fr.meta.get(group_key, None)
        label = meta_value_to_label(v)
        groups.setdefault(label, []).append(fr)
    return groups


def build_gif(frames: List[FrameRec], out_path: str, *, duration_ms: int, loop: int = 0) -> None:
    if not frames:
        raise ValueError("no frames")

    imgs: List[Image.Image] = []
    for fr in frames:
        im = Image.open(fr.path)
        # convert to palette-friendly mode
        if im.mode not in ("RGB", "RGBA", "P"):
            im = im.convert("RGB")
        imgs.append(im)

    first, rest = imgs[0], imgs[1:]
    ensure_dir(os.path.dirname(out_path))

    first.save(
        out_path,
        save_all=True,
        append_images=rest,
        duration=duration_ms,
        loop=loop,
        optimize=False,
        disposal=2,
    )

    for im in imgs:
        try:
            im.close()
        except Exception:
            pass


# ---------- UI ----------
class GifExporterDialog(QtWidgets.QDialog):
    def __init__(self, ctx):
        super().__init__(ctx.main_window)
        self.ctx = ctx
        self.parent = ctx.main_window

        self.setWindowTitle("GIF Exporter")
        self.resize(720, 420)

        root = QtWidgets.QVBoxLayout(self)

        # dir chooser
        row0 = QtWidgets.QHBoxLayout()
        self.dir_edit = QtWidgets.QLineEdit()
        self.dir_edit.setPlaceholderText("Select capture output directory containing PNGs…")
        self.btn_browse = QtWidgets.QPushButton("Browse…")
        self.btn_open = QtWidgets.QPushButton("Open Dir")
        row0.addWidget(self.dir_edit, 1)
        row0.addWidget(self.btn_browse)
        row0.addWidget(self.btn_open)
        root.addLayout(row0)

        # options
        opts = QtWidgets.QGroupBox("GIF Options")
        root.addWidget(opts)
        form = QtWidgets.QFormLayout(opts)
        form.setLabelAlignment(QtCore.Qt.AlignRight)

        self.cmb_group = QtWidgets.QComboBox()
        self.cmb_group.setToolTip("Group frames by this metadata field (one GIF per unique value).")
        form.addRow("Group by:", self.cmb_group)

        self.cmb_order = QtWidgets.QComboBox()
        self.cmb_order.setToolTip("Order frames inside each GIF by this metadata field.")
        form.addRow("Order by:", self.cmb_order)

        self.spin_fps = QtWidgets.QSpinBox()
        self.spin_fps.setRange(1, 240)
        self.spin_fps.setValue(15)
        form.addRow("FPS:", self.spin_fps)

        self.out_dir = QtWidgets.QLineEdit()
        self.out_dir.setPlaceholderText("Output directory for GIFs (defaults to <input>/gifs)")
        form.addRow("GIF out dir:", self.out_dir)

        # buttons
        row1 = QtWidgets.QHBoxLayout()
        self.btn_scan = QtWidgets.QPushButton("Scan Metadata")
        self.btn_export = QtWidgets.QPushButton("Export GIFs")
        self.btn_export.setEnabled(False)
        row1.addWidget(self.btn_scan)
        row1.addStretch(1)
        row1.addWidget(self.btn_export)
        root.addLayout(row1)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        root.addWidget(self.log, 1)

        self._frames: List[FrameRec] = []
        self._keys: List[str] = []

        self.btn_browse.clicked.connect(self.on_browse)
        self.btn_open.clicked.connect(self.on_open_dir)
        self.btn_scan.clicked.connect(self.on_scan)
        self.btn_export.clicked.connect(self.on_export)

    def _log(self, s: str) -> None:
        self.log.appendPlainText(s)

    def on_browse(self) -> None:
        start = self.dir_edit.text().strip() or os.getcwd()
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Select capture directory", start)
        if d:
            self.dir_edit.setText(d)

    def on_open_dir(self) -> None:
        d = self.dir_edit.text().strip()
        if d and os.path.isdir(d):
            open_in_file_manager(d)

    def on_scan(self) -> None:
        d = self.dir_edit.text().strip()
        if not d or not os.path.isdir(d):
            self._log("ERR: directory missing")
            return

        self._log(f"Scanning PNG metadata in: {d}")
        self._frames = load_frames(d)
        self._log(f"Found {len(self._frames)} PNGs")

        # union of keys
        keys = set()
        for fr in self._frames:
            for k in (fr.meta or {}).keys():
                keys.add(str(k))

        # stable preferred ordering: show common scan/mech keys early
        preferred = [
            "TGTZ", "raw_tgtn", "ext", "rawn", "rawl", "turns", "stp",
            "DWELL", "INTEGRATION_MODE", "LASER",
            "PITCH", "XSTEP", "YSTEP", "XCENTER", "YCENTER", "XSIZE", "YSIZE",
            "SERVO1", "SERVO2", "SERVO3", "SERVO4", "FOCUS",
        ]
        rest = sorted(keys - set(preferred), key=str.lower)
        ordered = [k for k in preferred if k in keys] + rest
        self._keys = ordered

        self.cmb_group.clear()
        self.cmb_order.clear()

        # group-by: only keys that have at least 2 distinct values
        def distinct_count(k: str) -> int:
            vals = set()
            for fr in self._frames:
                vals.add(meta_value_to_label(fr.meta.get(k, None)))
            return len(vals)

        group_keys = [k for k in ordered if distinct_count(k) >= 2]
        if not group_keys:
            group_keys = ordered[:]  # fallback

        self.cmb_group.addItems(group_keys)
        self.cmb_order.addItems(ordered)

        # sensible defaults
        if "TGTZ" in ordered:
            self.cmb_order.setCurrentText("TGTZ")
        elif "ext" in ordered:
            self.cmb_order.setCurrentText("ext")
        elif "rawn" in ordered:
            self.cmb_order.setCurrentText("rawn")

        if "INTEGRATION_MODE" in group_keys:
            self.cmb_group.setCurrentText("INTEGRATION_MODE")
        elif "DWELL" in group_keys:
            self.cmb_group.setCurrentText("DWELL")
        elif group_keys:
            self.cmb_group.setCurrentIndex(0)

        # default out dir
        if not self.out_dir.text().strip():
            self.out_dir.setText(os.path.join(d, "gifs"))

        self.btn_export.setEnabled(len(self._frames) > 0)
        self._log("OK: metadata scanned")

    def on_export(self) -> None:
        if not self._frames:
            self._log("ERR: no frames loaded; run Scan Metadata")
            return

        in_dir = self.dir_edit.text().strip()
        group_key = self.cmb_group.currentText().strip()
        order_key = self.cmb_order.currentText().strip()
        fps = int(self.spin_fps.value())
        duration_ms = max(1, int(round(1000.0 / float(fps))))

        out_dir = self.out_dir.text().strip() or os.path.join(in_dir, "gifs")
        ensure_dir(out_dir)

        self._log(f"Export: group_by={group_key} order_by={order_key} fps={fps} out={out_dir}")

        groups = group_by_key(self._frames, group_key)
        # stable group order
        for gname in sorted(groups.keys(), key=natural_key):
            frs = sort_frames(groups[gname], order_key)
            safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", gname)[:120] or "group"
            out_path = os.path.join(out_dir, f"{group_key}={safe}.gif")

            try:
                build_gif(frs, out_path, duration_ms=duration_ms, loop=0)
                self._log(f"WROTE {out_path} ({len(frs)} frames)")
            except Exception as e:
                self._log(f"ERR {gname}: {e}")

        self._log("DONE")


def run(ctx):
    return GifExporterDialog(ctx)

