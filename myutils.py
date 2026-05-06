import json
import cv2
import math
import numpy as np
from PIL import PngImagePlugin
import os

def load_png_metadata(path):
	img = Image.open(path)
	info = img.info

	if "microscope_meta" not in info:
		return None

	meta = info["microscope_meta"]

	# iTXt may come back as str; ensure JSON decode
	if isinstance(meta, bytes):
		meta = meta.decode("utf-8")

	return json.loads(meta)

def save_scan(image, path=None, params={}, vmin=None, vmax=None, colormap=None):
		root, ext = os.path.splitext(path)
		mj = meta_json(params)

		if ext == ".npy":
			np.save(root + ".npy", image)
			with open(root + ".json", "w", encoding="utf-8") as f:
				f.write(mj)
			return

		img, _mode = _frame_to_pil_image(image, vmin=vmin, vmax=vmax, colormap=colormap)

		pnginfo = PngImagePlugin.PngInfo()
		if hasattr(pnginfo, "add_itxt"):
			pnginfo.add_itxt("microscope_meta", mj, lang="", tkey="")
		else:
			pnginfo.add_text("microscope_meta", mj)
		img.save(path, pnginfo=pnginfo, compress_level=6)



def meta_json(meta: dict) -> str:
	# Convert tuples -> lists (e.g., PITCH)
	def fix(v):
		if isinstance(v, tuple):
			return [fix(x) for x in v]
		if isinstance(v, list):
			return [fix(x) for x in v]
		if isinstance(v, dict):
			return {str(k): fix(val) for k, val in v.items()}
		if isinstance(v, (str, int, float)) or v is None:
			return v
		# last resort: stringize anything unexpected
		return str(v)

	return json.dumps(fix(meta or {}), ensure_ascii=False, separators=(",", ":"))


def tenengrad_score(frame_roi: np.ndarray, *, ksize: int = 3, threshold: float = 0.0) -> float:
    """Mean squared gradient magnitude (Tenengrad), optionally thresholded by gradient magnitude."""
    img = frame_roi.astype(np.float32, copy=False)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=ksize)
    g2 = gx * gx + gy * gy

    if threshold > 0.0:
        t2 = float(threshold) * float(threshold)
        g2 = g2[g2 > t2]
        if g2.size == 0:
            return 0.0

    return float(g2.mean())

def tenengrad_auto(frame: np.ndarray,
                   *,
                   roi_w: int = 512,
                   roi_h: int = 512,
                   downsample: int = 2,
                   ksize: int = 3,
                   pct: float = 99.0,
                   prev_thr: float | None = None,
                   thr_ema_alpha: float = 0.2,
                   thr_min: float = 0.0,
                   thr_max: float = 1.0e9) -> tuple[float, float]:
	"""
	Input: full frame (2D grayscale).
	Output: (threshold, tenengrad_score)

	threshold is computed from the ROI gradient magnitude distribution:
	  thr_new = percentile(|grad|, pct)
	  thr = EMA(prev_thr, thr_new) if prev_thr is provided
	"""

	if frame is None:
		raise ValueError("frame is None")
	frame = np.asarray(frame)
	if frame.ndim != 2:
		raise ValueError("frame must be 2D grayscale")

	H, W = frame.shape

	# --- center ROI ---
	rw = int(max(1, min(W, roi_w)))
	rh = int(max(1, min(H, roi_h)))
	x0 = (W - rw) // 2
	y0 = (H - rh) // 2
	roi = frame[y0:y0 + rh, x0:x0 + rw]

	# --- downsample (stabilizes noise + faster) ---
	if downsample and downsample > 1:
		nh = max(1, roi.shape[0] // downsample)
		nw = max(1, roi.shape[1] // downsample)
		roi = cv2.resize(roi, (nw, nh), interpolation=cv2.INTER_AREA)

	img = roi.astype(np.float32, copy=False)

	# --- gradient magnitude for auto-threshold ---
	gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=ksize)
	gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=ksize)
	gmag = cv2.magnitude(gx, gy)  # sqrt(gx^2 + gy^2)

	thr_new = float(np.percentile(gmag, pct))

	if prev_thr is None:
		thr = thr_new
	else:
		a = float(np.clip(thr_ema_alpha, 0.0, 1.0))
		thr = a * thr_new + (1.0 - a) * float(prev_thr)

	thr = float(np.clip(thr, thr_min, thr_max))

	score = tenengrad_score(roi, ksize=ksize, threshold=thr)
	return thr, score

def _frame_to_pil_image(frame: np.ndarray, vmin=None, vmax=None, colormap=None):
	"""
	Returns (PIL.Image, mode_str).
	vmin/vmax: histogram display levels (ADC counts).
	colormap: matplotlib colormap name, or None for grayscale.
	"""
	from PIL import Image

	f = np.asarray(frame)
	if f.ndim == 3 and f.shape[2] == 1:
		f = f[:, :, 0]

	if f.dtype.kind == "f":
		ff = f.astype(np.float32, copy=False)
		ff = np.nan_to_num(ff, nan=0.0, posinf=0.0, neginf=0.0)
	else:
		ff = f.astype(np.float32)

	mn = float(vmin) if vmin is not None else float(ff.min()) if ff.size else 0.0
	mx = float(vmax) if vmax is not None else float(ff.max()) if ff.size else 0.0

	if mx <= mn:
		normalized = np.zeros(ff.shape[:2], dtype=np.float32)
	else:
		normalized = np.clip((ff - mn) / (mx - mn), 0.0, 1.0)

	if colormap and colormap != "gray":
		import matplotlib.cm as cm
		cmap = cm.get_cmap(colormap)
		rgba = (cmap(normalized) * 255).astype(np.uint8)  # H x W x 4
		return Image.fromarray(rgba[..., :3], mode="RGB"), "RGB"
	else:
		u8 = (normalized * 255).astype(np.uint8)
		return Image.fromarray(u8, mode="L"), "L"

	# uint16 grayscale: keep 16-bit
	if f.dtype == np.uint16 and f.ndim == 2:
		return Image.fromarray(f, mode="I;16"), "I;16"

	# Everything else: coerce to uint8
	if f.dtype != np.uint8:
		f = np.clip(f, 0, 255).astype(np.uint8)

	if f.ndim == 2:
		return Image.fromarray(f, mode="L"), "L"
	return Image.fromarray(f[..., :3], mode="RGB"), "RGB"


