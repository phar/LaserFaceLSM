#!/usr/bin/env python3
"""
One-off: correct per-row horizontal shift ("zigzag") in a raster scan.

Approach:
  1. For each row, estimate its horizontal shift relative to the previous row
     via cross-correlation (sub-pixel via quadratic fit around the peak).
  2. Integrate to get absolute per-row offsets.
  3. Optionally detrend (remove slow drift if you only want to kill zigzag).
  4. Apply opposite shift per-row (sub-pixel via scipy.ndimage or numpy).
  5. Save corrected npy + a PNG diff for visual QC.

Usage:
  python3 dezigzag.py input.npy [--max-shift N] [--detrend] [--out PATH]
"""
import argparse
import os
import numpy as np


def row_shift_subpix(r1, r2, max_shift=6):
    """Return shift (positive = r2 shifted right relative to r1) via xcorr + quadratic fit."""
    r1 = r1 - r1.mean()
    r2 = r2 - r2.mean()
    best_c, best_s = -np.inf, 0
    scores = {}
    for s in range(-max_shift, max_shift + 1):
        if s < 0:
            c = np.corrcoef(r1[-s:], r2[:s])[0, 1]
        elif s > 0:
            c = np.corrcoef(r1[:-s], r2[s:])[0, 1]
        else:
            c = np.corrcoef(r1, r2)[0, 1]
        scores[s] = c
        if c > best_c:
            best_c, best_s = c, s
    # Quadratic refinement around best integer shift
    if best_s - 1 in scores and best_s + 1 in scores:
        y0, y1, y2 = scores[best_s - 1], scores[best_s], scores[best_s + 1]
        denom = (y0 - 2 * y1 + y2)
        if denom != 0:
            offset = 0.5 * (y0 - y2) / denom
            if abs(offset) <= 1:
                return best_s + offset
    return float(best_s)


def apply_subpix_shift(row, shift):
    """Shift a 1D row by `shift` pixels (positive = right) using linear interp."""
    n = len(row)
    x = np.arange(n, dtype=np.float32) - shift
    # out-of-range → edge-replicate
    x = np.clip(x, 0, n - 1)
    x_floor = np.floor(x).astype(np.int32)
    x_frac = x - x_floor
    x_ceil = np.minimum(x_floor + 1, n - 1)
    return (1 - x_frac) * row[x_floor] + x_frac * row[x_ceil]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="input .npy file")
    ap.add_argument("--max-shift", type=int, default=6)
    ap.add_argument("--detrend", action="store_true",
                    help="remove slow drift; only correct zigzag")
    ap.add_argument("--col-range", nargs=2, type=int, default=None,
                    help="col range to use for xcorr (defaults to center half)")
    ap.add_argument("--out", default=None, help="output .npy path")
    args = ap.parse_args()

    a = np.load(args.input).astype(np.float32)
    h, w = a.shape
    print(f"Loaded {args.input}: shape={a.shape}, dtype=float32")

    if args.col_range:
        c0, c1 = args.col_range
    else:
        c0, c1 = w // 4, 3 * w // 4
    print(f"Using cols {c0}:{c1} for row correlation")

    # 1) per-row shifts relative to previous row
    shifts = np.zeros(h - 1, dtype=np.float32)
    for i in range(h - 1):
        shifts[i] = row_shift_subpix(a[i, c0:c1], a[i + 1, c0:c1], args.max_shift)
        if i % 500 == 0:
            print(f"  row {i}/{h-1}: shift={shifts[i]:+.3f}")

    print(f"Shift stats: mean={shifts.mean():+.3f}, std={shifts.std():.3f}, "
          f"min={shifts.min():+.2f}, max={shifts.max():+.2f}")

    # 2) integrate to absolute offsets, anchor row 0 at 0
    abs_offsets = np.concatenate([[0.0], np.cumsum(shifts)])

    if args.detrend:
        # remove slow drift (low-freq). Keep only zigzag (HF).
        from numpy.polynomial import polynomial as P
        x = np.arange(h)
        # fit a low-order poly to the trend
        coeffs = np.polyfit(x, abs_offsets, 5)
        trend = np.polyval(coeffs, x)
        abs_offsets = abs_offsets - trend
        print(f"Detrended. New offset std: {abs_offsets.std():.3f}")

    # Also remove DC so we don't shift entire image
    abs_offsets = abs_offsets - abs_offsets.mean()

    print(f"Applying per-row shifts (mean={abs_offsets.mean():+.3f}, "
          f"std={abs_offsets.std():.3f})")

    # 3) apply opposite shifts
    corrected = np.empty_like(a)
    for i in range(h):
        corrected[i] = apply_subpix_shift(a[i], -abs_offsets[i])

    out = args.out or os.path.splitext(args.input)[0] + "_dezigzag.npy"
    np.save(out, corrected.astype(a.dtype if a.dtype != np.float32 else np.uint16))
    print(f"Saved corrected array: {out}")

    # PNG QC (center crop)
    try:
        from PIL import Image
        def norm(x):
            x = x.astype(np.float32)
            lo, hi = np.percentile(x, [1, 99])
            x = np.clip((x - lo) / max(hi - lo, 1), 0, 1)
            return (x * 255).astype(np.uint8)
        Image.fromarray(norm(a)).save(out.replace(".npy", "_before.png"))
        Image.fromarray(norm(corrected)).save(out.replace(".npy", "_after.png"))
        print(f"Saved QC PNGs (before/after)")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
