#!/usr/bin/env python3
"""
Dezigzag v2: align each row to a smoothed reference (no pairwise accumulation).

Approach:
  1. Build a reference image by low-pass filtering the scan along rows
     (e.g., averaging a window of adjacent rows). This assumes the true scan
     features are correlated across nearby rows but the zigzag is row-unique.
  2. For each row, find sub-pixel shift that best aligns it to the reference.
  3. Apply inverse shift.

This avoids pairwise error accumulation.
"""
import argparse
import os
import numpy as np


def row_shift_subpix(row, ref, max_shift=6):
    row = row - row.mean()
    ref = ref - ref.mean()
    scores = {}
    for s in range(-max_shift, max_shift + 1):
        if s < 0:
            c = np.corrcoef(row[-s:], ref[:s])[0, 1]
        elif s > 0:
            c = np.corrcoef(row[:-s], ref[s:])[0, 1]
        else:
            c = np.corrcoef(row, ref)[0, 1]
        scores[s] = c
    best_s = max(scores, key=scores.get)
    if best_s - 1 in scores and best_s + 1 in scores:
        y0, y1, y2 = scores[best_s - 1], scores[best_s], scores[best_s + 1]
        denom = (y0 - 2 * y1 + y2)
        if denom != 0:
            offset = 0.5 * (y0 - y2) / denom
            if abs(offset) <= 1:
                return best_s + offset
    return float(best_s)


def apply_subpix_shift(row, shift):
    n = len(row)
    x = np.arange(n, dtype=np.float32) - shift
    x = np.clip(x, 0, n - 1)
    xf = np.floor(x).astype(np.int32)
    fr = x - xf
    xc = np.minimum(xf + 1, n - 1)
    return (1 - fr) * row[xf] + fr * row[xc]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--max-shift", type=int, default=8)
    ap.add_argument("--window", type=int, default=11,
                    help="rows averaged to make reference (odd)")
    ap.add_argument("--col-range", nargs=2, type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--iters", type=int, default=2,
                    help="iterate alignment N times (refines reference)")
    args = ap.parse_args()

    a0 = np.load(args.input).astype(np.float32)
    h, w = a0.shape
    print(f"Loaded {args.input}: {a0.shape}")

    if args.col_range:
        c0, c1 = args.col_range
    else:
        c0, c1 = w // 4, 3 * w // 4
    print(f"Correlation col range: {c0}:{c1}")

    a = a0.copy()
    total_shifts = np.zeros(h, dtype=np.float32)

    for it in range(args.iters):
        # Build reference by row-wise averaging (low-pass along Y)
        ref = np.zeros_like(a)
        half = args.window // 2
        # cumulative sum trick for fast windowed average
        csum = np.concatenate([np.zeros((1, w), dtype=np.float32), np.cumsum(a, axis=0)], axis=0)
        for i in range(h):
            lo = max(0, i - half)
            hi = min(h, i + half + 1)
            ref[i] = (csum[hi] - csum[lo]) / (hi - lo)

        # Per-row shift relative to reference
        shifts = np.zeros(h, dtype=np.float32)
        for i in range(h):
            shifts[i] = row_shift_subpix(a[i, c0:c1], ref[i, c0:c1], args.max_shift)
            if i % 500 == 0:
                print(f"  iter {it+1}: row {i}: shift={shifts[i]:+.3f}")

        # Remove DC
        shifts -= shifts.mean()
        print(f"Iter {it+1}: shift stats mean={shifts.mean():+.3f} std={shifts.std():.3f}")

        # Apply
        for i in range(h):
            a[i] = apply_subpix_shift(a[i], -shifts[i])
        total_shifts += shifts

    out = args.out or os.path.splitext(args.input)[0] + "_dezigzag2.npy"
    np.save(out, a.astype(np.uint16) if a0.dtype == np.uint16 else a)
    print(f"Saved: {out}")

    try:
        from PIL import Image
        def norm(x):
            x = x.astype(np.float32)
            lo, hi = np.percentile(x, [1, 99])
            x = np.clip((x - lo) / max(hi - lo, 1), 0, 1)
            return (x * 255).astype(np.uint8)
        Image.fromarray(norm(a0)).save(out.replace(".npy", "_before.png"))
        Image.fromarray(norm(a)).save(out.replace(".npy", "_after.png"))
        print("Saved before/after PNGs")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
