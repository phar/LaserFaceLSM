#!/usr/bin/env python3
"""
tilt_analysis.py — Analyze sample tilt from a laser scan frame.
MENU_LABEL = "Analyze Sample Tilt"
"""

import sys
import numpy as np


def tenengrad(roi: np.ndarray) -> float:
    roi = roi.astype(np.float32)
    gx = np.diff(roi, axis=1)
    gy = np.diff(roi, axis=0)
    return float((gx[:-1, :] ** 2 + gy[:, :-1] ** 2).mean())


def analyze_tilt_frame(frame: np.ndarray, grid: int = 8) -> str:
    """Analyze tilt from a numpy frame array. Returns result as string."""
    h, w = frame.shape[:2]
    th, tw = h // grid, w // grid
    lines = []

    if th < 4 or tw < 4:
        return f"Frame too small for {grid}x{grid} grid."

    scores = np.zeros((grid, grid))
    for row in range(grid):
        for col in range(grid):
            r0, r1 = row * th, (row + 1) * th
            c0, c1 = col * tw, (col + 1) * tw
            scores[row, col] = tenengrad(frame[r0:r1, c0:c1])

    lines.append(f"Sharpness map ({grid}x{grid} tiles):")
    lines.append("       " + "".join(f"  X{c:<3}" for c in range(grid)))
    for row in range(grid):
        lines.append(f"  Y{row:<3} " + "".join(f"  {scores[row, col]:5.0f}" for col in range(grid)))

    rows_idx, cols_idx = np.mgrid[0:grid, 0:grid]
    A = np.column_stack([cols_idx.ravel(), rows_idx.ravel(), np.ones(grid * grid)])
    result, _, _, _ = np.linalg.lstsq(A, scores.ravel(), rcond=None)
    dx, dy, _ = result
    total = np.sqrt(dx**2 + dy**2)
    uniformity = max(0.0, 1.0 - (scores.std() / (scores.mean() + 1e-6)))

    lines.append(f"\nGradient: X={dx:+.1f}/tile  Y={dy:+.1f}/tile")
    lines.append(f"Uniformity: {uniformity*100:.0f}%  (100% = perfectly flat)")
    lines.append("\n--- Tilt correction ---")

    if total < 5:
        lines.append("✓ Sample appears level.")
    else:
        threshold = total * 0.2
        x_frac = abs(dx) / total
        y_frac = abs(dy) / total

        if abs(dx) > threshold:
            direction = "raise LEFT side" if dx > 0 else "raise RIGHT side"
            magnitude = "large" if x_frac > 0.7 else "moderate" if x_frac > 0.4 else "small"
            lines.append(f"  X ({magnitude}, {x_frac*100:.0f}% of total): {direction}")
        if abs(dy) > threshold:
            direction = "raise NEAR side" if dy > 0 else "raise FAR side"
            magnitude = "large" if y_frac > 0.7 else "moderate" if y_frac > 0.4 else "small"
            lines.append(f"  Y ({magnitude}, {y_frac*100:.0f}% of total): {direction}")
        lines.append(f"\n  After adjusting tilt, REFOCUS before scanning again.")

    return "\n".join(lines)


def analyze_tilt(frame_path: str, grid: int = 8):
    frame = np.load(frame_path).astype(np.float32)
    print(analyze_tilt_frame(frame, grid))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    grid_size = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    analyze_tilt(sys.argv[1], grid_size)
