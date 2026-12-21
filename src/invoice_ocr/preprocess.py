"""Conservative image preprocessing and high-res tiling utilities for CPU OCR."""

from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np


def estimate_skew_angle(rgb: np.ndarray) -> float:
    """Estimate conservative skew angle in degrees (returns 0.0 if uncertain)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=100,
        minLineLength=max(40, rgb.shape[1] // 8),
        maxLineGap=15,
    )
    if lines is None or len(lines) < 3:
        return 0.0

    angles: List[float] = []
    for line in lines[:, 0, :]:
        x1, y1, x2, y2 = line
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        if abs(dx) < 1e-3:
            continue
        ang = float(np.degrees(np.arctan2(dy, dx)))
        if -15.0 <= ang <= 15.0:
            angles.append(ang)
    if len(angles) < 3:
        return 0.0
    med = float(np.median(angles))
    if abs(med) < 1.2:
        return 0.0
    return med


def conservative_deskew_and_contrast(
    rgb: np.ndarray,
    *,
    apply_deskew: bool = True,
    apply_clahe: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Apply conservative deskew (only small validated angles) and gentle CLAHE contrast."""
    out = rgb
    skew_deg = 0.0
    if apply_deskew:
        skew_deg = estimate_skew_angle(out)
        if abs(skew_deg) >= 1.2:
            h, w = out.shape[:2]
            mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), skew_deg, 1.0)
            out = cv2.warpAffine(
                out,
                mat,
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
    if apply_clahe:
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        out = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2RGB)
    return np.ascontiguousarray(out), {"skew_angle_deg": round(skew_deg, 3)}


def split_image_tiles(
    rgb: np.ndarray,
    *,
    rows: int = 2,
    cols: int = 1,
    overlap_px: int = 80,
) -> List[Tuple[int, int, np.ndarray]]:
    """Split a tall/high-res page into overlapping tiles (x_offset, y_offset, tile_rgb)."""
    h, w = rgb.shape[:2]
    if rows <= 1 and cols <= 1:
        return [(0, 0, rgb)]

    tiles: List[Tuple[int, int, np.ndarray]] = []
    step_y = max(1, h // rows)
    step_x = max(1, w // cols)
    for r in range(rows):
        y0 = max(0, r * step_y - (overlap_px if r > 0 else 0))
        y1 = h if r == rows - 1 else min(h, (r + 1) * step_y + overlap_px)
        for c in range(cols):
            x0 = max(0, c * step_x - (overlap_px if c > 0 else 0))
            x1 = w if c == cols - 1 else min(w, (c + 1) * step_x + overlap_px)
            tiles.append((x0, y0, np.ascontiguousarray(rgb[y0:y1, x0:x1])))
    return tiles
