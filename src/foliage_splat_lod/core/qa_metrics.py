"""Pure-NumPy image metrics and contact sheet compositor for Visual-QA.

Operates strictly on in-memory (H, W, 4) float32 RGBA arrays (top-to-bottom row
order for visual composition). Zero file I/O and zero PIL dependency so this
module runs identically inside Blender 5.3+ and host pytest.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .color import rec709_luminance
from .types import VisualQaMetrics

Float32Array = NDArray[np.float32]

# Compact 5x7 ASCII bitmap font (uppercase + digits + punctuation) for labels
_FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": (".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "B": ("####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."),
    "C": (".####", "#....", "#....", "#....", "#....", "#....", ".####"),
    "D": ("####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."),
    "E": ("#####", "#....", "#....", "####.", "#....", "#....", "#####"),
    "F": ("#####", "#....", "#....", "####.", "#....", "#....", "#...."),
    "G": (".####", "#....", "#....", "#.###", "#...#", "#...#", ".####"),
    "H": ("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "I": (".###.", "..#..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "J": ("..###", "...#.", "...#.", "...#.", "#..#.", "#..#.", ".##.."),
    "K": ("#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"),
    "L": ("#....", "#....", "#....", "#....", "#....", "#....", "#####"),
    "M": ("#...#", "##.##", "#.#.#", "#...#", "#...#", "#...#", "#...#"),
    "N": ("#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#", "#...#"),
    "O": (".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "P": ("####.", "#...#", "#...#", "####.", "#....", "#....", "#...."),
    "Q": (".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"),
    "R": ("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"),
    "S": (".####", "#....", "#....", ".###.", "....#", "....#", "####."),
    "T": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    "U": ("#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "V": ("#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."),
    "W": ("#...#", "#...#", "#...#", "#...#", "#.#.#", "##.##", "#...#"),
    "X": ("#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"),
    "Y": ("#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."),
    "Z": ("#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"),
    "0": (".###.", "#..##", "#.#.#", "#.#.#", "##..#", "#...#", ".###."),
    "1": ("..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "2": (".###.", "#...#", "....#", "..##.", ".#...", "#....", "#####"),
    "3": ("####.", "....#", "....#", ".###.", "....#", "....#", "####."),
    "4": ("#...#", "#...#", "#...#", "#####", "....#", "....#", "....#"),
    "5": ("#####", "#....", "####.", "....#", "....#", "#...#", ".###."),
    "6": (".###.", "#....", "####.", "#...#", "#...#", "#...#", ".###."),
    "7": ("#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."),
    "8": (".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."),
    "9": (".###.", "#...#", "#...#", ".####", "....#", "....#", ".###."),
    "-": (".....", ".....", ".....", "#####", ".....", ".....", "....."),
    "_": (".....", ".....", ".....", ".....", ".....", ".....", "#####"),
    ":": (".....", "..#..", "..#..", ".....", "..#..", "..#..", "....."),
    ".": (".....", ".....", ".....", ".....", ".....", "..#..", "..#.."),
    "/": ("....#", "....#", "...#.", "..#..", ".#...", "#....", "#...."),
    "(": ("...#.", "..#..", ".#...", ".#...", ".#...", "..#..", "...#."),
    ")": (".#...", "..#..", "...#.", "...#.", "...#.", "..#..", ".#..."),
    "%": ("##..#", "##.#.", "...#.", "..#..", ".#...", ".#.##", "#..##"),
    " ": (".....", ".....", ".....", ".....", ".....", ".....", "....."),
}


def _erode_mask(mask: NDArray[np.bool_], iterations: int = 1) -> NDArray[np.bool_]:
    out = mask.copy()
    for _ in range(iterations):
        if out.shape[0] < 3 or out.shape[1] < 3:
            return np.zeros_like(out)
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        eroded = np.ones_like(out, dtype=bool)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                eroded &= padded[dy : dy + out.shape[0], dx : dx + out.shape[1]]
        out = eroded
    return out


def compute_mask_iou(
    rgba_a: Float32Array,
    rgba_b: Float32Array,
    alpha_threshold: float = 0.1,
) -> float:
    """Compute alpha-mask Intersection-over-Union between two identically sized RGBA images."""
    if rgba_a.shape != rgba_b.shape:
        raise ValueError(f"Image shape mismatch: {rgba_a.shape} vs {rgba_b.shape}")
    mask_a = rgba_a[..., 3] >= alpha_threshold
    mask_b = rgba_b[..., 3] >= alpha_threshold
    union = int(np.count_nonzero(mask_a | mask_b))
    if union == 0:
        return 0.0
    inter = int(np.count_nonzero(mask_a & mask_b))
    return float(inter) / float(union)


def compute_contrast_metrics(
    rgba_ref: Float32Array,
    rgba_test: Float32Array,
    alpha_threshold: float = 0.2,
    erode_px: int = 2,
) -> dict[str, float]:
    """Compare interior Laplacian variance and luminance std (anti-cotton-ball check)."""
    if rgba_ref.shape != rgba_test.shape:
        raise ValueError(f"Image shape mismatch: {rgba_ref.shape} vs {rgba_test.shape}")

    def _stats(rgba: Float32Array) -> tuple[float, float]:
        mask = _erode_mask(rgba[..., 3] >= alpha_threshold, iterations=erode_px)
        if int(np.count_nonzero(mask)) < 16:
            mask = rgba[..., 3] >= alpha_threshold
        if int(np.count_nonzero(mask)) < 4:
            return 0.0, 0.0
        luma = rec709_luminance(rgba[..., :3])
        padded = np.pad(luma, 1, mode="edge")
        lap = (
            4.0 * luma
            - padded[:-2, 1:-1]
            - padded[2:, 1:-1]
            - padded[1:-1, :-2]
            - padded[1:-1, 2:]
        )
        return float(np.var(lap[mask])), float(np.std(luma[mask]))

    lap_ref, std_ref = _stats(rgba_ref)
    lap_test, std_test = _stats(rgba_test)
    return {
        "laplacian_ref": lap_ref,
        "laplacian_test": lap_test,
        "laplacian_ratio": lap_test / max(lap_ref, 1e-8),
        "luma_std_ref": std_ref,
        "luma_std_test": std_test,
        "luma_std_ratio": std_test / max(std_ref, 1e-8),
    }


def compute_color_fidelity(
    rgba_ref: Float32Array,
    rgba_test: Float32Array,
    alpha_threshold: float = 0.2,
) -> dict[str, float]:
    """Compare mean luminance and RGB channels within each image's canopy mask."""
    mask_ref = rgba_ref[..., 3] >= alpha_threshold
    mask_test = rgba_test[..., 3] >= alpha_threshold
    if not np.any(mask_ref) or not np.any(mask_test):
        return {
            "luma_ref": 0.0,
            "luma_test": 0.0,
            "luma_delta_pct": 100.0,
            "max_rgb_drift": 1.0,
        }
    rgb_ref = np.mean(rgba_ref[..., :3][mask_ref], axis=0)
    rgb_test = np.mean(rgba_test[..., :3][mask_test], axis=0)
    luma_ref = float(rec709_luminance(rgb_ref))
    luma_test = float(rec709_luminance(rgb_test))
    luma_delta_pct = abs(luma_test - luma_ref) / max(luma_ref, 1e-6) * 100.0
    max_rgb_drift = float(np.max(np.abs(rgb_test - rgb_ref)))
    return {
        "luma_ref": luma_ref,
        "luma_test": luma_test,
        "luma_delta_pct": luma_delta_pct,
        "max_rgb_drift": max_rgb_drift,
        "rgb_ref_r": float(rgb_ref[0]),
        "rgb_ref_g": float(rgb_ref[1]),
        "rgb_ref_b": float(rgb_ref[2]),
        "rgb_test_r": float(rgb_test[0]),
        "rgb_test_g": float(rgb_test[1]),
        "rgb_test_b": float(rgb_test[2]),
    }


def compute_relighting_metrics(
    rgba_left: Float32Array,
    rgba_right: Float32Array,
    alpha_threshold: float = 0.1,
) -> dict[str, float]:
    """Measure directional Sun relighting response on Left vs Right canopy halves."""

    def _side_stats(rgba: Float32Array) -> tuple[float, float, float]:
        mask = rgba[..., 3] >= alpha_threshold
        coverage = float(np.mean(mask))
        if not np.any(mask):
            return 0.0, 0.0, 0.0
        _ys, xs = np.where(mask)
        x_mid = float(np.mean(xs))
        x_idx = np.arange(rgba.shape[1])[None, :]
        left_mask = mask & (x_idx < x_mid)
        right_mask = mask & (x_idx >= x_mid)
        luma = rec709_luminance(rgba[..., :3])
        l_mean = float(np.mean(luma[left_mask])) if np.any(left_mask) else 0.0
        r_mean = float(np.mean(luma[right_mask])) if np.any(right_mask) else 0.0
        return coverage, l_mean, r_mean

    cov_l, l_when_left, r_when_left = _side_stats(rgba_left)
    cov_r, l_when_right, r_when_right = _side_stats(rgba_right)
    ratio_left = l_when_left / max(r_when_left, 1e-6)
    ratio_right = r_when_right / max(l_when_right, 1e-6)
    return {
        "coverage_left": cov_l,
        "coverage_right": cov_r,
        "sun_left_luma_left": l_when_left,
        "sun_left_luma_right": r_when_left,
        "sun_left_ratio": ratio_left,
        "sun_right_luma_left": l_when_right,
        "sun_right_luma_right": r_when_right,
        "sun_right_ratio": ratio_right,
    }


def evaluate_visual_qa(
    side_lod0: Float32Array,
    side_lod1: Float32Array,
    side_lod2: Float32Array,
    top_lod0: Float32Array,
    top_lod1: Float32Array,
    relight_left: Float32Array,
    relight_right: Float32Array,
    max_floater_pct: float,
) -> VisualQaMetrics:
    """Evaluate all 5 mandatory Visual-QA criteria and return structured pass/fail metrics."""
    iou_s1 = compute_mask_iou(side_lod0, side_lod1)
    iou_s2 = compute_mask_iou(side_lod0, side_lod2)
    iou_t1 = compute_mask_iou(top_lod0, top_lod1)
    contrast = compute_contrast_metrics(side_lod0, side_lod1)
    color = compute_color_fidelity(side_lod0, side_lod1)
    relight = compute_relighting_metrics(relight_left, relight_right)

    checks = {
        "iou_side_lod0_lod1": iou_s1 >= 0.78,
        "iou_side_lod0_lod2": iou_s2 >= 0.68,
        "iou_topdown_lod0_lod1": iou_t1 >= 0.75,
        "anti_cotton_contrast_std": contrast["luma_std_ratio"] >= 0.45,
        "anti_cotton_contrast_laplacian": contrast["laplacian_ratio"] >= 0.45,
        "luma_delta_lod1": color["luma_delta_pct"] <= 15.0,
        "relight_non_empty": (
            relight["coverage_left"] >= 0.05 and relight["coverage_right"] >= 0.05
        ),
        "relight_sun_left": relight["sun_left_ratio"] >= 1.25,
        "relight_sun_right": relight["sun_right_ratio"] >= 1.25,
        "zero_floaters": max_floater_pct == 0.0,
    }
    return VisualQaMetrics(
        iou_side_lod0_lod1=iou_s1,
        iou_side_lod0_lod2=iou_s2,
        iou_topdown_lod0_lod1=iou_t1,
        contrast_laplacian_ratio_lod1=contrast["laplacian_ratio"],
        contrast_luma_std_ratio_lod1=contrast["luma_std_ratio"],
        luma_delta_pct_lod1=color["luma_delta_pct"],
        max_rgb_drift_lod1=color["max_rgb_drift"],
        relight_coverage_left=relight["coverage_left"],
        relight_coverage_right=relight["coverage_right"],
        relight_sun_left_ratio=relight["sun_left_ratio"],
        relight_sun_right_ratio=relight["sun_right_ratio"],
        max_floater_pct=max_floater_pct,
        checks=checks,
    )


def _draw_text(
    canvas: Float32Array,
    text: str,
    x0: int,
    y0: int,
    scale: int = 2,
    color: tuple[float, float, float, float] = (0.95, 0.96, 0.97, 1.0),
) -> None:
    h, w, _ = canvas.shape
    cx = x0
    col = np.asarray(color, dtype=np.float32)
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for row_idx, row_str in enumerate(glyph):
            for col_idx, pixel in enumerate(row_str):
                if pixel != "#":
                    continue
                py = y0 + row_idx * scale
                px = cx + col_idx * scale
                py_end = min(py + scale, h)
                px_end = min(px + scale, w)
                if py >= 0 and px >= 0 and py < h and px < w:
                    canvas[py:py_end, px:px_end] = col
        cx += 6 * scale


def compose_contact_sheet(
    tiles: list[tuple[str, Float32Array]],
    cols: int = 4,
    pad: int = 8,
    header_h: int = 28,
    bg_rgba: tuple[float, float, float, float] = (0.14, 0.16, 0.18, 1.0),
) -> Float32Array:
    """Composite labeled top-down RGBA tiles into a single contact sheet image."""
    if not tiles:
        raise ValueError("compose_contact_sheet requires at least one tile")
    tile_h, tile_w, _ = tiles[0][1].shape
    n_tiles = len(tiles)
    rows = (n_tiles + cols - 1) // cols
    sheet_w = cols * tile_w + (cols + 1) * pad
    sheet_h = rows * (tile_h + header_h) + (rows + 1) * pad
    sheet = np.empty((sheet_h, sheet_w, 4), dtype=np.float32)
    sheet[:, :] = np.array([0.08, 0.09, 0.10, 1.0], dtype=np.float32)

    bg = np.asarray(bg_rgba[:3], dtype=np.float32)
    for idx, (label, rgba) in enumerate(tiles):
        if rgba.shape != (tile_h, tile_w, 4):
            raise ValueError(
                f"Tile '{label}' shape {rgba.shape} does not match {(tile_h, tile_w, 4)}"
            )
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (tile_h + header_h + pad)
        sheet[y0 : y0 + header_h, x0 : x0 + tile_w] = np.array(
            [0.12, 0.14, 0.17, 1.0], dtype=np.float32
        )
        _draw_text(sheet, label, x0 + 8, y0 + 7, scale=2)

        alpha = np.clip(rgba[..., 3:4], 0.0, 1.0)
        comp = rgba[..., :3] * alpha + bg * (1.0 - alpha)
        img_y0 = y0 + header_h
        sheet[img_y0 : img_y0 + tile_h, x0 : x0 + tile_w, :3] = np.clip(comp, 0.0, 1.0)
        sheet[img_y0 : img_y0 + tile_h, x0 : x0 + tile_w, 3] = 1.0

    return sheet
