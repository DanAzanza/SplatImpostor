"""Color-space conversion utilities (IEC 61966-2-1 sRGB <-> Linear & Rec.709)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def srgb_to_linear(rgb: ArrayLike) -> NDArray[np.float32]:
    """Convert sRGB values in [0, 1] to linear RGB float32."""
    arr = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    low = arr / np.float32(12.92)
    high = np.power((arr + np.float32(0.055)) / np.float32(1.055), np.float32(2.4))
    return np.where(arr <= np.float32(0.04045), low, high).astype(np.float32)


def linear_to_srgb(rgb: ArrayLike) -> NDArray[np.float32]:
    """Convert linear RGB values in [0, 1] to sRGB float32."""
    arr = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    low = arr * np.float32(12.92)
    high = np.float32(1.055) * np.power(arr, np.float32(1.0 / 2.4)) - np.float32(0.055)
    return np.where(arr <= np.float32(0.0031308), low, high).astype(np.float32)


def rec709_luminance(rgb: ArrayLike) -> NDArray[np.float32]:
    """Compute Rec.709 linear luminance along the last axis (size >= 3)."""
    arr = np.asarray(rgb, dtype=np.float32)
    return (
        np.float32(0.2126) * arr[..., 0]
        + np.float32(0.7152) * arr[..., 1]
        + np.float32(0.0722) * arr[..., 2]
    ).astype(np.float32)
