"""Gaussian and Laplacian spatial pyramid builders and reconstructors."""

from __future__ import annotations

import cv2
import numpy as np


def clamp_pyramid_levels(height: int, width: int, levels: int) -> int:
    """Clamp pyramid depth so the coarsest level remains at least 4x4 pixels."""
    min_dim = max(4, min(height, width))
    max_levels = max(1, int(np.floor(np.log2(min_dim))) - 1)
    return max(1, min(int(levels), max_levels))


def build_gaussian_pyramid(frame: np.ndarray, levels: int) -> list[np.ndarray]:
    """Build a float32 Gaussian pyramid [G_0, G_1, ..., G_{L-1}]."""
    img = np.asarray(frame, dtype=np.float32)
    effective_levels = clamp_pyramid_levels(img.shape[0], img.shape[1], levels)
    pyramid: list[np.ndarray] = [img]
    current = img
    for _ in range(1, effective_levels):
        current = cv2.pyrDown(current)
        pyramid.append(current)
    return pyramid


def build_laplacian_pyramid(frame: np.ndarray, levels: int) -> list[np.ndarray]:
    """Build a float32 Laplacian pyramid [L_0, ..., L_{L-2}, G_{L-1}]."""
    gauss = build_gaussian_pyramid(frame, levels)
    laplacian: list[np.ndarray] = []
    for i in range(len(gauss) - 1):
        h, w = gauss[i].shape[:2]
        upsampled = cv2.pyrUp(gauss[i + 1], dstsize=(w, h))
        laplacian.append((gauss[i] - upsampled).astype(np.float32))
    laplacian.append(gauss[-1].astype(np.float32))
    return laplacian


def collapse_laplacian_pyramid(pyramid: list[np.ndarray]) -> np.ndarray:
    """Reconstruct a full-resolution frame from a Laplacian pyramid."""
    if not pyramid:
        raise ValueError("Cannot collapse an empty pyramid")
    img = np.asarray(pyramid[-1], dtype=np.float32)
    for i in range(len(pyramid) - 2, -1, -1):
        h, w = pyramid[i].shape[:2]
        img = cv2.pyrUp(img, dstsize=(w, h)) + pyramid[i]
    return img.astype(np.float32)


def upsample_level_to_shape(
    level_img: np.ndarray, level_shapes: list[tuple[int, int]]
) -> np.ndarray:
    """Upsample the coarsest Gaussian level back to full frame resolution."""
    img = np.asarray(level_img, dtype=np.float32)
    for i in range(len(level_shapes) - 2, -1, -1):
        h, w = level_shapes[i]
        img = cv2.pyrUp(img, dstsize=(w, h))
    return img.astype(np.float32)
