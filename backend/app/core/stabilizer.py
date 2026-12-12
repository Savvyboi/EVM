"""Feature-based video stabilization, ROI tracking, and inverse warping."""

from __future__ import annotations

from typing import Callable, Literal

import cv2
import numpy as np


def _build_roi_mask(
    height: int,
    width: int,
    roi: tuple[int, int, int, int] | None,
    margin: int = 8,
) -> np.ndarray:
    """Create a uint8 feature-detection mask covering the ROI or inset full frame."""
    mask = np.zeros((height, width), dtype=np.uint8)
    if roi is not None:
        x, y, w, h = roi
        x0 = max(0, min(width - 1, int(x)))
        y0 = max(0, min(height - 1, int(y)))
        x1 = max(x0 + 1, min(width, int(x + w)))
        y1 = max(y0 + 1, min(height, int(y + h)))
        mask[y0:y1, x0:x1] = 255
    else:
        mx = min(margin, max(0, width // 10))
        my = min(margin, max(0, height // 10))
        mask[my : height - my, mx : width - mx] = 255
    return mask


def _detect_features(
    gray: np.ndarray,
    roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray | None:
    """Detect Shi-Tomasi corners with automatic fallback if a small ROI has few features."""
    h, w = gray.shape[:2]
    mask = _build_roi_mask(h, w, roi)

    pts = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=400,
        qualityLevel=0.01,
        minDistance=10,
        blockSize=7,
        mask=mask,
    )
    if pts is not None and len(pts) >= 12:
        return pts.astype(np.float32)

    if roi is not None:
        pts_relaxed = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=400,
            qualityLevel=0.001,
            minDistance=5,
            blockSize=5,
            mask=mask,
        )
        if pts_relaxed is not None and len(pts_relaxed) >= 8:
            return pts_relaxed.astype(np.float32)

        # Fallback to full-frame mask if ROI itself is completely featureless
        full_mask = _build_roi_mask(h, w, None)
        pts_full = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=400,
            qualityLevel=0.01,
            minDistance=10,
            blockSize=7,
            mask=full_mask,
        )
        if pts_full is not None:
            return pts_full.astype(np.float32)

    return pts.astype(np.float32) if pts is not None else None


def _estimate_matrix(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    method: Literal["lk_affine", "homography"],
) -> np.ndarray | None:
    """Estimate a 3x3 transform mapping src_pts -> dst_pts."""
    if len(src_pts) < 4:
        return None

    if method == "homography":
        H, _ = cv2.findHomography(
            src_pts,
            dst_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=2.5,
        )
        if H is None or abs(np.linalg.det(H)) < 1e-6:
            return None
        return H.astype(np.float64)

    if len(src_pts) < 3:
        return None
    m_2x3, _ = cv2.estimateAffinePartial2D(
        src_pts,
        dst_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=2.0,
    )
    if m_2x3 is None:
        return None
    M = np.eye(3, dtype=np.float64)
    M[:2, :] = m_2x3
    if abs(np.linalg.det(M[:2, :2])) < 1e-6:
        return None
    return M


def compute_transforms(
    frames_bgr: np.ndarray,
    roi: tuple[int, int, int, int] | None = None,
    method: Literal["lk_affine", "homography"] = "lk_affine",
    progress_cb: Callable[[float], None] | None = None,
) -> list[np.ndarray]:
    """Compute per-frame 3x3 transforms mapping Frame t -> Frame 0 (stabilized) space.

    Uses direct Frame 0 -> Frame t optical flow initialized from Frame t-1's predicted
    point positions (eliminating accumulated drift), with forward-backward consistency
    filtering and incremental fallback for extreme motion.
    """
    n_frames = len(frames_bgr)
    if n_frames == 0:
        return []

    transforms: list[np.ndarray] = [np.eye(3, dtype=np.float64)]
    if n_frames == 1:
        if progress_cb:
            progress_cb(1.0)
        return transforms

    gray0 = cv2.cvtColor(frames_bgr[0], cv2.COLOR_BGR2GRAY)
    ref_pts = _detect_features(gray0, roi=roi)
    if ref_pts is None or len(ref_pts) < 4:
        for t in range(1, n_frames):
            transforms.append(np.eye(3, dtype=np.float64))
            if progress_cb:
                progress_cb((t + 1) / n_frames)
        return transforms

    curr_pts = ref_pts.copy()
    prev_gray = gray0

    lk_params = dict(
        winSize=(21, 21),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )

    for t in range(1, n_frames):
        gray_t = cv2.cvtColor(frames_bgr[t], cv2.COLOR_BGR2GRAY)
        M_t: np.ndarray | None = None

        # 1. Direct Frame 0 -> Frame t LK with initial flow guess from Frame t-1
        p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            gray0,
            gray_t,
            ref_pts,
            curr_pts.copy(),
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            **lk_params,
        )
        if p1 is not None and st_fwd is not None:
            p0_back, st_back, _ = cv2.calcOpticalFlowPyrLK(
                gray_t,
                gray0,
                p1,
                ref_pts.copy(),
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                **lk_params,
            )
            if p0_back is not None and st_back is not None:
                fb_err = np.linalg.norm(
                    p0_back.reshape(-1, 2) - ref_pts.reshape(-1, 2), axis=1
                )
                good = (st_fwd.ravel() == 1) & (st_back.ravel() == 1) & (fb_err < 1.5)
                if int(np.sum(good)) >= 6:
                    src = p1.reshape(-1, 2)[good]
                    dst = ref_pts.reshape(-1, 2)[good]
                    M_t = _estimate_matrix(src, dst, method=method)

        # 2. Fallback: incremental Frame t-1 -> Frame t composed with M_{t-1}
        if M_t is None:
            inc_pts = cv2.goodFeaturesToTrack(
                prev_gray, maxCorners=250, qualityLevel=0.01, minDistance=10, blockSize=7
            )
            if inc_pts is not None and len(inc_pts) >= 6:
                p_next, st_inc, _ = cv2.calcOpticalFlowPyrLK(
                    prev_gray, gray_t, inc_pts, None, **lk_params
                )
                if p_next is not None and st_inc is not None:
                    good_inc = st_inc.ravel() == 1
                    if int(np.sum(good_inc)) >= 6:
                        M_step = _estimate_matrix(
                            p_next.reshape(-1, 2)[good_inc],
                            inc_pts.reshape(-1, 2)[good_inc],
                            method=method,
                        )
                        if M_step is not None:
                            M_t = transforms[-1] @ M_step

        # 3. Last-resort fallback: reuse previous frame transform
        if M_t is None:
            M_t = transforms[-1].copy()

        transforms.append(M_t)
        try:
            M_inv = np.linalg.inv(M_t)
            curr_pts = cv2.perspectiveTransform(ref_pts, M_inv).astype(np.float32)
        except np.linalg.LinAlgError:
            curr_pts = ref_pts.copy()

        prev_gray = gray_t
        if progress_cb:
            progress_cb((t + 1) / n_frames)

    return transforms


def warp_frames(
    frames: np.ndarray,
    transforms: list[np.ndarray],
    border_mode: int = cv2.BORDER_REPLICATE,
    border_value: float | tuple[float, ...] = 0.0,
) -> np.ndarray:
    """Warp frames using per-frame 3x3 transformation matrices."""
    if len(frames) != len(transforms):
        raise ValueError(
            f"Frame count ({len(frames)}) != transform count ({len(transforms)})"
        )
    if len(frames) == 0:
        return frames.copy()

    _, h, w = frames.shape[:3]
    out = np.empty_like(frames)
    bval = (
        (float(border_value),) * frames.shape[3]
        if isinstance(border_value, (int, float)) and frames.ndim == 4
        else border_value
    )

    for t, M in enumerate(transforms):
        if np.allclose(M[2], [0.0, 0.0, 1.0], atol=1e-6):
            out[t] = cv2.warpAffine(
                frames[t],
                M[:2].astype(np.float64),
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=border_mode,
                borderValue=bval,
            )
        else:
            out[t] = cv2.warpPerspective(
                frames[t],
                M.astype(np.float64),
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=border_mode,
                borderValue=bval,
            )
    return out


def unwarp_frames(
    frames: np.ndarray,
    transforms: list[np.ndarray],
    border_mode: int = cv2.BORDER_REPLICATE,
    border_value: float | tuple[float, ...] = 0.0,
) -> np.ndarray:
    """Warp frames back from stabilized coordinates to original camera coordinates."""
    inv_transforms = [np.linalg.inv(M) for M in transforms]
    return warp_frames(
        frames,
        inv_transforms,
        border_mode=border_mode,
        border_value=border_value,
    )


def compute_motion_mse(frames_bgr: np.ndarray, crop_margin: int = 24) -> float:
    """Compute mean consecutive-frame squared pixel error in the interior region."""
    if len(frames_bgr) < 2:
        return 0.0
    _, h, w = frames_bgr.shape[:3]
    m = min(crop_margin, max(0, min(h, w) // 8))
    interior = frames_bgr[:, m : h - m, m : w - m].astype(np.float32)
    diffs = interior[1:] - interior[:-1]
    return float(np.mean(diffs * diffs))
