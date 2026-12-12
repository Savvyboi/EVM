"""Feature-based video stabilization, ROI tracking, and inverse warping."""

from __future__ import annotations

from typing import Callable, Literal

import cv2
import numpy as np

from app.core.temporal_filter import lowpass_trajectory_1d


def _to_bgr_u8(frame_bgr: np.ndarray) -> np.ndarray:
    """Ensure a uint8 [0, 255] BGR frame for feature detection and optical flow."""
    if frame_bgr.dtype == np.uint8:
        return frame_bgr
    return np.clip(frame_bgr * 255.0, 0.0, 255.0).astype(np.uint8)


def _frame_to_gray_u8(frame_bgr: np.ndarray) -> np.ndarray:
    """Convert a uint8 [0, 255] or float32 [0, 1] BGR frame to uint8 grayscale."""
    return cv2.cvtColor(_to_bgr_u8(frame_bgr), cv2.COLOR_BGR2GRAY)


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
    ref_idx: int = 0,
) -> list[np.ndarray]:
    """Compute per-frame 3x3 transforms mapping Frame t -> Frame ref_idx (stabilized) space.

    Uses direct Frame ref_idx -> Frame t optical flow initialized from the previous
    tracked frame's predicted point positions (eliminating accumulated drift), with
    forward-backward consistency filtering and incremental fallback for extreme motion.
    """
    n_frames = len(frames_bgr)
    if n_frames == 0:
        return []

    ref_idx = max(0, min(n_frames - 1, int(ref_idx)))
    transforms: list[np.ndarray] = [np.eye(3, dtype=np.float64) for _ in range(n_frames)]
    if n_frames == 1:
        if progress_cb:
            progress_cb(1.0)
        return transforms

    gray_ref = _frame_to_gray_u8(frames_bgr[ref_idx])
    ref_pts = _detect_features(gray_ref, roi=roi)
    if ref_pts is None or len(ref_pts) < 4:
        if progress_cb:
            progress_cb(1.0)
        return transforms

    lk_params = dict(
        winSize=(21, 21),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )

    done_count = 1
    if progress_cb:
        progress_cb(done_count / n_frames)

    for indices in (range(ref_idx + 1, n_frames), range(ref_idx - 1, -1, -1)):
        curr_pts = ref_pts.copy()
        prev_gray = gray_ref
        prev_M = np.eye(3, dtype=np.float64)

        for t in indices:
            gray_t = _frame_to_gray_u8(frames_bgr[t])
            M_t: np.ndarray | None = None

            # 1. Direct Frame ref_idx -> Frame t LK with initial flow guess from previous frame
            p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
                gray_ref,
                gray_t,
                ref_pts,
                curr_pts.copy(),
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                **lk_params,
            )
            if p1 is not None and st_fwd is not None:
                p0_back, st_back, _ = cv2.calcOpticalFlowPyrLK(
                    gray_t,
                    gray_ref,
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

            # 2. Fallback: incremental prev -> t composed with prev_M
            if M_t is None:
                inc_mask: np.ndarray | None = None
                if roi is not None:
                    rx, ry, rw, rh = roi
                    corners_ref = np.array(
                        [[[rx, ry], [rx + rw, ry], [rx + rw, ry + rh], [rx, ry + rh]]],
                        dtype=np.float32,
                    )
                    try:
                        inv_prev = np.linalg.inv(prev_M)
                        warped_corners = cv2.perspectiveTransform(corners_ref, inv_prev)[0]
                        poly = np.rint(warped_corners).astype(np.int32)
                        inc_mask = np.zeros(prev_gray.shape[:2], dtype=np.uint8)
                        cv2.fillConvexPoly(inc_mask, poly, 255)
                        if np.count_nonzero(inc_mask) == 0:
                            inc_mask = None
                    except np.linalg.LinAlgError:
                        inc_mask = None

                inc_pts = cv2.goodFeaturesToTrack(
                    prev_gray,
                    maxCorners=250,
                    qualityLevel=0.01,
                    minDistance=10,
                    blockSize=7,
                    mask=inc_mask,
                )
                if (inc_pts is None or len(inc_pts) < 6) and inc_mask is not None:
                    inc_pts = cv2.goodFeaturesToTrack(
                        prev_gray,
                        maxCorners=250,
                        qualityLevel=0.001,
                        minDistance=5,
                        blockSize=5,
                        mask=inc_mask,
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
                                M_t = prev_M @ M_step

            # 3. Last-resort fallback: reuse previous frame transform
            if M_t is None:
                M_t = prev_M.copy()

            transforms[t] = M_t
            prev_M = M_t
            try:
                M_inv = np.linalg.inv(M_t)
                curr_pts = cv2.perspectiveTransform(ref_pts, M_inv).astype(np.float32)
            except np.linalg.LinAlgError:
                curr_pts = ref_pts.copy()

            prev_gray = gray_t
            done_count += 1
            if progress_cb:
                progress_cb(done_count / n_frames)

    return transforms


def warp_frames(
    frames: np.ndarray,
    transforms: list[np.ndarray],
    border_mode: int = cv2.BORDER_REPLICATE,
    border_value: float | tuple[float, ...] = 0.0,
    clip_01: bool | None = None,
) -> np.ndarray:
    """Warp frames using per-frame 3x3 transformation matrices."""
    if len(frames) != len(transforms):
        raise ValueError(
            f"Frame count ({len(frames)}) != transform count ({len(transforms)})"
        )
    if len(frames) == 0:
        return frames.copy()

    should_clip = False
    if frames.dtype == np.float32:
        if clip_01 is True:
            should_clip = True
        elif clip_01 is None:
            should_clip = float(np.min(frames)) >= 0.0 and float(np.max(frames)) <= 1.0

    _, h, w = frames.shape[:3]
    out = np.empty_like(frames)
    bval = (
        (float(border_value),) * frames.shape[3]
        if isinstance(border_value, (int, float)) and frames.ndim == 4
        else border_value
    )

    for t, M in enumerate(transforms):
        if np.allclose(M[2], [0.0, 0.0, 1.0], atol=1e-6):
            warped = cv2.warpAffine(
                frames[t],
                M[:2].astype(np.float64),
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=border_mode,
                borderValue=bval,
            )
        else:
            warped = cv2.warpPerspective(
                frames[t],
                M.astype(np.float64),
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=border_mode,
                borderValue=bval,
            )
        if should_clip:
            np.clip(warped, 0.0, 1.0, out=warped)
        out[t] = warped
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
        clip_01=False,
    )


def compute_motion_mse(
    frames_bgr: np.ndarray,
    crop_margin: int = 24,
    roi: tuple[int, int, int, int] | None = None,
) -> float:
    """Compute mean consecutive-frame squared pixel error in the ROI or interior region."""
    if len(frames_bgr) < 2:
        return 0.0
    _, h, w = frames_bgr.shape[:3]
    if roi is not None:
        rx, ry, rw, rh = roi
        x0 = max(0, min(w - 1, int(rx)))
        y0 = max(0, min(h - 1, int(ry)))
        x1 = max(x0 + 1, min(w, int(rx + rw)))
        y1 = max(y0 + 1, min(h, int(ry + rh)))
        ew, eh = x1 - x0, y1 - y0
        inset = max(2, min(ew, eh) // 10)
        if ew > 2 * inset and eh > 2 * inset:
            interior = frames_bgr[:, y0 + inset : y1 - inset, x0 + inset : x1 - inset].astype(
                np.float32
            )
        else:
            interior = frames_bgr[:, y0:y1, x0:x1].astype(np.float32)
    else:
        m = min(crop_margin, max(0, min(h, w) // 8))
        interior = frames_bgr[:, m : h - m, m : w - m].astype(np.float32)
    diffs = interior[1:] - interior[:-1]
    if frames_bgr.dtype != np.uint8:
        diffs = diffs * np.float32(255.0)
    return float(np.mean(diffs * diffs))


def _clamp_roi(
    roi: tuple[int, int, int, int], width: int, height: int
) -> tuple[int, int, int, int]:
    rx, ry, rw, rh = roi
    x0 = max(0, min(width - 4, int(rx)))
    y0 = max(0, min(height - 4, int(ry)))
    w0 = max(4, min(width - x0, int(rw)))
    h0 = max(4, min(height - y0, int(rh)))
    return (x0, y0, w0, h0)


def _build_foreground_roi_mask(
    frame0_bgr: np.ndarray, roi: tuple[int, int, int, int]
) -> np.ndarray:
    """Build a foreground-weighted binary mask inside ROI using elliptical prior + border color distance."""
    h, w = frame0_bgr.shape[:2]
    rx, ry, rw, rh = _clamp_roi(roi, w, h)

    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    cx = (rw - 1) * 0.5
    cy = (rh - 1) * 0.5
    rx_rad = max(1.0, rw * 0.5)
    ry_rad = max(1.0, rh * 0.5)
    r_norm = np.sqrt(((xx - cx) / rx_rad) ** 2 + ((yy - cy) / ry_rad) ** 2)

    roi_patch = frame0_bgr[ry : ry + rh, rx : rx + rw].astype(np.float32)
    border_ring = r_norm > 0.96
    if np.count_nonzero(border_ring) >= 8:
        bg_pts = roi_patch[border_ring]
        if len(bg_pts) > 160:
            step = max(1, len(bg_pts) // 160)
            bg_pts = bg_pts[::step][:160]
        flat_roi = roi_patch.reshape(-1, 3)
        diff = flat_roi[:, None, :] - bg_pts[None, :, :]
        min_dist = np.sqrt(np.min(np.sum(diff * diff, axis=-1), axis=1)).reshape(rh, rw)

        center_region = r_norm <= 0.60
        center_p75 = (
            float(np.percentile(min_dist[center_region], 75))
            if np.any(center_region)
            else 0.0
        )
        thresh = max(12.0, center_p75 * 0.35)
        fg_local = (r_norm <= 0.95) & (min_dist >= thresh)
        if int(np.count_nonzero(fg_local)) < max(32, int(0.18 * rw * rh)):
            fg_local = r_norm <= 0.88
    else:
        fg_local = r_norm <= 0.88

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[ry : ry + rh, rx : rx + rw][fg_local] = 255
    return mask


def _detect_object_features(gray: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """Detect Shi-Tomasi features strictly inside the foreground ROI mask."""
    pts = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=300,
        qualityLevel=0.01,
        minDistance=5,
        blockSize=5,
        mask=mask,
    )
    if pts is not None and len(pts) >= 16:
        return pts.astype(np.float32)
    pts_relaxed = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=300,
        qualityLevel=0.002,
        minDistance=3,
        blockSize=5,
        mask=mask,
    )
    if pts_relaxed is not None and len(pts_relaxed) > 0:
        return pts_relaxed.astype(np.float32)
    return pts.astype(np.float32) if pts is not None else None


def _box_from_transform(
    M_t: np.ndarray, rx: int, ry: int, rw: int, rh: int
) -> list[float]:
    """Compute [cx, cy, w, h, angle_rad] in Frame t coordinates via inv(M_t)."""
    cx0 = rx + rw * 0.5
    cy0 = ry + rh * 0.5
    try:
        M_inv = np.linalg.inv(M_t)
    except np.linalg.LinAlgError:
        return [float(cx0), float(cy0), float(rw), float(rh), 0.0]

    pts = np.array([[[cx0, cy0], [cx0 + 1.0, cy0]]], dtype=np.float64)
    warped = cv2.perspectiveTransform(pts, M_inv)[0]
    cx_t, cy_t = float(warped[0, 0]), float(warped[0, 1])
    vx = float(warped[1, 0] - cx_t)
    vy = float(warped[1, 1] - cy_t)
    scale_t = float(np.hypot(vx, vy))
    angle_rad = float(np.arctan2(vy, vx))
    return [cx_t, cy_t, float(rw * scale_t), float(rh * scale_t), angle_rad]


def _estimate_similarity(
    src_pts: np.ndarray, dst_pts: np.ndarray, ransac_thresh: float = 2.0
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Estimate a 3x3 4-DOF similarity matrix (translation + rotation + uniform scale)."""
    if len(src_pts) < 3:
        return None, None
    m_2x3, inliers = cv2.estimateAffinePartial2D(
        src_pts,
        dst_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_thresh,
    )
    if m_2x3 is None:
        return None, None
    M = np.eye(3, dtype=np.float64)
    M[:2, :] = m_2x3
    det = float(np.linalg.det(M[:2, :2]))
    if not np.isfinite(det) or det <= 1e-4:
        return None, None
    return M, inliers


def compute_object_transforms(
    frames_bgr: np.ndarray,
    roi: tuple[int, int, int, int],
    progress_cb: Callable[[float], None] | None = None,
    ref_idx: int = 0,
) -> tuple[list[np.ndarray], list[list[float]]]:
    """Track an independently moving object inside ROI using 4-DOF similarity + anchor refinement.

    Returns:
        Tuple of (transforms, tracked_boxes) where transforms[t] maps Frame t -> Frame ref_idx,
        and tracked_boxes[t] is [cx, cy, w, h, angle_rad] in Frame t coordinates.
    """
    n_frames = len(frames_bgr)
    if n_frames == 0:
        return [], []

    ref_idx = max(0, min(n_frames - 1, int(ref_idx)))
    _, h, w = frames_bgr.shape[:3]
    rx, ry, rw, rh = _clamp_roi(roi, w, h)
    transforms: list[np.ndarray] = [np.eye(3, dtype=np.float64) for _ in range(n_frames)]
    ref_box = _box_from_transform(transforms[ref_idx], rx, ry, rw, rh)
    tracked_boxes: list[list[float]] = [list(ref_box) for _ in range(n_frames)]

    if n_frames == 1:
        if progress_cb:
            progress_cb(1.0)
        return transforms, tracked_boxes

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_ref = clahe.apply(_frame_to_gray_u8(frames_bgr[ref_idx]))
    fg_mask_ref = _build_foreground_roi_mask(_to_bgr_u8(frames_bgr[ref_idx]), (rx, ry, rw, rh))
    pts_ref = _detect_object_features(gray_ref, fg_mask_ref)

    if pts_ref is None or len(pts_ref) < 4:
        if progress_cb:
            progress_cb(1.0)
        return transforms, tracked_boxes

    corners_ref = np.array(
        [[[rx, ry], [rx + rw, ry], [rx + rw, ry + rh], [rx, ry + rh]]],
        dtype=np.float32,
    )
    lk_params = dict(
        winSize=(21, 21),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )

    initial_count = len(pts_ref)
    done_count = 1
    if progress_cb:
        progress_cb(done_count / n_frames)

    for indices in (range(ref_idx + 1, n_frames), range(ref_idx - 1, -1, -1)):
        prev_gray = gray_ref
        active_pts = pts_ref.copy()
        prev_M = np.eye(3, dtype=np.float64)

        anchor_gray = gray_ref
        anchor_pts = pts_ref.copy()
        M_anchor = np.eye(3, dtype=np.float64)
        prev_clean_gray = gray_ref
        prev_clean_mask = fg_mask_ref
        prev_clean_M = np.eye(3, dtype=np.float64)
        anchor_fail_streak = 0

        for t in indices:
            gray_t = clahe.apply(_frame_to_gray_u8(frames_bgr[t]))
            M_t: np.ndarray | None = None
            next_pts = active_pts
            step_ok = False

            # 1. Frame-to-frame similarity tracking with FB check < 1.8 px
            if len(active_pts) >= 4:
                p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
                    prev_gray, gray_t, active_pts, None, **lk_params
                )
                if p1 is not None and st_fwd is not None:
                    p0_back, st_back, _ = cv2.calcOpticalFlowPyrLK(
                        gray_t, prev_gray, p1, None, **lk_params
                    )
                    if p0_back is not None and st_back is not None:
                        fb_err = np.linalg.norm(
                            p0_back.reshape(-1, 2) - active_pts.reshape(-1, 2), axis=1
                        )
                        good = (st_fwd.ravel() == 1) & (st_back.ravel() == 1) & (fb_err < 1.8)
                        if int(np.sum(good)) >= 4:
                            src = p1.reshape(-1, 2)[good]
                            dst = active_pts.reshape(-1, 2)[good]
                            M_step, _ = _estimate_similarity(src, dst, ransac_thresh=2.0)
                            if M_step is not None:
                                step_scale = float(np.sqrt(np.linalg.det(M_step[:2, :2])))
                                step_shift = float(np.hypot(M_step[0, 2], M_step[1, 2]))
                                if 0.80 <= step_scale <= 1.25 and step_shift <= max(rw, rh) * 0.75:
                                    M_t = prev_M @ M_step
                                    next_pts = p1.reshape(-1, 1, 2)[good].astype(np.float32)
                                    step_ok = True

            if M_t is None:
                M_t = prev_M.copy()

            # 2. Refine against the last clean anchor when residual alignment error is small
            anchor_refined = False
            if len(anchor_pts) >= 6:
                try:
                    M_to_anchor = np.linalg.inv(M_anchor) @ M_t
                    warped_to_anchor = cv2.warpAffine(
                        gray_t,
                        M_to_anchor[:2].astype(np.float64),
                        (w, h),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    p1_a, st_fa, _ = cv2.calcOpticalFlowPyrLK(
                        anchor_gray, warped_to_anchor, anchor_pts, None, **lk_params
                    )
                    if p1_a is not None and st_fa is not None:
                        p0_a, st_ba, _ = cv2.calcOpticalFlowPyrLK(
                            warped_to_anchor, anchor_gray, p1_a, None, **lk_params
                        )
                        if p0_a is not None and st_ba is not None:
                            fb_a = np.linalg.norm(
                                p0_a.reshape(-1, 2) - anchor_pts.reshape(-1, 2), axis=1
                            )
                            good_a = (
                                (st_fa.ravel() == 1) & (st_ba.ravel() == 1) & (fb_a < 1.8)
                            )
                            if int(np.sum(good_a)) >= max(6, len(anchor_pts) // 3):
                                src_a = p1_a.reshape(-1, 2)[good_a]
                                dst_a = anchor_pts.reshape(-1, 2)[good_a]
                                med_disp = float(np.median(np.linalg.norm(src_a - dst_a, axis=1)))
                                M_res, inliers_a = _estimate_similarity(
                                    src_a, dst_a, ransac_thresh=1.5
                                )
                                if (
                                    M_res is not None
                                    and inliers_a is not None
                                    and med_disp < 5.0
                                    and int(np.sum(inliers_a)) >= 6
                                ):
                                    res_scale = float(np.sqrt(np.linalg.det(M_res[:2, :2])))
                                    res_rot = float(abs(np.arctan2(M_res[1, 0], M_res[0, 0])))
                                    inl_mask = inliers_a.ravel().astype(bool)
                                    src_h = np.concatenate(
                                        [src_a[inl_mask], np.ones((int(np.sum(inl_mask)), 1))],
                                        axis=1,
                                    )
                                    proj = (M_res[:2] @ src_h.T).T
                                    mean_err = float(
                                        np.mean(np.linalg.norm(proj - dst_a[inl_mask], axis=1))
                                    )
                                    if (
                                        0.92 <= res_scale <= 1.08
                                        and res_rot < 0.12
                                        and mean_err < 1.2
                                    ):
                                        M_t = M_anchor @ M_res @ M_to_anchor
                                        anchor_refined = True
                except np.linalg.LinAlgError:
                    pass

            # 3. Warp foreground ROI mask into Frame t and replenish features if needed
            try:
                M_inv = np.linalg.inv(M_t)
            except np.linalg.LinAlgError:
                M_inv = np.eye(3, dtype=np.float64)

            warped_fg = cv2.warpAffine(
                fg_mask_ref,
                M_inv[:2].astype(np.float64),
                (w, h),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            warped_corners = cv2.perspectiveTransform(corners_ref, M_inv)[0]
            poly_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(poly_mask, np.rint(warped_corners).astype(np.int32), 255)
            fg_mask_t = cv2.bitwise_and(warped_fg, poly_mask)

            # Keep only active points strictly inside the tracked foreground ROI
            if len(next_pts) > 0:
                coords = np.rint(next_pts.reshape(-1, 2)).astype(np.int32)
                in_bounds = (
                    (coords[:, 0] >= 0)
                    & (coords[:, 0] < w)
                    & (coords[:, 1] >= 0)
                    & (coords[:, 1] < h)
                )
                valid_idx = np.zeros(len(coords), dtype=bool)
                valid_idx[in_bounds] = (
                    fg_mask_t[coords[in_bounds, 1], coords[in_bounds, 0]] > 0
                )
                next_pts = next_pts[valid_idx]

            # Replenish Shi-Tomasi features inside fg_mask_t when < 40% of initial count remain
            if len(next_pts) < max(8, int(np.ceil(0.4 * initial_count))):
                fresh = _detect_object_features(gray_t, fg_mask_t)
                if fresh is not None and len(fresh) > 0:
                    if len(next_pts) == 0:
                        next_pts = fresh
                    else:
                        existing_xy = next_pts.reshape(-1, 2)
                        fresh_xy = fresh.reshape(-1, 2)
                        dists = np.linalg.norm(
                            fresh_xy[:, None, :] - existing_xy[None, :, :], axis=-1
                        )
                        keep_new = np.min(dists, axis=1) >= 4.0
                        if np.any(keep_new):
                            next_pts = np.concatenate([next_pts, fresh[keep_new]], axis=0)

            if anchor_refined:
                anchor_fail_streak = 0
            else:
                anchor_fail_streak += 1
                if anchor_fail_streak >= 3 and np.count_nonzero(prev_clean_mask) > 0:
                    cand_pts = _detect_object_features(prev_clean_gray, prev_clean_mask)
                    if cand_pts is not None and len(cand_pts) >= 8:
                        anchor_gray = prev_clean_gray
                        anchor_pts = cand_pts
                        M_anchor = prev_clean_M.copy()
                        anchor_fail_streak = 0

            transforms[t] = M_t
            tracked_boxes[t] = _box_from_transform(M_t, rx, ry, rw, rh)

            tracked_clean = (
                (step_ok or anchor_refined)
                and np.count_nonzero(fg_mask_t) > 0
                and len(next_pts) >= 4
            )
            if tracked_clean:
                prev_clean_gray = gray_t
                prev_clean_mask = fg_mask_t
                prev_clean_M = M_t.copy()

            prev_M = M_t
            prev_gray = gray_t
            active_pts = next_pts
            done_count += 1
            if progress_cb:
                progress_cb(done_count / n_frames)

    return transforms, tracked_boxes


def smooth_transforms_band_split(
    transforms: list[np.ndarray],
    fps: float,
    f_low: float,
    pivot: tuple[float, float],
) -> list[np.ndarray]:
    """Low-pass filter transforms below f_low so slow macro motion is stabilized while rigid tremors stay."""
    n = len(transforms)
    if n == 0:
        return []

    px, py = float(pivot[0]), float(pivot[1])
    pivot_vec = np.array([px, py], dtype=np.float64)

    tx = np.empty(n, dtype=np.float64)
    ty = np.empty(n, dtype=np.float64)
    thetas = np.empty(n, dtype=np.float64)
    scales = np.empty(n, dtype=np.float64)

    for t, M in enumerate(transforms):
        R_s = M[:2, :2].astype(np.float64)
        scale = float(np.hypot(R_s[0, 0], R_s[1, 0]))
        theta = float(np.arctan2(R_s[1, 0], R_s[0, 0]))
        pivot_t = R_s @ pivot_vec + M[:2, 2].astype(np.float64) - pivot_vec
        tx[t] = pivot_t[0]
        ty[t] = pivot_t[1]
        thetas[t] = theta
        scales[t] = scale

    unwrapped_theta = np.unwrap(thetas)
    log_scales = np.log(np.maximum(scales, 1e-4))
    f_cut = min(0.65 * float(f_low), 0.45 * 0.5 * float(fps))

    tx_s = lowpass_trajectory_1d(tx, fps=fps, f_cut=f_cut)
    ty_s = lowpass_trajectory_1d(ty, fps=fps, f_cut=f_cut)
    theta_s = lowpass_trajectory_1d(unwrapped_theta, fps=fps, f_cut=f_cut)
    log_scale_s = lowpass_trajectory_1d(log_scales, fps=fps, f_cut=f_cut)

    smoothed: list[np.ndarray] = []
    for t in range(n):
        s = float(np.exp(log_scale_s[t]))
        c = s * float(np.cos(theta_s[t]))
        sn = s * float(np.sin(theta_s[t]))
        M_s = np.eye(3, dtype=np.float64)
        M_s[0, 0] = c
        M_s[0, 1] = -sn
        M_s[1, 0] = sn
        M_s[1, 1] = c
        M_s[0, 2] = px + tx_s[t] - (c * px - sn * py)
        M_s[1, 2] = py + ty_s[t] - (sn * px + c * py)
        smoothed.append(M_s)
    return smoothed


def refine_non_rigid_roi(
    stab_roi_bgr: np.ndarray,
    progress_cb: Callable[[float], None] | None = None,
    ref_idx: int = 0,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Remove residual macroscopic non-rigid bending/flexing inside a stabilized ROI."""
    n_frames = len(stab_roi_bgr)
    if n_frames == 0:
        return stab_roi_bgr.copy(), []

    ref_idx = max(0, min(n_frames - 1, int(ref_idx)))
    _, h, w = stab_roi_bgr.shape[:3]
    flows: list[np.ndarray] = [np.zeros((h, w, 2), dtype=np.float32) for _ in range(n_frames)]
    refined = np.empty_like(stab_roi_bgr)
    refined[ref_idx] = stab_roi_bgr[ref_idx]

    if n_frames == 1:
        if progress_cb:
            progress_cb(1.0)
        return refined, flows

    is_f32 = stab_roi_bgr.dtype == np.float32
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_ref = clahe.apply(_frame_to_gray_u8(stab_roi_bgr[ref_idx]))
    sigma = max(4.0, min(w, h) / 6.0)
    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
    )

    done_count = 1
    if progress_cb:
        progress_cb(done_count / n_frames)

    for t in range(n_frames):
        if t == ref_idx:
            continue
        gray_t = clahe.apply(_frame_to_gray_u8(stab_roi_bgr[t]))
        flow = cv2.calcOpticalFlowFarneback(
            gray_ref,
            gray_t,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=25,
            iterations=3,
            poly_n=7,
            poly_sigma=1.5,
            flags=0,
        )
        smooth_flow = cv2.GaussianBlur(flow, (0, 0), sigmaX=sigma, sigmaY=sigma).astype(
            np.float32
        )
        map_x = grid_x + smooth_flow[..., 0]
        map_y = grid_y + smooth_flow[..., 1]
        remapped = cv2.remap(
            stab_roi_bgr[t],
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if is_f32:
            np.clip(remapped, 0.0, 1.0, out=remapped)
        refined[t] = remapped
        flows[t] = smooth_flow
        done_count += 1
        if progress_cb:
            progress_cb(done_count / n_frames)

    return refined, flows


def unwarp_non_rigid_delta(
    delta_roi_bgr: np.ndarray,
    flows: list[np.ndarray],
) -> np.ndarray:
    """Unwarp a magnified ROI delta from non-rigidly refined space back to similarity-stabilized ROI space."""
    if len(delta_roi_bgr) != len(flows):
        raise ValueError(
            f"Frame count ({len(delta_roi_bgr)}) != flow count ({len(flows)})"
        )
    if len(delta_roi_bgr) == 0:
        return delta_roi_bgr.copy()

    _, h, w = delta_roi_bgr.shape[:3]
    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
    )
    out = np.empty_like(delta_roi_bgr)
    for t in range(len(delta_roi_bgr)):
        flow = flows[t]
        if not np.any(flow):
            out[t] = delta_roi_bgr[t]
            continue
        map_x = grid_x - flow[..., 0]
        map_y = grid_y - flow[..., 1]
        out[t] = cv2.remap(
            delta_roi_bgr[t],
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
    return out


def _estimate_strip_translation_2dof(
    ref_gray: np.ndarray,
    cur_gray: np.ndarray,
    y0: int,
    y1: int,
    max_shift_px: float,
) -> tuple[float, float]:
    """Estimate sub-pixel (dx, dy) translation of a horizontal strip via 2-DOF IC-LK."""
    h, w = ref_gray.shape
    margin = max(2, min(w // 6, int(max_shift_px)))
    x0 = margin + 1
    x1 = w - margin - 1
    ys = max(1, y0)
    ye = min(h - 1, y1)
    if x1 <= x0 + 4 or ye <= ys + 2:
        return 0.0, 0.0

    patch_ref = ref_gray[ys:ye, x0:x1]
    ix = 0.5 * (ref_gray[ys:ye, x0 + 1 : x1 + 1] - ref_gray[ys:ye, x0 - 1 : x1 - 1])
    iy = 0.5 * (ref_gray[ys + 1 : ye + 1, x0:x1] - ref_gray[ys - 1 : ye - 1, x0:x1])

    h00 = float(np.sum(ix * ix)) + 1e-3
    h01 = float(np.sum(ix * iy))
    h11 = float(np.sum(iy * iy)) + 1e-3
    det = h00 * h11 - h01 * h01
    if abs(det) < 1e-6:
        return 0.0, 0.0

    yy, xx = np.mgrid[ys:ye, x0:x1].astype(np.float32)
    dx = 0.0
    dy = 0.0
    for _ in range(6):
        map_x = (xx + np.float32(dx)).astype(np.float32)
        map_y = (yy + np.float32(dy)).astype(np.float32)
        sampled = cv2.remap(
            cur_gray,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        err = sampled - patch_ref
        err = err - float(np.mean(err))
        b0 = float(np.sum(ix * err))
        b1 = float(np.sum(iy * err))
        ddx = (h11 * b0 - h01 * b1) / det
        ddy = (h00 * b1 - h01 * b0) / det
        if not (np.isfinite(ddx) and np.isfinite(ddy)):
            break
        dx = float(np.clip(dx - np.clip(ddx, -2.0, 2.0), -max_shift_px, max_shift_px))
        dy = float(np.clip(dy - np.clip(ddy, -2.0, 2.0), -max_shift_px, max_shift_px))
        if abs(ddx) < 1e-3 and abs(ddy) < 1e-3:
            break
    return dx, dy


def correct_rolling_shutter_strips(
    frames_f32: np.ndarray,
    ref_idx: int = 0,
    num_strips: int = 4,
    max_shift_px: float = 8.0,
) -> np.ndarray:
    """Compensate row-wise rolling-shutter wobble via horizontal strip 2-DOF IC-LK alignment."""
    n_frames, h, w = frames_f32.shape[:3]
    if n_frames < 2 or h < 24 or w < 24:
        return frames_f32

    ref = max(0, min(n_frames - 1, int(ref_idx)))
    strips = max(2, min(8, int(num_strips)))
    strip_h = max(8, h // strips)

    ref_gray = _frame_to_gray_u8(frames_f32[ref]).astype(np.float32)
    out = np.empty_like(frames_f32)
    out[ref] = frames_f32[ref]

    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
    )
    y_rows = np.arange(h, dtype=np.float32)

    strip_bounds: list[tuple[int, int, float]] = []
    for s in range(strips):
        y0 = s * strip_h
        y1 = h if s == strips - 1 else min(h, (s + 1) * strip_h)
        if y1 - y0 >= 6:
            strip_bounds.append((y0, y1, 0.5 * (y0 + y1 - 1)))

    if len(strip_bounds) < 2:
        return frames_f32

    centers_y = np.array([b[2] for b in strip_bounds], dtype=np.float32)
    is_f32 = frames_f32.dtype == np.float32

    for t in range(n_frames):
        if t == ref:
            continue
        gray_t = _frame_to_gray_u8(frames_f32[t]).astype(np.float32)
        dxs = np.zeros(len(strip_bounds), dtype=np.float32)
        dys = np.zeros(len(strip_bounds), dtype=np.float32)

        for idx, (y0, y1, _) in enumerate(strip_bounds):
            dx, dy = _estimate_strip_translation_2dof(
                ref_gray, gray_t, y0=y0, y1=y1, max_shift_px=max_shift_px
            )
            dxs[idx] = dx
            dys[idx] = dy

        row_dx = np.interp(y_rows, centers_y, dxs).astype(np.float32)[:, None]
        row_dy = np.interp(y_rows, centers_y, dys).astype(np.float32)[:, None]
        map_x = grid_x + row_dx
        map_y = grid_y + row_dy
        remapped = cv2.remap(
            frames_f32[t],
            map_x,
            map_y,
            interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if is_f32:
            np.clip(remapped, 0.0, 1.0, out=remapped)
        out[t] = remapped

    return out
