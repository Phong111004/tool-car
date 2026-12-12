"""Critical Safety Gate: ORB + RANSAC Homography + Structural Scene Match Validation.

Verifies that KTRI's pre-annotated direction reference image depicts the exact
same intersection and camera angle as the input surveillance video (checking
the first clear frame plus additional frames across the video to catch mid-video
camera switches).
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

from core.models import (
    FrameValidationDetail,
    SCENE_MISMATCH_MESSAGE,
    SceneValidationResult,
    load_image_unicode,
)


class SceneValidator:
    """Validates camera & intersection alignment between reference image and video."""

    def __init__(
        self,
        min_inliers: int = 30,
        min_inlier_ratio: float = 0.22,
        max_reproj_error: float = 4.5,
        min_structural_ncc: float = 0.22,
        min_ssim: float = 0.18,
        max_rotation_deg: float = 12.0,
        max_shift_fraction: float = 0.18,
        work_width: int = 1024,
        n_features: int = 3000,
    ) -> None:
        self.min_inliers = min_inliers
        self.min_inlier_ratio = min_inlier_ratio
        self.max_reproj_error = max_reproj_error
        self.min_structural_ncc = min_structural_ncc
        self.min_ssim = min_ssim
        self.max_rotation_deg = max_rotation_deg
        self.max_shift_fraction = max_shift_fraction
        self.work_width = work_width
        self.n_features = n_features

    def validate(
        self,
        reference_image_path: str,
        video_path: str,
        extra_samples: int = 2,
    ) -> SceneValidationResult:
        """Compare the reference image against sampled frames of the video."""
        ref_bgr = load_image_unicode(reference_image_path)
        if ref_bgr is None:
            return SceneValidationResult(
                is_valid=False,
                match_score=0.0,
                min_inliers=0,
                min_inlier_ratio=0.0,
                error_message=f"Không thể đọc ảnh hướng dẫn: {reference_image_path}",
            )

        sampled_frames = self._sample_video_frames(video_path, extra_samples=extra_samples)
        if not sampled_frames:
            return SceneValidationResult(
                is_valid=False,
                match_score=0.0,
                min_inliers=0,
                min_inlier_ratio=0.0,
                reference_bgr=ref_bgr,
                error_message=f"Không thể trích xuất khung hình từ video: {video_path}",
            )

        return self.validate_arrays(ref_bgr, sampled_frames)

    def validate_arrays(
        self,
        ref_bgr: np.ndarray,
        sampled_frames: List[Tuple[int, float, np.ndarray]],
    ) -> SceneValidationResult:
        """Compare an in-memory reference image against sampled (idx, ts_sec, bgr) frames."""
        ref_work, ref_gray, ref_mask = self._prepare_image(ref_bgr, is_reference=True)
        orb = cv2.ORB_create(
            nfeatures=self.n_features,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=21,
            fastThreshold=12,
        )
        kp_ref, des_ref = orb.detectAndCompute(ref_gray, ref_mask)

        details: List[FrameValidationDetail] = []
        for frame_idx, ts_sec, frame_bgr in sampled_frames:
            detail = self._validate_single_frame(
                ref_work=ref_work,
                ref_gray=ref_gray,
                ref_mask=ref_mask,
                kp_ref=kp_ref,
                des_ref=des_ref,
                orb=orb,
                frame_idx=frame_idx,
                ts_sec=ts_sec,
                frame_bgr=frame_bgr,
            )
            details.append(detail)

        all_passed = all(d.passed for d in details)
        worst = min(details, key=lambda d: (1 if d.passed else 0, d.match_score))
        min_inliers = min(d.num_inliers for d in details)
        min_ratio = min(d.inlier_ratio for d in details)
        overall_score = min(d.match_score for d in details)

        error_msg = ""
        if not all_passed:
            error_msg = (
                f"{SCENE_MISMATCH_MESSAGE}\n\n"
                f"Chi tiết kiểm tra (Frame #{worst.frame_index}, {worst.timestamp_sec:.1f}s): "
                f"Inliers={worst.num_inliers} (yêu cầu >= {self.min_inliers}), "
                f"Inlier Ratio={worst.inlier_ratio:.2%} (yêu cầu >= {self.min_inlier_ratio:.0%}), "
                f"NCC={worst.ncc_score:.2f}, SSIM={worst.ssim_score:.2f}. "
                f"Lý do: {worst.failure_reason}"
            )

        return SceneValidationResult(
            is_valid=all_passed,
            match_score=overall_score,
            min_inliers=min_inliers,
            min_inlier_ratio=min_ratio,
            frame_details=details,
            worst_frame=worst,
            reference_bgr=ref_bgr,
            error_message=error_msg,
        )

    def _validate_single_frame(
        self,
        ref_work: np.ndarray,
        ref_gray: np.ndarray,
        ref_mask: np.ndarray,
        kp_ref: Tuple[cv2.KeyPoint, ...],
        des_ref: Optional[np.ndarray],
        orb: cv2.ORB,
        frame_idx: int,
        ts_sec: float,
        frame_bgr: np.ndarray,
    ) -> FrameValidationDetail:
        _, frm_gray, frm_mask = self._prepare_image(frame_bgr, is_reference=False)
        kp_frm, des_frm = orb.detectAndCompute(frm_gray, frm_mask)

        n_kp_ref = len(kp_ref) if kp_ref is not None else 0
        n_kp_frm = len(kp_frm) if kp_frm is not None else 0

        # Aspect ratio sanity check
        ref_h, ref_w = ref_gray.shape[:2]
        frm_h, frm_w = frm_gray.shape[:2]
        ref_ar = ref_w / max(1, ref_h)
        frm_ar = frm_w / max(1, frm_h)
        if abs(ref_ar - frm_ar) / max(ref_ar, frm_ar) > 0.15:
            return FrameValidationDetail(
                frame_index=frame_idx,
                timestamp_sec=ts_sec,
                num_keypoints_ref=n_kp_ref,
                num_keypoints_frame=n_kp_frm,
                num_good_matches=0,
                num_inliers=0,
                inlier_ratio=0.0,
                reproj_error=999.0,
                ncc_score=0.0,
                ssim_score=0.0,
                match_score=0.0,
                passed=False,
                failure_reason=f"Tỷ lệ khung hình không khớp ({ref_ar:.2f} vs {frm_ar:.2f})",
                frame_bgr=frame_bgr,
            )

        if des_ref is None or des_frm is None or len(des_ref) < 15 or len(des_frm) < 15:
            return FrameValidationDetail(
                frame_index=frame_idx,
                timestamp_sec=ts_sec,
                num_keypoints_ref=n_kp_ref,
                num_keypoints_frame=n_kp_frm,
                num_good_matches=0,
                num_inliers=0,
                inlier_ratio=0.0,
                reproj_error=999.0,
                ncc_score=0.0,
                ssim_score=0.0,
                match_score=0.0,
                passed=False,
                failure_reason="Không đủ đặc trưng ORB tĩnh để đối chiếu",
                frame_bgr=frame_bgr,
            )

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        knn_matches = bf.knnMatch(des_ref, des_frm, k=2)
        good_matches = []
        for pair in knn_matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

        # Keep strongest unique matches per frame keypoint to stabilize RANSAC
        best_by_train: dict[int, cv2.DMatch] = {}
        for m in good_matches:
            prev = best_by_train.get(m.trainIdx)
            if prev is None or m.distance < prev.distance:
                best_by_train[m.trainIdx] = m
        unique_matches = list(best_by_train.values())

        n_good = len(unique_matches)
        if n_good < 15:
            return FrameValidationDetail(
                frame_index=frame_idx,
                timestamp_sec=ts_sec,
                num_keypoints_ref=n_kp_ref,
                num_keypoints_frame=n_kp_frm,
                num_good_matches=n_good,
                num_inliers=0,
                inlier_ratio=0.0,
                reproj_error=999.0,
                ncc_score=0.0,
                ssim_score=0.0,
                match_score=0.0,
                passed=False,
                failure_reason=f"Số điểm tương đồng quá ít ({n_good} < 15)",
                frame_bgr=frame_bgr,
            )

        pts_ref = np.float32([kp_ref[m.queryIdx].pt for m in unique_matches]).reshape(-1, 1, 2)
        pts_frm = np.float32([kp_frm[m.trainIdx].pt for m in unique_matches]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(
            pts_ref,
            pts_frm,
            cv2.RANSAC,
            ransacReprojThreshold=5.0,
            maxIters=2500,
            confidence=0.995,
        )

        if H is None or mask is None:
            return FrameValidationDetail(
                frame_index=frame_idx,
                timestamp_sec=ts_sec,
                num_keypoints_ref=n_kp_ref,
                num_keypoints_frame=n_kp_frm,
                num_good_matches=n_good,
                num_inliers=0,
                inlier_ratio=0.0,
                reproj_error=999.0,
                ncc_score=0.0,
                ssim_score=0.0,
                match_score=0.0,
                passed=False,
                failure_reason="Không tìm được ma trận Homography hợp lệ",
                frame_bgr=frame_bgr,
            )

        inlier_mask = mask.ravel().astype(bool)
        num_inliers = int(inlier_mask.sum())
        inlier_ratio = num_inliers / max(1, n_good)

        if num_inliers < 4:
            reproj_error = 999.0
        else:
            in_ref = pts_ref[inlier_mask]
            in_frm = pts_frm[inlier_mask]
            proj = cv2.perspectiveTransform(in_ref, H)
            reproj_error = float(np.linalg.norm(proj - in_frm, axis=2).mean())

        geom_ok, geom_reason = self._check_homography_geometry(H, ref_w, ref_h, frm_w, frm_h)
        ncc_score, edge_ncc, ssim_score, overlap_ratio = self._compute_structural_scores(
            ref_gray=ref_gray,
            ref_mask=ref_mask,
            frm_gray=frm_gray,
            frm_mask=frm_mask,
            H=H if geom_ok else None,
        )
        effective_ncc = max(ncc_score, edge_ncc)

        failures: List[str] = []
        if num_inliers < self.min_inliers:
            failures.append(f"inliers {num_inliers} < {self.min_inliers}")
        if inlier_ratio < self.min_inlier_ratio:
            failures.append(f"inlier_ratio {inlier_ratio:.2f} < {self.min_inlier_ratio:.2f}")
        if reproj_error > self.max_reproj_error:
            failures.append(f"reproj_error {reproj_error:.2f}px > {self.max_reproj_error:.1f}px")
        if not geom_ok:
            failures.append(geom_reason)
        if overlap_ratio < 0.35:
            failures.append(f"vùng chồng khớp tĩnh quá nhỏ ({overlap_ratio:.0%})")
        if effective_ncc < self.min_structural_ncc:
            failures.append(f"NCC cấu trúc nền thấp ({effective_ncc:.2f} < {self.min_structural_ncc:.2f})")
        if ssim_score < self.min_ssim:
            failures.append(f"SSIM nền thấp ({ssim_score:.2f} < {self.min_ssim:.2f})")

        passed = len(failures) == 0

        inlier_norm = min(1.0, num_inliers / 120.0)
        ratio_norm = min(1.0, inlier_ratio / 0.65)
        err_norm = max(0.0, 1.0 - reproj_error / 8.0)
        struct_norm = max(0.0, min(1.0, 0.55 * effective_ncc + 0.45 * max(0.0, ssim_score)))
        match_score = float(
            0.30 * inlier_norm + 0.25 * ratio_norm + 0.15 * err_norm + 0.30 * struct_norm
        )
        if not geom_ok:
            match_score *= 0.25

        return FrameValidationDetail(
            frame_index=frame_idx,
            timestamp_sec=ts_sec,
            num_keypoints_ref=n_kp_ref,
            num_keypoints_frame=n_kp_frm,
            num_good_matches=n_good,
            num_inliers=num_inliers,
            inlier_ratio=inlier_ratio,
            reproj_error=reproj_error,
            ncc_score=effective_ncc,
            ssim_score=ssim_score,
            match_score=match_score,
            passed=passed,
            failure_reason="; ".join(failures),
            frame_bgr=frame_bgr,
        )

    def _prepare_image(
        self, image_bgr: np.ndarray, is_reference: bool
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Resize to comparison width and generate static-background mask."""
        h, w = image_bgr.shape[:2]
        if w != self.work_width:
            scale = self.work_width / max(1, w)
            work_h = max(1, int(round(h * scale)))
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            work_bgr = cv2.resize(image_bgr, (self.work_width, work_h), interpolation=interp)
        else:
            work_bgr = image_bgr.copy()

        gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
        mask = self._build_static_mask(work_bgr, is_reference=is_reference)
        return work_bgr, gray, mask

    @staticmethod
    def _build_static_mask(image_bgr: np.ndarray, is_reference: bool) -> np.ndarray:
        """Mask out top-left OSD clock and (on reference) yellow/red annotation overlays."""
        h, w = image_bgr.shape[:2]
        mask = np.full((h, w), 255, dtype=np.uint8)

        # Exclude top-left timestamp OSD region on both reference and video frames
        osd_h = int(0.11 * h)
        osd_w = int(0.46 * w)
        mask[:osd_h, :osd_w] = 0

        if is_reference:
            hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
            # Yellow arrow overlays
            yellow_mask = cv2.inRange(
                hsv,
                np.array([15, 90, 110], dtype=np.uint8),
                np.array([42, 255, 255], dtype=np.uint8),
            )
            # Red number overlays (dual hue band)
            red1 = cv2.inRange(
                hsv,
                np.array([0, 85, 70], dtype=np.uint8),
                np.array([14, 255, 255], dtype=np.uint8),
            )
            red2 = cv2.inRange(
                hsv,
                np.array([165, 85, 70], dtype=np.uint8),
                np.array([180, 255, 255], dtype=np.uint8),
            )
            overlay = cv2.bitwise_or(yellow_mask, cv2.bitwise_or(red1, red2))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            overlay = cv2.dilate(overlay, kernel, iterations=1)
            mask[overlay > 0] = 0

        return mask

    def _check_homography_geometry(
        self,
        H: np.ndarray,
        ref_w: int,
        ref_h: int,
        frm_w: int,
        frm_h: int,
    ) -> Tuple[bool, str]:
        """Verify estimated homography represents the same camera angle (no huge shift/tilt/flip)."""
        if not np.all(np.isfinite(H)):
            return False, "Ma trận Homography chứa giá trị không hữu hạn"

        det = float(np.linalg.det(H[:2, :2]))
        if abs(det) < 1e-4:
            return False, "Homography suy biến"

        corners = np.float32(
            [[0, 0], [ref_w - 1, 0], [ref_w - 1, ref_h - 1], [0, ref_h - 1]]
        ).reshape(-1, 1, 2)
        warped = cv2.perspectiveTransform(corners, H).reshape(4, 2)
        if not np.all(np.isfinite(warped)):
            return False, "Biến đổi góc ảnh không hợp lệ"

        # Verify convexity and positive orientation
        if not cv2.isContourConvex(warped.astype(np.float32)):
            return False, "Khung biến dạng không lồi (góc camera khác biệt)"

        signed_area = 0.0
        for i in range(4):
            x1, y1 = warped[i]
            x2, y2 = warped[(i + 1) % 4]
            signed_area += x1 * y2 - x2 * y1
        signed_area *= 0.5
        if signed_area <= 0:
            return False, "Homography bị lật gương"

        area_ratio = signed_area / max(1.0, float(ref_w * ref_h))
        if not (0.55 <= area_ratio <= 1.85):
            return False, f"Tỷ lệ phóng đại bất thường ({area_ratio:.2f}x)"

        top_vec = warped[1] - warped[0]
        left_vec = warped[3] - warped[0]
        sx = float(np.linalg.norm(top_vec)) / max(1.0, float(ref_w))
        sy = float(np.linalg.norm(left_vec)) / max(1.0, float(ref_h))
        if not (0.70 <= sx <= 1.40 and 0.70 <= sy <= 1.40):
            return False, f"Tỷ lệ trục X/Y lệch quá mức ({sx:.2f}, {sy:.2f})"
        if max(sx / max(1e-6, sy), sy / max(1e-6, sx)) > 1.25:
            return False, "Biến dạng phối cảnh quá lớn (khác góc camera)"

        angle_deg = abs(math.degrees(math.atan2(float(top_vec[1]), float(top_vec[0]))))
        if angle_deg > self.max_rotation_deg:
            return False, f"Góc xoay camera lệch {angle_deg:.1f}° > {self.max_rotation_deg:.0f}°"

        ref_center = np.array([ref_w * 0.5, ref_h * 0.5], dtype=np.float32)
        warped_center = warped.mean(axis=0)
        diag = math.hypot(frm_w, frm_h)
        shift_frac = float(np.linalg.norm(warped_center - ref_center)) / max(1.0, diag)
        if shift_frac > self.max_shift_fraction:
            return (
                False,
                f"Khung hình bị dịch chuyển góc máy ({shift_frac:.1%} > {self.max_shift_fraction:.0%})",
            )

        return True, ""

    @staticmethod
    def _compute_structural_scores(
        ref_gray: np.ndarray,
        ref_mask: np.ndarray,
        frm_gray: np.ndarray,
        frm_mask: np.ndarray,
        H: Optional[np.ndarray],
    ) -> Tuple[float, float, float, float]:
        """Compute masked intensity NCC, gradient-edge NCC, SSIM, and valid overlap ratio."""
        h, w = ref_gray.shape[:2]
        if H is None:
            return 0.0, 0.0, 0.0, 0.0

        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return 0.0, 0.0, 0.0, 0.0

        warped_gray = cv2.warpPerspective(
            frm_gray, H_inv, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        warped_mask = cv2.warpPerspective(
            frm_mask, H_inv, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )

        valid = (ref_mask > 128) & (warped_mask > 128)
        # Erode slightly so warp/overlay boundaries do not bias Sobel edges
        valid_u8 = valid.astype(np.uint8) * 255
        valid_u8 = cv2.erode(valid_u8, np.ones((5, 5), dtype=np.uint8), iterations=1)
        valid_eroded = valid_u8 > 128

        total_unmasked_ref = max(1, int((ref_mask > 128).sum()))
        overlap_ratio = float(valid.sum()) / total_unmasked_ref

        if int(valid_eroded.sum()) < 500:
            return 0.0, 0.0, 0.0, overlap_ratio

        a = ref_gray[valid_eroded].astype(np.float64)
        b = warped_gray[valid_eroded].astype(np.float64)
        ncc = _zero_mean_ncc(a, b)

        # Edge-magnitude NCC handles day/cloud brightness differences well
        ref_blur = cv2.GaussianBlur(ref_gray, (3, 3), 0)
        wrp_blur = cv2.GaussianBlur(warped_gray, (3, 3), 0)
        gx1 = cv2.Sobel(ref_blur, cv2.CV_32F, 1, 0, ksize=3)
        gy1 = cv2.Sobel(ref_blur, cv2.CV_32F, 0, 1, ksize=3)
        gx2 = cv2.Sobel(wrp_blur, cv2.CV_32F, 1, 0, ksize=3)
        gy2 = cv2.Sobel(wrp_blur, cv2.CV_32F, 0, 1, ksize=3)
        mag1 = cv2.magnitude(gx1, gy1)
        mag2 = cv2.magnitude(gx2, gy2)
        edge_ncc = _zero_mean_ncc(
            mag1[valid_eroded].astype(np.float64),
            mag2[valid_eroded].astype(np.float64),
        )

        # Masked SSIM
        ssim_map = _compute_ssim_map(ref_gray.astype(np.float64), warped_gray.astype(np.float64))
        ssim_score = float(ssim_map[valid_eroded].mean())

        return ncc, edge_ncc, ssim_score, overlap_ratio

    @staticmethod
    def _sample_video_frames(
        video_path: str,
        extra_samples: int = 2,
    ) -> List[Tuple[int, float, np.ndarray]]:
        """Extract first clear frame plus up to `extra_samples` frames across the video."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0.0 or not math.isfinite(fps):
                fps = 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

            samples: List[Tuple[int, float, np.ndarray]] = []

            # Find first clear non-blank frame within first 30 frames
            first_idx = 0
            first_frame: Optional[np.ndarray] = None
            for idx in range(30):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if float(frame.std()) > 8.0 and float(frame.mean()) > 5.0:
                    first_idx = idx
                    first_frame = frame
                    break
                if first_frame is None:
                    first_frame = frame
                    first_idx = idx

            if first_frame is None:
                return []
            samples.append((first_idx, first_idx / fps, first_frame))

            if extra_samples > 0 and total_frames > 15:
                fractions = [
                    (i + 1) / (extra_samples + 1) for i in range(extra_samples)
                ]
                for frac in fractions:
                    target_idx = int(round(frac * (total_frames - 1)))
                    if target_idx <= first_idx + 2:
                        continue
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                    ok, frame = cap.read()
                    if ok and frame is not None and float(frame.std()) > 5.0:
                        samples.append((target_idx, target_idx / fps, frame))

            return samples
        finally:
            cap.release()


def _zero_mean_ncc(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - a.mean()
    b0 = b - b.mean()
    denom = float(np.sqrt((a0 * a0).sum() * (b0 * b0).sum()))
    if denom <= 1e-9:
        return 0.0
    return float((a0 * b0).sum() / denom)


def _compute_ssim_map(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(img1 * img1, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2 * img2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return num / np.maximum(den, 1e-12)
