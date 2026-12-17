"""Automatic 12-Arrow & Red Number (1..12) Extractor for KTRI Reference Images."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from core.models import ArrowPolyline, load_image_unicode


@dataclass
class _DetectedLabel:
    digit: int
    confidence: float
    center: Tuple[float, float]
    bbox: Tuple[int, int, int, int]


class ArrowExtractor:
    """Segments 12 yellow arrows and pairs them with red labels 1..12 via EasyOCR."""

    def __init__(
        self,
        num_samples: int = 24,
        gpu: Optional[bool] = None,
    ) -> None:
        self.num_samples = num_samples
        self._gpu = gpu
        self._ocr_reader = None

    def _get_reader(self):
        if self._ocr_reader is None:
            import os

            try:
                import certifi

                os.environ.setdefault("SSL_CERT_FILE", certifi.where())
                os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
            except ImportError:
                pass
            import easyocr
            import torch

            use_gpu = torch.cuda.is_available() if self._gpu is None else self._gpu
            self._ocr_reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
        return self._ocr_reader

    def extract_from_file(self, reference_image_path: str) -> List[ArrowPolyline]:
        """Load a reference image from disk and extract ordered arrow polylines."""
        img = load_image_unicode(reference_image_path)
        if img is None:
            raise ValueError(f"Không thể đọc ảnh hướng dẫn: {reference_image_path}")
        return self.extract(img)

    def extract(self, image_bgr: np.ndarray) -> List[ArrowPolyline]:
        """Extract up to 12 yellow directional polylines and pair them with red IDs 1..12."""
        h, w = image_bgr.shape[:2]
        yellow_mask = self._segment_yellow_arrows(image_bgr)
        raw_polylines = self._extract_arrow_polylines(yellow_mask, w, h)

        red_labels = self._detect_red_numbers(image_bgr)
        return self._pair_arrows_and_labels(raw_polylines, red_labels, w, h)

    def _segment_yellow_arrows(self, image_bgr: np.ndarray) -> np.ndarray:
        """Segment vivid yellow KTRI brush arrows while rejecting dull road paint."""
        h, w = image_bgr.shape[:2]
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

        # Tier 1: vivid digital yellow annotation arrows (rejects dull road markings)
        strict_mask = cv2.inRange(
            hsv,
            np.array([20, 150, 165], dtype=np.uint8),
            np.array([36, 255, 255], dtype=np.uint8),
        )
        # Tier 2 fallback for compressed/fainter yellow overlays
        wide_mask = cv2.inRange(
            hsv,
            np.array([18, 115, 135], dtype=np.uint8),
            np.array([38, 255, 255], dtype=np.uint8),
        )

        # Ignore top-left timestamp box and bottom strip (yellow road lane markings near camera)
        strict_mask[: int(0.08 * h), : int(0.35 * w)] = 0
        wide_mask[: int(0.08 * h), : int(0.35 * w)] = 0
        strict_mask[int(0.92 * h) :, :] = 0
        wide_mask[int(0.92 * h) :, :] = 0

        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        strict_clean = cv2.morphologyEx(strict_mask, cv2.MORPH_CLOSE, k_close)
        n_strict, _, stats_strict, _ = cv2.connectedComponentsWithStats(strict_clean)
        min_area = max(45, int(0.00008 * h * w))
        valid_strict = sum(
            1 for i in range(1, n_strict) if stats_strict[i, cv2.CC_STAT_AREA] >= min_area
        )

        if valid_strict >= 8:
            return strict_clean

        return cv2.morphologyEx(wide_mask, cv2.MORPH_CLOSE, k_close)

    def _extract_arrow_polylines(
        self,
        mask: np.ndarray,
        img_w: int,
        img_h: int,
    ) -> List[List[Tuple[float, float]]]:
        """Extract tail-to-arrowhead polylines from connected yellow components (handles crossings)."""
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        min_area = max(45, int(0.00008 * img_h * img_w))
        min_length = max(14.0, 0.018 * min(img_w, img_h))

        candidates: List[Tuple[float, List[Tuple[float, float]]]] = []

        for comp_id in range(1, num_labels):
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            if area < min_area:
                continue

            x, y, cw, ch, _ = stats[comp_id]
            pad = 4
            x0 = max(0, x - pad)
            y0 = max(0, y - pad)
            x1 = min(img_w, x + cw + pad)
            y1 = min(img_h, y + ch + pad)

            sub_mask = (labels[y0:y1, x0:x1] == comp_id).astype(np.uint8) * 255
            extracted = self._process_single_component(sub_mask, offset_x=x0, offset_y=y0)
            for score, poly in extracted:
                if _polyline_length(poly) >= min_length:
                    candidates.append((score, poly))

        # Keep top 12 arrow candidates ranked by arrow geometry quality & size
        candidates.sort(key=lambda item: item[0], reverse=True)
        selected = [poly for _, poly in candidates[:12]]
        return [resample_polyline(poly, self.num_samples) for poly in selected]

    def _process_single_component(
        self,
        sub_mask: np.ndarray,
        offset_x: int,
        offset_y: int,
    ) -> List[Tuple[float, List[Tuple[float, float]]]]:
        """Process one yellow blob into 1 or more tail->head polylines."""
        dist = cv2.distanceTransform(sub_mask, cv2.DIST_L2, 5)
        max_dist = float(dist.max())
        if max_dist < 1.2:
            return []

        skel = _zhang_suen_thinning((sub_mask > 0).astype(np.uint8))
        if int(skel.sum()) < 5:
            return []

        shaft_r = _estimate_shaft_radius(dist, skel)
        pruned = _prune_arrowhead_spurs(skel, dist, shaft_r)
        pruned, known_heads = _prune_v_chevron_barbs(pruned, sub_mask.shape)

        endpoints, junctions = _classify_skeleton_nodes(pruned)
        if len(endpoints) < 2:
            # Closed loop or thick short arrow fallback: use extreme mask PCA endpoints
            poly = _pca_fallback_polyline(sub_mask, dist, offset_x, offset_y)
            return [(float((sub_mask > 0).sum()), poly)] if poly else []

        # Single unbranched arrow (or simple 2-endpoint curve)
        if len(endpoints) == 2 and not junctions:
            path = _bfs_path(pruned, endpoints[0], endpoints[1])
            if len(path) < 3:
                return []
            ordered, quality = _orient_tail_to_head(path, dist, sub_mask, known_heads)
            ordered_ext = _extend_tip_to_mask_edge(ordered, sub_mask)
            pts = [(float(px + offset_x), float(py + offset_y)) for py, px in ordered_ext]
            return [(quality * float((sub_mask > 0).sum()), pts)]

        # Branched component (possible crossing arrows or residual fork)
        paths = _extract_crossing_paths(pruned, dist, sub_mask, shaft_r, known_heads)
        if not paths:
            # Fallback to longest simple path
            p1, p2 = _farthest_endpoint_pair(pruned, endpoints)
            path = _bfs_path(pruned, p1, p2)
            if len(path) >= 3:
                ordered, quality = _orient_tail_to_head(path, dist, sub_mask, known_heads)
                ordered_ext = _extend_tip_to_mask_edge(ordered, sub_mask)
                pts = [(float(px + offset_x), float(py + offset_y)) for py, px in ordered_ext]
                return [(quality * float((sub_mask > 0).sum()), pts)]
            return []

        results: List[Tuple[float, List[Tuple[float, float]]]] = []
        for ordered, quality in paths:
            ordered_ext = _extend_tip_to_mask_edge(ordered, sub_mask)
            pts = [(float(px + offset_x), float(py + offset_y)) for py, px in ordered_ext]
            results.append((quality * _polyline_length(pts), pts))
        return results

    def _detect_red_numbers(self, image_bgr: np.ndarray) -> List[_DetectedLabel]:
        """Detect red number annotations (1..12) and decode digits with EasyOCR."""
        h, w = image_bgr.shape[:2]
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

        red1 = cv2.inRange(
            hsv,
            np.array([0, 75, 65], dtype=np.uint8),
            np.array([14, 255, 255], dtype=np.uint8),
        )
        red2 = cv2.inRange(
            hsv,
            np.array([164, 75, 65], dtype=np.uint8),
            np.array([180, 255, 255], dtype=np.uint8),
        )
        red_mask = cv2.bitwise_or(red1, red2)
        red_mask[: int(0.08 * h), : int(0.35 * w)] = 0

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(red_mask, connectivity=8)
        raw_boxes: List[Tuple[int, int, int, int]] = []
        min_h = max(7, int(0.008 * h))
        max_h = max(40, int(0.12 * h))
        max_w = max(40, int(0.12 * w))

        for i in range(1, num_labels):
            bx, by, bw, bh, area = [int(v) for v in stats[i]]
            if area < 10:
                continue
            if not (min_h <= bh <= max_h and 2 <= bw <= max_w):
                continue
            raw_boxes.append((bx, by, bw, bh))

        merged_boxes = _merge_adjacent_digit_boxes(raw_boxes)
        if not merged_boxes:
            return []

        reader = self._get_reader()
        candidates: List[_DetectedLabel] = []

        for bx, by, bw, bh in merged_boxes:
            # Skip oversized non-label red blobs
            if bw > bh * 3.8 or bh > bw * 5.0:
                continue

            pad = max(6, int(round(0.35 * bh)))
            x0 = max(0, bx - pad)
            y0 = max(0, by - pad)
            x1 = min(w, bx + bw + pad)
            y1 = min(h, by + bh + pad)

            # Binary black-on-white crop from clean red mask
            mask_crop = red_mask[y0:y1, x0:x1]
            inv_bin = 255 - mask_crop
            inv_bin = cv2.copyMakeBorder(inv_bin, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
            up_bin = cv2.resize(inv_bin, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
            _, up_bin = cv2.threshold(up_bin, 127, 255, cv2.THRESH_BINARY)

            # Color contrast crop (red-minus-green highlights red digits cleanly)
            bgr_crop = image_bgr[y0:y1, x0:x1]
            b_ch, g_ch, r_ch = cv2.split(bgr_crop)
            red_enh = cv2.subtract(r_ch, cv2.max(g_ch, b_ch))
            red_enh = cv2.normalize(red_enh, None, 0, 255, cv2.NORM_MINMAX)
            red_enh = 255 - red_enh
            red_enh = cv2.copyMakeBorder(red_enh, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
            up_enh = cv2.resize(red_enh, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)

            best_digit: Optional[int] = None
            best_conf = 0.0
            for variant in (up_bin, up_enh):
                ocr_res = reader.readtext(
                    variant,
                    allowlist="0123456789",
                    detail=1,
                    paragraph=False,
                    min_size=5,
                )
                for _, text, conf in ocr_res:
                    cleaned = "".join(ch for ch in text if ch.isdigit())
                    if not cleaned:
                        continue
                    val = int(cleaned)
                    if 1 <= val <= 12 and float(conf) > best_conf:
                        best_digit = val
                        best_conf = float(conf)

            if best_digit is not None and best_conf >= 0.15:
                cx = bx + bw * 0.5
                cy = by + bh * 0.5
                candidates.append(
                    _DetectedLabel(
                        digit=best_digit,
                        confidence=best_conf,
                        center=(cx, cy),
                        bbox=(bx, by, bw, bh),
                    )
                )

        # Keep highest-confidence detection for each unique digit 1..12
        by_digit: Dict[int, _DetectedLabel] = {}
        for lbl in candidates:
            prev = by_digit.get(lbl.digit)
            if prev is None or lbl.confidence > prev.confidence:
                by_digit[lbl.digit] = lbl
        return list(by_digit.values())

    def _pair_arrows_and_labels(
        self,
        polylines: List[List[Tuple[float, float]]],
        labels: List[_DetectedLabel],
        img_w: int,
        img_h: int,
    ) -> List[ArrowPolyline]:
        """Match extracted polylines to detected numbers 1..12 and orient tail -> head."""
        n_arrows = len(polylines)
        if n_arrows == 0:
            return []

        diag = math.hypot(img_w, img_h)
        max_link_dist = 0.22 * diag

        assigned_ids: Dict[int, Tuple[int, Optional[_DetectedLabel]]] = {}
        used_digits = set()

        if labels:
            cost = np.full((n_arrows, len(labels)), 1e6, dtype=np.float64)
            for i, poly in enumerate(polylines):
                for j, lbl in enumerate(labels):
                    # Prioritize distance from red number to either endpoint of the arrow
                    d_end = math.hypot(lbl.center[0] - poly[-1][0], lbl.center[1] - poly[-1][1])
                    d_start = math.hypot(lbl.center[0] - poly[0][0], lbl.center[1] - poly[0][1])
                    d_tip = min(d_end, d_start)
                    d_seg = _point_to_polyline_distance(lbl.center, poly)
                    d = 0.7 * d_tip + 0.3 * d_seg
                    if d <= max_link_dist:
                        cost[i, j] = (d / max(1.0, diag)) - 0.04 * lbl.confidence

            row_idx, col_idx = linear_sum_assignment(cost)
            for r, c in zip(row_idx, col_idx):
                if cost[r, c] < 1e5:
                    lbl = labels[c]
                    assigned_ids[r] = (lbl.digit, lbl)
                    used_digits.add(lbl.digit)

        remaining_digits = [d for d in range(1, 13) if d not in used_digits]
        rem_iter = iter(remaining_digits)

        results: List[ArrowPolyline] = []
        for idx, poly in enumerate(polylines):
            oriented_poly = list(poly)
            if idx in assigned_ids:
                digit, lbl = assigned_ids[idx]
                # KTRI always places the red ID next to the ARROWHEAD -> closer endpoint is the Head
                if lbl is not None and len(oriented_poly) >= 2:
                    d_start = math.hypot(
                        lbl.center[0] - oriented_poly[0][0],
                        lbl.center[1] - oriented_poly[0][1],
                    )
                    d_end = math.hypot(
                        lbl.center[0] - oriented_poly[-1][0],
                        lbl.center[1] - oriented_poly[-1][1],
                    )
                    if d_start + 6.0 < d_end:
                        oriented_poly.reverse()

                results.append(
                    ArrowPolyline(
                        direction_id=digit,
                        points=oriented_poly,
                        ref_width=img_w,
                        ref_height=img_h,
                        label_pos=lbl.center if lbl else None,
                        ocr_confidence=lbl.confidence if lbl else 0.0,
                        manual_verified=False,
                    )
                )
            else:
                fallback_id = next(rem_iter, 100 + idx)
                results.append(
                    ArrowPolyline(
                        direction_id=fallback_id,
                        points=oriented_poly,
                        ref_width=img_w,
                        ref_height=img_h,
                        label_pos=None,
                        ocr_confidence=0.0,
                        manual_verified=False,
                    )
                )

        results.sort(key=lambda a: a.direction_id)
        return results


# ---------------------------------------------------------------------------
# Skeletonization & Polyline Geometry Helpers
# ---------------------------------------------------------------------------

def resample_polyline(
    points: Sequence[Tuple[float, float]],
    num_points: int = 24,
) -> List[Tuple[float, float]]:
    """Resample a polyline evenly by arc length into `num_points` coordinates."""
    if not points:
        return []
    if len(points) == 1 or num_points <= 1:
        return [(float(points[0][0]), float(points[0][1]))] * max(1, num_points)

    arr = np.asarray(points, dtype=np.float64)
    diffs = np.diff(arr, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum_len[-1])
    if total < 1e-6:
        return [(float(arr[0, 0]), float(arr[0, 1]))] * num_points

    targets = np.linspace(0.0, total, num_points)
    xs = np.interp(targets, cum_len, arr[:, 0])
    ys = np.interp(targets, cum_len, arr[:, 1])
    return [(float(x), float(y)) for x, y in zip(xs, ys)]


def _polyline_length(points: Sequence[Tuple[float, float]]) -> float:
    if len(points) < 2:
        return 0.0
    arr = np.asarray(points, dtype=np.float64)
    return float(np.linalg.norm(np.diff(arr, axis=0), axis=1).sum())


def _point_to_polyline_distance(
    pt: Tuple[float, float],
    poly: Sequence[Tuple[float, float]],
) -> float:
    if not poly:
        return 1e9
    if len(poly) == 1:
        return math.hypot(pt[0] - poly[0][0], pt[1] - poly[0][1])

    p = np.asarray(pt, dtype=np.float64)
    arr = np.asarray(poly, dtype=np.float64)
    best = 1e9
    for i in range(len(arr) - 1):
        a = arr[i]
        b = arr[i + 1]
        ab = b - a
        ab2 = float(np.dot(ab, ab))
        if ab2 < 1e-9:
            d = float(np.linalg.norm(p - a))
        else:
            t = max(0.0, min(1.0, float(np.dot(p - a, ab) / ab2)))
            proj = a + t * ab
            d = float(np.linalg.norm(p - proj))
        if d < best:
            best = d
    return best


def _merge_adjacent_digit_boxes(
    boxes: List[Tuple[int, int, int, int]],
) -> List[Tuple[int, int, int, int]]:
    """Cluster adjacent digit blobs (e.g. '1' and '0' in '10', '11', '12')."""
    if not boxes:
        return []
    boxes_sorted = sorted(boxes, key=lambda b: b[0])
    merged: List[Tuple[int, int, int, int]] = []

    for bx, by, bw, bh in boxes_sorted:
        placed = False
        for idx, (mx, my, mw, mh) in enumerate(merged):
            # Vertical overlap check
            y_overlap = min(by + bh, my + mh) - max(by, my)
            min_h = min(bh, mh)
            max_h = max(bh, mh)
            if y_overlap >= 0.45 * min_h and max_h <= 1.85 * min_h:
                h_gap = bx - (mx + mw)
                if -0.25 * max_h <= h_gap <= 0.85 * max_h:
                    nx0 = min(mx, bx)
                    ny0 = min(my, by)
                    nx1 = max(mx + mw, bx + bw)
                    ny1 = max(my + mh, by + bh)
                    merged[idx] = (nx0, ny0, nx1 - nx0, ny1 - ny0)
                    placed = True
                    break
        if not placed:
            merged.append((bx, by, bw, bh))
    return merged


def _zhang_suen_thinning(binary: np.ndarray) -> np.ndarray:
    """Fast vectorized Zhang-Suen skeletonization on a 0/1 uint8 array."""
    img = binary.copy()
    img = np.pad(img, 1, mode="constant", constant_values=0)
    changed = True
    iters = 0
    while changed and iters < 120:
        changed = False
        iters += 1
        for step in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]
            center = img[1:-1, 1:-1]

            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )

            if step == 0:
                cond = (
                    (center == 1)
                    & (neighbors >= 2)
                    & (neighbors <= 6)
                    & (transitions == 1)
                    & ((p2 * p4 * p6) == 0)
                    & ((p4 * p6 * p8) == 0)
                )
            else:
                cond = (
                    (center == 1)
                    & (neighbors >= 2)
                    & (neighbors <= 6)
                    & (transitions == 1)
                    & ((p2 * p4 * p8) == 0)
                    & ((p2 * p6 * p8) == 0)
                )

            if np.any(cond):
                img[1:-1, 1:-1][cond] = 0
                changed = True

    # Final sequential pass to break 4-connected diagonal staircase L-corners into strict 8-connected curves
    sk = img[1:-1, 1:-1]
    p = img
    for r, c in np.argwhere(sk > 0):
        rr = int(r) + 1
        cc = int(c) + 1
        if p[rr, cc] == 0:
            continue
        n = p[rr - 1, cc]
        s = p[rr + 1, cc]
        w = p[rr, cc - 1]
        e = p[rr, cc + 1]
        nw = p[rr - 1, cc - 1]
        ne = p[rr - 1, cc + 1]
        sw = p[rr + 1, cc - 1]
        se = p[rr + 1, cc + 1]
        if (
            (n and e and not s and not w and not sw)
            or (n and w and not s and not e and not se)
            or (s and e and not n and not w and not nw)
            or (s and w and not n and not e and not ne)
        ):
            p[rr, cc] = 0

    return p[1:-1, 1:-1]


def _estimate_shaft_radius(dist: np.ndarray, skel: np.ndarray) -> float:
    vals = dist[skel > 0]
    if vals.size == 0:
        return 3.0
    # Lower 35th percentile reflects shaft thickness before triangular arrowhead flare
    return max(1.5, float(np.percentile(vals, 35)))


def _neighbors8(skel: np.ndarray, r: int, c: int) -> List[Tuple[int, int]]:
    h, w = skel.shape
    out = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and skel[nr, nc] > 0:
                out.append((nr, nc))
    return out


def _classify_skeleton_nodes(
    skel: np.ndarray,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    ys, xs = np.where(skel > 0)
    endpoints: List[Tuple[int, int]] = []
    junctions: List[Tuple[int, int]] = []
    for r, c in zip(ys.tolist(), xs.tolist()):
        deg = len(_neighbors8(skel, r, c))
        if deg == 1:
            endpoints.append((r, c))
        elif deg >= 3:
            junctions.append((r, c))
    return endpoints, junctions


def _prune_arrowhead_spurs(
    skel: np.ndarray,
    dist: np.ndarray,
    shaft_r: float,
) -> np.ndarray:
    """Remove short barb spurs left inside triangular arrowheads or corner pixels."""
    pruned = skel.copy()
    max_spur = max(10, int(round(3.4 * shaft_r)))

    for _ in range(4):
        endpoints, _ = _classify_skeleton_nodes(pruned)
        if len(endpoints) <= 2:
            break

        removed_any = False
        for ep in endpoints:
            if pruned[ep] == 0:
                continue
            branch = [ep]
            curr = ep
            prev = None
            hit_junction = False
            while len(branch) <= max_spur:
                nbrs = [n for n in _neighbors8(pruned, curr[0], curr[1]) if n != prev]
                if len(nbrs) == 0:
                    break
                if len(nbrs) >= 2:
                    hit_junction = True
                    break
                nxt = nbrs[0]
                if len(_neighbors8(pruned, nxt[0], nxt[1])) >= 3:
                    hit_junction = True
                    break
                branch.append(nxt)
                prev = curr
                curr = nxt

            if hit_junction and len(branch) <= max_spur:
                local_peak = max(float(dist[p]) for p in branch)
                if len(branch) <= max(6, int(round(1.8 * shaft_r))) or local_peak >= 1.35 * shaft_r:
                    for p in branch:
                        pruned[p] = 0
                    removed_any = True

        if not removed_any:
            break

    return pruned


def _prune_v_chevron_barbs(
    skel: np.ndarray,
    mask_shape: Tuple[int, int],
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Detect and prune symmetric V-chevron arrowhead barbs, returning known head tips."""
    pruned = skel.copy()
    max_barb_len = max(20, int(round(0.42 * max(mask_shape))))
    known_heads: List[Tuple[int, int]] = []

    for _ in range(4):
        endpoints, junctions = _classify_skeleton_nodes(pruned)
        if not junctions or len(endpoints) < 3:
            break

        j_set = set(junctions)
        hub_id: Dict[Tuple[int, int], int] = {}
        hubs: List[List[Tuple[int, int]]] = []
        for jp in junctions:
            if jp in hub_id:
                continue
            cid = len(hubs)
            comp = []
            q = deque([jp])
            hub_id[jp] = cid
            while q:
                cur = q.popleft()
                comp.append(cur)
                for nb in _neighbors8(pruned, cur[0], cur[1]):
                    if nb in j_set and nb not in hub_id:
                        hub_id[nb] = cid
                        q.append(nb)
            hubs.append(comp)

        arms_by_hub: Dict[int, List[Tuple[List[Tuple[int, int]], np.ndarray]]] = {}
        for ep in endpoints:
            if pruned[ep] == 0:
                continue
            arm = [ep]
            curr = ep
            prev = None
            hit_hub: Optional[int] = None
            hit_node: Optional[Tuple[int, int]] = None
            while len(arm) <= max_barb_len:
                nbrs = [n for n in _neighbors8(pruned, curr[0], curr[1]) if n != prev]
                if not nbrs:
                    break
                j_nbrs = [n for n in nbrs if n in hub_id]
                if j_nbrs:
                    hit_node = j_nbrs[0]
                    hit_hub = hub_id[hit_node]
                    break
                if len(nbrs) > 1:
                    break
                nxt = nbrs[0]
                arm.append(nxt)
                prev = curr
                curr = nxt

            if hit_hub is not None and hit_node is not None and 4 <= len(arm) <= max_barb_len:
                sample_idx = max(0, len(arm) - min(len(arm), 14))
                ref_pt = arm[sample_idx]
                vec = np.array(
                    [ref_pt[0] - hit_node[0], ref_pt[1] - hit_node[1]],
                    dtype=np.float64,
                )
                norm = float(np.linalg.norm(vec))
                if norm > 1e-6:
                    arms_by_hub.setdefault(hit_hub, []).append((arm, vec / norm))

        removed_any = False
        for cid, arm_list in arms_by_hub.items():
            if len(arm_list) < 2:
                continue
            hub_pts = hubs[cid]
            hub_center = (
                int(round(sum(p[0] for p in hub_pts) / len(hub_pts))),
                int(round(sum(p[1] for p in hub_pts) / len(hub_pts))),
            )
            hub_set = set(hub_pts)

            arm_first_pixels = {arm[-1] for arm, _ in arm_list}
            shaft_dirs: List[np.ndarray] = []
            for jp in hub_pts:
                for nb in _neighbors8(pruned, jp[0], jp[1]):
                    if nb in hub_set or nb in arm_first_pixels:
                        continue
                    peek = _walk_away_from_hub(pruned, hub_set, nb, steps=14)
                    sv = np.array([peek[0] - jp[0], peek[1] - jp[1]], dtype=np.float64)
                    sn = float(np.linalg.norm(sv))
                    if sn > 1e-6:
                        shaft_dirs.append(sv / sn)

            best_pair = None
            best_sym = -1.0
            for i in range(len(arm_list)):
                for j in range(i + 1, len(arm_list)):
                    arm1, u1 = arm_list[i]
                    arm2, u2 = arm_list[j]
                    l1, l2 = len(arm1), len(arm2)
                    if min(l1, l2) / max(1, max(l1, l2)) < 0.50:
                        continue
                    if float(np.dot(u1, u2)) < -0.80:
                        continue
                    bis = u1 + u2
                    bn = float(np.linalg.norm(bis))
                    if bn < 1e-6:
                        continue
                    bis_u = bis / bn

                    cand_shafts = list(shaft_dirs)
                    for k in range(len(arm_list)):
                        if k != i and k != j and len(arm_list[k][0]) > max(l1, l2):
                            cand_shafts.append(arm_list[k][1])
                    matched_shaft = False
                    for sd in cand_shafts:
                        if (
                            float(np.dot(bis_u, sd)) > 0.65
                            and float(np.dot(u1, sd)) > 0.20
                            and float(np.dot(u2, sd)) > 0.20
                        ):
                            c1 = float(sd[0] * u1[1] - sd[1] * u1[0])
                            c2 = float(sd[0] * u2[1] - sd[1] * u2[0])
                            if c1 * c2 < 0:
                                matched_shaft = True
                                break
                    if matched_shaft:
                        sym = float(np.dot(u1, u2)) + min(l1, l2) / max(1, max(l1, l2))
                        if sym > best_sym:
                            best_sym = sym
                            best_pair = (arm1, arm2)

            if best_pair is not None:
                for p in best_pair[0] + best_pair[1]:
                    pruned[p] = 0
                known_heads.append(hub_center)
                removed_any = True

        if not removed_any:
            break

    return pruned, known_heads


def _walk_away_from_hub(
    skel: np.ndarray,
    hub_set: set[Tuple[int, int]],
    start: Tuple[int, int],
    steps: int = 14,
) -> Tuple[int, int]:
    curr = start
    seen = set(hub_set)
    seen.add(curr)
    for _ in range(steps):
        nbrs = [n for n in _neighbors8(skel, curr[0], curr[1]) if n not in seen]
        if not nbrs:
            break
        curr = nbrs[0]
        seen.add(curr)
    return curr


def _bfs_path(
    skel: np.ndarray,
    start: Tuple[int, int],
    goal: Tuple[int, int],
) -> List[Tuple[int, int]]:
    queue = deque([start])
    parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
    while queue:
        curr = queue.popleft()
        if curr == goal:
            path: List[Tuple[int, int]] = []
            node: Optional[Tuple[int, int]] = goal
            while node is not None:
                path.append(node)
                node = parent[node]
            path.reverse()
            return path
        for nxt in _neighbors8(skel, curr[0], curr[1]):
            if nxt not in parent:
                parent[nxt] = curr
                queue.append(nxt)
    return []


def _farthest_endpoint_pair(
    skel: np.ndarray,
    endpoints: List[Tuple[int, int]],
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    best_pair = (endpoints[0], endpoints[-1])
    best_len = -1
    for i in range(len(endpoints)):
        for j in range(i + 1, len(endpoints)):
            path = _bfs_path(skel, endpoints[i], endpoints[j])
            if len(path) > best_len:
                best_len = len(path)
                best_pair = (endpoints[i], endpoints[j])
    return best_pair


def _orient_tail_to_head(
    path: List[Tuple[int, int]],
    dist: np.ndarray,
    sub_mask: np.ndarray,
    known_heads: Optional[List[Tuple[int, int]]] = None,
) -> Tuple[List[Tuple[int, int]], float]:
    """Determine which end of `path` is the arrowhead via V-tip markers or distance flare."""
    n = len(path)
    if n < 4:
        return path, 0.5

    if known_heads:
        p_start = path[0]
        p_end = path[-1]
        d_start = min(math.hypot(p_start[0] - h[0], p_start[1] - h[1]) for h in known_heads)
        d_end = min(math.hypot(p_end[0] - h[0], p_end[1] - h[1]) for h in known_heads)
        if min(d_start, d_end) <= 14.0 and abs(d_start - d_end) > 8.0:
            if d_start < d_end:
                return list(reversed(path)), 1.5
            return list(path), 1.5

    radii = np.array([float(dist[r, c]) for r, c in path], dtype=np.float64)
    k = max(3, int(round(0.28 * n)))
    head_zone_start = radii[:k]
    head_zone_end = radii[-k:]
    mid_zone = radii[k:-k] if n > 2 * k else radii

    shaft_med = max(1.0, float(np.median(mid_zone)))
    score_start = float(np.max(head_zone_start)) / shaft_med
    score_end = float(np.max(head_zone_end)) / shaft_med

    if score_start > score_end * 1.04:
        oriented = list(reversed(path))
        flare = score_start
    else:
        oriented = list(path)
        flare = score_end

    quality = min(2.0, max(0.5, flare))
    return oriented, quality


def _extend_tip_to_mask_edge(
    path: List[Tuple[int, int]],
    sub_mask: np.ndarray,
) -> List[Tuple[float, float]]:
    """Extend the arrowhead skeleton endpoint along its final direction to the triangle tip."""
    pts = [(float(r), float(c)) for r, c in path]
    if len(pts) < 4:
        return pts

    h, w = sub_mask.shape
    lookback = min(len(pts) - 1, max(4, len(pts) // 5))
    end_r, end_c = pts[-1]
    prev_r, prev_c = pts[-1 - lookback]
    dr = end_r - prev_r
    dc = end_c - prev_c
    norm = math.hypot(dr, dc)
    if norm < 1e-3:
        return pts
    ur, uc = dr / norm, dc / norm

    best_r, best_c = end_r, end_c
    best_proj = 0.0
    max_step = max(8, int(round(0.25 * len(pts))))
    r0 = max(0, int(math.floor(end_r - max_step)))
    r1 = min(h, int(math.ceil(end_r + max_step + 1)))
    c0 = max(0, int(math.floor(end_c - max_step)))
    c1 = min(w, int(math.ceil(end_c + max_step + 1)))

    ys, xs = np.where(sub_mask[r0:r1, c0:c1] > 0)
    for yr, xc in zip((ys + r0).tolist(), (xs + c0).tolist()):
        vr = yr - end_r
        vc = xc - end_c
        proj = vr * ur + vc * uc
        if proj > best_proj:
            perp = abs(vr * uc - vc * ur)
            if perp <= max(4.0, 0.45 * proj + 2.0):
                best_proj = proj
                best_r, best_c = float(yr), float(xc)

    if best_proj > 1.5:
        pts.append((best_r, best_c))
    return pts


def _extract_crossing_paths(
    skel: np.ndarray,
    dist: np.ndarray,
    sub_mask: np.ndarray,
    shaft_r: float,
    known_heads: Optional[List[Tuple[int, int]]] = None,
) -> List[Tuple[List[Tuple[int, int]], float]]:
    """Trace smooth tail->head paths across junction crossings by tangent continuity."""
    endpoints, junctions = _classify_skeleton_nodes(skel)
    if len(endpoints) < 2:
        return []

    ep_scores: List[Tuple[Tuple[int, int], float]] = []
    for ep in endpoints:
        walk = [ep]
        curr = ep
        prev = None
        for _ in range(max(8, int(round(5.0 * shaft_r)))):
            nbrs = [n for n in _neighbors8(skel, curr[0], curr[1]) if n != prev]
            if len(nbrs) != 1:
                break
            prev = curr
            curr = nbrs[0]
            walk.append(curr)
        peak = max(float(dist[p]) for p in walk)
        bonus = 0.0
        if known_heads and min(math.hypot(ep[0] - h[0], ep[1] - h[1]) for h in known_heads) <= 14.0:
            bonus = 2.0
        ep_scores.append((ep, peak / max(1.0, shaft_r) + bonus))

    ep_scores.sort(key=lambda item: item[1], reverse=True)
    max_paths = max(1, len(endpoints) // 2)

    used_endpoints = set()
    extracted: List[Tuple[List[Tuple[int, int]], float]] = []

    for head_ep, head_score in ep_scores:
        if head_ep in used_endpoints:
            continue
        if len(extracted) >= max_paths and head_score < 1.30:
            break

        path = _trace_smooth_path_from_endpoint(skel, head_ep, used_endpoints)
        if len(path) < 6:
            continue
        tail_ep = path[-1]
        if tail_ep == head_ep:
            continue

        used_endpoints.add(head_ep)
        used_endpoints.add(tail_ep)
        oriented, quality = _orient_tail_to_head(
            list(reversed(path)), dist, sub_mask, known_heads
        )
        extracted.append((oriented, quality))

    return extracted


def _trace_smooth_path_from_endpoint(
    skel: np.ndarray,
    start: Tuple[int, int],
    forbidden_endpoints: set[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    """Walk from `start` through junctions by picking the branch with smallest bend."""
    path = [start]
    visited = {start}
    curr = start

    while True:
        nbrs = [n for n in _neighbors8(skel, curr[0], curr[1]) if n not in visited]
        if not nbrs:
            break
        if len(nbrs) == 1:
            nxt = nbrs[0]
        else:
            anchor = path[max(0, len(path) - 9)]
            in_vec = np.array([curr[0] - anchor[0], curr[1] - anchor[1]], dtype=np.float64)
            in_norm = float(np.linalg.norm(in_vec))
            if in_norm < 1e-6:
                nxt = nbrs[0]
            else:
                in_unit = in_vec / in_norm
                nxt = _best_smooth_next_step(skel, curr, nbrs, visited, in_unit)

        visited.add(nxt)
        path.append(nxt)
        curr = nxt

        deg = len(_neighbors8(skel, curr[0], curr[1]))
        if deg == 1 and curr != start:
            if curr in forbidden_endpoints:
                return []
            break

    return path


def _best_smooth_next_step(
    skel: np.ndarray,
    curr: Tuple[int, int],
    nbrs: List[Tuple[int, int]],
    visited: set[Tuple[int, int]],
    in_unit: np.ndarray,
    lookahead_depth: int = 8,
) -> Tuple[int, int]:
    """Use bounded BFS over skeleton junctions to pick the smoothest continuing step."""
    queue = deque()
    first_step: Dict[Tuple[int, int], Tuple[int, int]] = {}
    depth_map: Dict[Tuple[int, int], int] = {curr: 0}

    for nb in nbrs:
        queue.append(nb)
        first_step[nb] = nb
        depth_map[nb] = 1

    best_step = nbrs[0]
    best_score = -2.0

    while queue:
        node = queue.popleft()
        d = depth_map[node]
        vec = np.array([node[0] - curr[0], node[1] - curr[1]], dtype=np.float64)
        v_norm = float(np.linalg.norm(vec))
        if v_norm > 1e-6:
            dot = float(np.dot(in_unit, vec / v_norm))
            if d >= 5 or len(_neighbors8(skel, node[0], node[1])) == 1:
                score = dot + 0.02 * d
                if score > best_score:
                    best_score = score
                    best_step = first_step[node]

        if d >= lookahead_depth:
            continue
        for nxt in _neighbors8(skel, node[0], node[1]):
            if nxt in depth_map or nxt in visited:
                continue
            depth_map[nxt] = d + 1
            first_step[nxt] = first_step[node]
            queue.append(nxt)

    return best_step


def _pca_fallback_polyline(
    sub_mask: np.ndarray,
    dist: np.ndarray,
    offset_x: int,
    offset_y: int,
) -> List[Tuple[float, float]]:
    ys, xs = np.where(sub_mask > 0)
    if ys.size < 4:
        return []
    pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    mean = pts.mean(axis=0)
    centered = pts - mean
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))]
    proj = centered @ axis
    p_min = pts[int(np.argmin(proj))]
    p_max = pts[int(np.argmax(proj))]

    d_min = float(dist[int(round(p_min[1])), int(round(p_min[0]))])
    d_max = float(dist[int(round(p_max[1])), int(round(p_max[0]))])
    tail, head = (p_max, p_min) if d_min > d_max else (p_min, p_max)
    return [
        (float(tail[0] + offset_x), float(tail[1] + offset_y)),
        (float(head[0] + offset_x), float(head[1] + offset_y)),
    ]


# ---------------------------------------------------------------------------
# Arrow Calibration Preset Persistence (presets/<image_hash>.json)
# ---------------------------------------------------------------------------

def compute_image_hash(image_path: str) -> str:
    """Compute a short deterministic SHA-256 hash of a reference image file."""
    h = hashlib.sha256()
    with open(image_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def save_arrow_preset(
    ref_image_path: str,
    arrows: Sequence[ArrowPolyline],
    presets_dir: str = "presets",
    gate_polygons: Optional[Dict[str, List[Tuple[float, float]]]] = None,
    gate_polygons_ref_size: Optional[Tuple[int, int]] = None,
) -> str:
    """Save verified 12-arrow polylines, IDs, and optional 4 user-drawn OD gate polygons to `presets/<image_hash>.json`."""
    img_hash = compute_image_hash(ref_image_path)
    os.makedirs(presets_dir, exist_ok=True)
    out_path = os.path.join(presets_dir, f"{img_hash}.json")
    payload: Dict[str, object] = {
        "image_hash": img_hash,
        "arrows": [
            {
                "direction_id": int(a.direction_id),
                "points": [[float(x), float(y)] for x, y in a.points],
                "ref_width": int(a.ref_width),
                "ref_height": int(a.ref_height),
                "label_pos": list(a.label_pos) if a.label_pos is not None else None,
                "ocr_confidence": float(a.ocr_confidence),
                "manual_verified": bool(a.manual_verified),
                "origin_gate": str(a.origin_gate or ""),
                "exit_gate": str(a.exit_gate or ""),
                "lane_position": str(a.lane_position or "Any"),
                "decision_zone": [[float(x), float(y)] for x, y in (a.decision_zone or [])],
            }
            for a in arrows
        ],
    }
    if gate_polygons:
        payload["gate_polygons"] = {
            str(g): [[float(x), float(y)] for x, y in pts]
            for g, pts in gate_polygons.items()
            if pts and len(pts) >= 3
        }
        if gate_polygons_ref_size and len(gate_polygons_ref_size) == 2:
            payload["gate_polygons_ref_size"] = [
                int(gate_polygons_ref_size[0]),
                int(gate_polygons_ref_size[1]),
            ]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path


def load_arrow_preset_with_gates(
    ref_image_path: str,
    presets_dir: str = "presets",
) -> Tuple[Optional[List[ArrowPolyline]], Dict[str, List[Tuple[float, float]]], Tuple[int, int]]:
    """Auto-load saved 12-arrow polylines AND user-drawn OD gate polygons for `ref_image_path`."""
    if not os.path.isfile(ref_image_path):
        return None, {}, (0, 0)
    img_hash = compute_image_hash(ref_image_path)
    preset_path = os.path.join(presets_dir, f"{img_hash}.json")
    if not os.path.isfile(preset_path):
        return None, {}, (0, 0)
    try:
        with open(preset_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        raw_arrows = data.get("arrows", [])
        loaded: List[ArrowPolyline] = []
        for item in raw_arrows:
            pts = [(float(p[0]), float(p[1])) for p in item.get("points", [])]
            if len(pts) < 2:
                continue
            lbl = item.get("label_pos")
            loaded.append(
                ArrowPolyline(
                    direction_id=int(item["direction_id"]),
                    points=pts,
                    ref_width=int(item["ref_width"]),
                    ref_height=int(item["ref_height"]),
                    label_pos=(float(lbl[0]), float(lbl[1])) if lbl is not None else None,
                    ocr_confidence=float(item.get("ocr_confidence", 1.0)),
                    manual_verified=bool(item.get("manual_verified", True)),
                    origin_gate=str(item.get("origin_gate", "")),
                    exit_gate=str(item.get("exit_gate", "")),
                    lane_position=str(item.get("lane_position", "Any")),
                    decision_zone=[
                        (float(p[0]), float(p[1]))
                        for p in (item.get("decision_zone") or [])
                        if isinstance(p, (list, tuple)) and len(p) >= 2
                    ],
                )
            )
        raw_gates = data.get("gate_polygons") or {}
        gates: Dict[str, List[Tuple[float, float]]] = {}
        if isinstance(raw_gates, dict):
            for g, pts in raw_gates.items():
                if isinstance(pts, list) and len(pts) >= 3:
                    gates[str(g)] = [
                        (float(p[0]), float(p[1]))
                        for p in pts
                        if isinstance(p, (list, tuple)) and len(p) >= 2
                    ]
        raw_ref = data.get("gate_polygons_ref_size") or [0, 0]
        ref_size = (
            (int(raw_ref[0]), int(raw_ref[1]))
            if isinstance(raw_ref, (list, tuple)) and len(raw_ref) == 2
            else (0, 0)
        )
        return (loaded if loaded else None), gates, ref_size
    except (OSError, ValueError, KeyError, TypeError):
        return None, {}, (0, 0)


def load_arrow_preset(
    ref_image_path: str,
    presets_dir: str = "presets",
) -> Optional[List[ArrowPolyline]]:
    """Auto-load saved 12-arrow polylines for `ref_image_path` if preset exists."""
    arrows, _, _ = load_arrow_preset_with_gates(ref_image_path, presets_dir=presets_dir)
    return arrows