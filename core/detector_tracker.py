"""YOLOv8/v11 + BoT-SORT Detector, KTRI 6-Class Classifier, & Trajectory Matcher."""

from __future__ import annotations

import hashlib
import math
import os
import queue
import re
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.arrow_extractor import resample_polyline
from core.classifier import (
    PerspectiveCarScaleEstimator,
    TrackCropCandidate,
    TwoStageVehicleClassifier,
    classify_vehicle_ktri,
    estimate_axle_clusters,
    estimate_cab_boxiness,
    estimate_crop_sharpness,
    export_dataset_crops,
)
from core.models import (
    ArrowPolyline,
    DEFAULT_MARGINAL_ARROW_GAP,
    DEFAULT_SUSPECT_CONFIDENCE,
    INTERSECTION_GATES,
    SUSPECT_CLASSES,
    TimeSlotStats,
    VEHICLE_CLASSES,
    VehicleCountEvent,
    VideoTimeSlot,
    format_15min_bucket,
    normalize_gate_id,
    save_image_unicode,
)
from core.ocr_clock import ClockOCRReader
from core.session_manager import get_resource_path
from core.strict_gate import (
    StrictGateConfig,
    evaluate_strict_gate,
    flag_suspected_duplicate_events,
    save_uncertain_debug_image,
    summarize_uncertain_reasons,
)

# Standard COCO IDs to strictly ignore vs vehicle classes to track
COCO_IGNORED_NAMES = frozenset({"person", "bicycle", "motorcycle", "motorbike"})
COCO_VEHICLE_IDS = (2, 5, 6, 7)  # car=2, bus=5, train=6 (mapped to bus S/D), truck=7


# ---------------------------------------------------------------------------
# Smoothed Footpoint Trajectory (Kalman + Moving Average) & Entry-Exit Gates
# ---------------------------------------------------------------------------

def smooth_trajectory(
    points: Sequence[Tuple[float, float]],
    process_noise: float = 1.5,
    meas_noise: float = 9.0,
) -> List[Tuple[float, float]]:
    """Smooth raw center-bottom footpoints with a 2D constant-velocity Kalman filter + light MA."""
    n = len(points)
    if n <= 2:
        return [(float(p[0]), float(p[1])) for p in points]

    # Constant-velocity 2D Kalman filter: state = [x, y, vx, vy]
    x = np.array([float(points[0][0]), float(points[0][1]), 0.0, 0.0], dtype=np.float64)
    P = np.diag([10.0, 10.0, 50.0, 50.0])
    F = np.array(
        [
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    Q = np.eye(4, dtype=np.float64) * process_noise
    R = np.eye(2, dtype=np.float64) * meas_noise
    I4 = np.eye(4, dtype=np.float64)

    kf_pts: List[Tuple[float, float]] = [(float(points[0][0]), float(points[0][1]))]
    for i in range(1, n):
        z = np.array([float(points[i][0]), float(points[i][1])], dtype=np.float64)
        # Predict
        x = F @ x
        P = F @ P @ F.T + Q
        # Update
        y_res = z - (H @ x)
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ y_res
        P = (I4 - K @ H) @ P
        kf_pts.append((float(x[0]), float(x[1])))

    if n < 5:
        return kf_pts

    # Light 3-point moving average on interior points while keeping endpoints anchored
    out: List[Tuple[float, float]] = [kf_pts[0]]
    for i in range(1, n - 1):
        mx = 0.25 * kf_pts[i - 1][0] + 0.50 * kf_pts[i][0] + 0.25 * kf_pts[i + 1][0]
        my = 0.25 * kf_pts[i - 1][1] + 0.50 * kf_pts[i][1] + 0.25 * kf_pts[i + 1][1]
        out.append((mx, my))
    out.append(kf_pts[-1])
    return out


@dataclass
class ArrowGate:
    """Automatic Entry and Exit zones derived from a calibrated direction polyline."""

    direction_id: int
    entry_pt: np.ndarray
    exit_pt: np.ndarray
    entry_tangent: np.ndarray
    exit_tangent: np.ndarray
    gate_radius: float
    arrow_length: float


def build_arrow_gates(
    arrows: Sequence[ArrowPolyline],
    frame_width: int,
    frame_height: int,
) -> Dict[int, ArrowGate]:
    """Derive Entry Zone (polyline start) and Exit Zone (polyline end) for each arrow."""
    diag = max(1.0, math.hypot(frame_width, frame_height))
    gates: Dict[int, ArrowGate] = {}
    for arrow in arrows:
        pts = arrow.scaled_points(frame_width, frame_height).astype(np.float64)
        if len(pts) < 2:
            continue
        seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        total_len = float(seg_lens.sum())
        e_vec = pts[min(2, len(pts) - 1)] - pts[0]
        e_norm = float(np.linalg.norm(e_vec))
        e_unit = e_vec / e_norm if e_norm > 1e-6 else np.array([1.0, 0.0])

        x_vec = pts[-1] - pts[max(0, len(pts) - 3)]
        x_norm = float(np.linalg.norm(x_vec))
        x_unit = x_vec / x_norm if x_norm > 1e-6 else e_unit

        radius = max(38.0, min(0.11 * diag, 0.22 * max(total_len, 1.0)))
        gates[arrow.direction_id] = ArrowGate(
            direction_id=arrow.direction_id,
            entry_pt=pts[0],
            exit_pt=pts[-1],
            entry_tangent=e_unit,
            exit_tangent=x_unit,
            gate_radius=radius,
            arrow_length=total_len,
        )
    return gates


@dataclass
class LegGateZone:
    """Multi-lane Approach or Exit Gate polygon/corridor for an intersection leg (North/South/East/West)."""

    leg_name: str
    kind: str  # "approach" or "exit"
    center: np.ndarray
    radius: float
    mean_tangent: np.ndarray
    direction_ids: List[int] = field(default_factory=list)


def _default_gate_anchors(frame_width: int, frame_height: int) -> Dict[str, np.ndarray]:
    """Screen-relative canonical anchors for A (Trái-Trên), B (Trái-Dưới), C (Phải), D (Trên-Giữa)."""
    w = float(max(1, frame_width))
    h = float(max(1, frame_height))
    return {
        "A": np.array([0.14 * w, 0.36 * h], dtype=np.float64),  # Trái-Trên
        "B": np.array([0.30 * w, 0.80 * h], dtype=np.float64),  # Trái-Dưới
        "C": np.array([0.85 * w, 0.54 * h], dtype=np.float64),  # Phải
        "D": np.array([0.52 * w, 0.14 * h], dtype=np.float64),  # Trên-Giữa
    }


def _point_to_polygon_distance(
    pt: np.ndarray,
    poly: Sequence[Tuple[float, float]],
) -> float:
    """Return 0.0 if `pt` is inside `poly`, otherwise Euclidean distance to polygon boundary."""
    if not poly or len(poly) < 3:
        return 1e9
    contour = np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)
    signed = cv2.pointPolygonTest(contour, (float(pt[0]), float(pt[1])), True)
    if signed >= 0.0:
        return 0.0
    return float(-signed)


def bbox_bottom_center(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
    """Return stabilized road-contact bottom-center point `(cx, y2 - 0.1 * h)`."""
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    h = max(0.0, y2 - y1)
    return (0.5 * (x1 + x2), y2 - 0.1 * h)


def find_gate_for_point(
    pt: Tuple[float, float],
    gate_polygons: Dict[str, List[Tuple[float, float]]],
) -> str:
    """Return Gate ID (`A/B/C/D`) whose polygon contains `pt`, else empty string."""
    if not gate_polygons:
        return ""
    np_pt = np.asarray(pt, dtype=np.float64)
    for g in INTERSECTION_GATES:
        poly = gate_polygons.get(g)
        if poly and len(poly) >= 3 and _point_to_polygon_distance(np_pt, poly) == 0.0:
            return g
    return ""


def update_track_gate_dwell(
    trk: "_ActiveTrack",
    pt: Tuple[float, float],
    gate_polygons: Dict[str, List[Tuple[float, float]]],
    min_dwell_frames: int = 3,
) -> None:
    """Debounce gate entry/exit using >= `min_dwell_frames` consecutive road-contact frames."""
    g = find_gate_for_point(pt, gate_polygons)
    if not trk.origin_locked:
        if g:
            if g == trk.origin_dwell_gate:
                trk.origin_dwell_frames += 1
            else:
                trk.origin_dwell_gate = g
                trk.origin_dwell_frames = 1
            if trk.origin_dwell_frames >= min_dwell_frames:
                trk.origin_gate = g
                trk.origin_locked = True
                trk.origin_mid_spawn = False
                trk.origin_ambiguous = False
        else:
            trk.origin_dwell_gate = ""
            trk.origin_dwell_frames = 0
        return

    if not trk.exit_locked:
        if g and g != trk.origin_gate:
            if g == trk.exit_dwell_gate:
                trk.exit_dwell_frames += 1
            else:
                trk.exit_dwell_gate = g
                trk.exit_dwell_frames = 1
            if trk.exit_dwell_frames >= min_dwell_frames:
                trk.exit_gate = g
                trk.exit_locked = True
        else:
            trk.exit_dwell_gate = ""
            trk.exit_dwell_frames = 0


def build_default_gate_polygons(
    arrows: Sequence[ArrowPolyline],
    frame_width: int = 1280,
    frame_height: int = 720,
) -> Dict[str, List[Tuple[float, float]]]:
    """Generate 4 editable screen-relative Gate Polygons (A, B, C, D) hugging the outer road legs,
    keeping the intersection center open and ensuring the 4 gates never overlap or touch.
    """
    w = float(max(1, frame_width))
    h = float(max(1, frame_height))
    diag = max(1.0, math.hypot(w, h))
    anchors = _default_gate_anchors(frame_width, frame_height)
    origin_buckets: Dict[str, List[np.ndarray]] = {g: [] for g in INTERSECTION_GATES}
    exit_buckets: Dict[str, List[np.ndarray]] = {g: [] for g in INTERSECTION_GATES}
    midpoints: List[np.ndarray] = []

    for a in arrows:
        pts = a.scaled_points(frame_width, frame_height).astype(np.float64)
        if len(pts) < 2:
            continue
        midpoints.append(pts[len(pts) // 2])
        cur_o = normalize_gate_id(a.origin_gate)
        cur_x = normalize_gate_id(a.exit_gate)
        if cur_o in origin_buckets:
            origin_buckets[cur_o].append(pts[0])
        else:
            best_go = min(
                INTERSECTION_GATES,
                key=lambda g: math.hypot((pts[0][0] - anchors[g][0]) / w, (pts[0][1] - anchors[g][1]) / h),
            )
            origin_buckets[best_go].append(pts[0])

        if cur_x in exit_buckets:
            exit_buckets[cur_x].append(pts[-1])
        else:
            best_gx = min(
                INTERSECTION_GATES,
                key=lambda g: math.hypot((pts[-1][0] - anchors[g][0]) / w, (pts[-1][1] - anchors[g][1]) / h),
            )
            exit_buckets[best_gx].append(pts[-1])

    # Anchor each gate primarily on its approach starts (`pts[0]`). Only include exit endpoints
    # (`pts[-1]`) that genuinely land near that leg's approach cluster (<= 0.15 * diag) so short
    # approach-side KTRI guide arrows (whose arrowheads stop mid-intersection) never bloat a gate
    # across the intersection into another leg.
    buckets: Dict[str, List[np.ndarray]] = {g: list(origin_buckets[g]) for g in INTERSECTION_GATES}
    for g in INTERSECTION_GATES:
        if origin_buckets[g]:
            o_ctr = np.mean(np.asarray(origin_buckets[g], dtype=np.float64), axis=0)
            for ep in exit_buckets[g]:
                # Include exit endpoints co-located at the leg mouth (<= 0.06*diag),
                # or right-edge exit arrowheads (e.g., Arrow 6 head into Gate C at x >= 0.72*w).
                if float(np.linalg.norm(ep - o_ctr)) <= 0.06 * diag or (g == "C" and float(ep[0]) >= 0.72 * w):
                    buckets[g].append(ep)
        else:
            buckets[g].extend(exit_buckets[g])

    if midpoints:
        center_arr = np.asarray(midpoints, dtype=np.float64)
        mid_x = float(center_arr[:, 0].mean())
        mid_y = float(center_arr[:, 1].mean())
    else:
        mid_x = 0.5 * w
        mid_y = 0.5 * h

    inner_pad_x = 0.015 * w
    inner_pad_y = 0.018 * h
    outer_pad_x = 0.045 * w
    outer_pad_y = 0.050 * h

    # [x1, y1, x2, y2] per gate
    boxes: Dict[str, List[float]] = {}
    for g in INTERSECTION_GATES:
        pts_g = buckets[g]
        if pts_g:
            arr = np.asarray(pts_g, dtype=np.float64)
            min_x, max_x = float(arr[:, 0].min()), float(arr[:, 0].max())
            min_y, max_y = float(arr[:, 1].min()), float(arr[:, 1].max())
            if g == "A":  # Trái-Trên: outward left & top, tight right & bottom
                pad_l, pad_r, pad_t, pad_b = outer_pad_x, inner_pad_x, outer_pad_y, inner_pad_y
            elif g == "B":  # Trái-Dưới: outward left & bottom, tight right & top
                pad_l, pad_r, pad_t, pad_b = outer_pad_x, inner_pad_x, inner_pad_y, outer_pad_y
            elif g == "C":  # Phải: outward right, tight left
                pad_l, pad_r, pad_t, pad_b = inner_pad_x, outer_pad_x, inner_pad_y, inner_pad_y
            else:  # D (Trên-Giữa): cover all 3 incoming lanes (10,11,12) rightward without touching C
                pad_l, pad_r, pad_t, pad_b = 0.018 * w, 0.055 * w, 0.035 * h, 0.018 * h
            x1 = max(4.0, min_x - pad_l)
            y1 = max(4.0, min_y - pad_t)
            x2 = min(w - 4.0, max_x + pad_r)
            y2 = min(h - 4.0, max_y + pad_b)
        else:
            cx, cy = float(anchors[g][0]), float(anchors[g][1])
            x1 = max(4.0, cx - 0.075 * w)
            y1 = max(4.0, cy - 0.075 * h)
            x2 = min(w - 4.0, cx + 0.075 * w)
            y2 = min(h - 4.0, cy + 0.075 * h)
        boxes[g] = [x1, y1, x2, y2]

    # Pairwise non-overlap & center-clear enforcement
    gap = max(8.0, 0.012 * min(w, h))
    min_bw = 0.06 * w
    min_bh = 0.06 * h
    center_clear_rx = max(24.0, 0.045 * w)
    center_clear_ry = max(20.0, 0.045 * h)

    # First ensure no gate box overlaps the central intersection clear zone around (mid_x, mid_y)
    for g in INTERSECTION_GATES:
        b = boxes[g]
        cx_g = 0.5 * (b[0] + b[2])
        cy_g = 0.5 * (b[1] + b[3])
        if (
            b[2] > mid_x - center_clear_rx
            and b[0] < mid_x + center_clear_rx
            and b[3] > mid_y - center_clear_ry
            and b[1] < mid_y + center_clear_ry
        ):
            dx = cx_g - mid_x
            dy = cy_g - mid_y
            # Retract the edge closest to (mid_x, mid_y) along dominant axis while keeping min size
            if abs(dx) / max(1.0, w) >= abs(dy) / max(1.0, h):
                if dx < 0 and (mid_x - center_clear_rx) - b[0] >= min_bw:
                    b[2] = min(b[2], mid_x - center_clear_rx)
                elif dx > 0 and b[2] - (mid_x + center_clear_rx) >= min_bw:
                    b[0] = max(b[0], mid_x + center_clear_rx)
            else:
                if dy < 0 and (mid_y - center_clear_ry) - b[1] >= min_bh:
                    b[3] = min(b[3], mid_y - center_clear_ry)
                elif dy > 0 and b[3] - (mid_y + center_clear_ry) >= min_bh:
                    b[1] = max(b[1], mid_y + center_clear_ry)

    # Next resolve any pairwise overlaps between gates by retracting inner-facing edges symmetrically
    for _ in range(4):
        for i in range(len(INTERSECTION_GATES)):
            for j in range(i + 1, len(INTERSECTION_GATES)):
                b1 = boxes[INTERSECTION_GATES[i]]
                b2 = boxes[INTERSECTION_GATES[j]]
                ov_x = min(b1[2], b2[2]) - max(b1[0], b2[0]) + gap
                ov_y = min(b1[3], b2[3]) - max(b1[1], b2[1]) + gap
                if ov_x > 0.0 and ov_y > 0.0:
                    c1x, c1y = 0.5 * (b1[0] + b1[2]), 0.5 * (b1[1] + b1[3])
                    c2x, c2y = 0.5 * (b2[0] + b2[2]), 0.5 * (b2[1] + b2[3])
                    # Separate along axis requiring smaller normalized retraction (or axis connecting centers)
                    if ov_x / w <= ov_y / h:
                        if c1x <= c2x:
                            left_b, right_b = b1, b2
                        else:
                            left_b, right_b = b2, b1
                        avail_l = max(0.0, (left_b[2] - left_b[0]) - min_bw)
                        avail_r = max(0.0, (right_b[2] - right_b[0]) - min_bw)
                        if avail_l + avail_r >= ov_x:
                            cut_l = min(avail_l, 0.5 * ov_x)
                            cut_r = min(avail_r, ov_x - cut_l)
                            if cut_l + cut_r < ov_x:
                                cut_l = min(avail_l, ov_x - cut_r)
                            left_b[2] -= cut_l
                            right_b[0] += cut_r
                            continue
                    # Separate along Y axis
                    if c1y <= c2y:
                        top_b, bot_b = b1, b2
                    else:
                        top_b, bot_b = b2, b1
                    avail_t = max(0.0, (top_b[3] - top_b[1]) - min_bh)
                    avail_b = max(0.0, (bot_b[3] - bot_b[1]) - min_bh)
                    cut_t = min(avail_t, 0.5 * ov_y)
                    cut_b = min(avail_b, ov_y - cut_t)
                    if cut_t + cut_b < ov_y:
                        cut_t = min(avail_t, ov_y - cut_b)
                    top_b[3] -= cut_t
                    bot_b[1] += cut_b

    polys: Dict[str, List[Tuple[float, float]]] = {}
    for g, (x1, y1, x2, y2) in boxes.items():
        polys[g] = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    return polys


def _nearest_gate_for_point(
    pt: np.ndarray,
    gate_polygons: Dict[str, List[Tuple[float, float]]],
) -> str:
    """Assign a point to its spatially nearest Gate Polygon (A, B, C, D)."""
    best_g = "A"
    best_key = (1e18, 1e18)
    for g in INTERSECTION_GATES:
        poly = gate_polygons.get(g)
        if not poly or len(poly) < 3:
            continue
        d_edge = _point_to_polygon_distance(pt, poly)
        ctr = np.mean(np.asarray(poly, dtype=np.float64), axis=0)
        d_ctr = float(np.linalg.norm(pt - ctr))
        key = (d_edge, d_ctr)
        if key < best_key:
            best_key = key
            best_g = g
    return best_g


def infer_arrow_od_metadata(
    arrows: Sequence[ArrowPolyline],
    frame_width: int = 1280,
    frame_height: int = 720,
    overwrite: bool = False,
    gate_polygons: Optional[Dict[str, List[Tuple[float, float]]]] = None,
) -> None:
    """Auto-populate `origin_gate`, `exit_gate` (A/B/C/D), and parallel `lane_position`
    based on the spatially nearest Gate Polygon to each arrow's start and end points.
    """
    if not arrows:
        return
    all_pts = []
    scaled_map: Dict[int, np.ndarray] = {}
    for a in arrows:
        pts = a.scaled_points(frame_width, frame_height).astype(np.float64)
        if len(pts) >= 2:
            scaled_map[a.direction_id] = pts
            all_pts.append(pts[0])
            all_pts.append(pts[-1])
    if not all_pts:
        return
    center = np.mean(np.asarray(all_pts, dtype=np.float64), axis=0)
    polys = gate_polygons or build_default_gate_polygons(arrows, frame_width, frame_height)

    for a in arrows:
        pts = scaled_map.get(a.direction_id)
        if pts is None:
            continue
        cur_o = normalize_gate_id(a.origin_gate)
        cur_x = normalize_gate_id(a.exit_gate)
        if overwrite or not cur_o:
            a.origin_gate = _nearest_gate_for_point(pts[0], polys)
        else:
            a.origin_gate = cur_o
        if overwrite or not cur_x:
            a.exit_gate = _nearest_gate_for_point(pts[-1], polys)
        else:
            a.exit_gate = cur_x

    # Disambiguate directions sharing the same (origin_gate, exit_gate) by lateral lane position
    by_pair: Dict[Tuple[str, str], List[ArrowPolyline]] = {}
    for a in arrows:
        if a.origin_gate and a.exit_gate:
            by_pair.setdefault((a.origin_gate, a.exit_gate), []).append(a)

    for pair, group in by_pair.items():
        if len(group) == 1:
            if overwrite or not group[0].lane_position:
                group[0].lane_position = "Any"
            continue
        # Order parallel lanes by signed lateral offset from intersection center
        def _lateral_key(arr: ArrowPolyline) -> float:
            pts = scaled_map.get(arr.direction_id)
            if pts is None:
                return 0.0
            e_vec = pts[-1] - pts[0]
            e_norm = max(1e-6, float(np.linalg.norm(e_vec)))
            e_u = e_vec / e_norm
            left_n = np.array([-e_u[1], e_u[0]], dtype=np.float64)
            return float(np.dot(pts[0] - center, left_n))

        group_sorted = sorted(group, key=_lateral_key)
        labels = ["Inner", "Outer"] if len(group_sorted) == 2 else ["Inner", "Middle", "Outer"]
        for idx, arr in enumerate(group_sorted):
            if overwrite or arr.lane_position in ("", "Any"):
                arr.lane_position = labels[min(idx, len(labels) - 1)]


def build_od_gate_zones(
    arrows: Sequence[ArrowPolyline],
    frame_width: int,
    frame_height: int,
) -> Tuple[Dict[str, LegGateZone], Dict[str, LegGateZone]]:
    """Build Approach and Exit LegGateZones from the 12 calibrated arrows."""
    infer_arrow_od_metadata(arrows, frame_width, frame_height, overwrite=False)
    diag = max(1.0, math.hypot(frame_width, frame_height))

    app_pts: Dict[str, List[np.ndarray]] = {}
    app_tangs: Dict[str, List[np.ndarray]] = {}
    app_ids: Dict[str, List[int]] = {}
    exit_pts: Dict[str, List[np.ndarray]] = {}
    exit_tangs: Dict[str, List[np.ndarray]] = {}
    exit_ids: Dict[str, List[int]] = {}

    for a in arrows:
        pts = a.scaled_points(frame_width, frame_height).astype(np.float64)
        if len(pts) < 2:
            continue
        e_vec = pts[1] - pts[0]
        e_u = e_vec / max(1e-6, float(np.linalg.norm(e_vec)))
        x_vec = pts[-1] - pts[-2]
        x_u = x_vec / max(1e-6, float(np.linalg.norm(x_vec)))

        if a.origin_gate:
            app_pts.setdefault(a.origin_gate, []).append(pts[0])
            app_tangs.setdefault(a.origin_gate, []).append(e_u)
            app_ids.setdefault(a.origin_gate, []).append(a.direction_id)
        if a.exit_gate:
            exit_pts.setdefault(a.exit_gate, []).append(pts[-1])
            exit_tangs.setdefault(a.exit_gate, []).append(x_u)
            exit_ids.setdefault(a.exit_gate, []).append(a.direction_id)

    def _make_zones(pts_d, tangs_d, ids_d, kind: str) -> Dict[str, LegGateZone]:
        zones: Dict[str, LegGateZone] = {}
        for leg, p_list in pts_d.items():
            arr_p = np.asarray(p_list, dtype=np.float64)
            ctr = arr_p.mean(axis=0)
            spread = float(np.linalg.norm(arr_p - ctr, axis=1).max()) if len(arr_p) > 1 else 0.0
            radius = max(0.11 * diag, spread + 0.08 * diag)
            t_mean = np.mean(np.asarray(tangs_d[leg], dtype=np.float64), axis=0)
            t_mean = t_mean / max(1e-6, float(np.linalg.norm(t_mean)))
            zones[leg] = LegGateZone(
                leg_name=leg,
                kind=kind,
                center=ctr,
                radius=radius,
                mean_tangent=t_mean,
                direction_ids=list(ids_d[leg]),
            )
        return zones

    # For short approach-side KTRI arrows, arrowheads (`pts[-1]`) stop mid-intersection instead of
    # reaching the destination leg mouth. Anchor each exit zone on exit points that actually land
    # near that leg's approach cluster (<= 0.18 * diag); otherwise anchor at the leg's true mouth.
    clean_exit_pts: Dict[str, List[np.ndarray]] = {}
    for leg, e_list in exit_pts.items():
        if leg in app_pts and app_pts[leg]:
            leg_ctr = np.mean(np.asarray(app_pts[leg], dtype=np.float64), axis=0)
            near_e = [p for p in e_list if float(np.linalg.norm(p - leg_ctr)) <= 0.08 * diag]
            clean_exit_pts[leg] = near_e if near_e else list(app_pts[leg])
        else:
            clean_exit_pts[leg] = list(e_list)

    return (
        _make_zones(app_pts, app_tangs, app_ids, "approach"),
        _make_zones(clean_exit_pts, exit_tangs, exit_ids, "exit"),
    )


@dataclass
class OriginGateDetection:
    """Result of Origin-Gate locking or mid-intersection entry-vector inference."""

    origin_gate: str
    locked: bool
    mid_spawn: bool
    ambiguous: bool
    reason: str = ""


@dataclass
class DirectionMatchOutcome:
    """Unified OD-Gate + Same-Origin Polyline trajectory resolution result."""

    matched: bool
    direction_id: int
    origin_gate: str
    exit_gate: str
    match_score: float
    same_origin_margin: float
    unique_od_matched: bool
    ambiguous_same_origin: bool
    unmatched_reason: str = ""


def _point_to_segment_distance(pt: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray) -> float:
    """Exact 2D Euclidean distance from `pt` to line segment `[seg_a, seg_b]`."""
    ab = seg_b - seg_a
    ab_len2 = float(np.dot(ab, ab))
    if ab_len2 < 1e-9:
        return float(np.linalg.norm(pt - seg_a))
    t = max(0.0, min(1.0, float(np.dot(pt - seg_a, ab)) / ab_len2))
    proj = seg_a + t * ab
    return float(np.linalg.norm(pt - proj))


def detect_origin_gate(
    points: Sequence[Tuple[float, float]],
    arrows: Sequence[ArrowPolyline],
    frame_width: int,
    frame_height: int,
    gate_polygons: Optional[Dict[str, List[Tuple[float, float]]]] = None,
    approach_zones: Optional[Dict[str, LegGateZone]] = None,
    exit_zones: Optional[Dict[str, LegGateZone]] = None,
) -> OriginGateDetection:
    """Lock `origin_gate` when initial trajectory points enter an Origin Gate, or infer/reject
    mid-intersection re-spawns via backward entry-vector projection.
    """
    if not arrows or len(points) < 2:
        return OriginGateDetection("", locked=False, mid_spawn=False, ambiguous=False)

    infer_arrow_od_metadata(arrows, frame_width, frame_height, overwrite=False, gate_polygons=gate_polygons)
    if gate_polygons is None:
        gate_polygons = build_default_gate_polygons(arrows, frame_width, frame_height)
    if approach_zones is None or exit_zones is None:
        approach_zones, exit_zones = build_od_gate_zones(arrows, frame_width, frame_height)

    diag = max(1.0, math.hypot(frame_width, frame_height))
    start_pt = np.asarray(points[0], dtype=np.float64)

    # Find initial movement vector once the track has moved >= 6px
    init_vec = np.zeros(2, dtype=np.float64)
    init_disp = 0.0
    max_k = min(5, len(points) - 1)
    for k in range(1, max_k + 1):
        cand_v = np.asarray(points[k], dtype=np.float64) - start_pt
        cand_d = float(np.linalg.norm(cand_v))
        if cand_d > init_disp:
            init_disp = cand_d
            init_vec = cand_v
        if cand_d >= 10.0:
            break
    if init_disp < 6.0:
        return OriginGateDetection("", locked=False, mid_spawn=False, ambiguous=False)
    init_u = init_vec / init_disp

    # Group arrow geometry by normalized origin_gate
    arrow_geom: Dict[str, List[Tuple[ArrowPolyline, np.ndarray, np.ndarray, np.ndarray]]] = {}
    for a in arrows:
        og = normalize_gate_id(a.origin_gate)
        if not og:
            continue
        c_pts = a.scaled_points(frame_width, frame_height).astype(np.float64)
        if len(c_pts) < 2:
            continue
        ev = c_pts[min(2, len(c_pts) - 1)] - c_pts[0]
        en = float(np.linalg.norm(ev))
        eu = ev / en if en > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)
        arrow_geom.setdefault(og, []).append((a, c_pts, eu, _unit_tangents(c_pts)))

    if not arrow_geom:
        return OriginGateDetection("", locked=False, mid_spawn=False, ambiguous=False)

    # Phase 1: Direct Origin Gate polygon or upstream feeder corridor entry -> LOCK origin_gate
    init_sample = [np.asarray(p, dtype=np.float64) for p in points[: min(3, len(points))]]
    direct_hits: List[Tuple[float, str]] = []
    for g, g_list in arrow_geom.items():
        poly = gate_polygons.get(g, [])
        d_poly = (
            min(_point_to_polygon_distance(p, poly) for p in init_sample)
            if len(poly) >= 3
            else 1e9
        )
        d_feeder = 1e9
        max_entry_cos = -1.0
        for _a, c_pts, eu, _tangs in g_list:
            seg_a = c_pts[0] - eu * (0.28 * diag)
            seg_b = c_pts[0] + eu * (0.06 * diag)
            d_feeder = min(d_feeder, _point_to_segment_distance(start_pt, seg_a, seg_b))
            max_entry_cos = max(max_entry_cos, float(np.dot(init_u, eu)))

        if max_entry_cos < 0.12:
            continue
        if d_poly <= 0.045 * diag or d_feeder <= 0.075 * diag:
            cost = (min(d_poly, d_feeder) / diag) + 0.20 * (1.0 - max_entry_cos)
            direct_hits.append((cost, g))

    if direct_hits:
        direct_hits.sort(key=lambda item: item[0])
        return OriginGateDetection(
            origin_gate=direct_hits[0][1],
            locked=True,
            mid_spawn=False,
            ambiguous=False,
        )

    # Phase 2: Mid-intersection spawn (did NOT touch any Origin Gate or upstream feeder)
    # Route directly to Chưa XĐ (?) instead of guessing origin mid-intersection.
    return OriginGateDetection(
        origin_gate="",
        locked=False,
        mid_spawn=True,
        ambiguous=True,
        reason="Xuất hiện giữa ngã tư — không có cổng vào",
    )


def match_od_gates(
    trajectory: Sequence[Tuple[float, float]],
    arrows: Sequence[ArrowPolyline],
    frame_width: int,
    frame_height: int,
    approach_zones: Optional[Dict[str, LegGateZone]] = None,
    exit_zones: Optional[Dict[str, LegGateZone]] = None,
    locked_origin_gate: Optional[str] = None,
    gate_polygons: Optional[Dict[str, List[Tuple[float, float]]]] = None,
) -> Tuple[Optional[int], str, str]:
    """Resolve exact `direction_id` (1..12) from multi-lane Origin->Destination Gate Zones.

    Strictly enforces `locked_origin_gate` when set, and uses causal backward-ray inference
    (never blind nearest-arrow assignment) for mid-intersection spawns.
    """
    if not arrows or len(trajectory) < 3:
        return None, "", ""

    infer_arrow_od_metadata(arrows, frame_width, frame_height, overwrite=False, gate_polygons=gate_polygons)
    if gate_polygons is None:
        gate_polygons = build_default_gate_polygons(arrows, frame_width, frame_height)
    if approach_zones is None or exit_zones is None:
        approach_zones, exit_zones = build_od_gate_zones(arrows, frame_width, frame_height)
    if not approach_zones or not exit_zones:
        return None, "", ""

    smoothed = smooth_trajectory(trajectory)
    pts = np.asarray(smoothed, dtype=np.float64)
    diag = max(1.0, math.hypot(frame_width, frame_height))

    start_pt = pts[0]
    end_pt = pts[-1]
    seg_k = max(1, min(3, len(pts) // 4))
    init_vec = pts[seg_k] - start_pt
    init_u = init_vec / max(1e-6, float(np.linalg.norm(init_vec)))
    exit_vec = end_pt - pts[-1 - seg_k]
    exit_u = exit_vec / max(1e-6, float(np.linalg.norm(exit_vec)))

    # 1. Determine origin_leg strictly (locked origin gate OR validated gate/ray detection)
    norm_locked = normalize_gate_id(locked_origin_gate or "")
    if norm_locked:
        best_origin = norm_locked
    else:
        det = detect_origin_gate(
            smoothed,
            arrows,
            frame_width,
            frame_height,
            gate_polygons=gate_polygons,
            approach_zones=approach_zones,
            exit_zones=exit_zones,
        )
        if det.ambiguous or not det.origin_gate:
            return None, "", ""
        best_origin = det.origin_gate

    # 2. Identify exit_leg (must genuinely approach/cross an Exit Gate)
    origin_cands = [a for a in arrows if normalize_gate_id(a.origin_gate) == best_origin]
    if not origin_cands:
        return None, best_origin, ""

    best_exit = ""
    best_x_cost = 1e9
    for leg, z in exit_zones.items():
        x_poly = gate_polygons.get(leg, [])
        if len(x_poly) >= 3:
            d_poly_end = _point_to_polygon_distance(end_pt, x_poly)
            # Require end_pt to genuinely reach the calibrated Exit Gate polygon (<= 0.045*diag,
            # or <= 0.075*diag for U-turn exit returning to the opposite side of the same leg).
            max_poly_d = (0.075 if leg == best_origin else 0.045) * diag
            if d_poly_end > max_poly_d:
                continue
            eff_d = d_poly_end
        else:
            d_end = float(np.linalg.norm(end_pt - z.center))
            if d_end > z.radius * 1.15:
                continue
            eff_d = d_end

        cos_x = float(np.dot(exit_u, z.mean_tangent))
        for cand in origin_cands:
            if normalize_gate_id(cand.exit_gate) == leg:
                c_pts = cand.scaled_points(frame_width, frame_height).astype(np.float64)
                if len(c_pts) >= 2:
                    cx_v = c_pts[-1] - c_pts[-2]
                    cx_u = cx_v / max(1e-6, float(np.linalg.norm(cx_v)))
                    cos_x = max(cos_x, float(np.dot(exit_u, cx_u)))
        if cos_x < 0.10:
            continue

        cost = (eff_d / diag) + 0.18 * (1.0 - max(-1.0, cos_x))
        if cost < best_x_cost:
            best_x_cost = cost
            best_exit = leg

    if not best_origin or not best_exit:
        return None, best_origin, best_exit

    # Detect U-turn (~150-180 deg heading reversal) if same leg
    if best_origin == best_exit:
        heading_cos = float(np.dot(init_u, exit_u))
        if heading_cos > -0.65:
            return None, best_origin, best_exit

    candidates = [
        a for a in origin_cands if normalize_gate_id(a.exit_gate) == best_exit
    ]
    if not candidates:
        return None, best_origin, best_exit
    if len(candidates) == 1:
        return candidates[0].direction_id, best_origin, best_exit

    # Multiple directions share (origin_leg, exit_leg) -> disambiguate cleanly by exact lateral offset
    traj_global_v = end_pt - start_pt
    traj_global_u = traj_global_v / max(1e-6, float(np.linalg.norm(traj_global_v)))
    traj_turn = math.atan2(
        float(init_u[0] * exit_u[1] - init_u[1] * exit_u[0]),
        float(init_u[0] * exit_u[0] + init_u[1] * exit_u[1]),
    )

    valid_cands: List[ArrowPolyline] = []
    for cand in candidates:
        c_pts = cand.scaled_points(frame_width, frame_height).astype(np.float64)
        if len(c_pts) < 2:
            continue
        ce_v = c_pts[1] - c_pts[0]
        ce_u = ce_v / max(1e-6, float(np.linalg.norm(ce_v)))
        cx_v = c_pts[-1] - c_pts[-2]
        cx_u = cx_v / max(1e-6, float(np.linalg.norm(cx_v)))
        cg_v = c_pts[-1] - c_pts[0]
        cg_u = cg_v / max(1e-6, float(np.linalg.norm(cg_v)))

        if best_origin != best_exit and float(np.dot(traj_global_u, cg_u)) < 0.45:
            continue
        if float(np.dot(init_u, ce_u)) < 0.25 or float(np.dot(exit_u, cx_u)) < 0.30:
            continue
        arr_turn = math.atan2(
            float(ce_u[0] * cx_u[1] - ce_u[1] * cx_u[0]),
            float(ce_u[0] * cx_u[0] + ce_u[1] * cx_u[1]),
        )
        turn_diff = abs(((traj_turn - arr_turn + math.pi) % (2 * math.pi)) - math.pi)
        if turn_diff > math.radians(60.0):
            continue
        valid_cands.append(cand)

    if not valid_cands:
        return None, best_origin, best_exit
    if len(valid_cands) == 1:
        return valid_cands[0].direction_id, best_origin, best_exit

    best_cand_id = valid_cands[0].direction_id
    best_cand_dist = 1e18
    for cand in valid_cands:
        c_pts = cand.scaled_points(frame_width, frame_height).astype(np.float64)
        if len(c_pts) < 2:
            continue
        d_s = float(np.linalg.norm(start_pt - c_pts[0]))
        d_e = float(np.linalg.norm(end_pt - c_pts[-1]))
        d_path = float(np.linalg.norm(pts[:, None, :] - c_pts[None, :, :], axis=2).min(axis=1).mean())
        total_d = 0.35 * d_s + 0.35 * d_e + 0.30 * d_path
        if total_d < best_cand_dist:
            best_cand_dist = total_d
            best_cand_id = cand.direction_id
    return best_cand_id, best_origin, best_exit


# ---------------------------------------------------------------------------
# Trajectory-to-Arrow Polyline Matcher (Entry/Exit Gate + Chamfer + Frechet + Cosine)
# ---------------------------------------------------------------------------

def _point_to_segment_distance(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Exact Euclidean distance from point `pt` to finite line segment `ab`."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 1e-9:
        return float(np.linalg.norm(pt - a))
    t = max(0.0, min(1.0, float(np.dot(pt - a, ab)) / denom))
    proj = a + t * ab
    return float(np.linalg.norm(pt - proj))


def _point_to_polyline_perp_distance(pt: np.ndarray, poly: np.ndarray) -> float:
    """Minimum perpendicular distance from `pt` to any segment of polyline `poly`."""
    if len(poly) == 0:
        return 1e9
    if len(poly) == 1:
        return float(np.linalg.norm(pt - poly[0]))
    best = 1e18
    for i in range(len(poly) - 1):
        d = _point_to_segment_distance(pt, poly[i], poly[i + 1])
        if d < best:
            best = d
    return best


def _bbox_iou(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
    ix1 = max(float(b1[0]), float(b2[0]))
    iy1 = max(float(b1[1]), float(b2[1]))
    ix2 = min(float(b1[2]), float(b2[2]))
    iy2 = min(float(b1[3]), float(b2[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    a1 = max(1.0, float(b1[2] - b1[0]) * float(b1[3] - b1[1]))
    a2 = max(1.0, float(b2[2] - b2[0]) * float(b2[3] - b2[1]))
    return inter / max(1e-6, a1 + a2 - inter)


def is_duplicate_exit_event(
    candidate: VehicleCountEvent,
    recent_events: Sequence[VehicleCountEvent],
    window_sec: float = 1.2,
    iou_thresh: float = 0.35,
    dist_width_ratio: float = 0.60,
) -> bool:
    """Spatial-temporal exit deduplication to prevent 1 physical vehicle from being counted 2-3x.

    Returns True if a valid vehicle was already counted in the same `direction_id` within
    `window_sec` (default 1.2s) whose bounding box overlapped (`IoU > 0.35`) or centroid
    distance was `< 0.6 * box_width` (either at exit or on their latest shared frame).
    """
    if candidate.routing_group != "valid" or candidate.direction_id <= 0 or candidate.deleted:
        return False

    cx1 = 0.5 * (candidate.bbox[0] + candidate.bbox[2])
    cy1 = 0.5 * (candidate.bbox[1] + candidate.bbox[3])
    w1 = max(1.0, float(candidate.bbox[2] - candidate.bbox[0]))

    cand_fh: Optional[Dict[int, Tuple[int, int, int, int]]] = None

    for prev in reversed(recent_events):
        if prev.deleted or prev.routing_group != "valid":
            continue
        if prev.direction_id != candidate.direction_id:
            continue
        if abs(float(candidate.video_sec) - float(prev.video_sec)) > window_sec:
            continue

        # 1. Direct exit-box IoU / centroid proximity check
        iou = _bbox_iou(candidate.bbox, prev.bbox)
        if iou > iou_thresh:
            return True
        cx2 = 0.5 * (prev.bbox[0] + prev.bbox[2])
        cy2 = 0.5 * (prev.bbox[1] + prev.bbox[3])
        w2 = max(1.0, float(prev.bbox[2] - prev.bbox[0]))
        ref_w = max(1.0, 0.5 * (w1 + w2))
        if math.hypot(cx1 - cx2, cy1 - cy2) < dist_width_ratio * ref_w:
            return True

        # 2. Shared-frame overlap check (catches dual-box tracks finalized a few frames apart)
        if candidate.frame_history and prev.frame_history:
            if cand_fh is None:
                cand_fh = {int(rec[0]): rec[1] for rec in candidate.frame_history if len(rec) >= 2}
            for rec in reversed(prev.frame_history):
                if len(rec) < 2:
                    continue
                fi = int(rec[0])
                cb = cand_fh.get(fi)
                if cb is not None:
                    pb = rec[1]
                    if _bbox_iou(cb, pb) > iou_thresh:
                        return True
                    fcx1 = 0.5 * (cb[0] + cb[2])
                    fcy1 = 0.5 * (cb[1] + cb[3])
                    fcx2 = 0.5 * (pb[0] + pb[2])
                    fcy2 = 0.5 * (pb[1] + pb[3])
                    fw = max(1.0, 0.5 * ((cb[2] - cb[0]) + (pb[2] - pb[0])))
                    if math.hypot(fcx1 - fcx2, fcy1 - fcy2) < dist_width_ratio * fw:
                        return True
                    break

    return False


def _unit_tangents(pts: np.ndarray) -> np.ndarray:
    n = len(pts)
    if n < 2:
        return np.zeros((n, 2), dtype=np.float64)
    tangents = np.zeros((n, 2), dtype=np.float64)
    for i in range(n):
        i0 = max(0, i - 1)
        i1 = min(n - 1, i + 1)
        v = pts[i1] - pts[i0]
        norm = float(np.linalg.norm(v))
        if norm > 1e-6:
            tangents[i] = v / norm
    return tangents


def _discrete_frechet(p: np.ndarray, q: np.ndarray) -> float:
    """Iterative dynamic-programming Discrete Frechet Distance between two polylines."""
    n, m = len(p), len(q)
    if n == 0 or m == 0:
        return 1e9
    dist_mat = np.linalg.norm(p[:, None, :] - q[None, :, :], axis=2)
    ca = np.full((n, m), -1.0, dtype=np.float64)
    ca[0, 0] = dist_mat[0, 0]
    for i in range(1, n):
        ca[i, 0] = max(ca[i - 1, 0], dist_mat[i, 0])
    for j in range(1, m):
        ca[0, j] = max(ca[0, j - 1], dist_mat[0, j])
    for i in range(1, n):
        for j in range(1, m):
            ca[i, j] = max(
                min(ca[i - 1, j], ca[i - 1, j - 1], ca[i, j - 1]),
                dist_mat[i, j],
            )
    return float(ca[n - 1, m - 1])


def _subsequence_frechet(traj: np.ndarray, arrow: np.ndarray) -> Tuple[float, int, int]:
    """Find best monotonic forward slice arrow[j_start..j_end] minimizing Frechet distance."""
    m = len(arrow)
    if m < 4 or len(traj) < 2:
        return _discrete_frechet(traj, arrow), 0, max(0, m - 1)

    # Locate closest arrow index for trajectory start and end
    d_start = np.linalg.norm(arrow - traj[0], axis=1)
    d_end = np.linalg.norm(arrow - traj[-1], axis=1)
    j0 = int(np.argmin(d_start))
    j1 = int(np.argmin(d_end))

    if j1 <= j0:
        # Backwards relative to arrow direction: evaluate full Frechet (heavily penalized)
        return _discrete_frechet(traj, arrow), j0, j1

    sub_arrow = arrow[j0 : j1 + 1]
    if len(sub_arrow) < 2:
        return _discrete_frechet(traj, arrow), j0, j1
    return _discrete_frechet(traj, sub_arrow), j0, j1


def extend_arrow_polyline(
    arr_pts: np.ndarray,
    frame_width: int,
    frame_height: int,
    ray_frac: float = 0.28,
    steps: int = 5,
) -> np.ndarray:
    """Virtually extend an arrow polyline upstream into feeder lanes and downstream into exit lanes."""
    if len(arr_pts) < 2:
        return arr_pts
    diag = max(1.0, math.hypot(frame_width, frame_height))
    seg_lens = np.linalg.norm(np.diff(arr_pts, axis=0), axis=1)
    arrow_len = float(seg_lens.sum()) if len(seg_lens) > 0 else 0.0
    # Cap upstream extension so short arrows (e.g., 12 at D) never reach back across the intersection
    # into an upstream leg (e.g., 8 at C), while keeping full downstream extension into exit lanes.
    up_ray_len = min(0.10 * diag, max(0.04 * diag, 0.75 * arrow_len))
    down_ray_len = ray_frac * diag

    e_vec = arr_pts[min(2, len(arr_pts) - 1)] - arr_pts[0]
    e_norm = float(np.linalg.norm(e_vec))
    e_u = e_vec / e_norm if e_norm > 1e-6 else np.array([1.0, 0.0])

    x_vec = arr_pts[-1] - arr_pts[max(0, len(arr_pts) - 3)]
    x_norm = float(np.linalg.norm(x_vec))
    x_u = x_vec / x_norm if x_norm > 1e-6 else e_u

    upstream: List[np.ndarray] = []
    for k in range(steps, 0, -1):
        pt = arr_pts[0] - e_u * (up_ray_len * k / steps)
        pt = np.array(
            [
                max(0.0, min(float(frame_width), float(pt[0]))),
                max(0.0, min(float(frame_height), float(pt[1]))),
            ],
            dtype=np.float64,
        )
        upstream.append(pt)

    downstream: List[np.ndarray] = []
    for k in range(1, steps + 1):
        pt = arr_pts[-1] + x_u * (down_ray_len * k / steps)
        pt = np.array(
            [
                max(0.0, min(float(frame_width), float(pt[0]))),
                max(0.0, min(float(frame_height), float(pt[1]))),
            ],
            dtype=np.float64,
        )
        downstream.append(pt)

    return np.vstack([np.asarray(upstream, dtype=np.float64), arr_pts, np.asarray(downstream, dtype=np.float64)])


def match_trajectory_to_arrows(
    trajectory: Sequence[Tuple[float, float]],
    arrows: Sequence[ArrowPolyline],
    frame_width: int,
    frame_height: int,
    gates: Optional[Dict[int, ArrowGate]] = None,
    origin_gate: Optional[str] = None,
) -> Tuple[int, float, float]:
    """Match a vehicle trajectory against ray-extended arrow polylines with perspective-scaled
    multi-lane corridor tolerance, Entry/Exit gate proximity, Directional Chamfer, Frechet, and Cosine.

    When `origin_gate` is provided, strictly restricts candidate arrows to that origin gate.
    Returns `(best_direction_id, best_score, margin_to_second_best)`.
    Lower `best_score` means a tighter match; larger `margin` means unambiguous.
    """
    if not arrows:
        return 1, 1.0, 0.0
    norm_og = normalize_gate_id(origin_gate or "")
    if norm_og:
        scoped_arrows = [a for a in arrows if normalize_gate_id(a.origin_gate) == norm_og]
        if scoped_arrows:
            arrows = scoped_arrows
    if len(trajectory) < 2:
        return arrows[0].direction_id, 1.0, 0.0

    diag = max(1.0, math.hypot(frame_width, frame_height))
    smoothed = smooth_trajectory(trajectory)
    traj_res = np.asarray(resample_polyline(smoothed, num_points=20), dtype=np.float64)
    traj_tang = _unit_tangents(traj_res)

    # Perspective depth factor per trajectory point: lanes closer to camera (larger y) are wider
    y_fracs = np.clip(traj_res[:, 1] / max(1.0, float(frame_height)), 0.0, 1.0)
    depth_scales = 0.65 + 0.85 * y_fracs  # [0.65 at top .. 1.50 at bottom]
    lane_deadzone = 0.010 * depth_scales  # sharp perspective-scaled lane tolerance (~15-33px at 1080p)

    traj_vec = traj_res[-1] - traj_res[0]
    traj_norm = float(np.linalg.norm(traj_vec))
    traj_unit = traj_vec / traj_norm if traj_norm > 1e-6 else np.array([1.0, 0.0])

    half = max(1, len(traj_res) // 2)
    t_entry = traj_res[half] - traj_res[0]
    t_exit = traj_res[-1] - traj_res[half]
    t_entry_u = t_entry / max(1e-6, float(np.linalg.norm(t_entry)))
    t_exit_u = t_exit / max(1e-6, float(np.linalg.norm(t_exit)))

    # Sample 5 canonical points along the smoothed track: start (0%), 25%, 50%, 75%, end (100%)
    traj_5 = np.asarray(resample_polyline(smoothed, num_points=5), dtype=np.float64)
    y_fracs_5 = np.clip(traj_5[:, 1] / max(1.0, float(frame_height)), 0.0, 1.0)
    depth_scales_5 = 0.65 + 0.85 * y_fracs_5
    lane_deadzone_5 = 0.010 * depth_scales_5

    scored: List[Tuple[float, int]] = []
    for arrow in arrows:
        arr_pts = arrow.scaled_points(frame_width, frame_height).astype(np.float64)
        if len(arr_pts) < 2:
            continue
        ext_pts = extend_arrow_polyline(arr_pts, frame_width, frame_height)
        ext_tang = _unit_tangents(ext_pts)

        # 1. Perspective-Scaled Directional Chamfer against ray-extended polyline
        pw_dist = np.linalg.norm(traj_res[:, None, :] - ext_pts[None, :, :], axis=2) / diag
        pw_corridor = np.maximum(0.0, pw_dist - lane_deadzone[:, None]) / depth_scales[:, None]
        pw_cos = np.clip(traj_tang @ ext_tang.T, -1.0, 1.0)
        dir_cost = pw_corridor + 0.10 * (1.0 - pw_cos)
        chamfer = float(dir_cost.min(axis=1).mean())

        # 1b. Average perpendicular distance from 5 sampled track points (0%, 25%, 50%, 75%, 100%) to arrow corridor
        perp_dists_5 = np.array(
            [_point_to_polyline_perp_distance(p5, ext_pts) / diag for p5 in traj_5],
            dtype=np.float64,
        )
        perp_corridor_5 = float(
            (np.maximum(0.0, perp_dists_5 - lane_deadzone_5) / depth_scales_5).mean()
        )

        # 2. Sub-sequence Discrete Frechet against ray-extended polyline (handles upstream/exit lanes)
        frechet_raw, j0, j1 = _subsequence_frechet(traj_res, ext_pts)
        mean_depth = float(depth_scales.mean())
        frechet_norm = max(0.0, (frechet_raw / diag) - 0.015 * mean_depth) / mean_depth

        # 3. Entry & Exit Zone Proximity (evaluated gently so parallel feeder lanes aren't over-penalized)
        gate = gates.get(arrow.direction_id) if gates is not None else None
        entry_pt = gate.entry_pt if gate is not None else arr_pts[0]
        exit_pt = gate.exit_pt if gate is not None else arr_pts[-1]
        min_d_entry = float(np.linalg.norm(traj_res - entry_pt, axis=1).min()) / diag
        min_d_exit = float(np.linalg.norm(traj_res - exit_pt, axis=1).min()) / diag
        gate_prox = 0.5 * (
            max(0.0, min_d_entry - 0.04 * mean_depth) + max(0.0, min_d_exit - 0.04 * mean_depth)
        )

        # 4. Full-Path Cosine Vector Alignment (global + entry + exit tangents)
        arr_vec = arr_pts[-1] - arr_pts[0]
        arr_norm = float(np.linalg.norm(arr_vec))
        arr_u = arr_vec / max(1e-6, arr_norm)
        cos_global = float(np.dot(traj_unit, arr_u))

        if j1 > j0 + 1:
            sub_arr = ext_pts[j0 : j1 + 1]
        else:
            sub_arr = arr_pts
        mid_a = max(1, len(sub_arr) // 2)
        a_entry = sub_arr[mid_a] - sub_arr[0]
        a_exit = sub_arr[-1] - sub_arr[mid_a]
        a_entry_u = a_entry / max(1e-6, float(np.linalg.norm(a_entry)))
        a_exit_u = a_exit / max(1e-6, float(np.linalg.norm(a_exit)))

        # Detect U-turn arrow geometry (same origin/exit gate or >=120 deg internal heading reversal)
        is_uturn_arrow = (
            bool(arrow.origin_gate)
            and normalize_gate_id(arrow.origin_gate) == normalize_gate_id(arrow.exit_gate)
        ) or (float(np.dot(a_entry_u, a_exit_u)) < -0.50)

        cos_entry = float(np.dot(t_entry_u, a_entry_u))
        cos_exit = float(np.dot(t_exit_u, a_exit_u))
        cos_align = 0.40 * cos_global + 0.30 * cos_entry + 0.30 * cos_exit

        # Turn-angle consistency (prevents straight movements matching left/right turn arrows)
        traj_turn = math.atan2(
            float(t_entry_u[0] * t_exit_u[1] - t_entry_u[1] * t_exit_u[0]),
            float(t_entry_u[0] * t_exit_u[0] + t_entry_u[1] * t_exit_u[1]),
        )
        arr_turn = math.atan2(
            float(a_entry_u[0] * a_exit_u[1] - a_entry_u[1] * a_exit_u[0]),
            float(a_entry_u[0] * a_exit_u[0] + a_entry_u[1] * a_exit_u[1]),
        )
        turn_diff = abs(((traj_turn - arr_turn + math.pi) % (2 * math.pi)) - math.pi)
        turn_penalty = max(0.0, (turn_diff - math.radians(20.0)) / math.pi) * 0.55

        # Strict heading gate: reject opposite, perpendicular, or >45 deg misaligned headings (cos < 0.70)
        wrong_dir_penalty = 0.0
        if j1 <= j0:
            wrong_dir_penalty += 0.65
        if is_uturn_arrow:
            if cos_entry < 0.50 or cos_exit < 0.50:
                wrong_dir_penalty += 1.0 + max(0.0, 0.50 - min(cos_entry, cos_exit))
        else:
            if cos_global < 0.70:
                # Angle diff > ~45 deg -> hard rejection above max_arrow_match_score (0.38)
                wrong_dir_penalty += 0.90 + 0.85 * (0.70 - cos_global)
            if cos_entry < 0.0 or cos_exit < 0.0:
                # Entry or exit leg runs perpendicular/opposite to arrow tangent
                wrong_dir_penalty += 0.65 + 0.50 * abs(min(cos_entry, cos_exit))
            if cos_align < 0.50:
                wrong_dir_penalty += 0.45 * (0.50 - cos_align)

        score = (
            0.24 * chamfer
            + 0.16 * perp_corridor_5
            + 0.18 * frechet_norm
            + 0.10 * gate_prox
            + 0.32 * (1.0 - max(-1.0, cos_align))
            + turn_penalty
            + wrong_dir_penalty
        )
        scored.append((score, arrow.direction_id))

    if not scored:
        return 1, 1.0, 0.0

    scored.sort(key=lambda item: item[0])
    best_score, best_dir = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else best_score + 1.0
    margin = max(0.0, float(second_score - best_score))
    return best_dir, float(best_score), margin


def resolve_direction_with_od_gates(
    trajectory: Sequence[Tuple[float, float]],
    arrows: Sequence[ArrowPolyline],
    frame_width: int,
    frame_height: int,
    locked_origin_gate: str = "",
    locked_exit_gate: str = "",
    tracked_frames: Optional[int] = None,
    arrow_gates: Optional[Dict[int, ArrowGate]] = None,
    gate_polygons: Optional[Dict[str, List[Tuple[float, float]]]] = None,
    approach_zones: Optional[Dict[str, LegGateZone]] = None,
    exit_zones: Optional[Dict[str, LegGateZone]] = None,
    max_arrow_match_score: float = 0.38,
    marginal_arrow_gap: float = DEFAULT_MARGINAL_ARROW_GAP,
) -> DirectionMatchOutcome:
    """Resolve vehicle direction strictly within its Origin Gate using Hybrid OD + 50° Vector Verification.

    - Mid-intersection spawns without a valid Origin Gate go straight to Group 3 (`matched=False`).
    - When both Origin and Dest gates are confirmed, cross-checks overall trajectory vector angle vs the
      mapped arrow vector; angles > 50° are rejected into Group 3 with reason `'Lệch góc quỹ đạo so với hướng OD'`.
    - When Origin is confirmed but the track drops before Dest, vector fallback ONLY considers directions
      originating from that locked Origin Gate (never another origin), and rejects tracks < 10 frames or < 40px.
    """
    if not arrows or len(trajectory) < 2:
        return DirectionMatchOutcome(
            matched=False,
            direction_id=0,
            origin_gate="",
            exit_gate="",
            match_score=1.0,
            same_origin_margin=0.0,
            unique_od_matched=False,
            ambiguous_same_origin=False,
            unmatched_reason="Quỹ đạo quá ngắn",
        )

    infer_arrow_od_metadata(arrows, frame_width, frame_height, overwrite=False, gate_polygons=gate_polygons)
    if gate_polygons is None:
        gate_polygons = build_default_gate_polygons(arrows, frame_width, frame_height)
    if approach_zones is None or exit_zones is None:
        approach_zones, exit_zones = build_od_gate_zones(arrows, frame_width, frame_height)

    smoothed = smooth_trajectory(trajectory)
    norm_locked = normalize_gate_id(locked_origin_gate)
    if norm_locked:
        origin_gate = norm_locked
    else:
        det = detect_origin_gate(
            smoothed,
            arrows,
            frame_width,
            frame_height,
            gate_polygons=gate_polygons,
            approach_zones=approach_zones,
            exit_zones=exit_zones,
        )
        if det.ambiguous or not det.origin_gate:
            sug_dir, sug_score, _ = match_trajectory_to_arrows(
                smoothed, arrows, frame_width, frame_height, gates=arrow_gates
            )
            return DirectionMatchOutcome(
                matched=False,
                direction_id=sug_dir,
                origin_gate="",
                exit_gate="",
                match_score=sug_score,
                same_origin_margin=0.0,
                unique_od_matched=False,
                ambiguous_same_origin=False,
                unmatched_reason=det.reason or "Không xác định được cổng vào",
            )
        origin_gate = det.origin_gate

    cand_arrows = [a for a in arrows if normalize_gate_id(a.origin_gate) == origin_gate]
    if not cand_arrows:
        sug_dir, sug_score, _ = match_trajectory_to_arrows(
            smoothed, arrows, frame_width, frame_height, gates=arrow_gates
        )
        return DirectionMatchOutcome(
            matched=False,
            direction_id=sug_dir,
            origin_gate=origin_gate,
            exit_gate="",
            match_score=sug_score,
            same_origin_margin=0.0,
            unique_od_matched=False,
            ambiguous_same_origin=False,
            unmatched_reason=f"Không có mũi tên cho cổng vào {origin_gate}",
        )

    poly_dir, poly_score, same_origin_margin = match_trajectory_to_arrows(
        smoothed, cand_arrows, frame_width, frame_height, gates=arrow_gates
    )

    od_dir, _o_leg, detected_exit = match_od_gates(
        smoothed,
        arrows,
        frame_width,
        frame_height,
        approach_zones=approach_zones,
        exit_zones=exit_zones,
        locked_origin_gate=origin_gate,
        gate_polygons=gate_polygons,
    )
    od_exit = normalize_gate_id(locked_exit_gate) or detected_exit

    def _overall_angle_deg(arr: ArrowPolyline) -> Optional[float]:
        if origin_gate == normalize_gate_id(arr.exit_gate):
            return None
        c_pts = arr.scaled_points(frame_width, frame_height).astype(np.float64)
        if len(c_pts) < 2:
            return None
        tv = np.asarray(smoothed[-1], dtype=np.float64) - np.asarray(smoothed[0], dtype=np.float64)
        av = c_pts[-1] - c_pts[0]
        tn = float(np.linalg.norm(tv))
        an = float(np.linalg.norm(av))
        if tn <= 1e-6 or an <= 1e-6:
            return None
        dot_v = max(-1.0, min(1.0, float(np.dot(tv / tn, av / an))))
        return float(math.degrees(math.acos(dot_v)))

    if od_exit:
        od_pair_arrows = [
            a for a in cand_arrows if normalize_gate_id(a.exit_gate) == od_exit
        ]
        if len(od_pair_arrows) == 1:
            only_arr = od_pair_arrows[0]
            angle_deg = _overall_angle_deg(only_arr)
            if angle_deg is not None and angle_deg > 50.0:
                return DirectionMatchOutcome(
                    matched=False,
                    direction_id=only_arr.direction_id,
                    origin_gate=origin_gate,
                    exit_gate=od_exit,
                    match_score=max(poly_score, 0.65),
                    same_origin_margin=same_origin_margin,
                    unique_od_matched=False,
                    ambiguous_same_origin=False,
                    unmatched_reason="Lệch góc quỹ đạo so với hướng OD",
                )
            # Cross-validate against same-origin polyline match when exit was NOT dwell-locked:
            # NEVER let a noisy un-dwelled `detected_exit` override a conflicting sibling direction.
            if not normalize_gate_id(locked_exit_gate) and poly_dir != only_arr.direction_id:
                _, only_poly_score, _ = match_trajectory_to_arrows(
                    smoothed, [only_arr], frame_width, frame_height, gates=arrow_gates
                )
                chosen_poly = next((a for a in cand_arrows if a.direction_id == poly_dir), None)
                p_ang = _overall_angle_deg(chosen_poly) if chosen_poly is not None else None
                min_req_m = 0.022 if poly_score <= 0.05 else 0.045
                if (
                    chosen_poly is not None
                    and poly_score <= max_arrow_match_score
                    and same_origin_margin >= min_req_m
                    and only_poly_score > poly_score + 0.015
                    and (p_ang is None or p_ang <= 45.0)
                ):
                    return DirectionMatchOutcome(
                        matched=True,
                        direction_id=poly_dir,
                        origin_gate=origin_gate,
                        exit_gate=normalize_gate_id(chosen_poly.exit_gate),
                        match_score=poly_score,
                        same_origin_margin=same_origin_margin,
                        unique_od_matched=False,
                        ambiguous_same_origin=(same_origin_margin < marginal_arrow_gap),
                    )
                return DirectionMatchOutcome(
                    matched=False,
                    direction_id=poly_dir,
                    origin_gate=origin_gate,
                    exit_gate=od_exit,
                    match_score=max(poly_score, only_poly_score),
                    same_origin_margin=same_origin_margin,
                    unique_od_matched=False,
                    ambiguous_same_origin=True,
                    unmatched_reason="Xung đột giữa cổng ra OD và hướng quỹ đạo",
                )
            is_any_lane = str(only_arr.lane_position or "Any") in ("", "Any")
            return DirectionMatchOutcome(
                matched=True,
                direction_id=only_arr.direction_id,
                origin_gate=origin_gate,
                exit_gate=od_exit,
                match_score=min(poly_score, 0.20),
                same_origin_margin=max(same_origin_margin, 1.0) if is_any_lane else same_origin_margin,
                unique_od_matched=is_any_lane,
                ambiguous_same_origin=(not is_any_lane and same_origin_margin < marginal_arrow_gap),
            )
        elif len(od_pair_arrows) >= 2:
            p_dir, par_score, par_margin = match_trajectory_to_arrows(
                smoothed, od_pair_arrows, frame_width, frame_height, gates=arrow_gates
            )
            chosen_id = od_dir if (od_dir and any(a.direction_id == od_dir for a in od_pair_arrows)) else p_dir
            chosen_arr = next((a for a in od_pair_arrows if a.direction_id == chosen_id), od_pair_arrows[0])
            angle_deg = _overall_angle_deg(chosen_arr)
            if angle_deg is not None and angle_deg > 50.0:
                return DirectionMatchOutcome(
                    matched=False,
                    direction_id=chosen_arr.direction_id,
                    origin_gate=origin_gate,
                    exit_gate=od_exit,
                    match_score=max(par_score, 0.65),
                    same_origin_margin=par_margin,
                    unique_od_matched=False,
                    ambiguous_same_origin=False,
                    unmatched_reason="Lệch góc quỹ đạo so với hướng OD",
                )
            return DirectionMatchOutcome(
                matched=True,
                direction_id=chosen_arr.direction_id,
                origin_gate=origin_gate,
                exit_gate=od_exit,
                match_score=min(par_score, 0.25),
                same_origin_margin=par_margin,
                unique_od_matched=False,
                ambiguous_same_origin=(par_margin < marginal_arrow_gap),
            )

    # Track has clear Origin Gate but did not reach a valid Exit Gate -> strict origin-only fallback
    n_frames = tracked_frames if tracked_frames is not None else len(trajectory)
    net_disp = math.hypot(
        float(smoothed[-1][0]) - float(smoothed[0][0]),
        float(smoothed[-1][1]) - float(smoothed[0][1]),
    )
    if n_frames < 10 or net_disp < 40.0:
        return DirectionMatchOutcome(
            matched=False,
            direction_id=poly_dir,
            origin_gate=origin_gate,
            exit_gate="",
            match_score=poly_score,
            same_origin_margin=same_origin_margin,
            unique_od_matched=False,
            ambiguous_same_origin=False,
            unmatched_reason="Mất dấu giữa ngã tư (quỹ đạo quá ngắn)",
        )

    if poly_score <= max_arrow_match_score:
        chosen_arr = next((a for a in cand_arrows if a.direction_id == poly_dir), cand_arrows[0])
        angle_deg = _overall_angle_deg(chosen_arr)
        if angle_deg is not None and angle_deg > 50.0:
            return DirectionMatchOutcome(
                matched=False,
                direction_id=poly_dir,
                origin_gate=origin_gate,
                exit_gate=normalize_gate_id(chosen_arr.exit_gate),
                match_score=max(poly_score, 0.65),
                same_origin_margin=same_origin_margin,
                unique_od_matched=False,
                ambiguous_same_origin=False,
                unmatched_reason="Lệch góc quỹ đạo so với hướng OD",
            )
        # Never auto-accept an Origin-only fallback when two sibling arrows are nearly tied
        min_req_margin = 0.015 if poly_score <= 0.03 else (0.025 if poly_score <= 0.06 else 0.045)
        if len(cand_arrows) > 1 and same_origin_margin < min_req_margin:
            return DirectionMatchOutcome(
                matched=False,
                direction_id=poly_dir,
                origin_gate=origin_gate,
                exit_gate=normalize_gate_id(chosen_arr.exit_gate),
                match_score=poly_score,
                same_origin_margin=same_origin_margin,
                unique_od_matched=False,
                ambiguous_same_origin=True,
                unmatched_reason="Quỹ đạo mơ hồ giữa 2 hướng cùng cổng vào",
            )
        is_ambig = (len(cand_arrows) > 1) and (same_origin_margin < marginal_arrow_gap)
        return DirectionMatchOutcome(
            matched=True,
            direction_id=poly_dir,
            origin_gate=origin_gate,
            exit_gate=normalize_gate_id(chosen_arr.exit_gate),
            match_score=poly_score,
            same_origin_margin=same_origin_margin,
            unique_od_matched=False,
            ambiguous_same_origin=is_ambig,
        )

    reason = (
        "Không khớp cổng ra"
        if not od_exit
        else f"Không khớp quỹ đạo cổng {origin_gate} (score={poly_score:.2f})"
    )
    return DirectionMatchOutcome(
        matched=False,
        direction_id=poly_dir,
        origin_gate=origin_gate,
        exit_gate=od_exit,
        match_score=poly_score,
        same_origin_margin=same_origin_margin,
        unique_od_matched=False,
        ambiguous_same_origin=False,
        unmatched_reason=reason,
    )


@dataclass
class _ActiveTrack:
    track_id: int
    points: List[Tuple[float, float]] = field(default_factory=list)
    frame_history: List[Tuple[Any, ...]] = field(
        default_factory=list
    )
    class_votes: Counter = field(default_factory=Counter)
    raw_class_votes: Counter = field(default_factory=Counter)
    initial_raw_class: str = ""
    box_areas: List[float] = field(default_factory=list)
    dir_votes: Counter = field(default_factory=Counter)
    top_crops: List[TrackCropCandidate] = field(default_factory=list)
    confidences: List[float] = field(default_factory=list)
    first_seen_frame: int = 0
    last_seen_frame: int = 0
    first_seen_sec: float = 0.0
    last_seen_sec: float = 0.0
    best_crop_score: float = -1.0
    best_frame_bgr: Optional[np.ndarray] = None
    best_bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    best_frame_idx: int = 0
    best_pos_msec: float = 0.0
    best_raw_class: str = ""
    best_timestamp: Optional[datetime] = None
    fallback_frame_bgr: Optional[np.ndarray] = None
    fallback_bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    fallback_frame_idx: int = 0
    fallback_pos_msec: float = 0.0
    fallback_conf: float = -1.0
    origin_gate: str = ""
    origin_locked: bool = False
    origin_dwell_gate: str = ""
    origin_dwell_frames: int = 0
    exit_gate: str = ""
    exit_locked: bool = False
    exit_dwell_gate: str = ""
    exit_dwell_frames: int = 0
    origin_mid_spawn: bool = False
    origin_ambiguous: bool = False
    stitched_checked: bool = False
    cached_dir: Optional[int] = None
    cached_score: float = 1.0
    cached_margin: float = 0.0
    last_match_pt_count: int = 0


@dataclass
class PreviewBoxOverlay:
    """Crisp vector overlay item drawn by QPainter in native video coordinates."""

    bbox: Tuple[int, int, int, int]
    group: str  # "valid", "excluded", "unidentified"
    label: str
    wheel_pt: Optional[Tuple[float, float]] = None


@dataclass
class ProgressSnapshot:
    """Periodic progress payload emitted during video analysis."""

    frame_index: int
    total_frames: int
    progress_pct: float
    current_clock_str: str
    current_bucket: str
    counted_total: int
    suspect_count: int
    unidentified_count: int = 0
    excluded_count: int = 0
    processing_fps: float = 0.0
    slot_stats: Dict[str, TimeSlotStats] = field(default_factory=dict)
    recent_unidentified: List[VehicleCountEvent] = field(default_factory=list)
    preview_bgr: Optional[np.ndarray] = None
    preview_boxes: List[PreviewBoxOverlay] = field(default_factory=list)
    preview_frame_size: Tuple[int, int] = (1280, 720)


# BGR annotation colors matching UI spec (#22C55E green, #EF4444 red, #F59E0B amber)
COLOR_VALID_BGR = (94, 197, 34)
COLOR_EXCLUDED_BGR = (68, 68, 239)
COLOR_UNIDENTIFIED_BGR = (11, 158, 245)


def enhance_frame_clarity(bgr: np.ndarray) -> np.ndarray:
    """Apply fast LAB luminance CLAHE + light unsharp mask for dim/compressed CCTV preview."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(merged, (0, 0), sigmaX=1.2)
    return cv2.addWeighted(merged, 1.35, blur, -0.35, 0)


def _build_arrow_overlay(
    arrows: Sequence[ArrowPolyline],
    frame_w: int,
    frame_h: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pre-render the 12 calibrated arrow polylines into a cached overlay layer + mask."""
    layer = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
    mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
    if not arrows:
        return layer, mask > 0

    for arrow in arrows:
        pts = arrow.scaled_points(frame_w, frame_h)
        if len(pts) < 2:
            continue
        ipts = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(layer, [ipts], False, (0, 235, 255), thickness=3, lineType=cv2.LINE_AA)
        cv2.polylines(mask, [ipts], False, 255, thickness=4, lineType=cv2.LINE_AA)

        # Arrowhead tip
        p_prev = tuple(int(v) for v in np.round(pts[-2]))
        p_tip = tuple(int(v) for v in np.round(pts[-1]))
        cv2.arrowedLine(
            layer, p_prev, p_tip, (0, 235, 255), thickness=3, tipLength=0.45, line_type=cv2.LINE_AA
        )
        cv2.arrowedLine(
            mask, p_prev, p_tip, 255, thickness=4, tipLength=0.45, line_type=cv2.LINE_AA
        )

        # Subtle direction ID badge near midpoint
        mid = pts[len(pts) // 2]
        mx, my = int(round(mid[0])), int(round(mid[1]))
        cv2.circle(layer, (mx, my), 13, (20, 30, 45), -1, lineType=cv2.LINE_AA)
        cv2.circle(mask, (mx, my), 13, 255, -1, lineType=cv2.LINE_AA)
        cv2.putText(
            layer,
            str(arrow.direction_id),
            (mx - (8 if arrow.direction_id >= 10 else 4), my + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 240, 255),
            1,
            cv2.LINE_AA,
        )

    return layer, mask > 0


def _draw_labeled_box(
    img: np.ndarray,
    bbox: Tuple[int, int, int, int],
    color_bgr: Tuple[int, int, int],
    label: str,
    draw_cross: bool = False,
) -> None:
    """Draw bounding box, optional 'X' cross lines, and high-contrast tag above box."""
    x1, y1, x2, y2 = bbox
    cv2.rectangle(img, (x1, y1), (x2, y2), color_bgr, 2, lineType=cv2.LINE_AA)
    if draw_cross:
        cv2.line(img, (x1, y1), (x2, y2), color_bgr, 2, lineType=cv2.LINE_AA)
        cv2.line(img, (x2, y1), (x1, y2), color_bgr, 2, lineType=cv2.LINE_AA)

    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        thickness = 2
        (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)
        tag_y1 = max(0, y1 - th - 8)
        tag_y2 = max(th + 8, y1)
        tag_x2 = min(img.shape[1], x1 + tw + 10)
        cv2.rectangle(img, (x1, tag_y1), (tag_x2, tag_y2), color_bgr, -1)
        cv2.putText(
            img,
            label,
            (x1 + 5, tag_y2 - 5),
            font,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )


def _resolve_tracker_config(explicit_path: Optional[str] = None) -> str:
    """Resolve a valid tracker YAML with `tracker_type` for both source and frozen .exe."""
    candidates: List[str] = []
    if explicit_path:
        candidates.append(explicit_path)
    bundled_custom = get_resource_path(os.path.join("core", "ktri_botsort.yaml"))
    candidates.append(str(bundled_custom))
    bundled_ultra = get_resource_path(os.path.join("ultralytics", "cfg", "trackers", "botsort.yaml"))
    candidates.append(str(bundled_ultra))

    for path in candidates:
        try:
            if os.path.isfile(path) and os.path.getsize(path) > 0:
                with open(path, "r", encoding="utf-8") as f:
                    if "tracker_type" in f.read():
                        return path
        except OSError:
            continue
    return "botsort.yaml"


def compute_road_roi_crop(
    arrows: Sequence[ArrowPolyline],
    frame_w: int,
    frame_h: int,
) -> Tuple[int, int, int, int]:
    """Compute a road-plane Detection ROI crop `(x1, y1, x2, y2)` trimming upper sky/buildings."""
    if not arrows or frame_h < 120:
        return (0, 0, frame_w, frame_h)
    min_y = float(frame_h)
    for arr in arrows:
        pts = arr.scaled_points(frame_w, frame_h)
        if len(pts) > 0:
            min_y = min(min_y, float(pts[:, 1].min()))
    headroom = max(80, int(round(0.14 * frame_h)))
    roi_y1 = max(0, int(round(min_y)) - headroom)
    # Only crop when trimming at least 10% of upper background and leaving >= 55% road height
    if roi_y1 < int(0.10 * frame_h) or (frame_h - roi_y1) < int(0.55 * frame_h):
        return (0, 0, frame_w, frame_h)
    return (0, roi_y1, frame_w, frame_h)


def _compute_overlap_metrics(idx: int, xyxys: np.ndarray) -> Tuple[float, float]:
    """Return `(max_iou_any, max_iou_with_larger_neighbor)` for detection `idx`."""
    if len(xyxys) <= 1:
        return 0.0, 0.0
    box = xyxys[idx]
    bx1, by1, bx2, by2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    max_iou_any = 0.0
    max_iou_larger = 0.0
    for j in range(len(xyxys)):
        if j == idx:
            continue
        ob = xyxys[j]
        ix1 = max(bx1, float(ob[0]))
        iy1 = max(by1, float(ob[1]))
        ix2 = min(bx2, float(ob[2]))
        iy2 = min(by2, float(ob[3]))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        inter = (ix2 - ix1) * (iy2 - iy1)
        area_o = max(1.0, (float(ob[2]) - float(ob[0])) * (float(ob[3]) - float(ob[1])))
        iou = inter / max(1.0, area_b + area_o - inter)
        if iou > max_iou_any:
            max_iou_any = iou
        if area_o > area_b and iou > max_iou_larger:
            max_iou_larger = iou
    return max_iou_any, max_iou_larger


def _compute_max_iou_with_others(idx: int, xyxys: np.ndarray) -> float:
    """Return max IoU overlap between box `idx` and all other boxes on the same frame."""
    max_iou_any, _ = _compute_overlap_metrics(idx, xyxys)
    return max_iou_any


def _sanitize_filename_token(text: str, fallback: str) -> str:
    """Convert an arbitrary string (including Korean/Vietnamese paths or slot labels) into a safe ASCII filename token."""
    raw = str(text or "").strip()
    if not raw:
        return fallback
    cleaned = raw.replace("~", "-").replace(":", "-")
    ascii_tok = re.sub(r"[^A-Za-z0-9_\-]+", "_", cleaned).strip("_-")
    if ascii_tok:
        return ascii_tok[:48]
    short_hash = hashlib.md5(raw.encode("utf-8")).hexdigest()[:8]
    return f"{fallback}_{short_hash}"


def update_track_best_crop(
    trk: _ActiveTrack,
    frame_bgr: np.ndarray,
    frame_idx: int,
    bbox: Tuple[int, int, int, int],
    raw_class: str,
    conf: float,
    max_iou_any: float,
    max_iou_larger: float,
    sharp_norm: float,
    eff_start: int = 0,
    current_dt: Optional[datetime] = None,
    pad: int = 15,
    pos_msec: float = 0.0,
) -> Tuple[bool, float]:
    """Update `trk.best_frame_bgr`, `trk.best_bbox`, and `trk.best_frame_idx` with strict consistency guards.

    Rejects candidate frames where:
      1. Raw YOLO class (`raw_class`) does not match the track's majority raw class (blocks bus-over-car ID switch).
      2. Bounding box overlaps a larger neighboring vehicle with IoU > 0.25.
      3. Bounding box area jumps abruptly (> 2.2x the track's median area).

    Returns `(accepted_as_valid_candidate, crop_score)`.
    """
    frame_h, frame_w = frame_bgr.shape[:2]
    bx1, by1, bx2, by2 = bbox
    box_area = float(max(1, (bx2 - bx1) * (by2 - by1)))
    raw_norm = str(raw_class or "car").strip().lower()

    if not trk.initial_raw_class:
        trk.initial_raw_class = raw_norm
    trk.raw_class_votes[raw_norm] += 1

    # Majority raw YOLO class across the track (tie-break in favor of existing best/initial raw class)
    top_count = max(trk.raw_class_votes.values())
    tied = [cls_k for cls_k, cnt in trk.raw_class_votes.items() if cnt == top_count]
    if trk.best_raw_class in tied:
        majority_raw = trk.best_raw_class
    elif trk.initial_raw_class in tied:
        majority_raw = trk.initial_raw_class
    else:
        majority_raw = tied[0]

    # If earlier provisional best_crop had a minority raw class that was outvoted, invalidate it
    if trk.best_raw_class and trk.best_raw_class != majority_raw:
        trk.best_crop_score = -1.0
        trk.best_frame_bgr = None
        trk.best_raw_class = ""

    # Compute median area robustly across single-frame spikes and edge entries
    prior_areas = trk.box_areas
    if not prior_areas:
        median_area = box_area
    elif len(prior_areas) == 1:
        median_area = prior_areas[0]
    else:
        median_area = float(np.median(prior_areas + [box_area]))
    trk.box_areas.append(box_area)

    area_factor = min(1.5, box_area / max(1.0, 0.015 * frame_w * frame_h))
    occlusion_factor = max(0.20, 1.0 - max_iou_any)
    crop_score = float(conf) * occlusion_factor * (0.60 + 0.25 * area_factor + 0.15 * sharp_norm)

    cx1 = max(0, bx1 - pad)
    cy1 = max(0, by1 - pad)
    cx2 = min(frame_w, bx2 + pad)
    cy2 = min(frame_h, by2 + pad)

    # Keep emergency fallback ONLY for majority-class frames without area spike (used only if 100% occluded)
    if (
        raw_norm == majority_raw
        and box_area <= 2.2 * median_area
        and float(conf) > trk.fallback_conf
        and cx2 > cx1
        and cy2 > cy1
    ):
        trk.fallback_conf = float(conf)
        trk.fallback_frame_bgr = frame_bgr[cy1:cy2, cx1:cx2].copy()
        trk.fallback_bbox = (bx1, by1, bx2, by2)
        trk.fallback_frame_idx = int(frame_idx)
        trk.fallback_pos_msec = float(pos_msec)

    if trk.best_timestamp is None and frame_idx >= eff_start and current_dt is not None:
        trk.best_timestamp = current_dt

    # Strict 3-way consistency rejection gate
    if raw_norm != majority_raw:
        return False, crop_score
    if max_iou_larger > 0.25:
        return False, crop_score
    if box_area > 2.2 * median_area:
        return False, crop_score

    if crop_score > trk.best_crop_score and cx2 > cx1 and cy2 > cy1:
        trk.best_crop_score = crop_score
        trk.best_frame_bgr = frame_bgr[cy1:cy2, cx1:cx2].copy()
        trk.best_bbox = (bx1, by1, bx2, by2)
        trk.best_frame_idx = int(frame_idx)
        trk.best_pos_msec = float(pos_msec)
        trk.best_raw_class = raw_norm
        if frame_idx >= eff_start and current_dt is not None:
            trk.best_timestamp = current_dt

    return True, crop_score


def _are_vehicle_classes_compatible(cls_a: str, cls_b: str) -> bool:
    """Return True if two track fragments represent compatible vehicle classes for occlusion stitching."""
    a = str(cls_a or "").strip().upper()
    b = str(cls_b or "").strip().upper()
    if not a or not b or a == "?" or b == "?":
        return True
    if a == b:
        return True
    if a in {"D", "S"} and b in {"D", "S"}:
        return True
    if a in {"R", "E", "W"} and b in {"R", "E", "W"}:
        return True
    return False


def _can_stitch_trajectories(
    pts_a: Sequence[Tuple[float, float]],
    end_sec_a: float,
    origin_gate_a: str,
    cls_a: str,
    pts_b: Sequence[Tuple[float, float]],
    start_sec_b: float,
    cls_b: str,
    b_origin_locked: bool,
    arrows: Sequence[ArrowPolyline],
    frame_w: int,
    frame_h: int,
    max_gap_sec: float = 2.5,
) -> Tuple[bool, float]:
    """Evaluate whether Fragment B (mid-intersection re-spawn) is the post-occlusion continuation of Fragment A."""
    og = normalize_gate_id(origin_gate_a)
    if not og or b_origin_locked or len(pts_a) < 2 or len(pts_b) < 2:
        return False, 1e9
    dt_sec = float(start_sec_b - end_sec_a)
    if dt_sec < -0.20 or dt_sec > max_gap_sec:
        return False, 1e9
    if not _are_vehicle_classes_compatible(cls_a, cls_b):
        return False, 1e9

    diag = max(1.0, math.hypot(frame_w, frame_h))
    p_a_end = np.asarray(pts_a[-1], dtype=np.float64)
    p_a_prev = np.asarray(pts_a[max(0, len(pts_a) - 4)], dtype=np.float64)
    v_a = p_a_end - p_a_prev
    n_a = float(np.linalg.norm(v_a))

    p_b_start = np.asarray(pts_b[0], dtype=np.float64)
    p_b_next = np.asarray(pts_b[min(len(pts_b) - 1, 3)], dtype=np.float64)
    v_b = p_b_next - p_b_start
    n_b = float(np.linalg.norm(v_b))
    if n_a < 5.0 or n_b < 5.0:
        return False, 1e9

    u_a = v_a / n_a
    u_b = v_b / n_b
    gap_v = p_b_start - p_a_end
    gap_dist = float(np.linalg.norm(gap_v))
    if gap_dist > 0.48 * diag:
        return False, 1e9
    if gap_dist >= 10.0 and float(np.dot(gap_v / gap_dist, u_a)) < 0.30:
        return False, 1e9

    cos_ab = float(np.dot(u_a, u_b))
    arrow_turn_ok = False
    for arr in arrows:
        if normalize_gate_id(arr.origin_gate) != og:
            continue
        c_pts = arr.scaled_points(frame_w, frame_h).astype(np.float64)
        if len(c_pts) < 2:
            continue
        tangs = _unit_tangents(c_pts)
        d_a = np.linalg.norm(c_pts - p_a_end, axis=1)
        d_b = np.linalg.norm(c_pts - p_b_start, axis=1)
        j_a = int(np.argmin(d_a))
        j_b = int(np.argmin(d_b))
        if (
            j_b >= j_a
            and float(d_a[j_a]) <= 0.14 * diag
            and float(d_b[j_b]) <= 0.14 * diag
            and float(np.dot(u_a, tangs[j_a])) >= 0.45
            and float(np.dot(u_b, tangs[j_b])) >= 0.45
        ):
            arrow_turn_ok = True
            break

    if cos_ab < 0.35 and not arrow_turn_ok:
        return False, 1e9

    cost = (gap_dist / diag) + 0.12 * max(0.0, dt_sec) + 0.25 * (1.0 - max(-1.0, cos_ab))
    return True, float(cost)


def stitch_occluded_tracks(
    events: Sequence[VehicleCountEvent],
    arrows: Sequence[ArrowPolyline],
    frame_w: int = 1280,
    frame_h: int = 720,
    max_gap_sec: float = 2.5,
    fps: float = 25.0,
    gate_polygons: Optional[Dict[str, List[Tuple[float, float]]]] = None,
) -> List[VehicleCountEvent]:
    """Post-occlusion Track Stitching pass: merge an `Origin Gate X` track dropped mid-intersection
    with a same-class track spawning ahead within `< 2.5s` and exiting `Gate Y` into one `X -> Y` vehicle.
    """
    if len(events) < 2 or not arrows:
        return list(events)

    infer_arrow_od_metadata(arrows, frame_w, frame_h, overwrite=False)
    active_gate_polygons = (
        gate_polygons
        if gate_polygons
        else build_default_gate_polygons(arrows, frame_w, frame_h)
    )
    approach_zones, exit_zones = build_od_gate_zones(arrows, frame_w, frame_h)
    arrow_gates = build_arrow_gates(arrows, frame_w, frame_h)

    ev_list = list(events)
    consumed: set[int] = set()
    output: List[VehicleCountEvent] = []

    def _ev_start_sec(e: VehicleCountEvent) -> float:
        if e.frame_history and len(e.frame_history[0]) >= 4 and float(e.frame_history[0][3]) > 0.0:
            return float(e.frame_history[0][3]) / 1000.0
        if e.start_frame > 0 and fps > 0:
            return float(e.start_frame) / fps
        return max(0.0, float(e.video_sec) - 0.3)

    for i, ev_a in enumerate(ev_list):
        if i in consumed:
            continue
        if ev_a.deleted or ev_a.routing_group != "unidentified" or len(ev_a.trajectory) < 2:
            output.append(ev_a)
            continue

        det_a = detect_origin_gate(
            ev_a.trajectory,
            arrows,
            frame_w,
            frame_h,
            gate_polygons=active_gate_polygons,
            approach_zones=approach_zones,
            exit_zones=exit_zones,
        )
        if not det_a.locked or not det_a.origin_gate:
            output.append(ev_a)
            continue

        cls_a = ev_a.suggested_class if (ev_a.vehicle_class == "?" and ev_a.suggested_class) else ev_a.vehicle_class
        best_j: Optional[int] = None
        best_cost = 1e9
        best_outcome: Optional[DirectionMatchOutcome] = None

        for j in range(i + 1, len(ev_list)):
            if j in consumed:
                continue
            ev_b = ev_list[j]
            if ev_b.deleted or ev_b.routing_group != "unidentified" or len(ev_b.trajectory) < 2:
                continue
            if ev_a.video_path and ev_b.video_path and ev_a.video_path != ev_b.video_path:
                continue

            det_b = detect_origin_gate(
                ev_b.trajectory,
                arrows,
                frame_w,
                frame_h,
                gate_polygons=active_gate_polygons,
                approach_zones=approach_zones,
                exit_zones=exit_zones,
            )
            cls_b = ev_b.suggested_class if (ev_b.vehicle_class == "?" and ev_b.suggested_class) else ev_b.vehicle_class
            ok_stitch, cost = _can_stitch_trajectories(
                pts_a=ev_a.trajectory,
                end_sec_a=float(ev_a.video_sec),
                origin_gate_a=det_a.origin_gate,
                cls_a=cls_a or "",
                pts_b=ev_b.trajectory,
                start_sec_b=_ev_start_sec(ev_b),
                cls_b=cls_b or "",
                b_origin_locked=det_b.locked,
                arrows=arrows,
                frame_w=frame_w,
                frame_h=frame_h,
                max_gap_sec=max_gap_sec,
            )
            if not ok_stitch or cost >= best_cost:
                continue

            merged_traj = list(ev_a.trajectory) + list(ev_b.trajectory)
            outcome = resolve_direction_with_od_gates(
                trajectory=merged_traj,
                arrows=arrows,
                frame_width=frame_w,
                frame_height=frame_h,
                locked_origin_gate=det_a.origin_gate,
                arrow_gates=arrow_gates,
                gate_polygons=active_gate_polygons,
                approach_zones=approach_zones,
                exit_zones=exit_zones,
            )
            if outcome.matched and outcome.exit_gate:
                best_cost = cost
                best_j = j
                best_outcome = outcome

        if best_j is not None and best_outcome is not None:
            ev_b = ev_list[best_j]
            consumed.add(best_j)
            pick_a_crop = float(ev_a.confidence) >= float(ev_b.confidence) and bool(ev_a.crop_path)
            chosen_ev = ev_a if pick_a_crop else (ev_b if ev_b.crop_path else ev_a)
            merged_cls = (
                cls_a
                if (cls_a in VEHICLE_CLASSES and float(ev_a.confidence) >= float(ev_b.confidence))
                else (
                    (ev_b.suggested_class if ev_b.vehicle_class == "?" else ev_b.vehicle_class)
                    or cls_a
                    or "F"
                )
            )
            if merged_cls not in VEHICLE_CLASSES:
                merged_cls = "F"
            merged_conf = max(float(ev_a.confidence), float(ev_b.confidence))
            merged_hist = sorted(
                list(ev_a.frame_history) + list(ev_b.frame_history),
                key=lambda r: int(r[0]),
            )
            stitched_ev = VehicleCountEvent(
                track_id=ev_a.track_id,
                direction_id=best_outcome.direction_id,
                vehicle_class=merged_cls,
                confidence=merged_conf,
                direction_margin=best_outcome.same_origin_margin,
                timestamp=ev_b.timestamp,
                bucket_label=ev_b.bucket_label,
                frame_index=chosen_ev.frame_index,
                bbox=chosen_ev.bbox,
                trajectory=smooth_trajectory(list(ev_a.trajectory) + list(ev_b.trajectory)),
                needs_review=(merged_conf < DEFAULT_SUSPECT_CONFIDENCE),
                review_reasons=(
                    [f"Độ tin cậy thấp ({merged_conf:.2f} < {DEFAULT_SUSPECT_CONFIDENCE:.2f})"]
                    if merged_conf < DEFAULT_SUSPECT_CONFIDENCE
                    else []
                ),
                crop_path=chosen_ev.crop_path,
                deleted=False,
                reviewed=(merged_conf >= DEFAULT_SUSPECT_CONFIDENCE),
                routing_group="valid",
                video_sec=ev_b.video_sec,
                suggested_class=merged_cls,
                suggested_direction=best_outcome.direction_id,
                start_frame=min(ev_a.start_frame or ev_a.frame_index, ev_b.start_frame or ev_b.frame_index),
                end_frame=max(ev_a.end_frame or ev_a.frame_index, ev_b.end_frame or ev_b.frame_index),
                best_frame_index=chosen_ev.best_frame_index or chosen_ev.frame_index,
                best_pos_msec=chosen_ev.best_pos_msec,
                video_path=ev_a.video_path or ev_b.video_path,
                frame_history=merged_hist,
            )
            output.append(stitched_ev)
        else:
            output.append(ev_a)

    return output


class _PrefetchVideoReader:
    """Producer thread reading cv2.VideoCapture frames into a bounded queue so decoding never stalls GPU."""

    def __init__(
        self,
        cap: cv2.VideoCapture,
        seek_frame: int = 0,
        end_frame: Optional[int] = None,
        maxsize: int = 16,
        fps: float = 25.0,
    ) -> None:
        self._cap = cap
        self._seek_frame = max(0, int(seek_frame))
        self._end_frame = end_frame
        self._fps = max(1.0, float(fps))
        self._q: "queue.Queue[Optional[Tuple[int, float, np.ndarray]]]" = queue.Queue(maxsize=maxsize)
        self._stop_evt = threading.Event()
        self._thread = threading.Thread(target=self._run, name="ktri-video-prefetch", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            if self._seek_frame > 0:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, self._seek_frame)
            f_idx = self._seek_frame - 1
            while not self._stop_evt.is_set():
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    break
                f_idx += 1
                if self._end_frame is not None and f_idx > self._end_frame:
                    break
                raw_msec = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                if raw_msec <= 0.0 and f_idx > 0:
                    raw_msec = (f_idx / self._fps) * 1000.0
                while not self._stop_evt.is_set():
                    try:
                        self._q.put((f_idx, raw_msec, frame), timeout=0.1)
                        break
                    except queue.Full:
                        continue
        finally:
            while True:
                try:
                    self._q.put(None, timeout=0.1)
                    break
                except queue.Full:
                    if self._stop_evt.is_set():
                        try:
                            self._q.get_nowait()
                        except queue.Empty:
                            pass

    def read(self) -> Optional[Tuple[int, float, np.ndarray]]:
        return self._q.get()

    def stop(self) -> None:
        self._stop_evt.set()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=1.5)


def export_tensorrt_engine(model_path: str, imgsz: int = 1280) -> str:
    """Export a YOLO `.pt` model to FP16 TensorRT `.engine` for 2x-3x faster RTX 3050 inference."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Cần GPU NVIDIA CUDA (như RTX 3050) để xuất model TensorRT FP16.")
    import importlib.util

    if importlib.util.find_spec("tensorrt") is None:
        raise RuntimeError(
            "Chưa cài thư viện `tensorrt` trong môi trường Python. "
            "Cài đặt bằng: pip install tensorrt"
        )

    from ultralytics import YOLO

    resolved = model_path
    if not os.path.isfile(resolved):
        bundled = get_resource_path(resolved)
        if bundled.is_file():
            resolved = str(bundled)
    model = YOLO(resolved)
    exported = model.export(format="engine", half=True, imgsz=imgsz, device=0)
    return str(exported)


class TrafficDetectorTracker:
    """Runs YOLOv8/v11 + BoT-SORT tracking, KTRI classification, and 3-tier routing."""

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        device: str = "auto",
        det_conf: float = 0.20,
        det_iou: float = 0.45,
        agnostic_nms: bool = True,
        suspect_conf_threshold: float = DEFAULT_SUSPECT_CONFIDENCE,
        unidentified_conf_threshold: float = 0.32,
        max_arrow_match_score: float = 0.38,
        marginal_arrow_gap: float = DEFAULT_MARGINAL_ARROW_GAP,
        frame_stride: int = 1,
        lost_patience_frames: int = 90,
        enhance_preview: bool = False,
        cls_model_path: Optional[str] = None,
        turbo_mode: bool = False,
        enable_roi_crop: bool = True,
        imgsz: Optional[int] = None,
        strict_gate_config: Optional[StrictGateConfig] = None,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.det_conf = float(det_conf)
        self.det_iou = float(det_iou)
        self.agnostic_nms = bool(agnostic_nms)
        self.imgsz = int(imgsz) if imgsz is not None else None
        self.suspect_conf_threshold = suspect_conf_threshold
        self.unidentified_conf_threshold = unidentified_conf_threshold
        self.max_arrow_match_score = max_arrow_match_score
        self.marginal_arrow_gap = marginal_arrow_gap
        self.frame_stride = max(1, frame_stride)
        self.lost_patience_frames = lost_patience_frames
        self.enhance_preview = bool(enhance_preview)
        self.turbo_mode = bool(turbo_mode)
        self.enable_roi_crop = bool(enable_roi_crop)
        self.cls_model_path = cls_model_path
        self.strict_gate_config: StrictGateConfig = strict_gate_config or StrictGateConfig()
        self.tracker_config = _resolve_tracker_config()
        self._model = None
        self._resolved_device = "cpu"
        self._stage2_classifier: Optional[TwoStageVehicleClassifier] = None
        self.last_excluded_events: List[VehicleCountEvent] = []
        self.last_slot_stats: Dict[str, TimeSlotStats] = {}
        self.last_uncertain_summary: str = ""
        self.last_avg_fps: float = 0.0
        self.last_was_cancelled: bool = False
        self.last_progress_pct: float = 0.0

    def reload_stage2_classifier(self, cls_model_path: Optional[str] = None) -> bool:
        """Hot-reload `models/ktri_6class.pt` immediately after local retraining."""
        if cls_model_path:
            self.cls_model_path = cls_model_path
        if self._stage2_classifier is not None:
            return self._stage2_classifier.reload(self.cls_model_path)
        self._stage2_classifier = TwoStageVehicleClassifier(
            cls_model_path=self.cls_model_path,
            device=self._resolved_device,
        )
        return self._stage2_classifier.has_dedicated_model

    def _get_model(self):
        if self._model is None:
            import torch
            from ultralytics import YOLO

            resolved_model = self.model_path
            if not os.path.isfile(resolved_model):
                bundled = get_resource_path(resolved_model)
                if bundled.is_file():
                    resolved_model = str(bundled)

            self._model = YOLO(resolved_model)
            cuda_ok = torch.cuda.is_available()
            if self.device == "auto":
                self._resolved_device = "cuda" if cuda_ok else "cpu"
            else:
                self._resolved_device = self.device
            if str(self._resolved_device).startswith("cuda") and cuda_ok:
                torch.backends.cudnn.benchmark = True
        return self._model

    def process_video(
        self,
        video_path: str,
        arrows: List[ArrowPolyline],
        crops_dir: str,
        clock_reader: Optional[ClockOCRReader] = None,
        progress_cb: Optional[Callable[[ProgressSnapshot], None]] = None,
        is_cancelled_cb: Optional[Callable[[], bool]] = None,
        start_frame: Optional[int] = None,
        end_frame: Optional[int] = None,
        warmup_frames: int = 90,
        target_start_hms: Optional[Tuple[int, int, int]] = None,
        target_end_hms: Optional[Tuple[int, int, int]] = None,
        custom_gate_polygons: Optional[Dict[str, List[Tuple[float, float]]]] = None,
        custom_gate_ref_size: Optional[Tuple[int, int]] = None,
    ) -> List[VehicleCountEvent]:
        """Process an entire video or a bounded time-slot segment, counting each valid track at most once."""
        os.makedirs(crops_dir, exist_ok=True)
        model = self._get_model()
        clock = clock_reader or ClockOCRReader()
        clock.reset()

        names_map: Dict[int, str] = getattr(model, "names", {})
        is_custom_ktri = any(
            str(v).strip().upper() in VEHICLE_CLASSES for v in names_map.values()
        )
        # Track both valid KTRI vehicles AND out-of-sheet objects (person, bicycle, motorcycle)
        # so Group 2 ('X') can be annotated in red and counted in excluded slot stats.
        if is_custom_ktri:
            allowed_ids = list(names_map.keys())
        else:
            allowed_ids = [
                int(k)
                for k, v in names_map.items()
                if int(k) in (0, 1, 2, 3, 5, 6, 7)
                or str(v).strip().lower() in COCO_IGNORED_NAMES
                or str(v).strip().lower() in {"car", "bus", "train", "truck"}
            ]
            if not allowed_ids:
                allowed_ids = [0, 1, 2, 3, 5, 6, 7]

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Không thể mở video: {video_path}")

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if fps <= 0.0 or not math.isfinite(fps):
                fps = 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
            frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
            frame_diag = math.hypot(frame_w, frame_h)
            min_travel_px = max(32.0, 0.055 * frame_diag)

            # Preserve full native video resolution up to 1920px width; overlays are vector QPainter
            preview_max_w = 1920
            if frame_w > preview_max_w:
                pv_scale = preview_max_w / float(frame_w)
                pv_w = preview_max_w
                pv_h = max(1, int(round(frame_h * pv_scale)))
            else:
                pv_scale = 1.0
                pv_w = frame_w
                pv_h = frame_h

            infer_imgsz = (
                self.imgsz
                if self.imgsz is not None
                else (1280 if str(self._resolved_device).startswith("cuda") else 640)
            )
            scale_est = PerspectiveCarScaleEstimator(frame_w, frame_h)
            infer_arrow_od_metadata(arrows, frame_w, frame_h, overwrite=False)
            using_user_gates = False
            if custom_gate_polygons:
                ref_gw, ref_gh = (
                    (int(custom_gate_ref_size[0]), int(custom_gate_ref_size[1]))
                    if custom_gate_ref_size and custom_gate_ref_size[0] > 1 and custom_gate_ref_size[1] > 1
                    else (frame_w, frame_h)
                )
                sx_g = float(frame_w) / max(1, ref_gw)
                sy_g = float(frame_h) / max(1, ref_gh)
                gate_polygons = {
                    str(gk): [(float(px) * sx_g, float(py) * sy_g) for px, py in gpts]
                    for gk, gpts in custom_gate_polygons.items()
                    if gpts and len(gpts) >= 3
                }
                if gate_polygons:
                    using_user_gates = True
                else:
                    gate_polygons = build_default_gate_polygons(arrows, frame_w, frame_h)
            else:
                gate_polygons = build_default_gate_polygons(arrows, frame_w, frame_h)
            approach_zones, exit_zones = build_od_gate_zones(arrows, frame_w, frame_h)
            arrow_gates = build_arrow_gates(arrows, frame_w, frame_h)
            abs_video_path = os.path.abspath(video_path)
            video_stem = _sanitize_filename_token(
                os.path.splitext(os.path.basename(video_path))[0], "video"
            )
            if self._stage2_classifier is None:
                self._stage2_classifier = TwoStageVehicleClassifier(
                    cls_model_path=self.cls_model_path,
                    device=self._resolved_device,
                )
            # Throttle EasyOCR to once every ~1s (30 frames at 30fps)
            ocr_step_frames = (
                max(15, min(30, int(round(fps))))
                if fps >= 15.0
                else max(1, int(round(fps)))
            )
            preview_step_frames = max(1, int(round(fps / 12.0)))  # ~12 FPS preview emission

            active_tracks: Dict[int, _ActiveTrack] = {}
            counted_track_ids: set[int] = set()
            counted_labels: Dict[int, Tuple[str, int]] = {}
            counted_last_seen: Dict[int, int] = {}
            excluded_track_ids: set[int] = set()
            events: List[VehicleCountEvent] = []
            excluded_events: List[VehicleCountEvent] = []
            slot_stats: Dict[str, TimeSlotStats] = {}
            pending_clock_events: List[Tuple[VehicleCountEvent, float]] = []
            proc_start_t = time.perf_counter()
            processed_frames_cnt = 0

            def _record_slot_event(ev: VehicleCountEvent) -> None:
                st = slot_stats.get(ev.bucket_label)
                if st is None:
                    st = TimeSlotStats(bucket_label=ev.bucket_label)
                    slot_stats[ev.bucket_label] = st
                if ev.routing_group == "valid":
                    st.valid_total += 1
                    if ev.vehicle_class in st.valid_by_class:
                        st.valid_by_class[ev.vehicle_class] += 1
                    st.valid_by_direction[ev.direction_id] = (
                        st.valid_by_direction.get(ev.direction_id, 0) + 1
                    )
                elif ev.routing_group == "unidentified":
                    st.unidentified_count += 1
                elif ev.routing_group == "excluded":
                    st.excluded_count += 1

            def _is_within_target_window(ev: VehicleCountEvent, last_frame: int) -> bool:
                if eff_start > 0 and last_frame < eff_start:
                    return False
                if target_start_hms is not None:
                    ev_hms = (ev.timestamp.hour, ev.timestamp.minute, ev.timestamp.second)
                    if ev_hms < target_start_hms:
                        return False
                if target_end_hms is not None:
                    ev_hms = (ev.timestamp.hour, ev.timestamp.minute, ev.timestamp.second)
                    if ev_hms >= target_end_hms:
                        return False
                return True

            eff_start = max(0, int(start_frame)) if start_frame is not None else 0
            if end_frame is not None:
                eff_end: Optional[int] = (
                    min(total_frames - 1, int(end_frame)) if total_frames > 0 else int(end_frame)
                )
            else:
                eff_end = (total_frames - 1) if total_frames > 0 else None

            seek_frame = (
                max(0, eff_start - max(0, int(warmup_frames)))
                if start_frame is not None
                else 0
            )
            frame_idx = seek_frame - 1
            span_frames = max(1, (eff_end - eff_start + 1)) if eff_end is not None else max(1, total_frames)

            # Automatic road-plane Detection ROI crop (trims upper sky/buildings while preserving far lanes)
            if self.enable_roi_crop:
                roi_x1, roi_y1, roi_x2, roi_y2 = compute_road_roi_crop(arrows, frame_w, frame_h)
            else:
                roi_x1, roi_y1, roi_x2, roi_y2 = (0, 0, frame_w, frame_h)
            use_roi_crop = (roi_x1 > 0) or (roi_y1 > 0) or (roi_x2 < frame_w) or (roi_y2 < frame_h)

            is_cuda = str(self._resolved_device).startswith("cuda")
            is_trt_engine = str(self.model_path).lower().endswith(".engine")
            import torch

            prefetch = _PrefetchVideoReader(
                cap, seek_frame=seek_frame, end_frame=eff_end, maxsize=64, fps=fps
            )
            try:
                while True:
                    if is_cancelled_cb is not None and is_cancelled_cb():
                        break

                    item = prefetch.read()
                    if item is None:
                        break
                    frame_idx, pos_msec, frame = item
                    if eff_end is not None and frame_idx > eff_end:
                        break
                    video_sec = frame_idx / fps

                    if frame_idx == seek_frame or (frame_idx - seek_frame) % ocr_step_frames == 0:
                        clock.sample(video_sec, frame)
                        if (
                            pending_clock_events
                            and clock.filter.last_valid_ts is not None
                            and clock.filter.last_valid_video_sec is not None
                        ):
                            anchor_ts = clock.filter.last_valid_ts
                            anchor_vsec = clock.filter.last_valid_video_sec

                            for ev, ev_vsec in pending_clock_events:
                                ev.timestamp = anchor_ts + timedelta(seconds=(ev_vsec - anchor_vsec))
                                ev.bucket_label = format_15min_bucket(ev.timestamp)
                            pending_clock_events.clear()
                            # Rebuild slot_stats cleanly after back-dating initial events
                            slot_stats.clear()
                            for ev in events + excluded_events:
                                _record_slot_event(ev)

                    # Stop early if OCR clock crossed past the target slot's end boundary
                    cur_clock_dt = clock.current_time(video_sec)
                    if (
                        target_end_hms is not None
                        and cur_clock_dt is not None
                        and frame_idx >= eff_start
                    ):
                        cur_hms = (cur_clock_dt.hour, cur_clock_dt.minute, cur_clock_dt.second)
                        if cur_hms >= target_end_hms:
                            break

                    if frame_idx % self.frame_stride != 0:
                        continue

                    processed_frames_cnt += 1
                    infer_frame = frame[roi_y1:roi_y2, roi_x1:roi_x2] if use_roi_crop else frame
                    track_kwargs = dict(
                        persist=True,
                        tracker=self.tracker_config,
                        classes=allowed_ids,
                        conf=self.det_conf,
                        iou=self.det_iou,
                        agnostic_nms=self.agnostic_nms,
                        imgsz=infer_imgsz,
                        verbose=False,
                        device=self._resolved_device,
                    )
                    if is_cuda and not is_trt_engine:
                        track_kwargs["half"] = True
                    with torch.inference_mode():
                        results = model.track(infer_frame, **track_kwargs)

                    current_dt = clock.current_time(video_sec)
                    turbo_pv_step = max(10, int(round(fps / 2.5)))  # ~2-3 FPS preview in Turbo mode
                    active_pv_step = turbo_pv_step if self.turbo_mode else preview_step_frames
                    emit_preview = progress_cb is not None and (
                        frame_idx == seek_frame or ((frame_idx - seek_frame) % active_pv_step == 0)
                    )
                    annotated_frame = None
                    preview_boxes: List[PreviewBoxOverlay] = []
                    if emit_preview:
                        if pv_scale < 1.0:
                            annotated_frame = cv2.resize(
                                frame, (pv_w, pv_h), interpolation=cv2.INTER_AREA
                            )
                        else:
                            annotated_frame = frame.copy()
                        if self.enhance_preview:
                            annotated_frame = enhance_frame_clarity(annotated_frame)

                    if results and results[0].boxes is not None and results[0].boxes.id is not None:
                        boxes = results[0].boxes
                        xyxys = boxes.xyxy.cpu().numpy().copy()
                        if use_roi_crop and len(xyxys) > 0:
                            xyxys[:, 0] += roi_x1
                            xyxys[:, 2] += roi_x1
                            xyxys[:, 1] += roi_y1
                            xyxys[:, 3] += roi_y1
                        track_ids = boxes.id.int().cpu().tolist()
                        cls_ids = boxes.cls.int().cpu().tolist()
                        confs = boxes.conf.float().cpu().tolist()

                        for det_idx, (xyxy, tid, cid, conf) in enumerate(zip(xyxys, track_ids, cls_ids, confs)):
                            default_cls = "bus" if (not is_custom_ktri and int(cid) == 6) else "car"
                            raw_name = str(names_map.get(cid, default_cls)).strip()
                            raw_lower = raw_name.lower()
                            # Side-profile yellow/long buses in CCTV are often detected as COCO 'train' (class 6)
                            if not is_custom_ktri and (raw_lower == "train" or int(cid) == 6):
                                raw_name = "bus"
                                raw_lower = "bus"
                            x1, y1, x2, y2 = [float(v) for v in xyxy]
                            bx1 = max(0, int(round(x1)))
                            by1 = max(0, int(round(y1)))
                            bx2 = min(frame_w, int(round(x2)))
                            by2 = min(frame_h, int(round(y2)))
                            if bx2 <= bx1 + 4 or by2 <= by1 + 4:
                                continue

                            is_excluded_class = (
                                raw_lower in COCO_IGNORED_NAMES
                                or (is_custom_ktri and raw_name.upper() not in VEHICLE_CLASSES)
                                or (not is_custom_ktri and raw_lower not in {"car", "bus", "truck"})
                            )

                            if is_excluded_class:
                                # Group 2: Out-of-sheet excluded object -> red box + 'X', never exported
                                if tid not in excluded_track_ids:
                                    excluded_track_ids.add(tid)
                                    ev_dt = current_dt or datetime.now()
                                    ex_ev = VehicleCountEvent(
                                        track_id=tid,
                                        direction_id=0,
                                        vehicle_class="X",
                                        confidence=float(conf),
                                        direction_margin=0.0,
                                        timestamp=ev_dt,
                                        bucket_label=format_15min_bucket(ev_dt),
                                        frame_index=frame_idx,
                                        bbox=(bx1, by1, bx2, by2),
                                        trajectory=[],
                                        needs_review=False,
                                        review_reasons=[f"Ngoài biểu mẫu ({raw_name})"],
                                        routing_group="excluded",
                                        video_sec=video_sec,
                                        video_path=abs_video_path,
                                    )
                                    excluded_events.append(ex_ev)
                                    _record_slot_event(ex_ev)
                                    if current_dt is None and clock.filter.last_valid_ts is None:
                                        pending_clock_events.append((ex_ev, video_sec))

                                if annotated_frame is not None:
                                    preview_boxes.append(
                                        PreviewBoxOverlay(
                                            bbox=(bx1, by1, bx2, by2),
                                            group="excluded",
                                            label="X",
                                        )
                                    )
                                continue

                            if tid in counted_track_ids:
                                if tid in counted_labels:
                                    counted_last_seen[tid] = frame_idx
                                    if annotated_frame is not None:
                                        c_cls, c_dir = counted_labels[tid]
                                        dir_txt = str(c_dir) if c_dir > 0 else "?"
                                        preview_boxes.append(
                                            PreviewBoxOverlay(
                                                bbox=(bx1, by1, bx2, by2),
                                                group="counted",
                                                label=f"✓{c_cls.lower()},{dir_txt}",
                                                wheel_pt=bbox_bottom_center((x1, y1, x2, y2)),
                                            )
                                        )
                                continue

                            crop_bgr = frame[by1:by2, bx1:bx2]
                            ktri_cls = classify_vehicle_ktri(
                                raw_label=raw_name,
                                bbox=(x1, y1, x2, y2),
                                conf=conf,
                                crop_bgr=crop_bgr,
                                scale_estimator=scale_est,
                            )

                            wheel_pt = bbox_bottom_center((x1, y1, x2, y2))

                            trk = active_tracks.get(tid)
                            if trk is None:
                                trk = _ActiveTrack(
                                    track_id=tid,
                                    first_seen_frame=frame_idx,
                                    first_seen_sec=video_sec,
                                    last_seen_sec=video_sec,
                                    last_seen_frame=frame_idx,
                                )
                                active_tracks[tid] = trk

                            trk.last_seen_frame = frame_idx
                            trk.last_seen_sec = video_sec
                            trk.frame_history.append(
                                (
                                    int(frame_idx),
                                    (bx1, by1, bx2, by2),
                                    wheel_pt,
                                    round(float(pos_msec), 1),
                                )
                            )
                            trk.confidences.append(float(conf))
                            vote_weight = float(conf) * (
                                1.15 if ktri_cls in SUSPECT_CLASSES or ktri_cls == "S" else 1.0
                            )
                            trk.class_votes[ktri_cls] += vote_weight

                            if not trk.points or math.hypot(
                                wheel_pt[0] - trk.points[-1][0],
                                wheel_pt[1] - trk.points[-1][1],
                            ) >= 4.0:
                                trk.points.append(wheel_pt)

                            max_iou_any, max_iou_larger = _compute_overlap_metrics(det_idx, xyxys)
                            # Only compute Laplacian sharpness every 3rd frame or until top-5 fills (faster FPS)
                            if len(trk.top_crops) < 5 or (len(trk.frame_history) % 3 == 0):
                                sharp_norm = min(1.5, estimate_crop_sharpness(crop_bgr) / 180.0)
                            else:
                                sharp_norm = 0.8

                            cand_ok, crop_score = update_track_best_crop(
                                trk=trk,
                                frame_bgr=frame,
                                frame_idx=frame_idx,
                                bbox=(bx1, by1, bx2, by2),
                                raw_class=raw_name,
                                conf=float(conf),
                                max_iou_any=max_iou_any,
                                max_iou_larger=max_iou_larger,
                                sharp_norm=sharp_norm,
                                eff_start=eff_start,
                                current_dt=current_dt,
                                pad=15,
                                pos_msec=pos_msec,
                            )

                            # Keep top-5 sharpest, unoccluded, class-consistent crops for Stage-2 majority voting
                            if cand_ok and crop_bgr.size > 0 and (
                                len(trk.top_crops) < 5 or crop_score > trk.top_crops[-1].quality
                            ):
                                trk.top_crops.append(
                                    TrackCropCandidate(
                                        quality=crop_score,
                                        raw_label=raw_name,
                                        bbox=(x1, y1, x2, y2),
                                        conf=float(conf),
                                        crop_bgr=crop_bgr.copy(),
                                    )
                                )
                                trk.top_crops.sort(key=lambda c: c.quality, reverse=True)
                                if len(trk.top_crops) > 5:
                                    trk.top_crops.pop()

                            # Gate Dwell / Debounce (>= 3 consecutive frames inside gate polygon using bottom-center)
                            update_track_gate_dwell(trk, wheel_pt, gate_polygons, min_dwell_frames=3)

                            # Lock Origin Gate hint if not yet dwelled for 3 frames (e.g., low-FPS clips)
                            if len(trk.points) >= 2:
                                net_disp_live = math.hypot(
                                    trk.points[-1][0] - trk.points[0][0],
                                    trk.points[-1][1] - trk.points[0][1],
                                )
                            else:
                                net_disp_live = 0.0

                            if not trk.origin_locked and net_disp_live >= 8.0:
                                og_det = detect_origin_gate(
                                    trk.points,
                                    arrows,
                                    frame_w,
                                    frame_h,
                                    gate_polygons=gate_polygons,
                                    approach_zones=approach_zones,
                                    exit_zones=exit_zones,
                                )
                                trk.origin_mid_spawn = og_det.mid_spawn
                                trk.origin_ambiguous = og_det.ambiguous
                                if og_det.origin_gate and not og_det.ambiguous and trk.origin_dwell_frames == 0:
                                    trk.origin_gate = og_det.origin_gate

                            # Live Occlusion Recovery Stitching: link mid-intersection spawn onto an inactive
                            # pre-occlusion fragment from Origin Gate X within < 2.5s
                            if (
                                not trk.origin_locked
                                and not trk.stitched_checked
                                and 3 <= len(trk.points) <= 6
                            ):
                                best_prev: Optional[_ActiveTrack] = None
                                best_stitch_cost = 1e9
                                cur_cls = trk.class_votes.most_common(1)[0][0] if trk.class_votes else ""
                                for prev_trk in list(active_tracks.values()):
                                    if prev_trk.track_id == tid:
                                        continue
                                    if prev_trk.last_seen_frame >= trk.first_seen_frame:
                                        continue
                                    if not prev_trk.origin_gate:
                                        continue
                                    prev_cls = (
                                        prev_trk.class_votes.most_common(1)[0][0]
                                        if prev_trk.class_votes
                                        else ""
                                    )
                                    ok_st, st_cost = _can_stitch_trajectories(
                                        pts_a=prev_trk.points,
                                        end_sec_a=prev_trk.last_seen_sec,
                                        origin_gate_a=prev_trk.origin_gate,
                                        cls_a=prev_cls,
                                        pts_b=trk.points,
                                        start_sec_b=trk.first_seen_sec,
                                        cls_b=cur_cls,
                                        b_origin_locked=False,
                                        arrows=arrows,
                                        frame_w=frame_w,
                                        frame_h=frame_h,
                                        max_gap_sec=2.5,
                                    )
                                    if ok_st and st_cost < best_stitch_cost:
                                        best_stitch_cost = st_cost
                                        best_prev = prev_trk
                                if len(trk.points) >= 5:
                                    trk.stitched_checked = True
                                if best_prev is not None:
                                    active_tracks.pop(best_prev.track_id, None)
                                    counted_track_ids.add(best_prev.track_id)
                                    trk.points = list(best_prev.points) + list(trk.points)
                                    trk.frame_history = list(best_prev.frame_history) + list(trk.frame_history)
                                    trk.class_votes.update(best_prev.class_votes)
                                    trk.raw_class_votes.update(best_prev.raw_class_votes)
                                    trk.box_areas = list(best_prev.box_areas) + list(trk.box_areas)
                                    trk.confidences = list(best_prev.confidences) + list(trk.confidences)
                                    trk.top_crops = sorted(
                                        list(best_prev.top_crops) + list(trk.top_crops),
                                        key=lambda c: c.quality,
                                        reverse=True,
                                    )[:5]
                                    trk.first_seen_frame = best_prev.first_seen_frame
                                    trk.first_seen_sec = best_prev.first_seen_sec
                                    trk.origin_gate = best_prev.origin_gate
                                    trk.origin_locked = True
                                    trk.origin_mid_spawn = False
                                    trk.origin_ambiguous = False
                                    trk.stitched_checked = True
                                    if best_prev.best_crop_score > trk.best_crop_score and best_prev.best_frame_bgr is not None:
                                        trk.best_crop_score = best_prev.best_crop_score
                                        trk.best_frame_bgr = best_prev.best_frame_bgr
                                        trk.best_bbox = best_prev.best_bbox
                                        trk.best_frame_idx = best_prev.best_frame_idx
                                        trk.best_pos_msec = best_prev.best_pos_msec
                                        trk.best_raw_class = best_prev.best_raw_class
                                        if best_prev.best_timestamp is not None:
                                            trk.best_timestamp = best_prev.best_timestamp

                            if net_disp_live >= 10.0 and (
                                trk.cached_dir is None
                                or len(trk.points) - trk.last_match_pt_count >= 2
                            ):
                                trk.last_match_pt_count = len(trk.points)
                                if trk.origin_ambiguous and not trk.origin_gate:
                                    trk.cached_dir = None
                                    trk.cached_score = 1.0
                                    trk.cached_margin = 0.0
                                else:
                                    cand_live = (
                                        [
                                            a
                                            for a in arrows
                                            if normalize_gate_id(a.origin_gate) == trk.origin_gate
                                        ]
                                        if trk.origin_gate
                                        else arrows
                                    )
                                    if not cand_live:
                                        cand_live = arrows
                                    d_id, m_sc, m_gap = match_trajectory_to_arrows(
                                        trk.points, cand_live, frame_w, frame_h, gates=arrow_gates
                                    )
                                    trk.cached_dir = d_id
                                    trk.cached_score = m_sc
                                    trk.cached_margin = m_gap
                                    if m_sc <= self.max_arrow_match_score:
                                        trk.dir_votes[d_id] += max(0.1, 1.0 - m_sc)

                            if annotated_frame is not None:
                                # Live 3-tier visual annotation (Group 1 Green vs Group 3 Amber)
                                live_cls = trk.class_votes.most_common(1)[0][0]
                                live_conf = float(np.mean(trk.confidences))
                                class_ok = live_conf >= self.unidentified_conf_threshold

                                traj_ok = (
                                    trk.cached_dir is not None
                                    and trk.cached_score <= self.max_arrow_match_score
                                )

                                if class_ok and traj_ok:
                                    preview_boxes.append(
                                        PreviewBoxOverlay(
                                            bbox=(bx1, by1, bx2, by2),
                                            group="valid",
                                            label=f"{live_cls.lower()},{trk.cached_dir}",
                                            wheel_pt=wheel_pt,
                                        )
                                    )
                                else:
                                    if not class_ok and traj_ok:
                                        warn_lbl = f"?,{trk.cached_dir}"
                                    elif class_ok:
                                        warn_lbl = f"{live_cls.lower()},?"
                                    else:
                                        warn_lbl = "UNIDENTIFIED"
                                    preview_boxes.append(
                                        PreviewBoxOverlay(
                                            bbox=(bx1, by1, bx2, by2),
                                            group="unidentified",
                                            label=warn_lbl,
                                            wheel_pt=wheel_pt,
                                        )
                                    )

                            # Strict One-Time Counting upon Exit Gate crossing
                            if (
                                tid not in counted_track_ids
                                and self._has_crossed_exit_gate(trk, arrows, arrow_gates, min_travel_px)
                            ):
                                active_tracks.pop(tid, None)
                                ev = self._finalize_track(
                                    trk=trk,
                                    arrows=arrows,
                                    arrow_gates=arrow_gates,
                                    scale_est=scale_est,
                                    frame_w=frame_w,
                                    frame_h=frame_h,
                                    min_travel_px=min_travel_px,
                                    crops_dir=crops_dir,
                                    fallback_dt=current_dt or datetime.now(),
                                    video_stem=video_stem,
                                    video_path=abs_video_path,
                                    gate_polygons=gate_polygons,
                                    approach_zones=approach_zones,
                                    exit_zones=exit_zones,
                                    strict_od_polygons=using_user_gates,
                                )
                                if ev is not None:
                                    counted_track_ids.add(tid)
                                    ev_cls = ev.vehicle_class if ev.routing_group == "valid" else (ev.suggested_class or "?")
                                    ev_dir = int(ev.direction_id) if ev.routing_group == "valid" else int(ev.suggested_direction or 0)
                                    counted_labels[tid] = (ev_cls, ev_dir)
                                    counted_last_seen[tid] = frame_idx
                                    if (
                                        _is_within_target_window(ev, trk.last_seen_frame)
                                        and not is_duplicate_exit_event(ev, events)
                                    ):
                                        events.append(ev)
                                        _record_slot_event(ev)
                                        if trk.best_timestamp is None and clock.filter.last_valid_ts is None:
                                            pending_clock_events.append((ev, trk.last_seen_sec))

                    # Finalize tracks that disappeared after moving cleanly through the intersection
                    unid_added_this_frame = False
                    lost_ids = [
                        tid
                        for tid, trk in active_tracks.items()
                        if (frame_idx - trk.last_seen_frame) >= self.lost_patience_frames
                    ]
                    for tid in lost_ids:
                        trk = active_tracks.pop(tid)
                        if tid in counted_track_ids:
                            continue
                        ev = self._finalize_track(
                            trk=trk,
                            arrows=arrows,
                            arrow_gates=arrow_gates,
                            scale_est=scale_est,
                            frame_w=frame_w,
                            frame_h=frame_h,
                            min_travel_px=min_travel_px,
                            crops_dir=crops_dir,
                            fallback_dt=clock.current_time(trk.last_seen_sec) or datetime.now(),
                            from_lost_or_stop=True,
                            video_stem=video_stem,
                            video_path=abs_video_path,
                            gate_polygons=gate_polygons,
                            approach_zones=approach_zones,
                            exit_zones=exit_zones,
                            strict_od_polygons=using_user_gates,
                        )
                        if ev is not None:
                            counted_track_ids.add(tid)
                            ev_cls = ev.vehicle_class if ev.routing_group == "valid" else (ev.suggested_class or "?")
                            ev_dir = int(ev.direction_id) if ev.routing_group == "valid" else int(ev.suggested_direction or 0)
                            counted_labels[tid] = (ev_cls, ev_dir)
                            counted_last_seen[tid] = frame_idx
                            if (
                                _is_within_target_window(ev, trk.last_seen_frame)
                                and not is_duplicate_exit_event(ev, events)
                            ):
                                events.append(ev)
                                _record_slot_event(ev)
                                if ev.routing_group == "unidentified":
                                    unid_added_this_frame = True
                                if trk.best_timestamp is None and clock.filter.last_valid_ts is None:
                                    pending_clock_events.append((ev, trk.last_seen_sec))

                    # Expire counted preview labels once detector stops returning tid for lost_patience_frames
                    stale_counted = [
                        c_tid
                        for c_tid, last_f in counted_last_seen.items()
                        if (frame_idx - last_f) >= self.lost_patience_frames
                    ]
                    for c_tid in stale_counted:
                        counted_last_seen.pop(c_tid, None)
                        counted_labels.pop(c_tid, None)

                    if emit_preview or (progress_cb is not None and unid_added_this_frame):
                        if eff_end is not None:
                            rel_pos = max(0, frame_idx - eff_start + 1)
                            pct = 100.0 * rel_pos / span_frames
                        elif total_frames > 0:
                            pct = 100.0 * (frame_idx + 1) / total_frames
                        else:
                            pct = 0.0
                        dt_disp = clock.current_time(video_sec)
                        clock_str = (
                            dt_disp.strftime("%m-%d-%Y %H:%M:%S")
                            if dt_disp
                            else "Đang đọc đồng hồ..."
                        )
                        bucket_str = format_15min_bucket(dt_disp) if dt_disp else "--:--~--:--"
                        valid_cnt = sum(
                            1 for e in events if e.routing_group == "valid" and not e.deleted
                        )
                        unid_list = [e for e in events if e.routing_group == "unidentified"]
                        suspect_cnt = sum(
                            1
                            for e in events
                            if e.routing_group == "valid" and e.needs_review and not e.deleted
                        )
                        elapsed_sec = max(1e-6, time.perf_counter() - proc_start_t)
                        proc_fps = processed_frames_cnt / elapsed_sec
                        progress_cb(
                            ProgressSnapshot(
                                frame_index=frame_idx,
                                total_frames=total_frames,
                                progress_pct=min(99.9, pct),
                                current_clock_str=clock_str,
                                current_bucket=bucket_str,
                                counted_total=valid_cnt,
                                suspect_count=suspect_cnt,
                                unidentified_count=len(unid_list),
                                excluded_count=len(excluded_events),
                                processing_fps=proc_fps,
                                slot_stats=dict(slot_stats),
                                recent_unidentified=list(unid_list),
                                preview_bgr=annotated_frame,
                                preview_boxes=preview_boxes,
                                preview_frame_size=(frame_w, frame_h),
                            )
                        )
            finally:
                prefetch.stop()

            # Flush remaining active tracks at end of video (each track counted at most once)
            for tid, trk in list(active_tracks.items()):
                if tid in counted_track_ids:
                    continue
                ev = self._finalize_track(
                    trk=trk,
                    arrows=arrows,
                    arrow_gates=arrow_gates,
                    scale_est=scale_est,
                    frame_w=frame_w,
                    frame_h=frame_h,
                    min_travel_px=min_travel_px,
                    crops_dir=crops_dir,
                    fallback_dt=clock.current_time(trk.last_seen_sec) or datetime.now(),
                    from_lost_or_stop=True,
                    video_stem=video_stem,
                    video_path=abs_video_path,
                    gate_polygons=gate_polygons,
                    approach_zones=approach_zones,
                    exit_zones=exit_zones,
                    strict_od_polygons=using_user_gates,
                )
                if ev is not None:
                    counted_track_ids.add(tid)
                    if (
                        _is_within_target_window(ev, trk.last_seen_frame)
                        and not is_duplicate_exit_event(ev, events)
                    ):
                        events.append(ev)
                        _record_slot_event(ev)

            # Post-occlusion Track Stitching sweep: stitch any lost Origin-X fragment with a <2.5s Exit-Y fragment
            if len(events) >= 2:
                prev_len = len(events)
                events = stitch_occluded_tracks(
                    events=events,
                    arrows=arrows,
                    frame_w=frame_w,
                    frame_h=frame_h,
                    max_gap_sec=2.5,
                    fps=fps,
                    gate_polygons=gate_polygons,
                )
                prev_valid_cnt = sum(1 for e in events if e.routing_group == "valid")
                # Strict Gate Spatio-Temporal Dedup (runs AFTER stitching, never flags parallel tracks)
                events = flag_suspected_duplicate_events(
                    events=events,
                    config=self.strict_gate_config,
                    fps=fps,
                )
                cur_valid_cnt = sum(1 for e in events if e.routing_group == "valid")
                if len(events) != prev_len or cur_valid_cnt != prev_valid_cnt:
                    slot_stats.clear()
                    for ev_s in events + excluded_events:
                        _record_slot_event(ev_s)

            _, _, self.last_uncertain_summary = summarize_uncertain_reasons(
                events, warn_rate=self.strict_gate_config.uncertain_warn_rate
            )
            if self.last_uncertain_summary:
                print(self.last_uncertain_summary)

            was_cancelled = bool(is_cancelled_cb is not None and is_cancelled_cb())
            self.last_was_cancelled = was_cancelled
            if eff_end is not None and frame_idx >= eff_start:
                final_pct = min(100.0, 100.0 * (frame_idx - eff_start + 1) / span_frames)
            elif total_frames > 0 and frame_idx >= 0:
                final_pct = min(100.0, 100.0 * (frame_idx + 1) / total_frames)
            else:
                final_pct = 0.0
            if not was_cancelled:
                final_pct = 100.0
            self.last_progress_pct = final_pct

            self.last_excluded_events = excluded_events
            self.last_slot_stats = slot_stats
            total_elapsed = max(1e-6, time.perf_counter() - proc_start_t)
            self.last_avg_fps = processed_frames_cnt / total_elapsed

            if progress_cb is not None:
                dt_disp = clock.current_time((frame_idx / fps) if frame_idx >= 0 else 0.0)
                clock_str = dt_disp.strftime("%m-%d-%Y %H:%M:%S") if dt_disp else "--"
                bucket_str = format_15min_bucket(dt_disp) if dt_disp else "--"
                valid_cnt = sum(
                    1 for e in events if e.routing_group == "valid" and not e.deleted
                )
                unid_list = [e for e in events if e.routing_group == "unidentified"]
                progress_cb(
                    ProgressSnapshot(
                        frame_index=max(0, frame_idx),
                        total_frames=total_frames,
                        progress_pct=final_pct,
                        current_clock_str=clock_str,
                        current_bucket=bucket_str,
                        counted_total=valid_cnt,
                        suspect_count=sum(
                            1
                            for e in events
                            if e.routing_group == "valid" and e.needs_review and not e.deleted
                        ),
                        unidentified_count=len(unid_list),
                        excluded_count=len(excluded_events),
                        processing_fps=self.last_avg_fps,
                        slot_stats=dict(slot_stats),
                        recent_unidentified=list(unid_list),
                        preview_bgr=None,
                    )
                )

            return events
        finally:
            cap.release()

    def _has_crossed_exit_gate(
        self,
        trk: _ActiveTrack,
        arrows: Sequence[ArrowPolyline],
        arrow_gates: Dict[int, ArrowGate],
        min_travel_px: float,
    ) -> bool:
        """Return True once track has sufficient history and genuinely reaches its Exit Gate.

        Prevents premature mid-intersection finalization on short turn arrows (e.g. `12: D->A`)
        when a vehicle from the same origin gate is actually driving straight (`11: D->B`).
        """
        if len(trk.points) < 6 or trk.cached_dir is None:
            return False
        if trk.cached_score > self.max_arrow_match_score:
            return False
        net_disp = math.hypot(
            trk.points[-1][0] - trk.points[0][0],
            trk.points[-1][1] - trk.points[0][1],
        )
        if net_disp < max(min_travel_px, 48.0):
            return False
        # Cleanly finalize once bottom-center has dwelled >= 3 frames inside a true Exit Gate != Origin
        if trk.exit_locked and trk.origin_locked and trk.exit_gate and trk.exit_gate != trk.origin_gate:
            return True
        gate = arrow_gates.get(trk.cached_dir)
        if gate is None:
            return False
        cur_pt = np.array(trk.points[-1], dtype=np.float64)
        prev_pt = np.array(trk.points[-3], dtype=np.float64)
        step_vec = cur_pt - prev_pt
        step_norm = float(np.linalg.norm(step_vec))
        if step_norm < 1e-3:
            return False
        if float(np.dot(step_vec / step_norm, gate.exit_tangent)) < 0.40:
            return False

        dist_exit = float(np.linalg.norm(cur_pt - gate.exit_pt))

        # When multiple arrows share this origin gate, ensure cur_pt is genuinely closest to THIS exit gate
        # and has separated cleanly from sibling directions before allowing early arrow-tip finalization.
        same_origin_count = 0
        if trk.origin_gate:
            for a in arrows:
                if normalize_gate_id(a.origin_gate) != trk.origin_gate:
                    continue
                same_origin_count += 1
                if a.direction_id == trk.cached_dir:
                    continue
                og_other = arrow_gates.get(a.direction_id)
                if og_other is not None:
                    d_other = float(np.linalg.norm(cur_pt - og_other.exit_pt))
                    if d_other < dist_exit * 1.15:
                        return False

        if dist_exit <= min(gate.gate_radius * 0.70, 55.0):
            if same_origin_count > 1 and trk.cached_margin < 0.08:
                return False
            return True

        # Only allow axis-projection trigger when single-branch origin AND tight lateral alignment
        if same_origin_count <= 1:
            axis = gate.exit_pt - gate.entry_pt
            axis_len2 = float(np.dot(axis, axis))
            if axis_len2 > 100.0:
                proj_t = float(np.dot(cur_pt - gate.entry_pt, axis) / axis_len2)
                perp_d = _point_to_segment_distance(cur_pt, gate.entry_pt, gate.exit_pt)
                if proj_t >= 0.94 and perp_d <= gate.gate_radius * 0.70:
                    return True
        return False

    def _finalize_track(
        self,
        trk: _ActiveTrack,
        arrows: List[ArrowPolyline],
        arrow_gates: Dict[int, ArrowGate],
        scale_est: PerspectiveCarScaleEstimator,
        frame_w: int,
        frame_h: int,
        min_travel_px: float,
        crops_dir: str,
        fallback_dt: datetime,
        from_lost_or_stop: bool = False,
        video_stem: str = "video",
        video_path: str = "",
        gate_polygons: Optional[Dict[str, List[Tuple[float, float]]]] = None,
        approach_zones: Optional[Dict[str, LegGateZone]] = None,
        exit_zones: Optional[Dict[str, LegGateZone]] = None,
        strict_od_polygons: bool = True,
    ) -> Optional[VehicleCountEvent]:
        """Validate displacement, run Stage-2 classification & strict Origin-Gate OD matching.

        Never silently drops meaningful moving tracks (>= 8 frames and >= 30px movement):
        unmatched/occluded tracks are routed directly into Group 3 (`unidentified`) with
        specific Vietnamese reasons for Spotlight manual review.
        """
        if len(trk.points) < 2:
            return None

        smoothed_pts = smooth_trajectory(trk.points)
        net_disp = math.hypot(
            smoothed_pts[-1][0] - smoothed_pts[0][0],
            smoothed_pts[-1][1] - smoothed_pts[0][1],
        )
        path_len = float(
            sum(
                math.hypot(
                    smoothed_pts[i][0] - smoothed_pts[i - 1][0],
                    smoothed_pts[i][1] - smoothed_pts[i - 1][1],
                )
                for i in range(1, len(smoothed_pts))
            )
        )
        effective_disp = max(net_disp, 0.8 * path_len)
        tracked_frames = len(trk.frame_history) if trk.frame_history else len(trk.points)

        # Reject truly stationary parked cars or tiny single-frame jitter
        if effective_disp < 30.0:
            return None
        short_partial_track = net_disp < min_travel_px
        if short_partial_track and not (from_lost_or_stop and tracked_frames >= 8 and effective_disp >= 30.0):
            return None

        # Stage-2 classification (dedicated `models/ktri_6class.pt` if present, else top-K geometric vote)
        if self._stage2_classifier is not None:
            vehicle_class, stage2_conf = self._stage2_classifier.classify_track(
                trk.top_crops, trk.class_votes, scale_est
            )
        else:
            vehicle_class = trk.class_votes.most_common(1)[0][0] if trk.class_votes else "F"
            stage2_conf = None

        avg_conf = float(np.mean(trk.confidences)) if trk.confidences else 0.0
        if stage2_conf is not None:
            avg_conf = 0.5 * avg_conf + 0.5 * stage2_conf

        locked_og = trk.origin_gate if trk.origin_locked else ""
        locked_xg = trk.exit_gate if trk.exit_locked else ""
        outcome = resolve_direction_with_od_gates(
            trajectory=smoothed_pts,
            arrows=arrows,
            frame_width=frame_w,
            frame_height=frame_h,
            locked_origin_gate=locked_og,
            locked_exit_gate=locked_xg,
            tracked_frames=tracked_frames,
            arrow_gates=arrow_gates,
            gate_polygons=gate_polygons,
            approach_zones=approach_zones,
            exit_zones=exit_zones,
            max_arrow_match_score=self.max_arrow_match_score,
            marginal_arrow_gap=self.marginal_arrow_gap,
        )
        best_dir = outcome.direction_id
        margin = outcome.same_origin_margin

        # Combine temporal majority direction vote ONLY among directions sharing the same locked origin gate
        if (
            not outcome.unique_od_matched
            and outcome.origin_gate
            and trk.dir_votes
            and margin < self.marginal_arrow_gap
        ):
            allowed_dids = {
                a.direction_id
                for a in arrows
                if normalize_gate_id(a.origin_gate) == outcome.origin_gate
            }
            scoped_votes = {d: w for d, w in trk.dir_votes.items() if d in allowed_dids}
            if scoped_votes:
                voted_dir = max(scoped_votes, key=scoped_votes.get)
                if voted_dir != best_dir and scoped_votes[voted_dir] >= 2.0 * scoped_votes.get(best_dir, 0.0):
                    best_dir = voted_dir

        class_reliable = (
            avg_conf >= self.unidentified_conf_threshold and vehicle_class in VEHICLE_CLASSES
        )
        traj_matched = (not short_partial_track) and outcome.matched

        # Strict Gate verification using bottom-center (cx, y2) points & FPS-independent seconds
        if trk.frame_history:
            sg_pts = [
                (0.5 * (float(fh[1][0]) + float(fh[1][2])), float(fh[1][3]))
                for fh in trk.frame_history
            ]
            sg_ts = [
                (float(fh[3]) / 1000.0) if (len(fh) >= 4 and float(fh[3]) > 0.0) else (float(fh[0]) / 15.0)
                for fh in trk.frame_history
            ]
        else:
            sg_pts = list(trk.points)
            sg_ts = [i / 15.0 for i in range(len(sg_pts))]

        sg_dec = evaluate_strict_gate(
            bottom_points=sg_pts,
            timestamps_sec=sg_ts,
            templates=arrows,
            frame_w=frame_w,
            frame_h=frame_h,
            gate_polygons=gate_polygons,
            od_origin_gate=outcome.origin_gate or locked_og,
            od_exit_gate=outcome.exit_gate or locked_xg,
            od_direction_id=best_dir if traj_matched else None,
            config=self.strict_gate_config,
            strict_od_polygons=strict_od_polygons,
        )

        # In OD-primary mode, if Strict Gate confirms both Origin & Exit gates and matcher cross-check passes,
        # trust the OD decision even if legacy polyline outcome had a minor quirk.
        if sg_dec.accepted and sg_dec.direction_id and not short_partial_track:
            traj_matched = True
            best_dir = sg_dec.direction_id

        reasons: List[str] = []
        if not class_reliable or not traj_matched or not sg_dec.accepted:
            routing_group = "unidentified"
            if not class_reliable:
                if vehicle_class not in VEHICLE_CLASSES:
                    reasons.append("Chưa rõ loại xe")
                else:
                    reasons.append(
                        f"Độ tin cậy thấp ({avg_conf:.2f} < {self.unidentified_conf_threshold:.2f})"
                    )
            if short_partial_track:
                reasons.append("Mất dấu giữa ngã tư")
            if not sg_dec.accepted and sg_dec.reasons:
                for r in sg_dec.reasons:
                    if r not in reasons:
                        reasons.append(r)
                if sg_dec.suggested_direction:
                    best_dir = sg_dec.suggested_direction
            elif not traj_matched:
                reasons.append(outcome.unmatched_reason or "Không khớp cổng ra")
            needs_review = False  # Routed to Unidentified Manual Review Notes / Round-2, NOT Excel sheet
            if self.strict_gate_config.debug_save_uncertain:
                dbg_frame = trk.best_frame_bgr if trk.best_frame_bgr is not None else trk.fallback_frame_bgr
                save_uncertain_debug_image(
                    frame_bgr=dbg_frame,
                    track_id=trk.track_id,
                    frame_idx=trk.best_frame_idx or trk.last_seen_frame,
                    bottom_points=sg_pts,
                    templates=arrows,
                    candidate_scores=sg_dec.candidate_scores,
                    reasons=reasons,
                    debug_dir=self.strict_gate_config.debug_dir,
                )
        else:
            routing_group = "valid"
            if sg_dec.direction_id:
                best_dir = sg_dec.direction_id
            if avg_conf < self.suspect_conf_threshold:
                reasons.append(
                    f"Độ tin cậy thấp ({avg_conf:.2f} < {self.suspect_conf_threshold:.2f})"
                )
            if not outcome.unique_od_matched and outcome.ambiguous_same_origin:
                reasons.append(
                    f"Quỹ đạo phân nhánh gần nhau trong cổng {outcome.origin_gate} (margin={margin:.3f})"
                )
            needs_review = len(reasons) > 0

        ev_dt = trk.best_timestamp or fallback_dt
        bucket_lbl = format_15min_bucket(ev_dt)

        if trk.best_frame_bgr is not None:
            chosen_crop_bgr = trk.best_frame_bgr
            chosen_bbox = trk.best_bbox
            chosen_frame_idx = trk.best_frame_idx
            chosen_pos_msec = trk.best_pos_msec
        elif trk.fallback_frame_bgr is not None:
            chosen_crop_bgr = trk.fallback_frame_bgr
            chosen_bbox = trk.fallback_bbox
            chosen_frame_idx = trk.fallback_frame_idx
            chosen_pos_msec = trk.fallback_pos_msec
        else:
            chosen_crop_bgr = None
            chosen_bbox = trk.best_bbox
            chosen_frame_idx = trk.last_seen_frame
            chosen_pos_msec = 0.0

        crop_path: Optional[str] = None
        if chosen_crop_bgr is not None:
            crop_path = self._save_padded_crop(
                frame_bgr=chosen_crop_bgr,
                bbox=chosen_bbox,
                track_id=trk.track_id,
                crops_dir=crops_dir,
                pad=15,
                video_stem=video_stem,
                time_slot=bucket_lbl,
                best_frame_idx=chosen_frame_idx,
            )

        return VehicleCountEvent(
            track_id=trk.track_id,
            direction_id=best_dir if traj_matched else 0,
            vehicle_class=vehicle_class if class_reliable else "?",
            confidence=avg_conf,
            direction_margin=margin,
            timestamp=ev_dt,
            bucket_label=bucket_lbl,
            frame_index=chosen_frame_idx,
            bbox=chosen_bbox,
            trajectory=list(smoothed_pts),
            needs_review=needs_review,
            review_reasons=reasons,
            crop_path=crop_path,
            deleted=False,
            reviewed=(not needs_review and routing_group == "valid"),
            routing_group=routing_group,
            video_sec=trk.last_seen_sec,
            suggested_class=vehicle_class,
            suggested_direction=best_dir,
            start_frame=trk.first_seen_frame,
            end_frame=trk.last_seen_frame,
            best_frame_index=chosen_frame_idx,
            best_pos_msec=chosen_pos_msec,
            video_path=video_path,
            frame_history=list(trk.frame_history),
        )

    @staticmethod
    def _save_padded_crop(
        frame_bgr: np.ndarray,
        bbox: Tuple[int, int, int, int],
        track_id: int,
        crops_dir: str,
        pad: int = 15,
        video_stem: str = "video",
        time_slot: str = "slot",
        best_frame_idx: int = 0,
        uid: Optional[str] = None,
    ) -> Optional[str]:
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        # `frame_bgr` is already the pre-sliced padded crop when stored in `_ActiveTrack`
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        if w <= (x2 - x1 + 2 * pad + 8) and h <= (y2 - y1 + 2 * pad + 8):
            crop = frame_bgr
        else:
            cx1 = max(0, x1 - pad)
            cy1 = max(0, y1 - pad)
            cx2 = min(w, x2 + pad)
            cy2 = min(h, y2 + pad)
            if cx2 <= cx1 or cy2 <= cy1:
                return None
            crop = frame_bgr[cy1:cy2, cx1:cx2]

        os.makedirs(crops_dir, exist_ok=True)
        stem_safe = _sanitize_filename_token(video_stem, "video")
        slot_safe = _sanitize_filename_token(time_slot, "slot")
        uid_tok = _sanitize_filename_token(uid, "") if uid else uuid.uuid4().hex[:8]
        if not uid_tok:
            uid_tok = uuid.uuid4().hex[:8]
        fname = f"{stem_safe}_{slot_safe}_{int(best_frame_idx)}_t{int(track_id)}_{uid_tok}.jpg"
        out_path = os.path.join(crops_dir, fname)
        if save_image_unicode(out_path, crop):
            return out_path
        return None


def export_unidentified_report(
    events: Sequence[VehicleCountEvent],
    output_path: str,
) -> str:
    """Export Group 3 (Unidentified) vehicles + cropped thumbnails to HTML or CSV."""
    import base64
    import csv
    import html

    unidentified = [ev for ev in events if ev.routing_group == "unidentified"]
    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if output_path.lower().endswith(".csv"):
        with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Track ID",
                "OCR Timestamp",
                "Time Slot",
                "Frame",
                "Video Sec",
                "Suggested Class",
                "Suggested Direction",
                "Confidence",
                "Reasons",
                "Crop Path",
            ])
            for ev in unidentified:
                writer.writerow([
                    ev.track_id,
                    ev.timestamp.strftime("%m-%d-%Y %H:%M:%S"),
                    ev.bucket_label,
                    ev.frame_index,
                    f"{ev.video_sec:.2f}",
                    ev.suggested_class or "?",
                    ev.suggested_direction or "?",
                    f"{ev.confidence:.2f}",
                    "; ".join(ev.review_reasons),
                    ev.crop_path or "",
                ])
        return output_path

    # Self-contained HTML visual review report with inline thumbnail images
    rows_html: List[str] = []
    for ev in unidentified:
        thumb_html = "<span>No crop</span>"
        if ev.crop_path and os.path.isfile(ev.crop_path):
            with open(ev.crop_path, "rb") as img_f:
                b64 = base64.b64encode(img_f.read()).decode("ascii")
            thumb_html = f'<img src="data:image/jpeg;base64,{b64}" style="max-width:160px;max-height:110px;border-radius:4px;" />'
        s_cls = html.escape(str(ev.suggested_class or "?").lower())
        s_dir = html.escape(str(ev.suggested_direction or "?"))
        reasons = html.escape("; ".join(ev.review_reasons))
        rows_html.append(
            f"<tr>"
            f"<td>{thumb_html}</td>"
            f"<td>#{ev.track_id}</td>"
            f"<td>{html.escape(ev.timestamp.strftime('%m-%d-%Y %H:%M:%S'))}<br><small>{html.escape(ev.bucket_label)}</small></td>"
            f"<td>#{ev.frame_index} ({ev.video_sec:.1f}s)</td>"
            f"<td><b>{s_cls},{s_dir}</b> (conf {ev.confidence:.2f})</td>"
            f"<td>{reasons}</td>"
            f"</tr>"
        )

    doc = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>KTRI Unidentified Vehicles Review</title>"
        "<style>body{font-family:Segoe UI,Arial,sans-serif;background:#0f172a;color:#f8fafc;padding:20px;}"
        "table{width:100%;border-collapse:collapse;background:#1e293b;}"
        "th,td{border:1px solid #334155;padding:8px 10px;text-align:left;vertical-align:middle;}"
        "th{background:#0f172a;color:#fbbf24;}</style></head><body>"
        f"<h2>KTRI Manual Review Report — Unidentified Vehicles ({len(unidentified)})</h2>"
        "<p>These Group 3 vehicles were excluded from automated .xls export for manual verification.</p>"
        "<table><thead><tr><th>Thumbnail</th><th>Track</th><th>OCR Time</th><th>Frame</th>"
        "<th>Suggested</th><th>Reason</th></tr></thead><tbody>"
        + "".join(rows_html)
        + "</tbody></table></body></html>"
    )
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(doc)
    return output_path


def parse_hhmmss(text: str) -> Optional[Tuple[int, int, int]]:
    """Parse 'HH:MM:SS' or 'HH:MM' into (hour, minute, second), returning None if invalid."""
    raw = text.strip()
    if not raw:
        return None
    parts = raw.split(":")
    if len(parts) not in (2, 3):
        return None
    try:
        hh = int(parts[0])
        mm = int(parts[1])
        ss = int(parts[2]) if len(parts) == 3 else 0
    except ValueError:
        return None
    if 0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59:
        return (hh, mm, ss)
    return None


def scan_video_time_slots(
    video_path: str,
    sample_interval_sec: float = 30.0,
    clock_reader: Optional[ClockOCRReader] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    is_cancelled_cb: Optional[Callable[[], bool]] = None,
) -> List[VideoTimeSlot]:
    """Fast-scan a CCTV video using OCR Clock ROI + Monotonic Filter to index all 15-min KTRI slots."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Không thể mở video để quét khung giờ: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0.0 or not math.isfinite(fps):
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            return []

        step_frames = max(1, int(round(sample_interval_sec * fps)))
        # Ensure at least a handful of samples on shorter test clips
        if total_frames < step_frames * 3:
            step_frames = max(1, total_frames // 5)

        sample_indices: List[int] = list(range(0, total_frames, step_frames))
        if sample_indices[-1] != total_frames - 1:
            sample_indices.append(total_frames - 1)

        clock = clock_reader or ClockOCRReader()
        clock.reset()

        anchors: List[Tuple[int, datetime]] = []
        total_samples = len(sample_indices)
        for s_idx, f_idx in enumerate(sample_indices):
            if is_cancelled_cb is not None and is_cancelled_cb():
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, frame = cap.read()
            if ok and frame is not None:
                res = clock.sample(f_idx / fps, frame)
                if res.validated_dt is not None:
                    anchors.append((f_idx, res.validated_dt))
            if progress_cb is not None:
                progress_cb(s_idx + 1, total_samples)

        if not anchors:
            return []

        # Estimate start/end datetime of the full video using earliest & latest monotonic anchors
        first_f, first_dt = anchors[0]
        last_f, last_dt = anchors[-1]
        video_start_dt = first_dt - timedelta(seconds=first_f / fps)
        video_end_dt = last_dt + timedelta(seconds=(total_frames - 1 - last_f) / fps)

        def _dt_to_frame(target_dt: datetime) -> int:
            # Interpolate using nearest surrounding anchors for best drift accuracy
            best_f, best_dt = min(anchors, key=lambda a: abs((a[1] - target_dt).total_seconds()))
            est = best_f + int(round((target_dt - best_dt).total_seconds() * fps))
            return max(0, min(total_frames - 1, est))

        # Walk 15-minute KTRI buckets from floor(video_start_dt, 15m) through video_end_dt
        cur_bucket_start = video_start_dt.replace(
            minute=(video_start_dt.minute // 15) * 15,
            second=0,
            microsecond=0,
        )
        slots: List[VideoTimeSlot] = []
        seen_labels: set[str] = set()
        while cur_bucket_start <= video_end_dt:
            cur_bucket_end = cur_bucket_start + timedelta(minutes=15)
            seg_start_dt = max(video_start_dt, cur_bucket_start)
            seg_end_dt = min(video_end_dt, cur_bucket_end - timedelta(seconds=1))
            if seg_end_dt >= seg_start_dt:
                sf = _dt_to_frame(seg_start_dt)
                ef = _dt_to_frame(seg_end_dt)
                if ef < sf:
                    ef = sf
                lbl = format_15min_bucket(cur_bucket_start)
                if lbl not in seen_labels:
                    seen_labels.add(lbl)
                    slots.append(
                        VideoTimeSlot(
                            slot_label=lbl,
                            start_frame=sf,
                            end_frame=ef,
                            start_ocr_time=seg_start_dt.strftime("%H:%M:%S"),
                            end_ocr_time=seg_end_dt.strftime("%H:%M:%S"),
                        )
                    )
            cur_bucket_start = cur_bucket_end

        return slots
    finally:
        cap.release()
