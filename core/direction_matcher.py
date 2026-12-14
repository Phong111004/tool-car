"""Weighted Trajectory-to-Template Direction Matcher (no track resampling, no Homography).

Matches a vehicle's bottom-center `(cx, y2)` trajectory against the 12 calibrated KTRI
arrow polylines (`direction_templates`) using tail-weighted point-to-segment distance
plus local heading alignment, enforcing a relative margin lock `(s2 - s1) / s2 >= margin`
and maximum distance threshold.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from core.models import ArrowPolyline


@dataclass
class DirectionMatcherConfig:
    """All tunable thresholds for `core.direction_matcher`."""

    smooth_window: int = 3
    margin_ratio: float = 0.15
    max_distance_px: Optional[float] = None
    max_distance_diag_ratio: float = 0.085
    tail_weight_min: float = 0.20
    tail_weight_power: float = 1.60
    heading_penalty_px: float = 42.0
    reverse_penalty_px: float = 220.0
    extend_downstream_diag_ratio: float = 0.24


@dataclass
class DirectionMatchResult:
    """Structured result of weighted template matching."""

    direction_id: Optional[int]
    top1_id: Optional[int]
    top1_score: float
    top2_id: Optional[int]
    top2_score: float
    margin_ratio: float
    candidate_scores: Dict[int, float] = field(default_factory=dict)
    reason: str = ""


def smooth_bottom_points(
    points: Sequence[Tuple[float, float]],
    window: int = 3,
) -> np.ndarray:
    """Apply light moving-average smoothing to `(cx, y2)` points without resampling count."""
    n = len(points)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)
    arr = np.asarray(points, dtype=np.float64).reshape(n, 2)
    if n <= 2 or window <= 1:
        return arr.copy()

    half = max(1, window // 2)
    out = arr.copy()
    for i in range(1, n - 1):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = arr[lo:hi].mean(axis=0)
    return out


def _extend_template_downstream(
    tpl: np.ndarray,
    frame_w: int,
    frame_h: int,
    ext_ratio: float,
) -> np.ndarray:
    """Optionally extend only the downstream tip of a short KTRI guide arrow."""
    if len(tpl) < 2 or ext_ratio <= 0.0:
        return tpl
    diag = max(1.0, math.hypot(frame_w, frame_h))
    ext_len = ext_ratio * diag
    v = tpl[-1] - tpl[max(0, len(tpl) - 3)]
    vn = float(np.linalg.norm(v))
    if vn < 1e-6:
        return tpl
    u = v / vn
    steps = 4
    extra = []
    for k in range(1, steps + 1):
        pt = tpl[-1] + u * (ext_len * k / steps)
        pt[0] = float(np.clip(pt[0], 0.0, float(frame_w)))
        pt[1] = float(np.clip(pt[1], 0.0, float(frame_h)))
        extra.append(pt)
    return np.vstack([tpl, np.asarray(extra, dtype=np.float64)])


def _nearest_segment_distance_and_tangent(
    pt: np.ndarray,
    poly: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Return `(min_perp_dist_px, unit_tangent_of_nearest_segment)` for point `pt` against `poly`."""
    best_d = 1e18
    best_u = np.array([1.0, 0.0], dtype=np.float64)
    for i in range(len(poly) - 1):
        a = poly[i]
        b = poly[i + 1]
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom <= 1e-9:
            d = float(np.linalg.norm(pt - a))
            u = best_u
        else:
            t = max(0.0, min(1.0, float(np.dot(pt - a, ab)) / denom))
            proj = a + t * ab
            d = float(np.linalg.norm(pt - proj))
            u = ab / math.sqrt(denom)
        if d < best_d:
            best_d = d
            best_u = u
    return best_d, best_u


def _local_unit_tangents(pts: np.ndarray) -> np.ndarray:
    """Compute local unit motion vectors along `pts` without altering point count."""
    n = len(pts)
    tangs = np.zeros((n, 2), dtype=np.float64)
    if n < 2:
        tangs[:, 0] = 1.0
        return tangs
    for i in range(n):
        if i == 0:
            v = pts[1] - pts[0]
        elif i == n - 1:
            v = pts[-1] - pts[-2]
        else:
            v = pts[i + 1] - pts[i - 1]
        vn = float(np.linalg.norm(v))
        if vn > 1e-6:
            tangs[i] = v / vn
        elif i > 0:
            tangs[i] = tangs[i - 1]
        else:
            tangs[i] = np.array([1.0, 0.0], dtype=np.float64)
    return tangs


def template_polyline_length(arrow: ArrowPolyline, frame_w: int, frame_h: int) -> float:
    """Return Euclidean polyline length (px) of `arrow` in target frame dimensions."""
    pts = arrow.scaled_points(frame_w, frame_h).astype(np.float64)
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def trajectory_polyline_length(points: Sequence[Tuple[float, float]]) -> float:
    """Return total Euclidean path length (px) of a trajectory."""
    if len(points) < 2:
        return 0.0
    arr = np.asarray(points, dtype=np.float64)
    return float(np.linalg.norm(np.diff(arr, axis=0), axis=1).sum())


def match_direction_weighted(
    raw_bottom_points: Sequence[Tuple[float, float]],
    templates: Sequence[ArrowPolyline],
    frame_w: int,
    frame_h: int,
    config: Optional[DirectionMatcherConfig] = None,
    allowed_direction_ids: Optional[Iterable[int]] = None,
) -> DirectionMatchResult:
    """Match bottom-center `(cx, y2)` trajectory to templates with tail-weighted distance & margin lock.

    - Does NOT resample the vehicle trajectory to fixed N points.
    - Emphasizes the later (post-split) portion of the trajectory via monotonically increasing weights.
    - Returns `direction_id=None` + full `candidate_scores` when `score_1 > max_distance`
      or `(score_2 - score_1) / score_2 < config.margin_ratio`.
    """
    cfg = config or DirectionMatcherConfig()
    if not templates or len(raw_bottom_points) < 2:
        return DirectionMatchResult(
            direction_id=None,
            top1_id=None,
            top1_score=1e9,
            top2_id=None,
            top2_score=1e9,
            margin_ratio=0.0,
            candidate_scores={},
            reason="Quỹ đạo quá ngắn để khớp mẫu hướng",
        )

    allowed_set = set(int(d) for d in allowed_direction_ids) if allowed_direction_ids is not None else None
    cands = [
        a for a in templates
        if (allowed_set is None or int(a.direction_id) in allowed_set)
        and len(a.points) >= 2
    ]
    if not cands:
        return DirectionMatchResult(
            direction_id=None,
            top1_id=None,
            top1_score=1e9,
            top2_id=None,
            top2_score=1e9,
            margin_ratio=0.0,
            candidate_scores={},
            reason="Không có mẫu hướng ứng viên phù hợp",
        )

    pts = smooth_bottom_points(raw_bottom_points, window=cfg.smooth_window)
    m = len(pts)
    tangs = _local_unit_tangents(pts)

    # Monotonically increasing weights toward the tail (post-split) of the trajectory
    if m == 1:
        weights = np.array([1.0], dtype=np.float64)
    else:
        frac = np.linspace(0.0, 1.0, m, dtype=np.float64)
        weights = cfg.tail_weight_min + (1.0 - cfg.tail_weight_min) * (frac ** cfg.tail_weight_power)
    w_sum = float(weights.sum())

    diag = max(1.0, math.hypot(frame_w, frame_h))
    max_dist = (
        float(cfg.max_distance_px)
        if cfg.max_distance_px is not None
        else float(cfg.max_distance_diag_ratio * diag)
    )

    scores: Dict[int, float] = {}
    for arr in cands:
        base_tpl = arr.scaled_points(frame_w, frame_h).astype(np.float64)
        tpl = _extend_template_downstream(
            base_tpl, frame_w, frame_h, cfg.extend_downstream_diag_ratio
        )
        weighted_cost = 0.0
        for i in range(m):
            d_perp, seg_u = _nearest_segment_distance_and_tangent(pts[i], tpl)
            cos_i = float(np.clip(np.dot(tangs[i], seg_u), -1.0, 1.0))
            h_pen = cfg.heading_penalty_px * (1.0 - cos_i)
            if cos_i < 0.0:
                h_pen += cfg.reverse_penalty_px * abs(cos_i)
            weighted_cost += float(weights[i]) * (d_perp + h_pen)
        scores[int(arr.direction_id)] = round(weighted_cost / max(1e-9, w_sum), 4)

    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    top1_id, top1_score = ranked[0]
    if len(ranked) >= 2:
        top2_id, top2_score = ranked[1]
        margin = (top2_score - top1_score) / max(1e-6, top2_score)
    else:
        top2_id, top2_score = None, 1e9
        margin = 1.0

    if top1_score > max_dist:
        return DirectionMatchResult(
            direction_id=None,
            top1_id=top1_id,
            top1_score=top1_score,
            top2_id=top2_id,
            top2_score=top2_score,
            margin_ratio=margin,
            candidate_scores=scores,
            reason=f"Khoảng cách quỹ đạo vượt ngưỡng ({top1_score:.1f}px > {max_dist:.1f}px)",
        )

    if len(ranked) >= 2 and margin < cfg.margin_ratio:
        return DirectionMatchResult(
            direction_id=None,
            top1_id=top1_id,
            top1_score=top1_score,
            top2_id=top2_id,
            top2_score=top2_score,
            margin_ratio=margin,
            candidate_scores=scores,
            reason=f"Biên độ tách hướng thấp H{top1_id}/H{top2_id} (margin={margin:.2f} < {cfg.margin_ratio:.2f})",
        )

    return DirectionMatchResult(
        direction_id=top1_id,
        top1_id=top1_id,
        top1_score=top1_score,
        top2_id=top2_id,
        top2_score=top2_score,
        margin_ratio=margin,
        candidate_scores=scores,
        reason="",
    )
