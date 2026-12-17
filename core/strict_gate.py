"""Strict Gate Decision & Spatio-Temporal Dedup Engine for KTRI Traffic Counter AI.

Enforces conservative auto-approval:
- Only auto-accepts a vehicle direction when all enabled Strict Gate rules pass.
- Any violation (short/mid-spawn trajectory, insufficient dwell seconds, uncrossed
  decision zone, low template margin, OD/template conflict, or suspected ID-switch
  duplicate) routes the vehicle to `"uncertain"` (`routing_group = "unidentified"`)
  with explicit Vietnamese reasons and full candidate score breakdown for Round-2 Review.
- Every rule has an independent boolean enable flag in `StrictGateConfig`.
"""

from __future__ import annotations

import math
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.direction_matcher import (
    DirectionMatcherConfig,
    DirectionMatchResult,
    match_direction_weighted,
    smooth_bottom_points,
    template_polyline_length,
    trajectory_polyline_length,
)
from core.models import ArrowPolyline, VehicleCountEvent, normalize_gate_id


@dataclass
class StrictGateConfig:
    """Configurable thresholds and per-rule feature flags for Strict Gate."""

    # Per-rule toggle flags
    enable_dwell_check: bool = True
    require_both_od_gates: bool = True
    enable_decision_zone_check: bool = True
    enable_matcher_agreement: bool = True
    enable_cosine_filter: bool = True
    enable_min_length_check: bool = True
    enable_dedup_check: bool = True

    # A. Direction confirmation thresholds
    min_dwell_sec: float = 0.15  # Dwell time in SECONDS (FPS-independent)
    shared_origin_min_cos: float = 0.85  # Cosine filter for non-turning shared-origin directions
    turn_arrow_angle_deg: float = 28.0  # Arrows curving > this angle are turning arrows (exempt from chord cosine veto)

    # B. Spatio-temporal dedup thresholds (non-overlapping tracks only)
    dedup_time_sec: float = 0.80
    dedup_dist_ratio: float = 0.50

    # C. Entry / minimum trajectory length thresholds
    min_len_ratio: float = 0.50  # Min track length = min_len_ratio * candidate template length
    entry_start_ratio: float = 0.65  # Max start distance from template tail as ratio of template length (min 90px)
    entry_start_min_px: float = 90.0

    # D. Matcher sub-config
    matcher: DirectionMatcherConfig = field(default_factory=DirectionMatcherConfig)

    # E. Review volume alert & Debug visualization
    uncertain_warn_rate: float = 0.25
    debug_save_uncertain: bool = False
    debug_dir: str = "debug"


@dataclass
class StrictGateDecision:
    """Outcome returned by `evaluate_strict_gate`."""

    accepted: bool
    direction_id: Optional[int]
    suggested_direction: Optional[int]
    reasons: List[str] = field(default_factory=list)
    candidate_scores: Dict[int, float] = field(default_factory=dict)
    margin_ratio: float = 0.0
    origin_gate: str = ""
    exit_gate: str = ""


def _segments_intersect(
    p1: np.ndarray, p2: np.ndarray, q1: np.ndarray, q2: np.ndarray
) -> bool:
    """Return True if 2D finite segments `p1-p2` and `q1-q2` intersect."""
    def _orient(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    def _on_seg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
        return (
            min(a[0], b[0]) - 1e-6 <= c[0] <= max(a[0], b[0]) + 1e-6
            and min(a[1], b[1]) - 1e-6 <= c[1] <= max(a[1], b[1]) + 1e-6
        )

    o1 = _orient(p1, p2, q1)
    o2 = _orient(p1, p2, q2)
    o3 = _orient(q1, q2, p1)
    o4 = _orient(q1, q2, p2)

    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True
    if abs(o1) <= 1e-6 and _on_seg(p1, p2, q1):
        return True
    if abs(o2) <= 1e-6 and _on_seg(p1, p2, q2):
        return True
    if abs(o3) <= 1e-6 and _on_seg(q1, q2, p1):
        return True
    if abs(o4) <= 1e-6 and _on_seg(q1, q2, p2):
        return True
    return False


def trajectory_crosses_decision_zone(
    points: Sequence[Tuple[float, float]],
    decision_zone: np.ndarray,
) -> bool:
    """Return True if trajectory crosses a 2-pt Decision Line or enters a >=3-pt Decision Polygon."""
    if len(points) < 2 or decision_zone is None or len(decision_zone) < 2:
        return True  # Fallback: no decision zone configured

    pts = np.asarray(points, dtype=np.float64)
    dz = np.asarray(decision_zone, dtype=np.float64)

    if len(dz) == 2:
        # Line segment crossing check
        for i in range(len(pts) - 1):
            if _segments_intersect(pts[i], pts[i + 1], dz[0], dz[1]):
                return True
        return False

    # Polygon containment or edge crossing check
    contour = dz.astype(np.float32).reshape(-1, 1, 2)
    for pt in pts:
        if cv2.pointPolygonTest(contour, (float(pt[0]), float(pt[1])), False) >= 0:
            return True
    for i in range(len(pts) - 1):
        for j in range(len(dz)):
            if _segments_intersect(pts[i], pts[i + 1], dz[j], dz[(j + 1) % len(dz)]):
                return True
    return False


def is_turning_template(
    arrow: ArrowPolyline,
    frame_w: int,
    frame_h: int,
    turn_angle_deg: float = 28.0,
) -> bool:
    """Return True if template polyline curves more than `turn_angle_deg` (exempt from chord cosine veto)."""
    pts = arrow.scaled_points(frame_w, frame_h).astype(np.float64)
    if len(pts) < 3:
        return False
    k = max(1, min(3, len(pts) // 3))
    v_start = pts[k] - pts[0]
    v_end = pts[-1] - pts[-1 - k]
    ns = float(np.linalg.norm(v_start))
    ne = float(np.linalg.norm(v_end))
    if ns < 1e-6 or ne < 1e-6:
        return False
    cos_v = max(-1.0, min(1.0, float(np.dot(v_start / ns, v_end / ne))))
    ang = math.degrees(math.acos(cos_v))
    return ang >= turn_angle_deg


def lookup_directions_by_od(
    origin_gate: str,
    exit_gate: str,
    templates: Sequence[ArrowPolyline],
) -> List[int]:
    """Look up all direction IDs in the 12-direction map matching `(origin_gate, exit_gate)`."""
    og = normalize_gate_id(origin_gate)
    xg = normalize_gate_id(exit_gate)
    if not og or not xg:
        return []
    return [
        int(a.direction_id)
        for a in templates
        if normalize_gate_id(a.origin_gate) == og and normalize_gate_id(a.exit_gate) == xg
    ]


def compute_first_last_zone_dwell(
    points: Sequence[Tuple[float, float]],
    timestamps_sec: Sequence[float],
    gate_polygons: Dict[str, List[Tuple[float, float]]],
    min_dwell_sec: float = 0.15,
) -> Tuple[str, str]:
    """Compute `(first_zone, last_zone)` using user-drawn gate polygons & bottom-center points.

    - `first_zone` (origin gate) requires continuous dwell >= `min_dwell_sec` (and >= 2 samples).
    - `last_zone` (exit gate != `first_zone`) confirms once dwell >= `min_dwell_sec` OR the track
      stays inside `g` for >= 2 consecutive samples up to the end of the track.
    - Distinguishes origin-only `(z, "")` from exit-only `("", z)` when only 1 gate is confirmed:
      if the track started outside all gates and ended inside `z`, returns `("", z)`.
    """
    if not points or not gate_polygons:
        return "", ""
    n = len(points)
    ts = list(timestamps_sec) if len(timestamps_sec) == n else [i / 15.0 for i in range(n)]

    contours: Dict[str, np.ndarray] = {}
    for g, poly in gate_polygons.items():
        if poly and len(poly) >= 3:
            contours[g] = np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)

    def _gate_at(pt: Tuple[float, float]) -> str:
        for g, cnt in contours.items():
            if cv2.pointPolygonTest(cnt, (float(pt[0]), float(pt[1])), False) >= 0:
                return g
        return ""

    # Collect contiguous runs inside each gate: (gate_id, start_idx, end_idx, dwell_dt, count)
    runs: List[Tuple[str, int, int, float, int]] = []
    cur_g = ""
    cur_i0 = 0
    cur_t0 = 0.0
    cur_count = 0

    for idx, (pt, t_sec) in enumerate(zip(points, ts)):
        g = _gate_at(pt)
        if g:
            if g == cur_g:
                cur_count += 1
                runs[-1] = (g, cur_i0, idx, float(t_sec) - cur_t0, cur_count)
            else:
                cur_g = g
                cur_i0 = idx
                cur_t0 = float(t_sec)
                cur_count = 1
                runs.append((g, idx, idx, 0.0, 1))
        else:
            cur_g = ""
            cur_count = 0

    if not runs:
        return "", ""

    req_dt = max(0.0, float(min_dwell_sec))
    confirmed: List[Tuple[str, int, int]] = []
    for g, i0, i1, dwell_dt, cnt in runs:
        dwell_ok = dwell_dt >= req_dt and (cnt >= 2 or req_dt <= 0.0)
        # Allow a clean terminal exit gate entry (>= 2 consecutive samples at end of track)
        # once a distinct origin has already been confirmed (handles 25-30 FPS early exit finalization).
        terminal_exit_ok = (
            bool(confirmed)
            and g != confirmed[0][0]
            and cnt >= 2
            and i1 >= n - 2
        )
        if dwell_ok or terminal_exit_ok:
            if not confirmed or confirmed[-1][0] != g:
                confirmed.append((g, i0, i1))
            else:
                confirmed[-1] = (g, confirmed[-1][1], i1)

    if not confirmed:
        return "", ""

    if len(confirmed) >= 2 and confirmed[-1][0] != confirmed[0][0]:
        return confirmed[0][0], confirmed[-1][0]

    # Single confirmed gate: distinguish exit-only (spawned outside gates, ended inside gate) vs origin-only
    only_g, i0, i1 = confirmed[0]
    if i0 > 0 and i1 >= n - 2 and i0 >= max(1, n // 3):
        return "", only_g
    return only_g, ""


def evaluate_strict_gate(
    bottom_points: Sequence[Tuple[float, float]],
    timestamps_sec: Sequence[float],
    templates: Sequence[ArrowPolyline],
    frame_w: int,
    frame_h: int,
    gate_polygons: Optional[Dict[str, List[Tuple[float, float]]]] = None,
    od_origin_gate: str = "",
    od_exit_gate: str = "",
    od_direction_id: Optional[int] = None,
    config: Optional[StrictGateConfig] = None,
    strict_od_polygons: bool = True,
) -> StrictGateDecision:
    """Evaluate all enabled Strict Gate rules on a finalized track trajectory.

    OD-Primary Rule:
    1. Determine `(origin_gate, exit_gate)` from user-drawn `gate_polygons` with dwell time.
    2. Require BOTH clear `origin_gate` (sufficient dwell) AND clear `exit_gate` -> look up
       direction from the 12-direction `(origin_gate, exit_gate)` map.
    3. Partial gates (only origin OR only exit) -> `"uncertain"` with explicit Vietnamese reason.
    4. `direction_matcher` acts as a cross-check: if OD direction differs from matcher's Top-1,
       route to `"uncertain"` with reason `"OD và quỹ đạo mâu thuẫn"`.
    """
    cfg = config or StrictGateConfig()
    if len(bottom_points) < 2 or not templates:
        return StrictGateDecision(
            accepted=False,
            direction_id=None,
            suggested_direction=od_direction_id,
            reasons=["Quỹ đạo cụt / sinh giữa đường"],
        )

    by_id: Dict[int, ArrowPolyline] = {int(a.direction_id): a for a in templates}
    origin_g = normalize_gate_id(od_origin_gate)
    exit_g = normalize_gate_id(od_exit_gate)
    has_user_gates = bool(gate_polygons)

    # Rule A1: First Zone -> Last Zone dwell time in SECONDS (FPS-independent) using user-drawn gates
    if cfg.enable_dwell_check and has_user_gates:
        fz, lz = compute_first_last_zone_dwell(
            bottom_points, timestamps_sec, gate_polygons or {}, min_dwell_sec=cfg.min_dwell_sec
        )
        if strict_od_polygons:
            origin_g = fz
            exit_g = lz
        else:
            if fz:
                origin_g = fz
            if lz:
                exit_g = lz

    # Scope candidate templates to origin_g if known (for direction_matcher cross-check)
    if origin_g:
        scoped_ids = [
            int(a.direction_id) for a in templates if normalize_gate_id(a.origin_gate) == origin_g
        ]
    else:
        scoped_ids = [int(a.direction_id) for a in templates]

    match_res: DirectionMatchResult = match_direction_weighted(
        raw_bottom_points=bottom_points,
        templates=templates,
        frame_w=frame_w,
        frame_h=frame_h,
        config=cfg.matcher,
        allowed_direction_ids=scoped_ids if scoped_ids else None,
    )

    reasons: List[str] = []

    # Rule A0: OD-Primary Gate Check (require BOTH origin_gate and exit_gate when user gates are active
    # or when caller did not supply a legacy gate-less od_direction_id)
    enforce_od_pair = cfg.require_both_od_gates and (
        has_user_gates or bool(exit_g) or (od_direction_id is None)
    )
    od_lookup_dir: Optional[int] = None

    if enforce_od_pair:
        if origin_g and not exit_g:
            reasons.append("Chỉ có cổng vào — thiếu cổng ra")
        elif exit_g and not origin_g:
            reasons.append("Chỉ có cổng ra — thiếu cổng vào")
        elif not origin_g and not exit_g:
            reasons.append("Thiếu cả cổng vào và cổng ra")
        else:
            od_cands = lookup_directions_by_od(origin_g, exit_g, templates)
            if len(od_cands) == 1:
                od_lookup_dir = od_cands[0]
            elif len(od_cands) > 1:
                # Multiple lanes share the exact same (origin_gate, exit_gate) -> disambiguate via matcher
                sub_match = match_direction_weighted(
                    raw_bottom_points=bottom_points,
                    templates=templates,
                    frame_w=frame_w,
                    frame_h=frame_h,
                    config=cfg.matcher,
                    allowed_direction_ids=od_cands,
                )
                if sub_match.direction_id is not None:
                    od_lookup_dir = sub_match.direction_id
                else:
                    reasons.append(sub_match.reason or "Không đủ độ tách giữa các hướng chung cặp cổng OD")
            else:
                reasons.append(f"Cặp cổng OD ({origin_g}->{exit_g}) không có trong bảng 12 hướng")

    cand_dir = od_lookup_dir or match_res.top1_id or od_direction_id
    cand_arr = by_id.get(int(cand_dir)) if cand_dir is not None else None

    # Rule C: Entry zone from template start + Minimum trajectory length = min_len_ratio * template_len
    if cfg.enable_min_length_check and cand_arr is not None:
        tpl_len = template_polyline_length(cand_arr, frame_w, frame_h)
        trk_len = trajectory_polyline_length(bottom_points)
        min_req_len = max(20.0, cfg.min_len_ratio * tpl_len)
        if trk_len < min_req_len:
            reasons.append("Quỹ đạo cụt / sinh giữa đường")
        elif not origin_g and not enforce_od_pair:
            # No dwell-confirmed origin gate -> verify start lies near candidate template's entry tail
            tpl_pts = cand_arr.scaled_points(frame_w, frame_h).astype(np.float64)
            start_pt = np.asarray(bottom_points[0], dtype=np.float64)
            d_start = float(np.linalg.norm(start_pt - tpl_pts[0]))
            max_entry_d = max(cfg.entry_start_min_px, cfg.entry_start_ratio * tpl_len)
            if d_start > max_entry_d:
                reasons.append("Quỹ đạo cụt / sinh giữa đường")

    # Rule A2: Direction matcher cross-check
    if cfg.enable_matcher_agreement:
        if od_lookup_dir is not None:
            # OD-primary mode: direction_matcher acts strictly as a cross-check against OD direction
            if match_res.top1_id is not None and int(match_res.top1_id) != int(od_lookup_dir):
                reasons.append("OD và quỹ đạo mâu thuẫn")
        elif not enforce_od_pair:
            # Legacy fallback when gate_polygons is not provided
            if match_res.direction_id is None:
                reasons.append(match_res.reason or "Không đủ độ tách giữa các hướng ứng viên")
            elif od_direction_id is not None and od_direction_id > 0 and match_res.direction_id != od_direction_id:
                reasons.append("OD và quỹ đạo mâu thuẫn")

    # Rule A3: Decision Zone check (fallback cleanly when preset has no decision_zone)
    if cfg.enable_decision_zone_check and cand_arr is not None:
        dz = cand_arr.scaled_decision_zone(frame_w, frame_h)
        if len(dz) >= 2 and not trajectory_crosses_decision_zone(bottom_points, dz):
            reasons.append(f"Chưa đi qua Decision Zone của H{cand_arr.direction_id}")

    # Rule A4: Strict cosine filter ONLY for non-turning shared-origin arrows (never veto turning arrows!)
    if (
        cfg.enable_cosine_filter
        and cand_arr is not None
        and len(scoped_ids) >= 2
        and not is_turning_template(cand_arr, frame_w, frame_h, cfg.turn_arrow_angle_deg)
        and od_lookup_dir is None
    ):
        smoothed = smooth_bottom_points(bottom_points, window=cfg.matcher.smooth_window)
        start_idx = len(smoothed) // 3 if len(smoothed) >= 6 else 0
        tv = smoothed[-1] - smoothed[start_idx]
        tpl_pts = cand_arr.scaled_points(frame_w, frame_h).astype(np.float64)
        av = tpl_pts[-1] - tpl_pts[0]
        tn = float(np.linalg.norm(tv))
        an = float(np.linalg.norm(av))
        if tn > 1e-6 and an > 1e-6:
            cos_sim = float(np.dot(tv / tn, av / an))
            if cos_sim < cfg.shared_origin_min_cos:
                reasons.append(
                    f"Lệch góc cosine nhóm chung cổng ({cos_sim:.2f} < {cfg.shared_origin_min_cos:.2f})"
                )

    if reasons:
        uniq_reasons = list(dict.fromkeys(reasons))
        return StrictGateDecision(
            accepted=False,
            direction_id=None,
            suggested_direction=cand_dir,
            reasons=uniq_reasons,
            candidate_scores=dict(match_res.candidate_scores),
            margin_ratio=match_res.margin_ratio,
            origin_gate=origin_g,
            exit_gate=exit_g,
        )

    final_dir = (
        od_lookup_dir
        if od_lookup_dir is not None
        else (match_res.direction_id if match_res.direction_id is not None else od_direction_id)
    )
    if final_dir is None or final_dir <= 0:
        return StrictGateDecision(
            accepted=False,
            direction_id=None,
            suggested_direction=cand_dir,
            reasons=["Không xác định được hướng ứng viên"],
            candidate_scores=dict(match_res.candidate_scores),
            margin_ratio=match_res.margin_ratio,
            origin_gate=origin_g,
            exit_gate=exit_g,
        )

    return StrictGateDecision(
        accepted=True,
        direction_id=int(final_dir),
        suggested_direction=int(final_dir),
        reasons=[],
        candidate_scores=dict(match_res.candidate_scores),
        margin_ratio=match_res.margin_ratio,
        origin_gate=origin_g,
        exit_gate=exit_g,
    )


def _event_time_span_sec(ev: VehicleCountEvent, fps: float = 15.0) -> Tuple[float, float]:
    """Return `(start_sec, end_sec)` of a VehicleCountEvent."""
    if ev.frame_history and len(ev.frame_history[0]) >= 4:
        t0 = float(ev.frame_history[0][3]) / 1000.0
        t1 = float(ev.frame_history[-1][3]) / 1000.0
        if t1 >= t0 and t1 > 0.0:
            return t0, t1
    safe_fps = fps if fps > 0.0 else 15.0
    t_end = float(ev.video_sec)
    if ev.start_frame > 0 and ev.end_frame >= ev.start_frame:
        dur = (ev.end_frame - ev.start_frame) / safe_fps
        return max(0.0, t_end - dur), t_end
    return max(0.0, t_end - 0.5), t_end


def _event_start_end_points(ev: VehicleCountEvent) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    if ev.trajectory and len(ev.trajectory) >= 2:
        return (
            (float(ev.trajectory[0][0]), float(ev.trajectory[0][1])),
            (float(ev.trajectory[-1][0]), float(ev.trajectory[-1][1])),
        )
    cx = 0.5 * (float(ev.bbox[0]) + float(ev.bbox[2]))
    y2 = float(ev.bbox[3])
    return (cx, y2), (cx, y2)


def flag_suspected_duplicate_events(
    events: Sequence[VehicleCountEvent],
    config: Optional[StrictGateConfig] = None,
    fps: float = 15.0,
) -> List[VehicleCountEvent]:
    """Post-stitching Spatio-Temporal Dedup: flag suspected ID-switch duplicates as `uncertain`.

    Rules (strictly enforced):
    - Only compares valid events with identical `direction_id` and `vehicle_class`.
    - Two tracks overlapping in time (`start_b < end_a`) are NEVER flagged (parallel/following cars!).
    - Only flags when Track B starts AFTER Track A ends (`0 <= start_b - end_a <= dedup_time_sec`)
      AND distance from Track A's end point to Track B's start point < `dedup_dist_ratio * avg_bbox_w`.
    - Flagged tracks are routed to `"unidentified"` (`uncertain`) with reason `"Nghi ngờ lặp xe"`
      instead of silently deleting them.
    """
    cfg = config or StrictGateConfig()
    ev_list = list(events)
    if not cfg.enable_dedup_check or len(ev_list) < 2:
        return ev_list

    spans = [_event_time_span_sec(ev, fps=fps) for ev in ev_list]
    endpoints = [_event_start_end_points(ev) for ev in ev_list]

    for j in range(len(ev_list)):
        ev_b = ev_list[j]
        if ev_b.deleted or ev_b.routing_group != "valid":
            continue
        start_b, _end_b = spans[j]
        pt_b_start, _ = endpoints[j]
        w_b = max(1.0, float(ev_b.bbox[2] - ev_b.bbox[0]))

        for i in range(len(ev_list)):
            if i == j:
                continue
            ev_a = ev_list[i]
            if ev_a.deleted or ev_a.routing_group != "valid":
                continue
            if ev_a.direction_id != ev_b.direction_id or ev_a.vehicle_class != ev_b.vehicle_class:
                continue
            if ev_a.video_path and ev_b.video_path and ev_a.video_path != ev_b.video_path:
                continue

            _start_a, end_a = spans[i]
            # CRITICAL: Two tracks existing simultaneously (overlapping in time) are NEVER duplicates!
            if start_b < end_a:
                continue
            dt = start_b - end_a
            if dt > cfg.dedup_time_sec:
                continue

            _, pt_a_end = endpoints[i]
            w_a = max(1.0, float(ev_a.bbox[2] - ev_a.bbox[0]))
            avg_w = 0.5 * (w_a + w_b)
            dist = math.hypot(pt_b_start[0] - pt_a_end[0], pt_b_start[1] - pt_a_end[1])
            if dist < cfg.dedup_dist_ratio * avg_w:
                ev_b.suggested_direction = ev_b.direction_id
                ev_b.suggested_class = ev_b.vehicle_class
                ev_b.routing_group = "unidentified"
                ev_b.direction_id = 0
                ev_b.needs_review = False
                if "Nghi ngờ lặp xe" not in ev_b.review_reasons:
                    ev_b.review_reasons.append("Nghi ngờ lặp xe")
                break

    return ev_list


def summarize_uncertain_reasons(
    events: Sequence[VehicleCountEvent],
    warn_rate: float = 0.25,
) -> Tuple[float, Counter, str]:
    """Return `(uncertain_rate, reason_counter, formatted_summary)` with auto-accepted & per-reason breakdown."""
    motor = [e for e in events if not e.deleted and e.routing_group != "excluded"]
    valid = [e for e in motor if e.routing_group == "valid"]
    unid = [e for e in motor if e.routing_group == "unidentified"]
    rate = (len(unid) / len(motor)) if motor else 0.0
    counts: Counter = Counter()
    for ev in unid:
        for r in (ev.review_reasons or ["Không rõ lý do"]):
            counts[str(r)] += 1
    lines = [
        f"[STRICT GATE] Tự chốt: {len(valid)}/{len(motor)} | Uncertain: {len(unid)}/{len(motor)} ({rate:.1%})"
    ]
    for r, c in counts.most_common():
        lines.append(f"  - {c:4d} | {r}")
    if rate > warn_rate and counts:
        top_reason, top_cnt = counts.most_common(1)[0]
        lines.append(
            f"[CANH BAO] Ty le uncertain ({rate:.1%}) vuot nguong {warn_rate:.0%}! "
            f"Ly do lon nhat: '{top_reason}' ({top_cnt} xe)."
        )
    return rate, counts, "\n".join(lines)


def save_uncertain_debug_image(
    frame_bgr: Optional[np.ndarray],
    track_id: int,
    frame_idx: int,
    bottom_points: Sequence[Tuple[float, float]],
    templates: Sequence[ArrowPolyline],
    candidate_scores: Dict[int, float],
    reasons: Sequence[str],
    debug_dir: str = "debug",
) -> Optional[str]:
    """Save annotated debug visualization (trajectory + top templates + scores + reasons) to `debug/`."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    Path(debug_dir).mkdir(parents=True, exist_ok=True)
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    # Draw top-3 candidate templates and their decision zones
    top_ids = [d for d, _ in sorted(candidate_scores.items(), key=lambda kv: kv[1])[:3]]
    palette = [(0, 255, 255), (255, 200, 0), (200, 150, 255)]
    for rank, did in enumerate(top_ids):
        arr = next((a for a in templates if int(a.direction_id) == did), None)
        if arr is None:
            continue
        col = palette[min(rank, len(palette) - 1)]
        pts = arr.scaled_points(w, h).astype(np.int32)
        if len(pts) >= 2:
            cv2.polylines(canvas, [pts], False, col, 2)
            cv2.putText(
                canvas,
                f"H{did}",
                tuple(pts[-1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                col,
                2,
            )
        dz = arr.scaled_decision_zone(w, h).astype(np.int32)
        if len(dz) >= 2:
            cv2.polylines(canvas, [dz], len(dz) >= 3, (0, 220, 140), 2)

    # Draw vehicle trajectory (Green Start -> Yellow Path -> Red End)
    if len(bottom_points) >= 2:
        t_pts = np.asarray(bottom_points, dtype=np.int32)
        cv2.polylines(canvas, [t_pts], False, (0, 255, 255), 3)
        cv2.circle(canvas, tuple(t_pts[0]), 6, (0, 255, 0), -1)
        cv2.circle(canvas, tuple(t_pts[-1]), 6, (0, 0, 255), -1)

    # Draw score & reason overlay banner
    score_str = " | ".join(
        f"H{d}:{s:.1f}" for d, s in sorted(candidate_scores.items(), key=lambda kv: kv[1])[:4]
    )
    reason_str = "; ".join(reasons) if reasons else "uncertain"
    cv2.rectangle(canvas, (8, 8), (min(w - 8, 920), 84), (15, 23, 42), -1)
    cv2.putText(
        canvas,
        f"Track #{track_id} (f={frame_idx}) | {score_str}",
        (16, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (56, 189, 248),
        2,
    )
    cv2.putText(
        canvas,
        f"Reason: {reason_str[:110]}",
        (16, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (80, 200, 255),
        1,
    )
    out_path = os.path.join(debug_dir, f"uncertain_t{int(track_id)}_f{int(frame_idx)}.jpg")
    ok, buf = cv2.imencode(".jpg", canvas)
    if ok:
        buf.tofile(out_path)
        return out_path
    return None
