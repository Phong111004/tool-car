"""Comprehensive unit tests for `core.direction_matcher` and `core.strict_gate`.

Covers:
1. Shared-origin late split (Direction 4 vs 5): clear post-split -> accepted; ambiguous pre-split -> uncertain.
2. Early-cut / mid-spawn trajectory -> uncertain ("Quỹ đạo cụt / sinh giữa đường").
3. Noisy / far-off trajectory -> uncertain with candidate_scores breakdown.
4. Turning vehicles (e.g., curved Direction 3 / 11) -> NEVER vetoed by chord cosine filter.
5. Two following/parallel vehicles overlapping in time -> NEVER flagged as duplicate.
6. Single vehicle switching ID mid-road (non-overlapping, <= 0.8s, dist < 0.5*w) -> MUST be flagged "Nghi ngờ lặp xe".
7. Short trajectories of directions 7/8/9 (>= 0.5 * template length) -> NEVER falsely flagged as short/cut.
8. Decision Zone crossing check + legacy preset fallback + Debug image saving + per-rule feature flags.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest

from core.direction_matcher import (
    DirectionMatcherConfig,
    match_direction_weighted,
    template_polyline_length,
)
from core.models import ArrowPolyline, VehicleCountEvent
from core.strict_gate import (
    StrictGateConfig,
    compute_first_last_zone_dwell,
    evaluate_strict_gate,
    flag_suspected_duplicate_events,
    save_uncertain_debug_image,
    summarize_uncertain_reasons,
)


def _make_12_templates() -> list[ArrowPolyline]:
    w, h = 1920, 1080
    return [
        ArrowPolyline(1, [(474.0, 427.0), (592.0, 414.0), (711.0, 402.0)], w, h, origin_gate="A", exit_gate="D"),
        ArrowPolyline(2, [(468.0, 440.0), (560.0, 451.0), (651.0, 462.0)], w, h, origin_gate="A", exit_gate="C"),
        # Curved turning arrow 3 (A -> B, curves sharply downward-left)
        ArrowPolyline(3, [(420.0, 451.0), (410.0, 495.0), (355.0, 535.0), (260.0, 580.0)], w, h, origin_gate="A", exit_gate="B"),
        # Shared-origin B: 4 (B->A) and 5 (B->D) share early approach then diverge late
        ArrowPolyline(
            4,
            [(491.0, 667.0), (560.0, 628.0), (640.0, 580.0), (764.0, 508.0)],
            w,
            h,
            origin_gate="B",
            exit_gate="A",
            decision_zone=[(720.0, 470.0), (800.0, 540.0)],
        ),
        ArrowPolyline(
            5,
            [(505.0, 675.0), (575.0, 645.0), (690.0, 625.0), (860.0, 615.0)],
            w,
            h,
            origin_gate="B",
            exit_gate="D",
            decision_zone=[(820.0, 580.0), (870.0, 660.0)],
        ),
        ArrowPolyline(6, [(1148.0, 971.0), (1346.0, 866.0), (1544.0, 762.0)], w, h, origin_gate="B", exit_gate="C"),
        # Short templates on far-right leg C (7, 8, 9)
        ArrowPolyline(7, [(1713.0, 501.0), (1610.0, 523.0), (1506.0, 545.0)], w, h, origin_gate="C", exit_gate="B"),
        ArrowPolyline(8, [(1752.0, 488.0), (1640.0, 479.0), (1528.0, 470.0)], w, h, origin_gate="C", exit_gate="A"),
        ArrowPolyline(9, [(1815.0, 472.0), (1696.0, 438.0), (1577.0, 404.0)], w, h, origin_gate="C", exit_gate="D"),
        ArrowPolyline(10, [(1290.0, 422.0), (1287.0, 463.0), (1284.0, 504.0)], w, h, origin_gate="D", exit_gate="C"),
        # Curved turning arrow 11 (D -> B)
        ArrowPolyline(11, [(1286.0, 405.0), (1245.0, 445.0), (1150.0, 495.0), (1010.0, 560.0)], w, h, origin_gate="D", exit_gate="B"),
        ArrowPolyline(12, [(1235.0, 401.0), (1030.0, 409.0), (826.0, 417.0)], w, h, origin_gate="D", exit_gate="A"),
    ]


def test_direction_matcher_late_split_4_vs_5_and_noisy_rejection() -> None:
    templates = _make_12_templates()
    w, h = 1920, 1080
    cfg = DirectionMatcherConfig(margin_ratio=0.15)

    # Clear post-split trajectory along Direction 5 -> MUST return 5 cleanly
    traj_5 = [(505.0, 675.0), (565.0, 648.0), (645.0, 632.0), (745.0, 622.0), (855.0, 616.0), (940.0, 610.0)]
    res5 = match_direction_weighted(traj_5, templates, w, h, config=cfg, allowed_direction_ids=[4, 5, 6])
    assert res5.direction_id == 5
    assert res5.margin_ratio >= 0.15
    assert 4 in res5.candidate_scores and 5 in res5.candidate_scores

    # Ambiguous trajectory sitting squarely equidistant between 4 and 5 -> MUST return None with candidate scores
    traj_mid_45 = [(498.0, 671.0), (533.0, 653.0), (568.0, 636.5), (602.0, 622.0)]
    res_mid = match_direction_weighted(traj_mid_45, templates, w, h, config=cfg, allowed_direction_ids=[4, 5, 6])
    assert res_mid.direction_id is None
    assert res_mid.top1_id in (4, 5)
    assert len(res_mid.candidate_scores) == 3

    # Wildly noisy / far-off trajectory -> MUST return None (exceeds max_distance)
    traj_noise = [(100.0, 950.0), (140.0, 880.0), (110.0, 810.0), (160.0, 740.0), (120.0, 670.0)]
    res_noise = match_direction_weighted(traj_noise, templates, w, h, config=cfg, allowed_direction_ids=[4, 5, 6])
    assert res_noise.direction_id is None
    assert "vượt ngưỡng" in res_noise.reason.lower() or "thấp" in res_noise.reason.lower()


def test_strict_gate_turning_vehicles_not_vetoed_by_cosine() -> None:
    templates = _make_12_templates()
    w, h = 1920, 1080
    # Curved trajectory following turning Arrow 3 (starts moving down, turns sharply left)
    traj_turn3 = [
        (420.0, 451.0),
        (415.0, 475.0),
        (405.0, 500.0),
        (375.0, 525.0),
        (330.0, 550.0),
        (280.0, 572.0),
        (235.0, 592.0),
    ]
    ts = [i * 0.10 for i in range(len(traj_turn3))]
    cfg = StrictGateConfig(shared_origin_min_cos=0.90)  # Even with strict 0.90 cosine, turning arrow 3 is exempt!
    dec = evaluate_strict_gate(
        bottom_points=traj_turn3,
        timestamps_sec=ts,
        templates=templates,
        frame_w=w,
        frame_h=h,
        od_origin_gate="A",
        od_exit_gate="B",
        od_direction_id=3,
        config=cfg,
    )
    assert dec.accepted is True
    assert dec.direction_id == 3


def test_strict_gate_short_cut_vs_short_templates_7_8_9() -> None:
    templates = _make_12_templates()
    w, h = 1920, 1080
    cfg = StrictGateConfig(min_len_ratio=0.50)

    # 1. Early-cut trajectory on Direction 5 (< 50% of template length & didn't cross Decision Zone) -> uncertain!
    cut_5 = [(505.0, 675.0), (545.0, 658.0), (585.0, 645.0)]
    dec_cut = evaluate_strict_gate(
        bottom_points=cut_5,
        timestamps_sec=[0.0, 0.1, 0.2],
        templates=templates,
        frame_w=w,
        frame_h=h,
        od_origin_gate="B",
        od_direction_id=5,
        config=cfg,
    )
    assert dec_cut.accepted is False
    assert any("Quỹ đạo cụt" in r or "Decision Zone" in r for r in dec_cut.reasons)

    # 2. Short trajectory of Direction 8 (~145px, which is < 10% of 1920px width,
    #    but >= 0.50 * template_len(8) ≈ 112px!) -> MUST NOT be falsely flagged as cut!
    arr8 = next(a for a in templates if a.direction_id == 8)
    assert template_polyline_length(arr8, w, h) < 250.0
    traj_8_short = [
        (1752.0, 488.0),
        (1720.0, 485.5),
        (1688.0, 483.0),
        (1656.0, 480.5),
        (1624.0, 478.0),
        (1592.0, 475.5),
    ]
    dec_8 = evaluate_strict_gate(
        bottom_points=traj_8_short,
        timestamps_sec=[i * 0.1 for i in range(len(traj_8_short))],
        templates=templates,
        frame_w=w,
        frame_h=h,
        od_origin_gate="C",
        od_direction_id=8,
        config=cfg,
    )
    assert dec_8.accepted is True
    assert dec_8.direction_id == 8


def test_strict_gate_dedup_parallel_following_vs_id_switch() -> None:
    cfg = StrictGateConfig(dedup_time_sec=0.80, dedup_dist_ratio=0.50)

    # 1. Two cars following/parallel OVERLAPPING in time (Car A: 1.0s..3.0s, Car B: 2.2s..3.8s)
    #    -> MUST NEVER be flagged as duplicate!
    car_a = VehicleCountEvent(
        track_id=10, direction_id=4, vehicle_class="F", confidence=0.90, direction_margin=0.25,
        timestamp=datetime(2024, 4, 26, 7, 1, 3), bucket_label="07:00~07:15", frame_index=45,
        bbox=(700, 480, 780, 530), trajectory=[(500.0, 660.0), (740.0, 530.0)],
        routing_group="valid", video_sec=3.0,
        frame_history=[(15, (460, 610, 540, 660), (500.0, 660.0), 1000.0), (45, (700, 480, 780, 530), (740.0, 530.0), 3000.0)],
    )
    car_b_parallel = VehicleCountEvent(
        track_id=11, direction_id=4, vehicle_class="F", confidence=0.89, direction_margin=0.24,
        timestamp=datetime(2024, 4, 26, 7, 1, 3), bucket_label="07:00~07:15", frame_index=57,
        bbox=(710, 485, 790, 535), trajectory=[(735.0, 532.0), (750.0, 535.0)],
        routing_group="valid", video_sec=3.8,
        frame_history=[(33, (695, 482, 775, 532), (735.0, 532.0), 2200.0), (57, (710, 485, 790, 535), (750.0, 535.0), 3800.0)],
    )
    res_parallel = flag_suspected_duplicate_events([car_a, car_b_parallel], config=cfg)
    assert all(e.routing_group == "valid" for e in res_parallel)

    # 2. Single car switching ID mid-road (Track A ends at 3.0s at (740,530), Track B starts at 3.4s at (755,525) -> dist=15.8 < 0.5*80=40)
    #    -> MUST be flagged as uncertain with reason "Nghi ngờ lặp xe"!
    car_b_id_switch = VehicleCountEvent(
        track_id=12, direction_id=4, vehicle_class="F", confidence=0.88, direction_margin=0.22,
        timestamp=datetime(2024, 4, 26, 7, 1, 4), bucket_label="07:00~07:15", frame_index=66,
        bbox=(715, 475, 795, 525), trajectory=[(755.0, 525.0), (820.0, 490.0)],
        routing_group="valid", video_sec=4.4,
        frame_history=[(51, (715, 475, 795, 525), (755.0, 525.0), 3400.0), (66, (780, 440, 860, 490), (820.0, 490.0), 4400.0)],
    )
    res_dup = flag_suspected_duplicate_events([car_a, car_b_id_switch], config=cfg)
    assert res_dup[0].routing_group == "valid"
    assert res_dup[1].routing_group == "unidentified"
    assert "Nghi ngờ lặp xe" in res_dup[1].review_reasons


def test_strict_gate_dwell_seconds_debug_image_and_feature_flags(tmp_path: Path) -> None:
    gate_polys = {
        "B": [(450.0, 620.0), (560.0, 620.0), (560.0, 720.0), (450.0, 720.0)],
        "D": [(820.0, 580.0), (920.0, 580.0), (920.0, 660.0), (820.0, 660.0)],
    }
    # Dwell < 0.15s (only 0.08s inside B) -> NOT confirmed
    fz_short, _ = compute_first_last_zone_dwell(
        [(500.0, 670.0), (505.0, 668.0), (650.0, 630.0)],
        [0.0, 0.08, 0.25],
        gate_polys,
        min_dwell_sec=0.15,
    )
    assert fz_short == ""

    # Dwell >= 0.15s in B then >= 0.15s in D -> confirmed B -> D
    fz_ok, lz_ok = compute_first_last_zone_dwell(
        [(500.0, 670.0), (510.0, 665.0), (680.0, 630.0), (850.0, 615.0), (870.0, 610.0)],
        [0.0, 0.20, 0.50, 0.80, 1.00],
        gate_polys,
        min_dwell_sec=0.15,
    )
    assert (fz_ok, lz_ok) == ("B", "D")

    # Debug image saving
    frame = np.full((720, 1280, 3), 60, dtype=np.uint8)
    out = save_uncertain_debug_image(
        frame_bgr=frame,
        track_id=77,
        frame_idx=123,
        bottom_points=[(500.0, 670.0), (600.0, 630.0)],
        templates=_make_12_templates(),
        candidate_scores={4: 28.5, 5: 30.1},
        reasons=["Biên độ tách hướng thấp"],
        debug_dir=str(tmp_path / "debug_out"),
    )
    assert out is not None and Path(out).is_file()

    # Uncertain > 25% warning report
    ev_u = VehicleCountEvent(
        1, 0, "?", 0.8, 0.0, datetime(2024, 4, 26, 7, 0, 0), "07:00~07:15", 10, (0, 0, 50, 50), [],
        routing_group="unidentified", review_reasons=["Biên độ tách hướng thấp"],
    )
    rate, counts, txt = summarize_uncertain_reasons([ev_u], warn_rate=0.25)
    assert rate == 1.0 and counts["Biên độ tách hướng thấp"] == 1
    assert "CANH BAO" in txt


def test_od_primary_user_gates_crosscheck_partial_gates_preset_and_stats(tmp_path: Path) -> None:
    """Verify OD-primary rules:
    1. User-drawn 4 gate polygons persist in preset & work in stitch_occluded_tracks.
    2. Direction = (origin_gate, exit_gate) lookup when BOTH origin (dwell >= 0.15s) and exit are clear.
    3. direction_matcher acts as cross-check -> conflict returns 'OD và quỹ đạo mâu thuẫn'.
    4. Origin-only / Exit-only / Neither -> uncertain with exact Vietnamese reasons.
    5. End-of-run summary includes both auto-accepted count and per-reason uncertain breakdown.
    """
    import cv2
    from core.arrow_extractor import load_arrow_preset_with_gates, save_arrow_preset
    from core.detector_tracker import stitch_occluded_tracks

    templates = _make_12_templates()
    w, h = 1920, 1080
    user_gates = {
        "A": [(700.0, 450.0), (820.0, 450.0), (820.0, 550.0), (700.0, 550.0)],
        "B": [(440.0, 620.0), (560.0, 620.0), (560.0, 720.0), (440.0, 720.0)],
        "C": [(1480.0, 700.0), (1620.0, 700.0), (1620.0, 820.0), (1480.0, 820.0)],
        "D": [(820.0, 575.0), (960.0, 575.0), (960.0, 665.0), (820.0, 665.0)],
    }

    # 1. Save & reload user-drawn 4 gates in preset JSON
    ref_img = tmp_path / "ref_cam.png"
    cv2.imwrite(str(ref_img), np.zeros((108, 192, 3), dtype=np.uint8))
    save_arrow_preset(
        str(ref_img),
        templates,
        presets_dir=str(tmp_path / "presets"),
        gate_polygons=user_gates,
        gate_polygons_ref_size=(w, h),
    )
    loaded_arrows, loaded_gates, loaded_ref = load_arrow_preset_with_gates(
        str(ref_img), presets_dir=str(tmp_path / "presets")
    )
    assert loaded_arrows is not None and len(loaded_arrows) == 12
    assert set(loaded_gates.keys()) == {"A", "B", "C", "D"}
    assert loaded_ref == (w, h)

    cfg = StrictGateConfig(min_dwell_sec=0.15)

    # 2. Clear Origin B (dwell 0.20s >= 0.15s) -> Exit D (maps to H5) AND matcher Top-1 == 5 -> ACCEPTED
    traj_b_to_d = [
        (495.0, 675.0),
        (515.0, 665.0),
        (540.0, 655.0),
        (640.0, 632.0),
        (750.0, 620.0),
        (850.0, 615.0),
        (890.0, 612.0),
    ]
    ts_ok = [0.0, 0.10, 0.20, 0.45, 0.70, 0.90, 1.10]
    dec_ok = evaluate_strict_gate(
        bottom_points=traj_b_to_d,
        timestamps_sec=ts_ok,
        templates=templates,
        frame_w=w,
        frame_h=h,
        gate_polygons=loaded_gates,
        config=cfg,
    )
    assert dec_ok.accepted is True
    assert dec_ok.direction_id == 5
    assert (dec_ok.origin_gate, dec_ok.exit_gate) == ("B", "D")

    # 3. OD vs direction_matcher conflict: trajectory lies squarely on Arrow 4 (matcher Top-1 == H4),
    #    while user-drawn Exit Gate D wraps Arrow 4's tip so OD lookup says (B -> D) = H5
    #    -> MUST be uncertain with exact reason 'OD và quỹ đạo mâu thuẫn'!
    conflict_gates = dict(loaded_gates)
    conflict_gates["A"] = [(100.0, 100.0), (180.0, 100.0), (180.0, 180.0), (100.0, 180.0)]
    conflict_gates["D"] = [(700.0, 450.0), (820.0, 450.0), (820.0, 550.0), (700.0, 550.0)]
    traj_conflict = [
        (491.0, 667.0),
        (515.0, 652.0),
        (545.0, 634.0),
        (600.0, 602.0),
        (660.0, 567.0),
        (720.0, 532.0),
        (750.0, 515.0),
        (770.0, 505.0),
    ]
    ts_conf = [0.0, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00, 1.20]
    dec_conf = evaluate_strict_gate(
        bottom_points=traj_conflict,
        timestamps_sec=ts_conf,
        templates=templates,
        frame_w=w,
        frame_h=h,
        gate_polygons=conflict_gates,
        config=cfg,
    )
    assert dec_conf.accepted is False
    assert "OD và quỹ đạo mâu thuẫn" in dec_conf.reasons

    # 4a. Origin-only (dwells in B, stops mid-intersection without touching any exit gate)
    traj_origin_only = [(495.0, 675.0), (515.0, 665.0), (540.0, 655.0), (630.0, 635.0), (680.0, 628.0)]
    dec_origin_only = evaluate_strict_gate(
        bottom_points=traj_origin_only,
        timestamps_sec=[0.0, 0.10, 0.20, 0.40, 0.60],
        templates=templates,
        frame_w=w,
        frame_h=h,
        gate_polygons=loaded_gates,
        config=cfg,
    )
    assert dec_origin_only.accepted is False
    assert "Chỉ có cổng vào — thiếu cổng ra" in dec_origin_only.reasons

    # 4b. Exit-only (spawns mid-intersection outside all gates, then enters & ends inside Gate A)
    traj_exit_only = [(620.0, 595.0), (660.0, 570.0), (720.0, 525.0), (750.0, 510.0), (775.0, 500.0)]
    dec_exit_only = evaluate_strict_gate(
        bottom_points=traj_exit_only,
        timestamps_sec=[0.0, 0.15, 0.30, 0.45, 0.60],
        templates=templates,
        frame_w=w,
        frame_h=h,
        gate_polygons=loaded_gates,
        config=cfg,
    )
    assert dec_exit_only.accepted is False
    assert "Chỉ có cổng ra — thiếu cổng vào" in dec_exit_only.reasons

    # 4c. Verify stitch_occluded_tracks accepts custom user gate_polygons cleanly
    stitched_empty = stitch_occluded_tracks([], templates, w, h, gate_polygons=loaded_gates)
    assert stitched_empty == []

    # 5. End-of-run statistics report both auto-accepted count and per-reason uncertain breakdown
    ev_valid = VehicleCountEvent(
        1, 5, "F", 0.92, 0.25, datetime(2024, 4, 26, 7, 0, 5), "07:00~07:15", 15, (0, 0, 50, 50), [],
        routing_group="valid",
    )
    ev_u1 = VehicleCountEvent(
        2, 0, "F", 0.88, 0.05, datetime(2024, 4, 26, 7, 0, 8), "07:00~07:15", 25, (0, 0, 50, 50), [],
        routing_group="unidentified", review_reasons=["OD và quỹ đạo mâu thuẫn"],
    )
    ev_u2 = VehicleCountEvent(
        3, 0, "R", 0.86, 0.0, datetime(2024, 4, 26, 7, 0, 12), "07:00~07:15", 40, (0, 0, 50, 50), [],
        routing_group="unidentified", review_reasons=["Chỉ có cổng vào — thiếu cổng ra"],
    )
    rate, counts, summary_txt = summarize_uncertain_reasons([ev_valid, ev_u1, ev_u2], warn_rate=0.25)
    assert abs(rate - (2.0 / 3.0)) < 1e-6
    assert counts["OD và quỹ đạo mâu thuẫn"] == 1
    assert counts["Chỉ có cổng vào — thiếu cổng ra"] == 1
    assert "Tự chốt: 1/3" in summary_txt
    assert "Uncertain: 2/3" in summary_txt
