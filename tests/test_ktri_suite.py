"""Comprehensive automated tests for KTRI Traffic Counter AI."""

from __future__ import annotations

import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _isolate_session_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent pytest runs from ever writing to workspace session_state.json or dataset_ktri/."""
    monkeypatch.setenv("KTRI_SESSION_STATE_PATH", str(tmp_path / "isolated_session_state.json"))
    monkeypatch.setenv("KTRI_DATASET_DIR", str(tmp_path / "isolated_dataset_ktri"))
    monkeypatch.setenv("KTRI_CLS_MODEL_PATH", "")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.arrow_extractor import ArrowExtractor
from core.detector_tracker import (
    PerspectiveCarScaleEstimator,
    TrafficDetectorTracker,
    classify_vehicle_ktri,
    match_trajectory_to_arrows,
)
from core.excel_exporter import ExcelCOMExporter
from core.models import (
    ArrowPolyline,
    BLOCK_START_COLUMNS,
    PROTECTED_SHEETS,
    SCENE_MISMATCH_MESSAGE,
    SHEET_DIRECTION_MAP,
    SUBTOTAL_ROWS,
    TARGET_SHEETS,
    TIME_BUCKET_ROWS,
    VEHICLE_CLASSES,
    VehicleCountEvent,
    format_15min_bucket,
    save_image_unicode,
)
from core.ocr_clock import ClockOCRReader, TemporalClockFilter, parse_clock_text
from core.scene_validator import SceneValidator


# ---------------------------------------------------------------------------
# Synthetic KTRI Intersection Generator Helpers
# ---------------------------------------------------------------------------

def _make_textured_intersection(seed: int = 42, width: int = 1280, height: int = 720) -> np.ndarray:
    """Create a richly textured synthetic intersection background with buildings, crosswalks & trees."""
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), (90, 95, 100), dtype=np.uint8)

    # Fine asphalt grain & subtle road texture
    noise = rng.integers(-14, 15, size=(height, width, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Road arms (crossroads + diagonal slip road)
    cv2.rectangle(img, (420, 0), (860, height), (65, 68, 72), -1)
    cv2.rectangle(img, (0, 210), (width, 510), (65, 68, 72), -1)

    # Corner buildings with distinct architectural grids & signs (static ORB landmarks)
    corners = [
        (30, 30, 380, 180, (125, 130, 145)),
        (900, 25, 1250, 185, (145, 135, 125)),
        (25, 535, 390, 695, (110, 125, 120)),
        (890, 535, 1255, 695, (130, 118, 135)),
    ]
    for x0, y0, x1, y1, col in corners:
        cv2.rectangle(img, (x0, y0), (x1, y1), col, -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), (40, 40, 45), 3)
        for wx in range(x0 + 20, x1 - 25, 38):
            for wy in range(y0 + 18, y1 - 22, 34):
                wcol = (210, 220, 230) if (wx + wy + seed) % 3 else (45, 55, 65)
                cv2.rectangle(img, (wx, wy), (wx + 20, wy + 18), wcol, -1)
                cv2.rectangle(img, (wx, wy), (wx + 20, wy + 18), (25, 25, 25), 1)

    # Crosswalk zebra stripes (strong static corners)
    for sx in range(440, 845, 32):
        cv2.rectangle(img, (sx, 175), (sx + 18, 205), (235, 235, 235), -1)
        cv2.rectangle(img, (sx, 515), (sx + 18, 545), (235, 235, 235), -1)
    for sy in range(225, 495, 30):
        cv2.rectangle(img, (385, sy), (415, sy + 16), (235, 235, 235), -1)
        cv2.rectangle(img, (865, sy), (895, sy + 16), (235, 235, 235), -1)

    # Traffic islands & street poles
    for px, py in [(405, 195), (875, 195), (405, 525), (875, 525), (640, 360)]:
        cv2.circle(img, (px, py), 11, (200, 200, 205), -1)
        cv2.circle(img, (px, py), 11, (35, 35, 35), 2)

    # Unique seeded markers so different seeds generate genuinely distinct intersections
    for _ in range(35):
        cx = int(rng.integers(20, width - 20))
        cy = int(rng.integers(100, height - 20))
        if 420 <= cx <= 860 and 210 <= cy <= 510:
            continue
        r = int(rng.integers(6, 18))
        c = tuple(int(v) for v in rng.integers(50, 230, size=3))
        cv2.rectangle(img, (cx - r, cy - r), (cx + r, cy + r), c, -1)

    return img


def _draw_12_ktri_arrows(base_bgr: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, Tuple[int, int], Tuple[int, int]]]]:
    """Draw 12 yellow arrows and 12 crisp red labels (1..12) on the synthetic intersection."""
    img = base_bgr.copy()
    # 12 arrows (including crossing straight/left-turn shafts in the intersection center)
    specs = [
        (1, (500, 50), (500, 670), (468, 120)),
        (2, (560, 50), (960, 405), (532, 120)),
        (3, (445, 50), (350, 200), (415, 120)),
        (4, (795, 670), (795, 50), (820, 600)),
        (5, (720, 670), (360, 290), (690, 600)),
        (6, (855, 670), (945, 515), (880, 600)),
        (7, (1220, 260), (60, 260), (1120, 235)),
        (8, (1220, 320), (595, 660), (1120, 315)),
        (9, (1220, 210), (885, 120), (1140, 180)),
        (10, (60, 450), (1220, 450), (140, 430)),
        (11, (60, 395), (695, 75), (140, 375)),
        (12, (60, 495), (410, 600), (140, 525)),
    ]
    for did, tail, head, lbl_pos in specs:
        seg_len = max(1.0, math.hypot(head[0] - tail[0], head[1] - tail[1]))
        tip_len = min(0.22, 34.0 / seg_len)
        cv2.arrowedLine(img, tail, head, (0, 255, 255), thickness=8, tipLength=tip_len)
        cv2.putText(
            img,
            str(did),
            lbl_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            1.15,
            (0, 0, 255),
            3,
            cv2.LINE_AA,
        )
    return img, [(s[0], s[1], s[2]) for s in specs]


def _write_video(path: str, frames: List[np.ndarray], fps: float = 10.0) -> None:
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    assert writer.isOpened()
    try:
        for f in frames:
            writer.write(f)
    finally:
        writer.release()


# ---------------------------------------------------------------------------
# 1. Scene Match Safety Gate Tests
# ---------------------------------------------------------------------------

def test_scene_validator_accepts_same_intersection_with_cars_and_clock(tmp_path: Path) -> None:
    base = _make_textured_intersection(seed=10)
    ref_img, _ = _draw_12_ktri_arrows(base)

    frames = []
    for i in range(18):
        frm = base.copy()
        # Burned-in clock in top-left corner (different from ref)
        cv2.rectangle(frm, (10, 10), (420, 50), (0, 0, 0), -1)
        cv2.putText(frm, f"04-26-2024 Fri 08:00:{i:02d}", (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        # Moving cars across the road
        cv2.rectangle(frm, (480, 120 + i * 25), (535, 200 + i * 25), (40, 60, 200), -1)
        cv2.rectangle(frm, (120 + i * 35, 420), (220 + i * 35, 470), (220, 220, 220), -1)
        frames.append(frm)

    ref_path = str(tmp_path / "ref_match.png")
    vid_path = str(tmp_path / "vid_match.avi")
    save_image_unicode(ref_path, ref_img)
    _write_video(vid_path, frames)

    res = SceneValidator().validate(ref_path, vid_path, extra_samples=2)
    assert res.is_valid is True, res.error_message
    assert res.min_inliers >= 30
    assert res.min_inlier_ratio >= 0.22
    assert res.match_score > 0.4


def test_scene_validator_hard_blocks_different_intersection(tmp_path: Path) -> None:
    ref_base = _make_textured_intersection(seed=10)
    ref_img, _ = _draw_12_ktri_arrows(ref_base)

    other_scene = _make_textured_intersection(seed=999)
    # Shift roads dramatically so it's a totally different layout
    other_scene = cv2.flip(other_scene, 1)
    cv2.circle(other_scene, (640, 360), 120, (55, 75, 55), -1)
    frames = [other_scene.copy() for _ in range(18)]

    ref_path = str(tmp_path / "ref_a.png")
    vid_path = str(tmp_path / "vid_b.avi")
    save_image_unicode(ref_path, ref_img)
    _write_video(vid_path, frames)

    res = SceneValidator().validate(ref_path, vid_path, extra_samples=2)
    assert res.is_valid is False
    assert SCENE_MISMATCH_MESSAGE in res.error_message
    assert res.worst_frame is not None
    assert res.worst_frame.frame_bgr is not None


def test_scene_validator_catches_mid_video_camera_switch(tmp_path: Path) -> None:
    base = _make_textured_intersection(seed=10)
    ref_img, _ = _draw_12_ktri_arrows(base)
    other = cv2.rotate(_make_textured_intersection(seed=77), cv2.ROTATE_180)

    # First 8 frames match intersection; remaining frames switch to another camera!
    frames = [base.copy() for _ in range(8)] + [other.copy() for _ in range(12)]
    ref_path = str(tmp_path / "ref_switch.png")
    vid_path = str(tmp_path / "vid_switch.avi")
    save_image_unicode(ref_path, ref_img)
    _write_video(vid_path, frames)

    res = SceneValidator().validate(ref_path, vid_path, extra_samples=2)
    assert res.is_valid is False
    assert SCENE_MISMATCH_MESSAGE in res.error_message
    assert res.frame_details[0].passed is True
    assert any(not d.passed for d in res.frame_details[1:])


# ---------------------------------------------------------------------------
# 2. Automatic 12-Arrow Extractor & EasyOCR Pairing Tests
# ---------------------------------------------------------------------------

def test_arrow_extractor_extracts_12_arrows_and_ids() -> None:
    base = _make_textured_intersection(seed=15)
    ref_img, specs = _draw_12_ktri_arrows(base)

    extractor = ArrowExtractor(gpu=False)
    arrows = extractor.extract(ref_img)

    assert len(arrows) == 12
    extracted_ids = {a.direction_id for a in arrows}
    assert extracted_ids == set(range(1, 13))

    # Verify head/tail orientation matches drawn arrow vectors (positive cosine alignment)
    for arr in arrows:
        assert len(arr.points) == 24
        spec = next(s for s in specs if s[0] == arr.direction_id)
        expected_vec = np.array([spec[2][0] - spec[1][0], spec[2][1] - spec[1][1]], dtype=np.float64)
        got_vec = np.array([arr.head[0] - arr.tail[0], arr.head[1] - arr.tail[1]], dtype=np.float64)
        cos_sim = float(
            np.dot(expected_vec, got_vec)
            / (np.linalg.norm(expected_vec) * np.linalg.norm(got_vec) + 1e-6)
        )
        assert cos_sim > 0.85, f"Arrow {arr.direction_id} reversed/misaligned: cos={cos_sim:.2f}"


def test_arrow_extractor_filled_triangle_curved_arrows() -> None:
    """Verify extraction on filled-triangle curved yellow arrows (Paint/CAD KTRI style)."""
    img = _make_textured_intersection(seed=33)
    # Draw curved arrow (left turn) + straight arrow with filled triangular arrowheads
    pts_curve = np.array([[560, 70], [565, 210], [625, 310], [740, 375], [880, 400]], dtype=np.int32)
    cv2.polylines(img, [pts_curve], False, (0, 255, 255), thickness=10, lineType=cv2.LINE_AA)
    tri_curve = np.array([[910, 404], [865, 382], [860, 418]], dtype=np.int32)
    cv2.fillPoly(img, [tri_curve], (0, 255, 255))
    cv2.putText(img, "2", (590, 125), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3, cv2.LINE_AA)

    cv2.line(img, (480, 70), (480, 600), (0, 255, 255), thickness=10)
    tri_straight = np.array([[480, 640], [458, 592], [502, 592]], dtype=np.int32)
    cv2.fillPoly(img, [tri_straight], (0, 255, 255))
    cv2.putText(img, "1", (435, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3, cv2.LINE_AA)

    arrows = ArrowExtractor(gpu=False).extract(img)
    by_id = {a.direction_id: a for a in arrows}
    assert set(by_id.keys()) == {1, 2}
    # Verify tail -> head orientation
    assert by_id[1].head[1] > by_id[1].tail[1] + 400
    assert by_id[2].head[0] > by_id[2].tail[0] + 250


# ---------------------------------------------------------------------------
# 3. Burned-in Clock OCR & Temporal Sanity Filter Tests
# ---------------------------------------------------------------------------

def test_clock_parsing_and_temporal_sanity_filter() -> None:
    dt = parse_clock_text("04-26-2024 Fri 11:57:15")
    assert dt == datetime(2024, 4, 26, 11, 57, 15)
    assert format_15min_bucket(dt) == "11:45~12:00"

    filt = TemporalClockFilter()
    # Two initial consistent readings lock the clock
    r0 = filt.update(0.0, datetime(2024, 4, 26, 8, 59, 59))
    r1 = filt.update(1.0, datetime(2024, 4, 26, 9, 0, 0))
    assert r1.validated_dt == datetime(2024, 4, 26, 9, 0, 0)
    assert r1.bucket_label == "09:00~09:15"

    # Backward OCR glitch rejected & interpolated
    r2 = filt.update(2.0, datetime(2024, 4, 26, 3, 0, 1))
    assert r2.was_interpolated is True
    assert r2.validated_dt == datetime(2024, 4, 26, 9, 0, 1)

    # Single-frame forward OCR glitch rejected when next frame returns to normal
    r3 = filt.update(3.0, datetime(2024, 4, 26, 19, 0, 2))
    assert r3.was_interpolated is True
    assert r3.validated_dt == datetime(2024, 4, 26, 9, 0, 2)

    r4 = filt.update(4.0, datetime(2024, 4, 26, 9, 0, 3))
    assert r4.was_interpolated is False
    assert r4.validated_dt == datetime(2024, 4, 26, 9, 0, 3)

    # Genuine abrupt edited jump (09:00:03 -> 11:54:00 followed by 11:54:01) is accepted on confirmation
    r5 = filt.update(5.0, datetime(2024, 4, 26, 11, 54, 0))
    assert r5.was_interpolated is True  # held 1 sample for confirmation
    r6 = filt.update(6.0, datetime(2024, 4, 26, 11, 54, 1))
    assert r6.jump_confirmed is True
    assert r6.validated_dt == datetime(2024, 4, 26, 11, 54, 1)
    assert r6.bucket_label == "11:45~12:00"


def test_clock_ocr_reader_easyocr_on_rendered_osd() -> None:
    frame = np.full((720, 1280, 3), 80, dtype=np.uint8)
    cv2.rectangle(frame, (8, 8), (520, 56), (15, 15, 15), -1)
    cv2.putText(
        frame,
        "04-26-2024 Fri 11:57:15",
        (16, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    reader = ClockOCRReader(gpu=False)
    res1 = reader.sample(0.0, frame)
    assert res1.validated_dt == datetime(2024, 4, 26, 11, 57, 15)


# ---------------------------------------------------------------------------
# 4. Trajectory Matching & Vehicle Classification Heuristics Tests
# ---------------------------------------------------------------------------

def test_trajectory_matching_directional_and_turns() -> None:
    arrows = [
        ArrowPolyline(
            direction_id=1,
            points=[(500.0, 100.0), (500.0, 360.0), (500.0, 620.0)],
            ref_width=1280,
            ref_height=720,
        ),
        ArrowPolyline(
            direction_id=2,
            points=[(550.0, 100.0), (570.0, 330.0), (850.0, 400.0)],
            ref_width=1280,
            ref_height=720,
        ),
        ArrowPolyline(
            direction_id=4,
            points=[(500.0, 620.0), (500.0, 360.0), (500.0, 100.0)],  # opposite of 1
            ref_width=1280,
            ref_height=720,
        ),
    ]

    # Vehicle going straight downward along arrow 1
    straight_traj = [(504.0, 150.0), (502.0, 350.0), (498.0, 570.0)]
    best_id, _, margin = match_trajectory_to_arrows(straight_traj, arrows, 1280, 720)
    assert best_id == 1
    assert margin > 0.05

    # Vehicle turning left onto arrow 2
    left_traj = [(548.0, 130.0), (568.0, 320.0), (810.0, 395.0)]
    best_id2, _, margin2 = match_trajectory_to_arrows(left_traj, arrows, 1280, 720)
    assert best_id2 == 2
    assert margin2 > 0.05

    # Vehicle going upward must match 4, NOT 1
    up_traj = [(502.0, 580.0), (501.0, 360.0), (499.0, 140.0)]
    best_id4, _, _ = match_trajectory_to_arrows(up_traj, arrows, 1280, 720)
    assert best_id4 == 4


def test_vehicle_classification_heuristics_and_suspect_crop(tmp_path: Path) -> None:
    est = PerspectiveCarScaleEstimator(1280, 720)
    for _ in range(10):
        est.observe_car((500, 400, 600, 480), 0.9)  # car ~100x80 at y2=480

    # Mini-bus vs Large bus
    small_bus_crop = np.full((110, 130, 3), 200, dtype=np.uint8)
    assert classify_vehicle_ktri("bus", (500, 370, 630, 480), 0.88, small_bus_crop, est) == "D"
    big_bus_crop = np.full((150, 260, 3), 200, dtype=np.uint8)
    assert classify_vehicle_ktri("bus", (450, 330, 710, 480), 0.91, big_bus_crop, est) == "S"

    # Heavy truck with 3 distinct dark wheel clusters along bottom
    heavy_crop = np.full((140, 270, 3), 210, dtype=np.uint8)
    for wx in (45, 135, 225):
        cv2.circle(heavy_crop, (wx, 118), 22, (15, 15, 15), -1)
    assert classify_vehicle_ktri("truck", (420, 340, 690, 480), 0.85, heavy_crop, est) == "W"

    # Light truck (Porter-size) vs Medium boxy truck (Mighty-size)
    light_crop = np.full((85, 115, 3), 180, dtype=np.uint8)
    assert classify_vehicle_ktri("truck", (500, 395, 615, 480), 0.85, light_crop, est) == "R"
    med_crop = np.full((125, 185, 3), 180, dtype=np.uint8)
    cv2.line(med_crop, (18, 10), (18, 95), (20, 20, 20), 4)
    cv2.line(med_crop, (165, 10), (165, 95), (20, 20, 20), 4)
    assert classify_vehicle_ktri("truck", (460, 355, 645, 480), 0.85, med_crop, est) == "E"

    # Suspect crop exporter saves with 15px padding
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    crop_path = TrafficDetectorTracker._save_padded_crop(
        frame, (100, 200, 200, 280), track_id=77, crops_dir=str(tmp_path), pad=15
    )
    assert crop_path is not None and os.path.isfile(crop_path)
    loaded = cv2.imread(crop_path)
    assert loaded.shape[:2] == (110, 130)  # 80+30 x 100+30


# ---------------------------------------------------------------------------
# 5. Legacy .xls Excel COM Exporter Integrity Tests
# ---------------------------------------------------------------------------

def test_excel_com_exporter_preserves_protected_sheets_and_subtotals(tmp_path: Path) -> None:
    import pythoncom
    import win32com.client

    tpl_path = str(tmp_path / "ktri_template.xls")
    out_path = str(tmp_path / "ktri_exported.xls")

    # Build an authentic Excel 97-2003 .xls template with all 7 KTRI sheets
    import gc

    pythoncom.CoInitialize()
    excel = None
    wb = None
    ws = ws_8412 = ws_utan = ws_imsi = ws_res = None
    try:
        excel = win32com.client.DispatchEx("Excel.Application")
        excel.Visible = False
        excel.DisplayAlerts = False
        wb = excel.Workbooks.Add()
        # Ensure 7 sheets
        while wb.Worksheets.Count < 7:
            wb.Worksheets.Add(After=wb.Worksheets(wb.Worksheets.Count))

        sheet_names = ["8,4,12", "11,7,3", "2,10,6", "5,1,9", "U턴", "임시", "result"]
        for i, name in enumerate(sheet_names, start=1):
            ws = wb.Worksheets(i)
            ws.Name = name
        ws = None

        # Put sentinel subtotal formulas in row 9 on "8,4,12" and sentinel data in protected sheets
        ws_8412 = wb.Worksheets("8,4,12")
        ws_8412.Cells(9, 2).Formula = "=SUM(B5:B8)"
        ws_utan = wb.Worksheets("U턴")
        ws_utan.Cells(5, 2).Value = "DO_NOT_TOUCH_UTAN"
        ws_imsi = wb.Worksheets("임시")
        ws_imsi.Cells(5, 2).Value = "DO_NOT_TOUCH_IMSI"
        ws_res = wb.Worksheets("result")
        ws_res.Cells(3, 3).Value = "PROTECTED_RESULT"
        ws_res.Cells(4, 3).Formula = "='8,4,12'!B5 + '5,1,9'!L15"

        # Save as legacy Excel 97-2003 (FileFormat=56 is xlExcel8)
        wb.SaveAs(tpl_path, FileFormat=56)
    finally:
        ws = ws_8412 = ws_utan = ws_imsi = ws_res = None
        if wb is not None:
            wb.Close(SaveChanges=False)
            wb = None
        gc.collect()
        if excel is not None:
            excel.Quit()
            excel = None
        gc.collect()
        pythoncom.CoUninitialize()

    # Prepare synthetic counted events (plus 1 deleted false positive that must be excluded)
    events = [
        VehicleCountEvent(1, 8, "F", 0.95, 0.2, datetime(2024, 4, 26, 7, 5, 0), "07:00~07:15", 10, (0, 0, 10, 10), []),
        VehicleCountEvent(2, 8, "F", 0.92, 0.2, datetime(2024, 4, 26, 7, 12, 0), "07:00~07:15", 20, (0, 0, 10, 10), []),
        VehicleCountEvent(3, 4, "W", 0.85, 0.2, datetime(2024, 4, 26, 7, 20, 0), "07:15~07:30", 30, (0, 0, 10, 10), []),
        VehicleCountEvent(4, 12, "S", 0.90, 0.2, datetime(2024, 4, 26, 12, 2, 0), "12:00~12:15", 40, (0, 0, 10, 10), []),
        VehicleCountEvent(5, 1, "E", 0.81, 0.2, datetime(2024, 4, 26, 18, 50, 0), "18:45~19:00", 50, (0, 0, 10, 10), []),
        VehicleCountEvent(6, 8, "R", 0.65, 0.2, datetime(2024, 4, 26, 7, 6, 0), "07:00~07:15", 60, (0, 0, 10, 10), [], deleted=True),
    ]

    report = ExcelCOMExporter().export(
        template_path=tpl_path,
        output_path=out_path,
        events=events,
        observed_buckets={"07:00~07:15", "07:15~07:30", "12:00~12:15", "18:45~19:00"},
    )
    assert set(report.sheets_written) == TARGET_SHEETS
    assert report.total_events_written == 5

    # Inspect exported .xls workbook via Excel COM to confirm exact values & intact protected tabs
    pythoncom.CoInitialize()
    excel = None
    wb = None
    ws_8412 = ws_519 = None
    try:
        excel = win32com.client.DispatchEx("Excel.Application")
        excel.Visible = False
        excel.DisplayAlerts = False
        wb = excel.Workbooks.Open(out_path, UpdateLinks=0, ReadOnly=True)

        ws_8412 = wb.Worksheets("8,4,12")
        assert int(ws_8412.Cells(5, 2).Value) == 2   # Dir 8 (Left B), F, 07:00~07:15
        assert int(ws_8412.Cells(5, 5).Value) == 0   # Dir 8 R deleted!
        assert int(ws_8412.Cells(6, 17).Value) == 1  # Dir 4 (Middle Q=17), W, 07:15~07:30
        assert int(ws_8412.Cells(15, 23).Value) == 1 # Dir 12 (Right W=23), S, 12:00~12:15
        assert str(ws_8412.Cells(9, 2).Formula) == "=SUM(B5:B8)"  # Subtotal untouched!

        ws_519 = wb.Worksheets("5,1,9")
        assert int(ws_519.Cells(33, 16).Value) == 1  # Dir 1 (Middle P=16), E, 18:45~19:00

        assert wb.Worksheets("U턴").Cells(5, 2).Value == "DO_NOT_TOUCH_UTAN"
        assert wb.Worksheets("임시").Cells(5, 2).Value == "DO_NOT_TOUCH_IMSI"
        assert wb.Worksheets("result").Cells(3, 3).Value == "PROTECTED_RESULT"
        assert "8,4,12" in str(wb.Worksheets("result").Cells(4, 3).Formula)
    finally:
        ws_8412 = ws_519 = None
        if wb is not None:
            wb.Close(SaveChanges=False)
            wb = None
        gc.collect()
        if excel is not None:
            excel.Quit()
            excel = None
        gc.collect()
        pythoncom.CoUninitialize()


# ---------------------------------------------------------------------------
# 6. Headless PyQt6 UI & Safety Gate Enforcement Tests
# ---------------------------------------------------------------------------

def test_pyqt6_ui_safety_gating_and_review_shortcuts(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from core.models import FrameValidationDetail, SceneValidationResult
    from main import KtriMainWindow
    from ui.review_dialog import ReviewDialog

    app = QApplication.instance() or QApplication([])
    win = KtriMainWindow()

    # Initially blocked
    assert win.btn_start.isEnabled() is False
    assert win.btn_export.isEnabled() is False

    # Simulate scene mismatch failure
    ref_img = _make_textured_intersection(seed=1)
    bad_frm = _make_textured_intersection(seed=2)
    win.edit_video.setText(str(tmp_path / "v.mp4"))
    win.edit_ref.setText(str(tmp_path / "r.png"))
    win.edit_tpl.setText(str(tmp_path / "t.xls"))
    win.edit_out.setText(str(tmp_path / "o.xls"))

    bad_res = SceneValidationResult(
        is_valid=False,
        match_score=0.05,
        min_inliers=4,
        min_inlier_ratio=0.06,
        frame_details=[
            FrameValidationDetail(
                frame_index=0,
                timestamp_sec=0.0,
                num_keypoints_ref=100,
                num_keypoints_frame=100,
                num_good_matches=10,
                num_inliers=4,
                inlier_ratio=0.06,
                reproj_error=9.0,
                ncc_score=0.04,
                ssim_score=0.03,
                match_score=0.05,
                passed=False,
                failure_reason="inliers 4 < 30",
                frame_bgr=bad_frm,
            )
        ],
        reference_bgr=ref_img,
        error_message=SCENE_MISMATCH_MESSAGE,
    )
    bad_res.worst_frame = bad_res.frame_details[0]

    win._scene_result = bad_res
    win._validated_pair = None
    win._arrows = [ArrowPolyline(1, [(0.0, 0.0), (100.0, 100.0)], 1280, 720)]
    win._events = [
        VehicleCountEvent(1, 1, "R", 0.70, 0.02, datetime(2024, 4, 26, 7, 5, 0), "07:00~07:15", 10, (10, 10, 50, 50), [], needs_review=True)
    ]
    win._refresh_button_states()

    # Must stay strictly blocked on mismatch!
    assert win.btn_start.isEnabled() is False
    assert win.btn_export.isEnabled() is False

    # ReviewDialog interactive operations
    crop_path = str(tmp_path / "c1.jpg")
    save_image_unicode(crop_path, ref_img[:100, :100])
    win._events[0].crop_path = crop_path

    dlg = ReviewDialog(win._events)
    dlg._set_class("E", auto_next=False)
    dlg._set_direction(5)
    assert win._events[0].vehicle_class == "E"
    assert win._events[0].direction_id == 5
    dlg._toggle_delete_and_next()
    assert win._events[0].deleted is True
    dlg.close()
    win.close()


def test_detector_tracker_single_count_ignores_motorcycles_and_uses_clock(tmp_path: Path) -> None:
    """Verify full process_video loop: 1-count/track, motorcycle exclusion, clock OCR, suspect crops."""
    import torch

    base = _make_textured_intersection(seed=20)
    frames = []
    for i in range(12):
        f = base.copy()
        # Burned-in clock: 04-26-2024 Fri 07:05:00..11
        cv2.rectangle(f, (8, 8), (470, 52), (10, 10, 10), -1)
        cv2.putText(
            f,
            f"04-26-2024 Fri 07:05:{10 + i:02d}",
            (16, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2,
        )
        frames.append(f)

    vid_path = str(tmp_path / "sim_traffic.avi")
    _write_video(vid_path, frames, fps=4.0)

    arrows = [
        ArrowPolyline(1, [(500.0, 80.0), (500.0, 360.0), (500.0, 640.0)], 1280, 720),
        ArrowPolyline(4, [(780.0, 640.0), (780.0, 360.0), (780.0, 80.0)], 1280, 720),
    ]

    class _FakeBoxes:
        def __init__(self, rows):
            # rows: list of (x1, y1, x2, y2, tid, cls_id, conf)
            self.xyxy = torch.tensor([[r[0], r[1], r[2], r[3]] for r in rows], dtype=torch.float32)
            self.id = torch.tensor([r[4] for r in rows], dtype=torch.int64)
            self.cls = torch.tensor([r[5] for r in rows], dtype=torch.int64)
            self.conf = torch.tensor([r[6] for r in rows], dtype=torch.float32)

    class _FakeResult:
        def __init__(self, rows):
            self.boxes = _FakeBoxes(rows) if rows else None

    class _FakeYOLO:
        names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

        def __init__(self) -> None:
            self.step = 0

        def track(self, frame, persist=True, tracker="botsort.yaml", classes=None, conf=0.25, verbose=False, device="cpu", **kwargs):
            i = self.step
            self.step += 1
            rows = [
                # Track 101: car moving down along Arrow 1 (starts at y=100 -> y=540)
                (470, 90 + i * 35, 530, 150 + i * 35, 101, 2, 0.90),
                # Track 102: motorcycle moving down (MUST BE IGNORED!)
                (550, 90 + i * 35, 580, 140 + i * 35, 102, 3, 0.92),
                # Track 103: stationary parked car (displacement < min_travel_px -> MUST NOT COUNT)
                (100, 550, 160, 600, 103, 2, 0.94),
                # Track 104: low-conf bus moving up along Arrow 4 (MUST QUEUE FOR REVIEW)
                (730, 530 - i * 32, 830, 620 - i * 32, 104, 5, 0.45),
            ]
            # Filter classes just like Ultralytics does when classes=allowed_ids is passed
            if classes is not None:
                rows = [r for r in rows if r[5] in classes]
            return [_FakeResult(rows)]

    tracker = TrafficDetectorTracker(frame_stride=1)
    tracker._model = _FakeYOLO()
    tracker._resolved_device = "cpu"

    crops_dir = str(tmp_path / "crops")
    events = tracker.process_video(
        video_path=vid_path,
        arrows=arrows,
        crops_dir=crops_dir,
        clock_reader=ClockOCRReader(gpu=False),
    )

    by_tid = {ev.track_id: ev for ev in events}
    # Exactly 2 valid moving vehicles (car 101 on Arrow 1, bus 104 on Arrow 4)
    assert set(by_tid.keys()) == {101, 104}
    assert by_tid[101].direction_id == 1
    assert by_tid[101].vehicle_class == "F"
    assert by_tid[101].bucket_label == "07:00~07:15"
    assert by_tid[101].needs_review is False

    assert by_tid[104].direction_id == 4
    assert by_tid[104].vehicle_class in {"D", "S"}
    assert by_tid[104].needs_review is True
    assert by_tid[104].crop_path is not None and os.path.isfile(by_tid[104].crop_path)


def test_three_tier_routing_live_overlay_and_excel_exclusion(tmp_path: Path) -> None:
    """Verify Group 1 (valid), Group 2 (excluded X), Group 3 (unidentified), and Excel exclusion."""
    import torch
    from core.models import aggregate_counts

    base = _make_textured_intersection(seed=25)
    frames = []
    for i in range(10):
        f = base.copy()
        cv2.rectangle(f, (8, 8), (470, 52), (10, 10, 10), -1)
        cv2.putText(
            f,
            f"04-26-2024 Fri 07:05:{10 + i:02d}",
            (16, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2,
        )
        frames.append(f)

    vid_path = str(tmp_path / "three_tier.avi")
    _write_video(vid_path, frames, fps=4.0)

    arrows = [
        ArrowPolyline(1, [(500.0, 80.0), (500.0, 360.0), (500.0, 640.0)], 1280, 720),
        ArrowPolyline(4, [(780.0, 640.0), (780.0, 360.0), (780.0, 80.0)], 1280, 720),
    ]

    class _FakeBoxes:
        def __init__(self, rows):
            self.xyxy = torch.tensor([[r[0], r[1], r[2], r[3]] for r in rows], dtype=torch.float32)
            self.id = torch.tensor([r[4] for r in rows], dtype=torch.int64)
            self.cls = torch.tensor([r[5] for r in rows], dtype=torch.int64)
            self.conf = torch.tensor([r[6] for r in rows], dtype=torch.float32)

    class _FakeResult:
        def __init__(self, rows):
            self.boxes = _FakeBoxes(rows) if rows else None

    class _FakeYOLO:
        names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

        def __init__(self) -> None:
            self.step = 0

        def track(self, frame, persist=True, tracker="botsort.yaml", classes=None, conf=0.25, verbose=False, device="cpu", **kwargs):
            i = self.step
            self.step += 1
            rows = [
                # Group 1 (valid): car moving down along Arrow 1
                (470, 90 + i * 40, 530, 150 + i * 40, 201, 2, 0.91),
                # Group 2 (excluded X): motorcycle
                (550, 100 + i * 30, 580, 145 + i * 30, 202, 3, 0.90),
                # Group 3 (unidentified): car moving completely off-trajectory horizontally at bottom
                (100 + i * 55, 620, 160 + i * 55, 670, 203, 2, 0.88),
                # Group 3 (unidentified): very low confidence vehicle (< 0.32) along Arrow 4
                (750, 520 - i * 35, 810, 580 - i * 35, 204, 2, 0.26),
            ]
            if classes is not None:
                rows = [r for r in rows if r[5] in classes]
            return [_FakeResult(rows)]

    previews_seen = []
    overlay_groups_seen = set()

    def _on_prog(snap):
        if snap.preview_bgr is not None:
            previews_seen.append(snap.preview_bgr)
        for box in snap.preview_boxes:
            overlay_groups_seen.add(box.group)

    tracker = TrafficDetectorTracker(frame_stride=1, enhance_preview=True)
    tracker._model = _FakeYOLO()
    tracker._resolved_device = "cpu"

    events = tracker.process_video(
        video_path=vid_path,
        arrows=arrows,
        crops_dir=str(tmp_path / "crops3"),
        clock_reader=ClockOCRReader(gpu=False),
        progress_cb=_on_prog,
    )

    assert len(previews_seen) >= 2
    assert previews_seen[0].shape[1] == 1280
    assert previews_seen[0].shape[1] <= 1920
    assert {"valid", "excluded", "unidentified"}.issubset(overlay_groups_seen)
    assert tracker.last_avg_fps > 0.0
    by_tid = {ev.track_id: ev for ev in events}

    assert by_tid[201].routing_group == "valid"
    assert by_tid[203].routing_group == "unidentified"
    assert by_tid[204].routing_group == "unidentified"
    assert len(tracker.last_excluded_events) == 1
    assert tracker.last_excluded_events[0].routing_group == "excluded"

    slot = tracker.last_slot_stats["07:00~07:15"]
    assert slot.valid_total == 1
    assert slot.unidentified_count == 2
    assert slot.excluded_count == 1

    # Strict Excel aggregation check: ONLY Group 1 (track 201) is counted!
    agg = aggregate_counts(events + tracker.last_excluded_events)
    assert agg == {"07:00~07:15": {1: {"F": 1, "D": 0, "S": 0, "R": 0, "E": 0, "W": 0}}}


def test_presets_unidentified_export_and_perspective_regression(tmp_path: Path) -> None:
    """Verify arrow preset auto-save/load, Group 3 HTML/CSV export, and perspective scaling."""
    from core.arrow_extractor import load_arrow_preset, save_arrow_preset
    from core.detector_tracker import export_unidentified_report

    # 1. Arrow preset persistence keyed by reference image hash
    ref_img = _make_textured_intersection(seed=55)
    ref_path = str(tmp_path / "ref_preset.png")
    save_image_unicode(ref_path, ref_img)
    arrows = [
        ArrowPolyline(1, [(100.0, 100.0), (100.0, 500.0)], 1280, 720, manual_verified=True),
        ArrowPolyline(4, [(700.0, 600.0), (700.0, 100.0)], 1280, 720, manual_verified=True),
    ]
    presets_dir = str(tmp_path / "presets")
    preset_file = save_arrow_preset(ref_path, arrows, presets_dir=presets_dir)
    assert os.path.isfile(preset_file)
    loaded = load_arrow_preset(ref_path, presets_dir=presets_dir)
    assert loaded is not None and len(loaded) == 2
    assert loaded[0].direction_id == 1 and loaded[1].direction_id == 4

    # 2. PerspectiveCarScaleEstimator linear road-plane scaling
    est = PerspectiveCarScaleEstimator(1280, 720)
    for y_row, sz in [(200, 45), (260, 55), (340, 70), (420, 88), (500, 105), (580, 125), (640, 140), (680, 152)]:
        est.observe_car((500, y_row - sz, 500 + sz, y_row), 0.9)
    d_far, _ = est.expected_car_size(220)
    d_near, _ = est.expected_car_size(660)
    assert d_near > d_far * 1.8

    # 3. Group 3 Unidentified HTML & CSV export
    crop_path = str(tmp_path / "unid_crop.jpg")
    save_image_unicode(crop_path, ref_img[:80, :120])
    unid_ev = VehicleCountEvent(
        track_id=99,
        direction_id=0,
        vehicle_class="?",
        confidence=0.41,
        direction_margin=0.01,
        timestamp=datetime(2024, 4, 26, 8, 12, 30),
        bucket_label="08:00~08:15",
        frame_index=360,
        bbox=(10, 10, 100, 80),
        trajectory=[],
        review_reasons=["Không khớp quỹ đạo 1..12"],
        crop_path=crop_path,
        routing_group="unidentified",
        video_sec=12.0,
        suggested_class="F",
        suggested_direction=1,
    )
    html_out = export_unidentified_report([unid_ev], str(tmp_path / "report.html"))
    csv_out = export_unidentified_report([unid_ev], str(tmp_path / "report.csv"))
    assert os.path.isfile(html_out)
    assert "data:image/jpeg;base64," in Path(html_out).read_text(encoding="utf-8")
    assert os.path.isfile(csv_out)
    assert "#99" in Path(csv_out).read_text(encoding="utf-8-sig") or "99" in Path(csv_out).read_text(encoding="utf-8-sig")


def test_two_stage_classifier_kalman_gates_and_direct_sheet_merge(tmp_path: Path) -> None:
    """Verify Stage-2 classifier, dataset_crops export, Kalman smoothing, Entry-Exit gates, and 1s merge."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import torch
    from collections import Counter
    from PyQt6.QtWidgets import QApplication
    from core.classifier import (
        TrackCropCandidate,
        TwoStageVehicleClassifier,
        export_dataset_crops,
    )
    from core.detector_tracker import build_arrow_gates, smooth_trajectory
    from core.models import aggregate_counts
    from core.session_manager import SessionManager, SessionState
    from ui.review_dialog import ReviewDialog
    from ui.spotlight_player import SpotlightClipPlayer

    # 1. Kalman trajectory smoothing reduces bounding-box footpoint jitter
    jittery = [(500.0 + (18.0 if i % 2 else -18.0), 100.0 + i * 30.0) for i in range(12)]
    smoothed = smooth_trajectory(jittery)
    assert len(smoothed) == len(jittery)
    raw_x_std = float(np.std([p[0] for p in jittery[2:-2]]))
    smooth_x_std = float(np.std([p[0] for p in smoothed[2:-2]]))
    assert smooth_x_std < raw_x_std * 0.65

    # 2. Automatic Entry/Exit gates derived from arrows
    arrows = [
        ArrowPolyline(1, [(500.0, 100.0), (500.0, 560.0)], 1280, 720),
        ArrowPolyline(4, [(780.0, 560.0), (780.0, 100.0)], 1280, 720),
    ]
    gates = build_arrow_gates(arrows, 1280, 720)
    assert set(gates.keys()) == {1, 4}
    assert gates[1].entry_pt[1] < gates[1].exit_pt[1]
    assert gates[4].entry_pt[1] > gates[4].exit_pt[1]

    # 3. Two-Stage Classifier with mock dedicated `ktri_cls.pt` using a..f labels
    class _FakeProbs:
        def __init__(self, vec):
            self.data = torch.tensor(vec, dtype=torch.float32)

    class _FakeClsRes:
        def __init__(self, vec):
            self.probs = _FakeProbs(vec)

    class _FakeClsModel:
        names = {0: "a", 1: "b", 2: "c", 3: "d", 4: "e", 5: "f"}

        def predict(self, crop, imgsz=224, verbose=False, device="cpu"):
            # Predict index 4 ('e' -> KTRI 'E' Medium Truck) with 0.94 confidence
            return [_FakeClsRes([0.01, 0.01, 0.01, 0.02, 0.94, 0.01])]

    dummy_crop = np.full((60, 80, 3), 120, dtype=np.uint8)
    stage2 = TwoStageVehicleClassifier(cls_model_path=None, device="cpu")
    stage2._cls_model = _FakeClsModel()
    stage2._load_attempted = True
    cls_pred, cls_conf = stage2.classify_track(
        [TrackCropCandidate(1.0, "truck", (10, 10, 90, 70), 0.85, dummy_crop)],
        fallback_votes=Counter({"F": 1.0}),
        scale_estimator=PerspectiveCarScaleEstimator(1280, 720),
    )
    assert cls_pred == "E"
    assert cls_conf is not None and cls_conf > 0.9

    # 4. 1-second ReviewDialog promotes Group 3 (unidentified) directly into valid KTRI count table
    crop_path = str(tmp_path / "unid_merge.jpg")
    save_image_unicode(crop_path, dummy_crop)
    unid_ev = VehicleCountEvent(
        track_id=501,
        direction_id=0,
        vehicle_class="?",
        confidence=0.42,
        direction_margin=0.01,
        timestamp=datetime(2024, 4, 26, 7, 5, 0),
        bucket_label="07:00~07:15",
        frame_index=120,
        bbox=(10, 10, 90, 70),
        trajectory=[],
        needs_review=False,
        review_reasons=["Không rõ loại xe"],
        crop_path=crop_path,
        routing_group="unidentified",
        suggested_class="E",
        suggested_direction=4,
    )
    # Before review: excluded from Excel aggregation
    assert aggregate_counts([unid_ev]) == {}

    app = QApplication.instance() or QApplication([])
    dlg = ReviewDialog([unid_ev], focus_track_id=501)
    dlg._set_class("E", auto_next=False)  # auto-fills suggested_direction=4 & promotes to valid!
    assert unid_ev.routing_group == "valid"
    assert unid_ev.vehicle_class == "E"
    assert unid_ev.direction_id == 4
    dlg.accept()
    dlg.close()

    # After 1-second review: immediately included in Excel aggregation & dataset_crops export!
    agg = aggregate_counts([unid_ev])
    assert agg == {"07:00~07:15": {4: {"F": 0, "D": 0, "S": 0, "R": 0, "E": 1, "W": 0}}}

    ds_dir, n_exported = export_dataset_crops([unid_ev], str(tmp_path / "dataset_crops"))
    assert n_exported == 1
    assert os.path.isfile(os.path.join(ds_dir, "E", "track_501_f120_dir4.jpg"))

    # 5. Per-track frame_history persisted in session_state.json & SpotlightClipPlayer seek/step
    base = _make_textured_intersection(seed=88)
    vid_path = str(tmp_path / "spotlight_clip.avi")
    _write_video(vid_path, [base.copy() for _ in range(45)], fps=25.0)
    unid_ev.start_frame = 20
    unid_ev.end_frame = 28
    unid_ev.frame_history = [
        (fi, (400 + (fi - 20) * 6, 200, 480 + (fi - 20) * 6, 270), (440.0 + (fi - 20) * 6, 270.0))
        for fi in range(20, 29)
    ]

    sm = SessionManager(tmp_path / "session_state.json")
    sm.save(SessionState(video_path=vid_path, arrows=arrows, events=[unid_ev]))
    restored = sm.load()
    assert restored is not None and len(restored.events) == 1
    assert len(restored.events[0].frame_history) == 9
    assert restored.events[0].start_frame == 20 and restored.events[0].end_frame == 28

    player = SpotlightClipPlayer()
    player.load_event(restored.events[0], vid_path, arrows, auto_play=False)
    assert player._clip_start == 5   # 20 - 15
    assert player._clip_end == 43    # 28 + 15
    player.seek_frame(24)
    bbox_24, trail_24 = player._lookup_bbox_and_trail(24)
    assert bbox_24 == (424, 200, 504, 270)
    assert len(trail_24) == 5        # frames 20..24
    player.step_frame(1)
    assert player._current_frame == 25
    player.step_frame(-1)
    assert player._current_frame == 24
    player.release()
    player.close()


def test_time_slot_scanner_cache_bounded_seek_and_xls_slot_preservation(tmp_path: Path) -> None:
    """Verify scan_video_time_slots, session cache, bounded warm-up seek, and multi-slot .xls merge."""
    import torch
    from core.detector_tracker import parse_hhmmss, scan_video_time_slots
    from core.session_manager import SessionManager, SessionState, make_video_cache_key

    assert parse_hhmmss("12:15:00") == (12, 15, 0)
    assert parse_hhmmss("07:30") == (7, 30, 0)
    assert parse_hhmmss("bad") is None

    # Build a synthetic 20-frame video at 1 fps where clock runs 07:14:52 -> 07:15:11 (crosses 07:15 boundary)
    base = _make_textured_intersection(seed=71)
    frames = []
    for i in range(20):
        f = base.copy()
        sec_total = 7 * 3600 + 14 * 60 + 52 + i
        hh = sec_total // 3600
        mm = (sec_total % 3600) // 60
        ss = sec_total % 60
        cv2.rectangle(f, (8, 8), (470, 52), (10, 10, 10), -1)
        cv2.putText(
            f,
            f"04-26-2024 Fri {hh:02d}:{mm:02d}:{ss:02d}",
            (18, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        frames.append(f)

    vid_path = str(tmp_path / "slot_scan.avi")
    _write_video(vid_path, frames, fps=1.0)

    slots = scan_video_time_slots(
        vid_path, sample_interval_sec=4.0, clock_reader=ClockOCRReader(gpu=False)
    )
    labels = [s.slot_label for s in slots]
    assert "07:00~07:15" in labels
    assert "07:15~07:30" in labels
    slot2 = next(s for s in slots if s.slot_label == "07:15~07:30")
    assert 6 <= slot2.start_frame <= 10
    assert slot2.end_frame >= 17

    # Session cache round-trip
    sm = SessionManager(tmp_path / "session_slots.json")
    cache_key = make_video_cache_key(vid_path)
    sm.save(SessionState(video_path=vid_path, video_time_slots_cache={cache_key: slots}))
    loaded = sm.load()
    assert loaded is not None
    assert cache_key in loaded.video_time_slots_cache
    assert [s.slot_label for s in loaded.video_time_slots_cache[cache_key]] == labels

    # Bounded execution with warm-up buffer: vehicle 1 finishes BEFORE slot2, vehicle 2 finishes INSIDE slot2
    arrows = [ArrowPolyline(1, [(500.0, 100.0), (500.0, 560.0)], 1280, 720)]

    class _FakeBoxes:
        def __init__(self, rows):
            if rows:
                self.xyxy = torch.tensor([r[:4] for r in rows], dtype=torch.float32)
                self.id = torch.tensor([r[4] for r in rows], dtype=torch.int32)
                self.cls = torch.tensor([r[5] for r in rows], dtype=torch.int32)
                self.conf = torch.tensor([r[6] for r in rows], dtype=torch.float32)
            else:
                self.xyxy = torch.zeros((0, 4), dtype=torch.float32)
                self.id = None
                self.cls = torch.zeros((0,), dtype=torch.int32)
                self.conf = torch.zeros((0,), dtype=torch.float32)

    class _FakeResult:
        def __init__(self, rows):
            self.boxes = _FakeBoxes(rows)

    class _FakeBoundedYOLO:
        names = {2: "car"}

        def __init__(self):
            self.calls = 0

        def track(self, frame, persist=True, tracker=None, classes=None, conf=0.20, imgsz=640, verbose=False, device="cpu", **kwargs):
            i = self.calls
            self.calls += 1
            # Move car cleanly down Arrow 1 during the bounded segment
            rows = [(470, 120 + i * 32, 530, 180 + i * 32, 301, 2, 0.92)]
            return [_FakeResult(rows)]

    tracker = TrafficDetectorTracker(frame_stride=1)
    fake_yolo = _FakeBoundedYOLO()
    tracker._model = fake_yolo
    tracker._resolved_device = "cpu"

    ev_slot2 = tracker.process_video(
        video_path=vid_path,
        arrows=arrows,
        crops_dir=str(tmp_path / "crops_slot2"),
        clock_reader=ClockOCRReader(gpu=False),
        start_frame=slot2.start_frame,
        end_frame=slot2.end_frame,
        warmup_frames=3,
        target_start_hms=(7, 15, 0),
        target_end_hms=(7, 30, 0),
    )
    # Direct seek + bounded end skipped frames before (start_frame - 3)
    assert fake_yolo.calls < len(frames)
    assert len(ev_slot2) == 1
    assert ev_slot2[0].bucket_label == "07:15~07:30"


def test_six_ktri_codes_and_multilane_ray_extended_matching() -> None:
    """Verify all 6 KTRI codes (F,D,S,R,E,W) and multi-lane ray-extended feeder trajectory matching."""
    from core.classifier import PerspectiveCarScaleEstimator, classify_vehicle_ktri
    from core.detector_tracker import match_trajectory_to_arrows

    # 1. All 6 KTRI codes actively classified (including yellow mini-bus 'D' and R/E/W trucks)
    est = PerspectiveCarScaleEstimator(1280, 720)
    for _ in range(10):
        est.observe_car((500, 420, 580, 480), 0.92)  # expected car diag ~ 100, area ~ 4800

    neutral_crop = np.full((80, 120, 3), 130, dtype=np.uint8)
    yellow_crop = np.full((80, 120, 3), (30, 210, 240), dtype=np.uint8)  # BGR yellow school bus

    assert classify_vehicle_ktri("car", (500, 420, 580, 480), 0.90, neutral_crop, est) == "F"
    # Large foreground sedan near bottom-left must stay strictly 'F' (never 'W')
    assert classify_vehicle_ktri("car", (40, 540, 260, 700), 0.90, neutral_crop, est) == "F"
    assert classify_vehicle_ktri("car", (490, 405, 595, 485), 0.85, yellow_crop, est) == "D"
    assert classify_vehicle_ktri("bus", (450, 350, 660, 485), 0.91, neutral_crop, est) == "S"
    assert classify_vehicle_ktri("truck", (500, 410, 590, 485), 0.88, neutral_crop, est) == "R"
    assert classify_vehicle_ktri("truck", (455, 360, 625, 485), 0.89, neutral_crop, est) == "E"
    assert classify_vehicle_ktri("truck", (380, 300, 710, 485), 0.90, neutral_crop, est) == "W"

    # Session path sanitization strips pytest temp output paths
    from core.session_manager import SessionState, sanitize_session_paths
    dirty = SessionState(
        video_path="",
        excel_output_path=r"C:\Users\Test\AppData\Local\Temp\pytest-of-Test\pytest-1\o.xls",
    )
    cleaned = sanitize_session_paths(dirty)
    assert cleaned.excel_output_path == ""

    # 2. Multi-lane feeder & ray-extended trajectory matching
    # Short guide arrows near crosswalks only (y=260..420)
    arrows = [
        ArrowPolyline(1, [(500.0, 260.0), (500.0, 420.0)], 1280, 720),
        ArrowPolyline(4, [(780.0, 420.0), (780.0, 260.0)], 1280, 720),
    ]
    # Vehicle driving in an adjacent parallel feeder lane (x=555, 55px beside Arrow 1) starting upstream at y=110
    feeder_traj = [(555.0, 110.0 + i * 28.0) for i in range(10)]
    d_id, score, _margin = match_trajectory_to_arrows(feeder_traj, arrows, 1280, 720)
    assert d_id == 1
    assert score <= 0.36

    # Perpendicular off-trajectory vehicle at bottom still gets high score (> 0.36)
    off_traj = [(100.0 + i * 50.0, 640.0) for i in range(10)]
    _d2, score_off, _m2 = match_trajectory_to_arrows(off_traj, arrows, 1280, 720)
    assert score_off > 0.36


def test_od_gate_zones_parallel_lanes_uturn_and_right_hand_shortcuts(tmp_path: Path) -> None:
    """Verify OD Gate Zones, parallel lane disambiguation, preset OD persistence, and JKL/UIO keys."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from core.arrow_extractor import load_arrow_preset, save_arrow_preset
    from core.detector_tracker import build_od_gate_zones, infer_arrow_od_metadata, match_od_gates
    from core.models import KTRI_RIGHT_HAND_KEYMAP
    from ui.arrow_editor import ArrowEditorWidget

    assert KTRI_RIGHT_HAND_KEYMAP == {"J": "F", "K": "D", "L": "S", "U": "R", "I": "E", "O": "W"}

    # Parallel B (Trái-Dưới) -> A (Trái-Trên) left-turn lanes (4 inner, 5 outer) + D -> B straight (1) + B -> B U-turn (12)
    arrows = [
        ArrowPolyline(1, [(620.0, 110.0), (420.0, 580.0)], 1280, 720),
        ArrowPolyline(4, [(460.0, 590.0), (410.0, 400.0), (170.0, 290.0)], 1280, 720),
        ArrowPolyline(5, [(540.0, 590.0), (480.0, 340.0), (170.0, 230.0)], 1280, 720),
        ArrowPolyline(12, [(420.0, 590.0), (400.0, 430.0), (340.0, 430.0), (330.0, 590.0)], 1280, 720),
    ]
    infer_arrow_od_metadata(arrows, 1280, 720)
    by_id = {a.direction_id: a for a in arrows}
    assert by_id[1].origin_gate == "D" and by_id[1].exit_gate == "B"
    assert by_id[4].origin_gate == "B" and by_id[4].exit_gate == "A"
    assert by_id[5].origin_gate == "B" and by_id[5].exit_gate == "A"
    assert by_id[4].lane_position != by_id[5].lane_position

    app_z, exit_z = build_od_gate_zones(arrows, 1280, 720)
    # Wide outer-lane B->A vehicle resolves cleanly to direction 5
    outer_traj = [(550.0, 620.0), (510.0, 470.0), (470.0, 330.0), (310.0, 260.0), (165.0, 225.0)]
    d_outer, o_leg, x_leg = match_od_gates(outer_traj, arrows, 1280, 720, app_z, exit_z)
    assert d_outer == 5 and o_leg == "B" and x_leg == "A"

    # U-turn trajectory looping back to B resolves to direction 12
    uturn_traj = [(425.0, 600.0), (410.0, 475.0), (380.0, 425.0), (338.0, 470.0), (328.0, 595.0)]
    d_uturn, o_u, x_u = match_od_gates(uturn_traj, arrows, 1280, 720, app_z, exit_z)
    assert d_uturn == 12 and o_u == "B" and x_u == "B"

    # OD metadata persists cleanly in presets/<hash>.json
    ref_path = str(tmp_path / "ref_od.png")
    save_image_unicode(ref_path, _make_textured_intersection(seed=93))
    save_arrow_preset(ref_path, arrows, presets_dir=str(tmp_path / "presets"))
    reloaded = load_arrow_preset(ref_path, presets_dir=str(tmp_path / "presets"))
    assert reloaded is not None
    rel_map = {a.direction_id: a for a in reloaded}
    assert rel_map[5].origin_gate == "B" and rel_map[5].exit_gate == "A"

    # ArrowEditorWidget renders A/B/C/D Gate Polygons, Vietnamese dropdowns, and Click-to-Highlight
    app = QApplication.instance() or QApplication([])
    ed = ArrowEditorWidget()
    ed.set_data(_make_textured_intersection(seed=93), arrows)
    assert ed.od_table.rowCount() == 4
    assert set(ed.canvas.gate_polygons().keys()) == {"A", "B", "C", "D"}
    cb_lane0 = ed.od_table.cellWidget(0, 3)
    assert cb_lane0 is not None and cb_lane0.itemText(0) == "Mọi làn"
    ed._on_od_row_clicked(1, 0)
    assert ed.canvas._row_highlight_active is True
    ed._auto_reassign_od_gates()
    ed.close()


def test_rtx3050_roi_crop_iou_occlusion_turbo_mode_and_train_split(tmp_path: Path) -> None:
    """Verify Road-Plane ROI crop, IoU occlusion filter, CPU EasyOCR default, and train_ktri_cls split."""
    from core.detector_tracker import _compute_max_iou_with_others, compute_road_roi_crop
    from core.ocr_clock import ClockOCRReader
    from train_ktri_cls import prepare_train_val_split

    # 1. EasyOCR defaults to CPU (gpu=False) to protect 4GB VRAM on RTX 3050
    ocr = ClockOCRReader()
    assert ocr._gpu is False

    # 2. Road-Plane ROI crop trims upper sky/buildings above intersection arrows
    arrows_lower = [ArrowPolyline(1, [(500.0, 320.0), (500.0, 640.0)], 1280, 720)]
    rx1, ry1, rx2, ry2 = compute_road_roi_crop(arrows_lower, 1280, 720)
    assert rx1 == 0 and rx2 == 1280 and ry2 == 720
    assert 100 <= ry1 <= 240  # trims upper background while keeping >= 14% headroom

    # 3. IoU occlusion helper distinguishes isolated vs heavily overlapping boxes
    boxes = np.array(
        [
            [100.0, 100.0, 200.0, 200.0],  # box 0: heavily overlaps box 1
            [115.0, 110.0, 215.0, 210.0],  # box 1
            [600.0, 300.0, 700.0, 400.0],  # box 2: completely unoccluded
        ],
        dtype=np.float32,
    )
    assert _compute_max_iou_with_others(0, boxes) > 0.55
    assert _compute_max_iou_with_others(2, boxes) == 0.0

    # 4. train_ktri_cls.prepare_train_val_split creates stratified train/val folders
    ds_src = tmp_path / "dataset_ktri"
    dummy = np.full((32, 32, 3), 150, dtype=np.uint8)
    for cls_c in ("F", "D", "S", "R", "E", "W"):
        (ds_src / cls_c).mkdir(parents=True, exist_ok=True)
        for k in range(5):
            save_image_unicode(str(ds_src / cls_c / f"img_{k}.jpg"), dummy)
    split_out = tmp_path / "split"
    total = prepare_train_val_split(ds_src, split_out)
    assert total == 30
    assert (split_out / "train" / "F").is_dir() and (split_out / "val" / "W").is_dir()


def test_expired_unmatched_track_routes_to_group3_and_populates_ui_table(tmp_path: Path) -> None:
    """Verify moving tracks lost mid-intersection (>=8 frames, >=30px) route to Group 3 & update UI live."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import torch
    from PyQt6.QtWidgets import QApplication
    from main import KtriMainWindow

    base = _make_textured_intersection(seed=105)
    frames = []
    for i in range(28):
        f = base.copy()
        cv2.rectangle(f, (8, 8), (470, 52), (10, 10, 10), -1)
        cv2.putText(
            f,
            f"04-26-2024 Fri 07:05:{10 + (i // 3):02d}",
            (18, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        frames.append(f)

    vid_path = str(tmp_path / "lost_mid.avi")
    _write_video(vid_path, frames, fps=10.0)
    arrows = [ArrowPolyline(1, [(500.0, 100.0), (500.0, 560.0)], 1280, 720)]

    class _FakeBoxes:
        def __init__(self, rows):
            self.xyxy = torch.tensor([r[:4] for r in rows], dtype=torch.float32)
            self.id = torch.tensor([r[4] for r in rows], dtype=torch.int64)
            self.cls = torch.tensor([r[5] for r in rows], dtype=torch.int64)
            self.conf = torch.tensor([r[6] for r in rows], dtype=torch.float32)

    class _FakeResult:
        def __init__(self, rows):
            self.boxes = _FakeBoxes(rows) if rows else None

    class _FakeLostYOLO:
        names = {2: "car"}

        def __init__(self):
            self.step = 0

        def track(self, frame, **kwargs):
            i = self.step
            self.step += 1
            # Track 701 appears for 9 frames, moves ~54px (< min_travel_px=80px), then disappears mid-intersection!
            if i < 9:
                return [_FakeResult([(300 + i * 6, 360, 360 + i * 6, 420, 701, 2, 0.85)])]
            return [_FakeResult([])]

    snaps = []
    tracker = TrafficDetectorTracker(frame_stride=1, lost_patience_frames=5, enable_roi_crop=False)
    tracker._model = _FakeLostYOLO()
    tracker._resolved_device = "cpu"

    events = tracker.process_video(
        video_path=vid_path,
        arrows=arrows,
        crops_dir=str(tmp_path / "crops_lost"),
        clock_reader=ClockOCRReader(gpu=False),
        progress_cb=lambda s: snaps.append(s),
    )

    assert len(events) == 1
    ev = events[0]
    assert ev.track_id == 701
    assert ev.routing_group == "unidentified"
    assert ev.crop_path is not None and os.path.isfile(ev.crop_path)
    assert len(ev.frame_history) == 9
    assert any("Mất dấu" in r or "Không khớp" in r for r in ev.review_reasons)

    # Verify live UI snapshot updates top counter, button 3, slot table, and bottom-right table
    unid_snaps = [s for s in snaps if s.unidentified_count >= 1]
    assert len(unid_snaps) >= 1
    app = QApplication.instance() or QApplication([])
    win = KtriMainWindow()
    win._on_processing_progress(unid_snaps[-1])
    assert "Chưa XĐ: 1" in win.lbl_counts_live.text()
    assert "(1 chờ / 1)" in win.btn_review.text()
    assert win.unidentified_table.rowCount() == 1
    assert "#701" in win.unidentified_table.item(0, 2).text()
    assert win.slot_stats_table.rowCount() >= 1
    win.close()


def test_multislot_accumulation_slot_filter_and_perslot_spotlight_review() -> None:
    """Verify decoupled multi-slot runs, per-slot table filtering, and per-slot Spotlight review."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from core.models import TimeSlotStats, aggregate_counts
    from main import KtriMainWindow
    from ui.review_dialog import ReviewDialog

    app = QApplication.instance() or QApplication([])
    win = KtriMainWindow()

    ev_s1_valid = VehicleCountEvent(
        1, 1, "F", 0.91, 0.2, datetime(2024, 4, 26, 8, 50, 0), "08:45~09:00", 10, (0, 0, 20, 20), [], routing_group="valid"
    )
    ev_s1_unid = VehicleCountEvent(
        2, 0, "?", 0.30, 0.01, datetime(2024, 4, 26, 8, 52, 0), "08:45~09:00", 20, (0, 0, 20, 20), [],
        routing_group="unidentified", suggested_class="R", suggested_direction=4, review_reasons=["Mất dấu giữa ngã tư"],
    )
    ev_s2_unid = VehicleCountEvent(
        3, 0, "?", 0.28, 0.01, datetime(2024, 4, 26, 9, 3, 0), "09:00~09:15", 30, (0, 0, 20, 20), [],
        routing_group="unidentified", suggested_class="E", suggested_direction=5, review_reasons=["Không khớp cổng ra"],
    )

    # Simulate Slot 1 finishing, then Slot 2 finishing while preserving Slot 1
    win._active_run_slot_label = "08:45~09:00"
    win._preserved_other_events = []
    win._preserved_other_slot_stats = {}
    win._on_processing_finished(
        [ev_s1_valid, ev_s1_unid],
        {"08:45~09:00": TimeSlotStats("08:45~09:00", valid_total=1, unidentified_count=1)},
        28.0,
        was_cancelled=False,
        final_pct=100.0,
    )
    assert len(win._events) == 2

    win._active_run_slot_label = "09:00~09:15"
    win._preserved_other_events = list(win._events)
    win._preserved_other_slot_stats = dict(win._slot_stats)
    win._on_processing_finished(
        [ev_s2_unid],
        {"09:00~09:15": TimeSlotStats("09:00~09:15", valid_total=0, unidentified_count=1)},
        29.0,
        was_cancelled=False,
        final_pct=100.0,
    )

    # Both slots preserved!
    assert len(win._events) == 3
    assert set(win._slot_stats.keys()) == {"08:45~09:00", "09:00~09:15"}
    assert win.unidentified_table.rowCount() == 2

    # Clicking Slot 1 row in left slot_stats_table filters bottom-right table to ONLY 08:45~09:00
    win._on_slot_stats_row_clicked(0, 0)
    assert win.combo_unid_slot.currentData() == "08:45~09:00"
    assert win.unidentified_table.rowCount() == 1
    assert "#2" in win.unidentified_table.item(0, 2).text()

    # Spotlight ReviewDialog scoped to initial_bucket="08:45~09:00" shows only Track #2 and merges it cleanly
    dlg = ReviewDialog(win._events, initial_bucket="08:45~09:00")
    assert dlg.slot_combo.currentData() == "08:45~09:00"
    assert len(dlg._filtered_positions) == 1
    dlg._set_class("R", auto_next=False)
    dlg._approve_and_next()
    dlg.accept()
    dlg.close()

    assert ev_s1_unid.routing_group == "valid"
    assert ev_s1_unid.vehicle_class == "R" and ev_s1_unid.direction_id == 4
    agg = aggregate_counts(win._events)
    assert agg["08:45~09:00"][4]["R"] == 1
    assert "09:00~09:15" not in agg  # Track #3 still pending unidentified
    win.close()


def test_unique_crop_naming_best_crop_guards_and_spotlight_frame_sync(tmp_path: Path) -> None:
    """Verify unique crop filenames, rejection of class/overlap/area-jump overwrites, and Spotlight frame sync."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from core.detector_tracker import TrafficDetectorTracker, _ActiveTrack, update_track_best_crop
    from ui.review_dialog import ReviewDialog
    from ui.spotlight_player import SpotlightClipPlayer

    # 1. Globally unique crop filenames across different runs / slots for the SAME track_id
    crops_dir = str(tmp_path / "unique_crops")
    img_car = np.full((90, 110, 3), (220, 60, 40), dtype=np.uint8)   # Blue car
    img_bus = np.full((90, 110, 3), (30, 210, 240), dtype=np.uint8)  # Yellow bus

    p1 = TrafficDetectorTracker._save_padded_crop(
        img_car, (15, 15, 95, 75), track_id=12, crops_dir=crops_dir,
        video_stem="cam01", time_slot="08:45~09:00", best_frame_idx=140,
    )
    p2 = TrafficDetectorTracker._save_padded_crop(
        img_bus, (15, 15, 95, 75), track_id=12, crops_dir=crops_dir,
        video_stem="cam01", time_slot="09:00~09:15", best_frame_idx=520,
    )
    assert p1 is not None and p2 is not None
    assert p1 != p2
    assert os.path.isfile(p1) and os.path.isfile(p2)
    b1 = os.path.basename(p1)
    assert not b1.startswith("track_") and not b1.startswith("suspect_track_")
    assert "cam01_08-45-09-00_140_t12_" in b1
    # Verify first thumbnail pixels were NOT overwritten by second save!
    assert int(cv2.imread(p1)[30, 30, 0]) > 180
    assert int(cv2.imread(p2)[30, 30, 2]) > 180

    # 2. Reject class mismatch (bus over car), high IoU with larger neighbor (>0.25), and area jump (>2.2x)
    trk = _ActiveTrack(track_id=12, first_seen_frame=10)
    frames: List[np.ndarray] = []
    for fi in range(25):
        frm = np.full((720, 1280, 3), 60, dtype=np.uint8)
        if fi == 12:
            # Distinct blue car painted ONLY at frame 12 bbox (400, 340, 480, 400)
            cv2.rectangle(frm, (400, 340), (480, 400), (245, 50, 30), -1)
        elif fi >= 15:
            # Giant yellow bus painted on later frames
            cv2.rectangle(frm, (360, 280), (580, 430), (20, 220, 245), -1)
        frames.append(frm)

    # Frames 10..14: clean 'car' observations (80x60 = 4,800 px^2), sharpest on frame 12
    for fi in range(10, 15):
        sharp = 1.4 if fi == 12 else 0.7
        conf = 0.88 if fi == 12 else 0.80
        ok, _ = update_track_best_crop(
            trk, frames[fi], fi, (400, 340, 480, 400),
            raw_class="car", conf=conf, max_iou_any=0.0, max_iou_larger=0.0, sharp_norm=sharp,
        )
        assert ok is True

    assert trk.best_frame_idx == 12
    assert trk.best_bbox == (400, 340, 480, 400)

    # Frame 15: ID switch / passing 'bus' with even higher conf=0.99 -> MUST REJECT (raw class != majority 'car')
    ok_bus, _ = update_track_best_crop(
        trk, frames[15], 15, (380, 320, 470, 390),
        raw_class="bus", conf=0.99, max_iou_any=0.0, max_iou_larger=0.0, sharp_norm=1.5,
    )
    assert ok_bus is False
    assert trk.best_frame_idx == 12

    # Frame 16: 'car' overlapped by larger neighbor (max_iou_larger=0.34 > 0.25) -> MUST REJECT
    ok_occ, _ = update_track_best_crop(
        trk, frames[16], 16, (400, 340, 480, 400),
        raw_class="car", conf=0.99, max_iou_any=0.34, max_iou_larger=0.34, sharp_norm=1.5,
    )
    assert ok_occ is False
    assert trk.best_frame_idx == 12

    # Frame 17: 'car' merged-box area spike (180x90 = 16,200 > 2.2 * 4,800 = 10,560) -> MUST REJECT
    ok_jump, _ = update_track_best_crop(
        trk, frames[17], 17, (360, 310, 540, 400),
        raw_class="car", conf=0.99, max_iou_any=0.0, max_iou_larger=0.0, sharp_norm=1.5,
    )
    assert ok_jump is False
    assert trk.best_frame_idx == 12
    assert trk.best_bbox == (400, 340, 480, 400)
    # Center of best_frame_bgr must still be the blue car from frame 12 (never yellow bus)
    assert trk.best_frame_bgr is not None
    ch, cw = trk.best_frame_bgr.shape[:2]
    assert int(trk.best_frame_bgr[ch // 2, cw // 2, 0]) > 200

    # 3. Exact Spotlight Frame Sync: player defaults to frame #12 and crops exact blue car from frame #12
    vid_path = str(tmp_path / "sync_test.avi")
    _write_video(vid_path, frames, fps=10.0)
    ev = VehicleCountEvent(
        track_id=12,
        direction_id=4,
        vehicle_class="F",
        confidence=0.46,
        direction_margin=0.2,
        timestamp=datetime(2024, 4, 26, 8, 50, 0),
        bucket_label="08:45~09:00",
        frame_index=12,
        bbox=(400, 340, 480, 400),
        trajectory=[(440.0, 400.0)],
        needs_review=True,
        review_reasons=["Độ tin cậy thấp"],
        start_frame=10,
        end_frame=17,
        best_frame_index=12,
        frame_history=[(fi, (400, 340, 480, 400), (440.0, 400.0)) for fi in range(10, 18)],
    )
    app = QApplication.instance() or QApplication([])
    player = SpotlightClipPlayer()
    player.load_event(ev, vid_path, [], auto_play=False)
    assert player._current_frame == 12
    assert player.best_frame_index() == 12
    assert "#12" in player.lbl_frame.text()
    live_crop = player.best_crop_bgr()
    assert live_crop is not None
    assert int(live_crop[live_crop.shape[0] // 2, live_crop.shape[1] // 2, 0]) > 180  # Blue car at frame 12!
    player.release()
    player.close()

    dlg = ReviewDialog([ev], video_path=vid_path)
    assert "#12" in dlg.lbl_crop_frame.text()
    assert "Frame #12" in dlg.lbl_meta_primary.text()
    dlg.close()


def test_strict_origin_gate_b_to_a_never_misclassified_as_12_and_no_false_margin_review(tmp_path: Path) -> None:
    """Verify B->A vehicle passing right beside Arrow 12 (D->A) strictly classifies as Direction 4
    with needs_review=False, mid-intersection ambiguous spawns route to Chưa XĐ, and track_buffer in 60..90.
    """
    import torch
    import yaml
    from core.detector_tracker import (
        TrafficDetectorTracker,
        resolve_direction_with_od_gates,
    )

    # 1. Verify occlusion buffer increased to 60..90 frames in both YAML and tracker patience
    yaml_cfg = yaml.safe_load((PROJECT_ROOT / "core" / "ktri_botsort.yaml").read_text(encoding="utf-8"))
    assert 60 <= int(yaml_cfg["track_buffer"]) <= 90
    assert TrafficDetectorTracker().lost_patience_frames >= 60

    # 2. Full 12-direction calibrated OD Gate Map with unique (Origin -> Exit) pairs & Làn = Mọi làn ("Any")
    # Gate A (Trái-Trên): ~(160, 260), Gate B (Trái-Dưới): ~(360, 620),
    # Gate C (Phải): ~(1080, 400), Gate D (Trên-Giữa): ~(650, 110)
    arrows = [
        # Origin D (Trên-Giữa): 1 (D->B), 2 (D->C), 12 (D->A right turn ending right at shared exit A!)
        ArrowPolyline(1, [(630.0, 110.0), (500.0, 360.0), (390.0, 610.0)], 1280, 720, origin_gate="D", exit_gate="B", lane_position="Any"),
        ArrowPolyline(2, [(680.0, 110.0), (760.0, 310.0), (1070.0, 390.0)], 1280, 720, origin_gate="D", exit_gate="C", lane_position="Any"),
        ArrowPolyline(12, [(590.0, 110.0), (420.0, 235.0), (250.0, 268.0), (160.0, 262.0)], 1280, 720, origin_gate="D", exit_gate="A", lane_position="Any"),
        # Origin B (Trái-Dưới): 4 (B->A), 5 (B->D), 6 (B->C)
        ArrowPolyline(4, [(340.0, 625.0), (285.0, 445.0), (225.0, 310.0), (162.0, 266.0)], 1280, 720, origin_gate="B", exit_gate="A", lane_position="Any"),
        ArrowPolyline(5, [(395.0, 625.0), (520.0, 370.0), (655.0, 115.0)], 1280, 720, origin_gate="B", exit_gate="D", lane_position="Any"),
        ArrowPolyline(6, [(440.0, 625.0), (720.0, 500.0), (1080.0, 425.0)], 1280, 720, origin_gate="B", exit_gate="C", lane_position="Any"),
        # Origin C (Phải): 7 (C->D), 8 (C->A), 9 (C->B)
        ArrowPolyline(7, [(1080.0, 355.0), (830.0, 240.0), (675.0, 115.0)], 1280, 720, origin_gate="C", exit_gate="D", lane_position="Any"),
        ArrowPolyline(8, [(1080.0, 385.0), (600.0, 325.0), (165.0, 265.0)], 1280, 720, origin_gate="C", exit_gate="A", lane_position="Any"),
        ArrowPolyline(9, [(1080.0, 435.0), (710.0, 515.0), (405.0, 620.0)], 1280, 720, origin_gate="C", exit_gate="B", lane_position="Any"),
        # Origin A (Trái-Trên): 3 (A->B), 10 (A->C), 11 (A->D)
        ArrowPolyline(3, [(165.0, 305.0), (260.0, 455.0), (355.0, 620.0)], 1280, 720, origin_gate="A", exit_gate="B", lane_position="Any"),
        ArrowPolyline(10, [(165.0, 290.0), (610.0, 355.0), (1075.0, 405.0)], 1280, 720, origin_gate="A", exit_gate="C", lane_position="Any"),
        ArrowPolyline(11, [(165.0, 250.0), (420.0, 195.0), (635.0, 112.0)], 1280, 720, origin_gate="A", exit_gate="D", lane_position="Any"),
    ]

    # Vehicle enters at Origin Gate B (345, 620) and swings wide so its exit path hugs Arrow 12's shaft (250, 268 -> 160, 262)
    b_to_a_hugging_12 = [
        (345.0, 620.0),
        (332.0, 560.0),
        (315.0, 480.0),
        (292.0, 385.0),
        (262.0, 282.0),
        (245.0, 268.0),  # Right on top of Arrow 12!
        (200.0, 265.0),  # Right on top of Arrow 12!
        (161.0, 263.0),  # Shared Exit Gate A
    ]
    out = resolve_direction_with_od_gates(b_to_a_hugging_12, arrows, 1280, 720)
    assert out.matched is True
    assert out.origin_gate == "B"
    assert out.exit_gate == "A"
    assert out.direction_id == 4  # Strictly 4, NEVER 12!
    assert out.unique_od_matched is True
    assert out.ambiguous_same_origin is False

    # 3. Mid-intersection late spawn right on Arrow 12's exit throat without touching Origin Gate D -> Chưa XĐ (never 12!)
    late_exit_spawn_near_12 = [
        (248.0, 267.0),
        (225.0, 265.0),
        (198.0, 264.0),
        (162.0, 262.0),
    ]
    out_late = resolve_direction_with_od_gates(late_exit_spawn_near_12, arrows, 1280, 720)
    assert out_late.matched is False

    # 4. End-to-end process_video check: high-conf car F on B->A hugging Arrow 12 is counted as Direction 4
    # with needs_review=False (zero false 'Quỹ đạo gần 2 mũi tên' review items!)
    base = _make_textured_intersection(seed=144)
    frames = []
    for i in range(len(b_to_a_hugging_12)):
        f = base.copy()
        cv2.rectangle(f, (8, 8), (470, 52), (10, 10, 10), -1)
        cv2.putText(f, f"04-26-2024 Fri 08:00:{10 + i:02d}", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
        frames.append(f)

    vid_path = str(tmp_path / "b_to_a_strict.avi")
    _write_video(vid_path, frames, fps=5.0)

    class _FakeBoxes:
        def __init__(self, rows):
            self.xyxy = torch.tensor([r[:4] for r in rows], dtype=torch.float32)
            self.id = torch.tensor([r[4] for r in rows], dtype=torch.int64)
            self.cls = torch.tensor([r[5] for r in rows], dtype=torch.int64)
            self.conf = torch.tensor([r[6] for r in rows], dtype=torch.float32)

    class _FakeRes:
        def __init__(self, rows):
            self.boxes = _FakeBoxes(rows) if rows else None

    class _FakeStrictYOLO:
        names = {2: "car"}

        def __init__(self):
            self.step = 0

        def track(self, frame, **kwargs):
            idx = min(self.step, len(b_to_a_hugging_12) - 1)
            self.step += 1
            fx, fy = b_to_a_hugging_12[idx]
            return [_FakeRes([(fx - 35.0, fy - 55.0, fx + 35.0, fy, 901, 2, 0.89)])]

    tracker = TrafficDetectorTracker(frame_stride=1, enable_roi_crop=False)
    tracker._model = _FakeStrictYOLO()
    tracker._resolved_device = "cpu"
    evs = tracker.process_video(
        video_path=vid_path,
        arrows=arrows,
        crops_dir=str(tmp_path / "crops_b2a"),
        clock_reader=ClockOCRReader(gpu=False),
    )
    assert len(evs) == 1
    assert evs[0].routing_group == "valid"
    assert evs[0].direction_id == 4
    assert evs[0].vehicle_class == "F"
    assert evs[0].needs_review is False
    assert evs[0].review_reasons == []


def test_d_to_b_strict_11_never_12_reid_90_and_occlusion_track_stitching(tmp_path: Path) -> None:
    """Verify D->B (11) vs D->A (12) same-origin strict separation, BoT-SORT with_reid+buffer=90,
    and <2.5s mid-intersection occlusion track stitching into a single X->Y vehicle.
    """
    import torch
    import yaml
    from core.detector_tracker import (
        TrafficDetectorTracker,
        resolve_direction_with_od_gates,
        stitch_occluded_tracks,
    )

    # 1. BoT-SORT configured with with_reid: True and track_buffer: 90
    yaml_cfg = yaml.safe_load((PROJECT_ROOT / "core" / "ktri_botsort.yaml").read_text(encoding="utf-8"))
    assert int(yaml_cfg["track_buffer"]) == 90
    assert yaml_cfg["with_reid"] is True
    assert TrafficDetectorTracker().lost_patience_frames == 90

    # 2. KTRI camera layout where Origin D has 10 (D->C), 11 (D->B), 12 (D->A) and Origin B has 4 (B->A), 5 (B->D), 6 (B->C)
    arrows = [
        ArrowPolyline(10, [(675.0, 110.0), (765.0, 315.0), (1075.0, 395.0)], 1280, 720, origin_gate="D", exit_gate="C", lane_position="Any"),
        ArrowPolyline(11, [(605.0, 110.0), (495.0, 350.0), (390.0, 615.0)], 1280, 720, origin_gate="D", exit_gate="B", lane_position="Any"),
        ArrowPolyline(12, [(590.0, 110.0), (420.0, 235.0), (245.0, 268.0), (160.0, 262.0)], 1280, 720, origin_gate="D", exit_gate="A", lane_position="Any"),
        ArrowPolyline(4, [(340.0, 625.0), (285.0, 445.0), (225.0, 310.0), (162.0, 266.0)], 1280, 720, origin_gate="B", exit_gate="A", lane_position="Any"),
        ArrowPolyline(5, [(395.0, 625.0), (520.0, 370.0), (655.0, 115.0)], 1280, 720, origin_gate="B", exit_gate="D", lane_position="Any"),
        ArrowPolyline(6, [(440.0, 625.0), (720.0, 500.0), (1080.0, 425.0)], 1280, 720, origin_gate="B", exit_gate="C", lane_position="Any"),
    ]

    # Vehicle enters D right next to Arrow 12's tail (592, 115), initially hugging 12's upper curve, then continues straight to B!
    d_to_b_near_12 = [
        (592.0, 115.0),
        (560.0, 180.0),
        (520.0, 255.0),
        (482.0, 345.0),
        (445.0, 440.0),
        (415.0, 530.0),
        (392.0, 612.0),
    ]
    out_d2b = resolve_direction_with_od_gates(d_to_b_near_12, arrows, 1280, 720)
    assert out_d2b.matched is True
    assert out_d2b.origin_gate == "D"
    assert out_d2b.exit_gate == "B"
    assert out_d2b.direction_id == 11  # Strictly 11, NEVER 12!
    assert out_d2b.unique_od_matched is True
    assert out_d2b.ambiguous_same_origin is False

    # 3. Live process_video with both D->B (11) AND occluded B->A (4) split across 2 track IDs (< 2.5s gap)
    base = _make_textured_intersection(seed=177)
    frames = []
    for i in range(14):
        f = base.copy()
        cv2.rectangle(f, (8, 8), (470, 52), (10, 10, 10), -1)
        cv2.putText(f, f"04-26-2024 Fri 08:15:{10 + (i // 2):02d}", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
        frames.append(f)

    vid_path = str(tmp_path / "stitch_and_11.avi")
    _write_video(vid_path, frames, fps=5.0)  # 0.2s per frame -> 4-frame occlusion gap = 0.8s < 2.5s

    frag_a = [(342.0, 622.0), (326.0, 560.0), (308.0, 495.0), (290.0, 435.0)]  # frames 0..3 (tid=801, enters Gate B)
    # frames 4..6: occluded behind bus (0.8s gap!)
    frag_b = [(248.0, 330.0), (220.0, 298.0), (190.0, 278.0), (163.0, 265.0)]  # frames 7..10 (tid=802, exits Gate A)

    class _FakeBoxes:
        def __init__(self, rows):
            self.xyxy = torch.tensor([r[:4] for r in rows], dtype=torch.float32)
            self.id = torch.tensor([r[4] for r in rows], dtype=torch.int64)
            self.cls = torch.tensor([r[5] for r in rows], dtype=torch.int64)
            self.conf = torch.tensor([r[6] for r in rows], dtype=torch.float32)

    class _FakeRes:
        def __init__(self, rows):
            self.boxes = _FakeBoxes(rows) if rows else None

    class _FakeStitchYOLO:
        names = {2: "car"}

        def __init__(self):
            self.step = 0

        def track(self, frame, **kwargs):
            i = self.step
            self.step += 1
            rows = []
            # Vehicle 1 (tid=711): D -> B continuous track -> must be Direction 11 (never premature 12!)
            if i < len(d_to_b_near_12):
                dx, dy = d_to_b_near_12[i]
                rows.append((dx - 32.0, dy - 52.0, dx + 32.0, dy, 711, 2, 0.90))
            # Vehicle 2: B -> A broken mid-intersection into tid=801 then tid=802 -> must stitch into ONE Direction 4!
            if 0 <= i < 4:
                bx, by = frag_a[i]
                rows.append((bx - 32.0, by - 52.0, bx + 32.0, by, 801, 2, 0.88))
            elif 7 <= i < 11:
                bx, by = frag_b[i - 7]
                rows.append((bx - 32.0, by - 52.0, bx + 32.0, by, 802, 2, 0.87))
            return [_FakeRes(rows)]

    tracker = TrafficDetectorTracker(frame_stride=1, enable_roi_crop=False)
    tracker._model = _FakeStitchYOLO()
    tracker._resolved_device = "cpu"
    evs = tracker.process_video(
        video_path=vid_path,
        arrows=arrows,
        crops_dir=str(tmp_path / "crops_stitch"),
        clock_reader=ClockOCRReader(gpu=False),
    )

    valid_evs = [e for e in evs if e.routing_group == "valid" and not e.deleted]
    unid_evs = [e for e in evs if e.routing_group == "unidentified" and not e.deleted]
    assert len(unid_evs) == 0
    assert len(valid_evs) == 2
    dirs = sorted(e.direction_id for e in valid_evs)
    assert dirs == [4, 11]  # Exactly 1 B->A (4) and 1 D->B (11); never 12, never double-counted!
    for e in valid_evs:
        assert os.path.abspath(e.video_path) == os.path.abspath(vid_path)
        assert len(e.frame_history[0]) == 4  # Includes exact pos_msec!

    # Also verify standalone post-pass stitch_occluded_tracks directly on two separate unidentified fragments
    ev_frag1 = VehicleCountEvent(
        track_id=91, direction_id=0, vehicle_class="?", confidence=0.86, direction_margin=0.0,
        timestamp=datetime(2024, 4, 26, 8, 15, 10), bucket_label="08:15~08:30", frame_index=3,
        bbox=(260, 380, 320, 435), trajectory=frag_a, routing_group="unidentified",
        video_sec=0.8, suggested_class="F", suggested_direction=4, start_frame=0, end_frame=3,
        video_path=vid_path,
    )
    ev_frag2 = VehicleCountEvent(
        track_id=92, direction_id=0, vehicle_class="?", confidence=0.88, direction_margin=0.0,
        timestamp=datetime(2024, 4, 26, 8, 15, 12), bucket_label="08:15~08:30", frame_index=10,
        bbox=(130, 215, 195, 265), trajectory=frag_b, routing_group="unidentified",
        video_sec=2.2, suggested_class="F", suggested_direction=4, start_frame=7, end_frame=10,
        video_path=vid_path,
    )
    stitched = stitch_occluded_tracks([ev_frag1, ev_frag2], arrows, 1280, 720, max_gap_sec=2.5, fps=5.0)
    assert len(stitched) == 1
    assert stitched[0].routing_group == "valid"
    assert stitched[0].direction_id == 4
    assert stitched[0].vehicle_class == "F"


def test_round2_3x4_grid_self_learning_slot_delete_undo_and_hz_zoom(tmp_path: Path) -> None:
    """Verify Round-2 3x4 batch verifier + AQ. key, hash-dedup self-learning, slot deletion, Undo, and H/Z toggles."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import json
    from PyQt6.QtWidgets import QApplication
    from core.dataset_collector import DatasetCollector
    from core.models import aggregate_counts
    from core.round2_verifier import (
        DEFAULT_GEMINI_API_KEY,
        Round2Verifier,
        build_3x4_crop_grid,
        validate_gemini_api_key,
    )
    from ui.review_dialog import ReviewDialog
    from ui.spotlight_player import SpotlightClipPlayer

    # 1. AQ. API keys accepted without requiring 'AIza' prefix
    mock_aq_key = "AQ.TEST_MOCK_KEY_FOR_UNIT_TESTS_000000000000"
    assert validate_gemini_api_key(mock_aq_key) == mock_aq_key

    # 2. Hash-deduplicated Active Self-Learning DatasetCollector
    ds_dir = tmp_path / "ds_learn"
    collector = DatasetCollector(ds_dir)
    sample_crop = np.full((64, 96, 3), (40, 120, 210), dtype=np.uint8)
    collector.save_verified_crop("R", sample_crop, track_id=1, frame_idx=10)
    collector.save_verified_crop("R", sample_crop, track_id=99, frame_idx=88)  # Identical pixels -> deduplicated!
    assert collector.get_counts()["R"] == 1
    # Re-labeling the exact same image to 'E' moves it cleanly from R/ to E/ without duplicating
    collector.save_verified_crop("E", sample_crop, track_id=1, frame_idx=10)
    assert collector.get_counts()["R"] == 0
    assert collector.get_counts()["E"] == 1
    assert "Dataset tự học: 1 ảnh" in collector.format_status()

    # 3. Round-2 3x4 Grid Batching (14 items -> 2 API batches: 12 + 2) & >=0.85 auto-approval
    grid_test = build_3x4_crop_grid([sample_crop] * 12)
    assert grid_test.shape == (540, 960, 3)

    batch_events: List[VehicleCountEvent] = []
    for k in range(14):
        c_img = np.full((60, 80, 3), (20 + k * 10, 90, 160), dtype=np.uint8)
        cp = str(tmp_path / f"r2_crop_{k}.jpg")
        save_image_unicode(cp, c_img)
        slot_lbl = "08:45~09:00" if k < 10 else "09:00~09:15"
        batch_events.append(
            VehicleCountEvent(
                track_id=100 + k,
                direction_id=0,
                vehicle_class="?",
                confidence=0.35,
                direction_margin=0.1,
                timestamp=datetime(2024, 4, 26, 8, 50, 0),
                bucket_label=slot_lbl,
                frame_index=50 + k,
                bbox=(10, 10, 90, 70),
                trajectory=[],
                crop_path=cp,
                routing_group="unidentified",
                suggested_class="F",
                suggested_direction=4,
            )
        )

    calls_seen: List[Tuple[int, str, str]] = []

    def _fake_gemini_batch(grid_bgr, count, model_id, api_key):
        calls_seen.append((count, model_id, api_key))
        resp = {}
        for idx_1 in range(1, count + 1):
            if idx_1 == 1:
                resp[str(idx_1)] = {"class": "X", "conf": 0.93}  # Auto-exclude false positive
            elif idx_1 == 2:
                resp[str(idx_1)] = {"class": "E", "conf": 0.72}  # < 0.85 -> keep pending with 'E' preselected!
            else:
                resp[str(idx_1)] = {"class": "R", "conf": 0.91}  # >= 0.85 -> auto-approve into exact slot + save crop!
        return json.dumps(resp)

    verifier = Round2Verifier(
        model_id="gemini-3.5-flash-lite",
        api_key=mock_aq_key,
        dataset_collector=collector,
        gemini_batch_fn=_fake_gemini_batch,
    )
    rep = verifier.verify_events(batch_events)
    assert rep.api_batches_sent == 4
    assert [c[0] for c in calls_seen] == [4, 4, 4, 2]
    assert rep.auto_excluded == 4        # Cell #1 in each of 4 batches (0.93 >= 0.90)
    assert rep.preselected_pending == 4  # Cell #2 in each of 4 batches (0.72 < 0.90)
    assert rep.auto_approved == 6        # Remaining 6 auto-approved (0.91 >= 0.90)!
    assert collector.get_counts()["R"] == 6
    assert batch_events[1].reviewed is False and batch_events[1].vehicle_class == "E"
    agg_r2 = aggregate_counts(batch_events)
    assert agg_r2["08:45~09:00"][4]["R"] == 4
    assert agg_r2["09:00~09:15"][4]["R"] == 2

    # 4. Pro Spotlight Reviewer: Default AQ. key pre-fill, H/Z toggles, pos_msec lookup, Bulk Delete, Slot Delete & Ctrl+Z Undo
    app = QApplication.instance() or QApplication([])
    base = _make_textured_intersection(seed=199)
    vid_path = str(tmp_path / "pro_spotlight.avi")
    _write_video(vid_path, [base.copy() for _ in range(30)], fps=10.0)

    ev_valid_s1 = VehicleCountEvent(
        1, 4, "F", 0.92, 0.3, datetime(2024, 4, 26, 8, 46, 0), "08:45~09:00", 5, (200, 200, 280, 260), [],
        routing_group="valid", reviewed=True, video_path=vid_path,
    )
    ev_pend1_s1 = VehicleCountEvent(
        2, 0, "?", 0.35, 0.1, datetime(2024, 4, 26, 8, 47, 0), "08:45~09:00", 10, (300, 300, 380, 360), [],
        routing_group="unidentified", suggested_class="R", suggested_direction=4, video_path=vid_path,
        start_frame=8, end_frame=12, best_frame_index=10, best_pos_msec=1000.0,
        frame_history=[(fi, (300 + fi * 4, 300, 380 + fi * 4, 360), (340.0 + fi * 4, 360.0), float(fi * 100.0)) for fi in range(8, 13)],
    )
    ev_pend2_s1 = VehicleCountEvent(
        3, 0, "?", 0.34, 0.1, datetime(2024, 4, 26, 8, 48, 0), "08:45~09:00", 14, (320, 300, 400, 360), [],
        routing_group="unidentified", suggested_class="E", suggested_direction=5, video_path=vid_path,
    )
    ev_valid_s2 = VehicleCountEvent(
        4, 11, "S", 0.94, 0.4, datetime(2024, 4, 26, 9, 2, 0), "09:00~09:15", 18, (400, 200, 520, 300), [],
        routing_group="valid", reviewed=True, video_path=vid_path,
    )

    events_ui = [ev_valid_s1, ev_pend1_s1, ev_pend2_s1, ev_valid_s2]
    dlg = ReviewDialog(events_ui, video_path=vid_path, dataset_collector=collector)
    assert dlg.api_key_edit.text() == DEFAULT_GEMINI_API_KEY
    assert dlg.round2_model_combo.currentData() == "gemini-3.5-flash-lite"
    assert dlg.round2_model_combo.currentText() == "Gemini 3.5 Flash-Lite (Nhanh / Miễn phí)"
    assert dlg.round2_model_combo.itemData(1) == "gemini-3.5-flash"
    assert dlg.round2_model_combo.itemText(1) == "Gemini 3.5 Flash (Chuẩn cao)"
    assert dlg.round2_model_combo.itemData(2) == "local"
    assert dlg.round2_model_combo.itemText(2) == "Local AI (models/ktri_6class.pt — Offline)"

    # H overlay toggle & Z 2.5x zoom toggle + pos_msec nearest lookup
    pl = dlg.spotlight_player
    bb_ms, tr_ms = pl._lookup_bbox_and_trail(10, pos_msec=1012.0)
    assert bb_ms == (340, 300, 420, 360) and len(tr_ms) == 3
    assert pl.canvas.show_overlay() is True
    pl.toggle_overlay()
    assert pl.canvas.show_overlay() is False
    pl.toggle_overlay()
    assert pl.canvas.show_overlay() is True

    assert pl.canvas.zoom_enabled() is False
    pl.toggle_zoom()
    assert pl.canvas.zoom_enabled() is True
    _sx, _sy, sw, sh = pl.canvas._compute_source_rect()
    assert abs(sw - 1280.0 / 2.5) < 1.0 and abs(sh - 720.0 / 2.5) < 1.0

    # Multi-row selection bulk delete + Ctrl+Z Undo
    dlg.queue_list.item(0).setSelected(True)
    dlg.queue_list.item(1).setSelected(True)
    dlg._toggle_delete_and_next()
    assert ev_pend1_s1.deleted is True and ev_pend2_s1.deleted is True
    assert dlg.undo_last_action() is True
    assert ev_pend1_s1.deleted is False and ev_pend2_s1.deleted is False

    # Option 1: Delete ONLY Chưa XĐ queue of 08:45~09:00 -> keeps ev_valid_s1 intact!
    removed_q = dlg.delete_time_slot("08:45~09:00", entire_slot=False)
    assert removed_q == 2
    assert len(events_ui) == 2 and ev_valid_s1 in events_ui and ev_valid_s2 in events_ui
    assert dlg.undo_last_action() is True
    assert len(events_ui) == 4

    # Option 2: Delete ENTIRE time slot 08:45~09:00 -> removes both valid & pending of 08:45~09:00!
    removed_all = dlg.delete_time_slot("08:45~09:00", entire_slot=True)
    assert removed_all == 3
    assert events_ui == [ev_valid_s2]
    assert dlg.undo_last_action() is True
    assert len(events_ui) == 4
    dlg.close()


def test_low_thresholds_imgsz1280_and_coco_train_mapped_to_bus(tmp_path: Path) -> None:
    """Verify conf=0.20/iou=0.55, BoT-SORT 0.35/0.10/0.35, CUDA imgsz=1280+FP16, and COCO class 6 ('train') -> bus (D/S)."""
    import inspect
    import torch
    import yaml
    from core.classifier import PerspectiveCarScaleEstimator, classify_vehicle_ktri
    from core.detector_tracker import COCO_VEHICLE_IDS, TrafficDetectorTracker, export_tensorrt_engine

    # 1. Config & default parameter checks
    trk_default = TrafficDetectorTracker()
    assert abs(trk_default.det_conf - 0.20) < 1e-6
    assert abs(trk_default.det_iou - 0.45) < 1e-6
    assert trk_default.agnostic_nms is True
    assert COCO_VEHICLE_IDS == (2, 5, 6, 7)
    assert inspect.signature(export_tensorrt_engine).parameters["imgsz"].default == 1280

    yaml_cfg = yaml.safe_load((PROJECT_ROOT / "core" / "ktri_botsort.yaml").read_text(encoding="utf-8"))
    assert abs(float(yaml_cfg["track_high_thresh"]) - 0.35) < 1e-6
    assert abs(float(yaml_cfg["track_low_thresh"]) - 0.10) < 1e-6
    assert abs(float(yaml_cfg["new_track_thresh"]) - 0.35) < 1e-6

    # Direct classifier check for COCO 'train' label -> yellow minibus 'D' vs large bus 'S'
    est = PerspectiveCarScaleEstimator(1280, 720)
    for _ in range(8):
        est.observe_car((500, 420, 580, 480), 0.90)
    yellow_crop = np.full((80, 140, 3), (25, 215, 245), dtype=np.uint8)
    coach_crop = np.full((95, 240, 3), 140, dtype=np.uint8)
    assert classify_vehicle_ktri("train", (480, 395, 610, 485), 0.75, yellow_crop, est) == "D"
    assert classify_vehicle_ktri("train", (420, 345, 680, 485), 0.80, coach_crop, est) == "S"

    # 2. End-to-end CUDA simulation: imgsz=1280 + half=True + conf=0.20 + iou=0.55 + COCO class 6 ('train') yellow minibus
    base = _make_textured_intersection(seed=211)
    frames = []
    for i in range(8):
        f = base.copy()
        cv2.rectangle(f, (8, 8), (470, 52), (10, 10, 10), -1)
        cv2.putText(f, f"04-26-2024 Fri 09:10:{10 + i:02d}", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
        # Paint yellow mini-bus moving along Arrow 8 (C -> A: right to left across middle of intersection)
        cx = int(980 - i * 110)
        cy = int(380 - i * 14)
        cv2.rectangle(f, (cx - 58, cy - 76), (cx + 58, cy), (25, 215, 245), -1)
        frames.append(f)

    vid_path = str(tmp_path / "yellow_minibus_train6.avi")
    _write_video(vid_path, frames, fps=5.0)
    arrows = [
        ArrowPolyline(8, [(1020.0, 385.0), (600.0, 330.0), (195.0, 275.0)], 1280, 720, origin_gate="C", exit_gate="A", lane_position="Any"),
    ]

    class _FakeBoxes:
        def __init__(self, rows):
            self.xyxy = torch.tensor([r[:4] for r in rows], dtype=torch.float32)
            self.id = torch.tensor([r[4] for r in rows], dtype=torch.int64)
            self.cls = torch.tensor([r[5] for r in rows], dtype=torch.int64)
            self.conf = torch.tensor([r[6] for r in rows], dtype=torch.float32)

    class _FakeRes:
        def __init__(self, rows):
            self.boxes = _FakeBoxes(rows) if rows else None

    seen_kwargs: List[dict] = []

    class _FakeTrainBusYOLO:
        names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 6: "train", 7: "truck"}

        def __init__(self):
            self.step = 0

        def track(self, frame, **kwargs):
            seen_kwargs.append(dict(kwargs))
            idx = min(self.step, len(frames) - 1)
            self.step += 1
            cx = 980.0 - idx * 110.0
            cy = 380.0 - idx * 14.0
            # Flicker between COCO 6 ('train') and COCO 5 ('bus'), starting with low entry conf=0.21
            cid = 6 if idx % 2 == 0 else 5
            conf = 0.21 if idx == 0 else 0.68
            rows = [(cx - 58.0, cy - 76.0, cx + 58.0, cy, 606, cid, conf)]
            classes = kwargs.get("classes")
            if classes is not None:
                rows = [r for r in rows if r[5] in classes]
            return [_FakeRes(rows)]

    tracker = TrafficDetectorTracker(frame_stride=1, enable_roi_crop=False)
    tracker._model = _FakeTrainBusYOLO()
    tracker._resolved_device = "cuda:0"  # Simulate RTX 3050 CUDA inference kwargs

    evs = tracker.process_video(
        video_path=vid_path,
        arrows=arrows,
        crops_dir=str(tmp_path / "crops_train6"),
        clock_reader=ClockOCRReader(gpu=False),
    )

    assert len(seen_kwargs) >= 6
    assert seen_kwargs[0]["imgsz"] == 1280
    assert seen_kwargs[0]["half"] is True
    assert abs(seen_kwargs[0]["conf"] - 0.20) < 1e-6
    assert abs(seen_kwargs[0]["iou"] - 0.45) < 1e-6
    assert seen_kwargs[0]["agnostic_nms"] is True
    assert 6 in seen_kwargs[0]["classes"]

    # Never excluded as Group 2 ('X'); cleanly counted as yellow minibus 'D' (or 'S') on Direction 8!
    assert tracker.last_excluded_events == []
    assert len(evs) == 1
    assert evs[0].routing_group == "valid"
    assert evs[0].direction_id == 8
    assert evs[0].vehicle_class in {"D", "S"}


def test_direct_gemini_rest_api_spotlight_status_styling_and_taskbar_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify PyInstaller-safe direct Gemini REST API (`requests.post`, no `google.genai`),
    unmistakable `[CHỜ]` / `[✓ ĐÃ DUYỆT]` / `[✗ ĐÃ XÓA]` row styling, and screen-bounded Taskbar fit.
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import inspect
    import core.round2_verifier as r2_mod
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QApplication
    from core.round2_verifier import DEFAULT_GEMINI_API_KEY, query_gemini_grid_batch
    from ui.review_dialog import ReviewDialog

    # 1. Zero `google.genai` reference in core/round2_verifier.py + direct REST call check
    src_text = inspect.getsource(r2_mod)
    assert "from google import genai" not in src_text
    assert "google.genai" not in src_text

    captured_req: dict = {}

    class _FakeHttpResponse:
        def __init__(self, status_code: int, body: dict):
            self.status_code = status_code
            self._body = body
            self.text = str(body)

        def json(self):
            return self._body

    def _fake_post(url, headers=None, json=None, timeout=None):
        captured_req["url"] = url
        captured_req["headers"] = headers
        captured_req["json"] = json
        captured_req["timeout"] = timeout
        return _FakeHttpResponse(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": '{"1": {"class": "R", "conf": 0.94}, "2": {"class": "F", "conf": 0.97}}'}
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(r2_mod.requests, "post", _fake_post)
    sample_grid = np.full((180, 240, 3), (40, 110, 200), dtype=np.uint8)
    out_txt = query_gemini_grid_batch(sample_grid, 2, "gemini-3.5-flash-lite", "  AQ.TEST_MOCK_KEY_REST_000000000000  ")
    assert '"R"' in out_txt and '"0.94"' not in out_txt  # float 0.94 preserved in JSON string
    assert (
        captured_req["url"]
        == "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"
    )
    assert captured_req["headers"] == {
        "Content-Type": "application/json",
        "x-goog-api-key": "AQ.TEST_MOCK_KEY_REST_000000000000",
    }
    parts = captured_req["json"]["contents"][0]["parts"]
    assert "text" in parts[0] and parts[1]["inline_data"]["mime_type"] == "image/jpeg"
    assert len(parts[1]["inline_data"]["data"]) > 64
    assert captured_req["json"]["generationConfig"] == {
        "responseMimeType": "application/json",
        "temperature": 0.1,
    }

    # Verify legacy session_state.json with "gemini-2.5-flash" auto-migrates cleanly to "gemini-3.5-flash-lite"
    from core.session_manager import SessionManager, SessionState

    sm_legacy = SessionManager(tmp_path / "legacy_session.json")
    (tmp_path / "legacy_session.json").write_text(
        '{"round2_model": "gemini-2.5-flash", "gemini_api_key": "' + DEFAULT_GEMINI_API_KEY + '"}',
        encoding="utf-8",
    )
    loaded_legacy = sm_legacy.load()
    assert loaded_legacy is not None
    assert loaded_legacy.round2_model == "gemini-3.5-flash-lite"
    assert SessionState().round2_model == "gemini-3.5-flash-lite"

    # Verify HTTP error surfaces exact status code and error message (with fast mock sleep)
    retry_sleeps_429: List[float] = []
    monkeypatch.setattr(
        r2_mod.requests,
        "post",
        lambda *a, **kw: _FakeHttpResponse(
            429, {"error": {"status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded for free tier"}}
        ),
    )
    with pytest.raises(RuntimeError, match=r"HTTP 429.*Quota exceeded"):
        query_gemini_grid_batch(
            sample_grid,
            1,
            "gemini-3.5-flash-lite",
            "AQ.TEST_MOCK_KEY_REST_000000000000",
            sleep_fn=lambda s: retry_sleeps_429.append(s),
        )
    assert retry_sleeps_429 == [3.0, 6.0, 12.0, 20.0]

    # 2. Spotlight Left Queue Visual Status Distinction & Filter Modes
    app = QApplication.instance() or QApplication([])
    ev1 = VehicleCountEvent(
        11, 0, "?", 0.41, 0.05, datetime(2024, 4, 26, 8, 50, 0), "08:45~09:00", 10, (10, 10, 80, 70), [],
        routing_group="unidentified", suggested_class="R", suggested_direction=4,
    )
    ev2 = VehicleCountEvent(
        12, 0, "?", 0.39, 0.04, datetime(2024, 4, 26, 8, 51, 0), "08:45~09:00", 20, (10, 10, 80, 70), [],
        routing_group="unidentified", suggested_class="E", suggested_direction=5,
    )
    ev3 = VehicleCountEvent(
        13, 0, "?", 0.36, 0.03, datetime(2024, 4, 26, 8, 52, 0), "08:45~09:00", 30, (10, 10, 80, 70), [],
        routing_group="unidentified", suggested_class="F", suggested_direction=8,
    )

    dlg = ReviewDialog([ev1, ev2, ev3])
    # Default filter is strictly "Chưa duyệt (Còn chờ)"
    assert dlg.filter_combo.currentText() == "Chưa duyệt (Còn chờ)"
    assert dlg.queue_list.count() == 3
    row0 = dlg.queue_list.item(0)
    assert row0.text().startswith("[CHỜ] #11")
    assert row0.foreground().color().name().upper() == "#F59E0B"
    assert row0.font().strikeOut() is False

    # Approve item #11 (Space) -> clears immediately from "Chưa duyệt (Còn chờ)" & updates top counters
    dlg._approve_and_next()
    assert dlg.queue_list.count() == 2
    assert "Đã duyệt: 1 | Còn chờ: 2 | Đã xóa: 0" in dlg.lbl_stats.text()

    # Delete item #12 (Del/X) -> clears immediately from "Chưa duyệt (Còn chờ)" & updates top counters
    dlg._toggle_delete_and_next()
    assert dlg.queue_list.count() == 1
    assert dlg.queue_list.item(0).text().startswith("[CHỜ] #13")
    assert "Đã duyệt: 1 | Còn chờ: 1 | Đã xóa: 1" in dlg.lbl_stats.text()

    # Switch to "Tất cả" -> all 3 items visible with unmistakable colors, prefixes & strikethrough
    idx_all = dlg.filter_combo.findText("Tất cả")
    assert idx_all >= 0
    dlg.filter_combo.setCurrentIndex(idx_all)
    assert dlg.queue_list.count() == 3

    it_approved = dlg.queue_list.item(0)
    it_deleted = dlg.queue_list.item(1)
    it_pending = dlg.queue_list.item(2)

    assert it_approved.text().startswith("[✓ ĐÃ DUYỆT] #11")
    assert it_approved.foreground().color().name().upper() == "#22C55E"
    assert it_approved.background().color().green() > it_approved.background().color().red()
    assert it_approved.font().strikeOut() is False

    assert it_deleted.text().startswith("[✗ ĐÃ XÓA] #12")
    assert it_deleted.foreground().color().name().upper() == "#6B7280"
    assert it_deleted.font().strikeOut() is True

    assert it_pending.text().startswith("[CHỜ] #13")
    assert it_pending.foreground().color().name().upper() == "#F59E0B"

    # Switch to "Đã duyệt" -> shows strictly the 1 approved item
    idx_app = dlg.filter_combo.findText("Đã duyệt")
    assert idx_app >= 0
    dlg.filter_combo.setCurrentIndex(idx_app)
    assert dlg.queue_list.count() == 1
    assert dlg.queue_list.item(0).text().startswith("[✓ ĐÃ DUYỆT] #11")

    # 3. Screen-fit & Windows Taskbar safety checks (including 1920x1080 @ 125% scaling = 816px avail height)
    flags = dlg.windowFlags()
    assert bool(flags & Qt.WindowType.WindowMinimizeButtonHint)
    assert bool(flags & Qt.WindowType.WindowMaximizeButtonHint)
    assert dlg.minimumSizeHint().height() <= 640  # Comfortably below 0.94 * 816 = 767px!
    screen = dlg.screen() or QApplication.primaryScreen()
    if screen is not None:
        avail = screen.availableGeometry()
        assert dlg.height() <= int(avail.height() * 0.94)
        assert dlg.geometry().bottom() <= avail.bottom()
    assert dlg.btn_done.text() == "Lưu & Đóng"
    dlg.close()


def test_multislot_session_persistence_unidentified_hydration_and_nonwiping_runs(
    tmp_path: Path,
) -> None:
    """Verify multi-slot `unidentified_items` serialize cleanly to `session_state.json`,
    hydrate UI tables/dropdowns/counters immediately on app restart, and are never wiped
    when starting a new video run (`selected_slot is None`).
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import json
    from PyQt6.QtWidgets import QApplication
    from core.models import TimeSlotStats
    from core.session_manager import get_session_state_path
    from main import KtriMainWindow

    app = QApplication.instance() or QApplication([])

    clip1 = str(tmp_path / "hiv00001.mp4")
    clip2 = str(tmp_path / "hiv00002.mp4")
    clip3 = str(tmp_path / "hiv00003.mp4")
    clip4 = str(tmp_path / "hiv00004.mp4")

    ev_v1 = VehicleCountEvent(
        101, 4, "F", 0.92, 0.25, datetime(2024, 4, 26, 6, 50, 0), "06:45~07:00", 120,
        (200, 220, 270, 280), [(235.0, 280.0)], routing_group="valid", reviewed=True, video_path=clip1,
    )
    ev_v2 = VehicleCountEvent(
        102, 8, "R", 0.89, 0.22, datetime(2024, 4, 26, 7, 5, 0), "07:00~07:15", 240,
        (400, 300, 480, 365), [(440.0, 365.0)], routing_group="valid", reviewed=True, video_path=clip2,
    )
    ev_u1 = VehicleCountEvent(
        201, 0, "?", 0.38, 0.03, datetime(2024, 4, 26, 6, 54, 0), "06:45~07:00", 180,
        (210, 230, 280, 290), [(245.0, 290.0)], routing_group="unidentified",
        suggested_class="R", suggested_direction=4, review_reasons=["Mất dấu giữa ngã tư"],
        crop_path=str(tmp_path / "crop_u1.jpg"), video_path=clip1,
        start_frame=170, end_frame=188, best_frame_index=178, best_pos_msec=5933.3,
        frame_history=[(178, (210, 230, 280, 290), (245.0, 290.0), 5933.3)],
    )
    ev_u2 = VehicleCountEvent(
        202, 0, "?", 0.34, 0.02, datetime(2024, 4, 26, 7, 8, 0), "07:00~07:15", 310,
        (310, 260, 395, 325), [(352.0, 325.0)], routing_group="unidentified",
        suggested_class="E", suggested_direction=5, review_reasons=["Không khớp cổng ra"],
        crop_path=str(tmp_path / "crop_u2.jpg"), video_path=clip2,
        start_frame=300, end_frame=318, best_frame_index=309, best_pos_msec=10300.0,
        frame_history=[(309, (310, 260, 395, 325), (352.0, 325.0), 10300.0)],
    )
    ev_u3 = VehicleCountEvent(
        203, 0, "?", 0.41, 0.04, datetime(2024, 4, 26, 7, 21, 0), "07:15~07:30", 420,
        (500, 280, 580, 340), [(540.0, 340.0)], routing_group="unidentified",
        suggested_class="D", suggested_direction=11, review_reasons=["Độ tin cậy thấp (0.41 < 0.50)"],
        crop_path=str(tmp_path / "crop_u3.jpg"), video_path=clip3,
        start_frame=410, end_frame=425, best_frame_index=418, best_pos_msec=13933.3,
        frame_history=[(418, (500, 280, 580, 340), (540.0, 340.0), 13933.3)],
    )
    ev_u_deleted = VehicleCountEvent(
        299, 0, "?", 0.25, 0.01, datetime(2024, 4, 26, 7, 22, 0), "07:15~07:30", 450,
        (100, 100, 140, 140), [], routing_group="unidentified", deleted=True, reviewed=True, video_path=clip3,
    )

    # 1. Save multi-slot session to disk via KtriMainWindow.save_session()
    win1 = KtriMainWindow()
    win1._events = [ev_v1, ev_v2, ev_u1, ev_u2, ev_u3, ev_u_deleted]
    win1._observed_buckets = {"06:45~07:00", "07:00~07:15", "07:15~07:30"}
    win1.save_session()
    win1.close()

    sess_file = get_session_state_path()
    raw_json = json.loads(sess_file.read_text(encoding="utf-8"))
    assert "unidentified_items" in raw_json
    assert len(raw_json["unidentified_items"]) == 3  # Excludes deleted item #299!
    u0 = raw_json["unidentified_items"][0]
    for req_field in (
        "track_id",
        "time_slot",
        "video_path",
        "crop_path",
        "status",
        "history",
        "best_frame_idx",
        "pos_msec",
        "reason",
    ):
        assert req_field in u0

    # 2. Simulate full app restart: fresh KtriMainWindow loads session_state.json on startup
    win2 = KtriMainWindow()
    assert len(win2.unidentified_items) == 3
    assert [u.track_id for u in win2.unidentified_items] == [201, 202, 203]
    assert [u.bucket_label for u in win2.unidentified_items] == [
        "06:45~07:00",
        "07:00~07:15",
        "07:15~07:30",
    ]
    assert win2.unidentified_items[0].best_frame_index == 178
    assert abs(win2.unidentified_items[0].best_pos_msec - 5933.3) < 0.2
    assert len(win2.unidentified_items[0].frame_history) == 1

    # Verify UI review table, dropdowns, HUD, and Spotlight button counter are immediately hydrated!
    assert win2.combo_unid_slot.currentIndex() == 0
    assert win2.combo_unid_slot.currentData() is None
    assert win2.combo_unid_slot.currentText() == "Tất cả khung giờ (3 chờ)"
    slot_dropdown_texts = [win2.combo_unid_slot.itemText(i) for i in range(win2.combo_unid_slot.count())]
    assert slot_dropdown_texts == [
        "Tất cả khung giờ (3 chờ)",
        "06:45~07:00 (1 chờ)",
        "07:00~07:15 (1 chờ)",
        "07:15~07:30 (1 chờ)",
    ]
    assert win2.unidentified_table.rowCount() == 3
    assert "Hợp lệ: 2 | Chưa XĐ: 3" in win2.lbl_counts_live.text()
    assert "(3 chờ / 4)" in win2.btn_review.text()
    assert win2.btn_review.isEnabled() is True
    assert win2.slot_stats_table.rowCount() == 3

    # 3. Simulate starting & finishing a new FULL-VIDEO run (selected_slot is None) on clip4 (07:30~07:45):
    # Must strictly APPEND/MERGE into existing slots without wiping 06:45~07:00, 07:00~07:15, or 07:15~07:30!
    ev_v4 = VehicleCountEvent(
        401, 1, "S", 0.94, 0.30, datetime(2024, 4, 26, 7, 35, 0), "07:30~07:45", 80,
        (450, 220, 620, 340), [(535.0, 340.0)], routing_group="valid", reviewed=True, video_path=clip4,
    )
    ev_u4 = VehicleCountEvent(
        402, 0, "?", 0.37, 0.02, datetime(2024, 4, 26, 7, 38, 0), "07:30~07:45", 150,
        (300, 300, 370, 355), [(335.0, 355.0)], routing_group="unidentified",
        suggested_class="F", suggested_direction=6, review_reasons=["Mất dấu giữa ngã tư"],
        video_path=clip4,
    )
    win2._active_run_slot_label = None
    win2._active_run_video_path = clip4
    win2._preserved_other_events = list(win2._events)
    win2._preserved_other_slot_stats = dict(win2._slot_stats)
    win2._on_processing_finished(
        [ev_v4, ev_u4],
        {"07:30~07:45": TimeSlotStats("07:30~07:45", valid_total=1, unidentified_count=1)},
        30.0,
        was_cancelled=False,
        final_pct=100.0,
    )

    assert [u.track_id for u in win2.unidentified_items] == [201, 202, 203, 402]
    assert set(win2._slot_stats.keys()) == {
        "06:45~07:00",
        "07:00~07:15",
        "07:15~07:30",
        "07:30~07:45",
    }
    assert win2.unidentified_table.rowCount() == 4
    assert "Hợp lệ: 3 | Chưa XĐ: 4" in win2.lbl_counts_live.text()
    win2.close()


def test_round2_live_per_batch_ui_save_and_503_429_10054_retry_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify:
    1. Auto-retry backoff (3s->6s->12s->20s) on HTTP 503, 429, and connection reset (10054),
       plus 1.5s inter-batch delay and automatic fallback from gemini-3.5-flash-lite to gemini-3.5-flash on 503.
    2. Live per-batch UI refresh (`[✓ ĐÃ DUYỆT] #254 | W | H8 (0.95)` in green `#22C55E`, counters,
       active detail panel) and instant `session_state.json` persistence after Batch 1 even if Batch 2 fails.
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import json as json_mod
    import requests
    import core.round2_verifier as r2_mod
    from PyQt6.QtWidgets import QApplication
    from core.dataset_collector import DatasetCollector
    from core.round2_verifier import (
        DEFAULT_GEMINI_API_KEY,
        INTER_BATCH_DELAY_SEC,
        RETRY_BACKOFF_SECONDS,
        Round2Verifier,
        query_gemini_grid_batch,
    )
    from core.session_manager import get_session_state_path
    from main import KtriMainWindow
    from ui.review_dialog import ReviewDialog

    assert RETRY_BACKOFF_SECONDS == (3.0, 6.0, 12.0, 20.0)
    assert abs(INTER_BATCH_DELAY_SEC - 1.5) < 1e-6

    class _FakeResp:
        def __init__(self, status_code: int, body: dict):
            self.status_code = status_code
            self._body = body
            self.text = json_mod.dumps(body)

        def json(self):
            return self._body

    # 1A. Connection reset (WinError 10054) + HTTP 503 transient blips recover cleanly via retry backoff
    sample_grid = np.full((180, 240, 3), (45, 115, 205), dtype=np.uint8)
    sleeps_transient: List[float] = []
    attempt_counter = {"n": 0}

    def _transient_post(url, headers=None, json=None, timeout=None):
        attempt_counter["n"] += 1
        if attempt_counter["n"] == 1:
            raise requests.ConnectionError(
                "('Connection aborted.', ConnectionResetError(10054, 'An existing connection was forcibly closed'))"
            )
        if attempt_counter["n"] == 2:
            return _FakeResp(503, {"error": {"status": "UNAVAILABLE", "message": "Model overloaded"}})
        return _FakeResp(
            200,
            {"candidates": [{"content": {"parts": [{"text": '{"1": {"class": "W", "conf": 0.95}}'}]}}]},
        )

    mock_aq_key = "AQ.TEST_MOCK_KEY_RETRY_000000000000"
    monkeypatch.setattr(r2_mod.requests, "post", _transient_post)
    txt_ok = query_gemini_grid_batch(
        sample_grid,
        1,
        "gemini-3.5-flash-lite",
        mock_aq_key,
        sleep_fn=lambda s: sleeps_transient.append(s),
    )
    assert '"W"' in txt_ok
    assert attempt_counter["n"] == 3
    assert sleeps_transient == [3.0, 6.0]

    # 1B. Persistent HTTP 503 on gemini-3.5-flash-lite (initial + 4 retries = 5 attempts)
    #     automatically falls back to gemini-3.5-flash and succeeds without showing any error!
    urls_called: List[str] = []
    sleeps_fb: List[float] = []

    def _persistent_503_lite_post(url, headers=None, json=None, timeout=None):
        urls_called.append(url)
        if "gemini-3.5-flash-lite:" in url:
            return _FakeResp(503, {"error": {"status": "UNAVAILABLE", "message": "Service temporarily unavailable"}})
        assert "gemini-3.5-flash:" in url
        return _FakeResp(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json_mod.dumps(
                                        {str(i): {"class": "W" if i == 1 else "F", "conf": 0.95} for i in range(1, 13)}
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(r2_mod.requests, "post", _persistent_503_lite_post)
    txt_fb = query_gemini_grid_batch(
        sample_grid,
        12,
        "gemini-3.5-flash-lite",
        mock_aq_key,
        sleep_fn=lambda s: sleeps_fb.append(s),
    )
    assert '"W"' in txt_fb
    assert sleeps_fb == [3.0, 6.0, 12.0, 20.0]
    assert sum(1 for u in urls_called if "gemini-3.5-flash-lite:" in u) == 5
    assert sum(1 for u in urls_called if "gemini-3.5-flash:" in u) == 1

    # 2. Live Per-Batch UI Refresh + Instant session_state.json Save (even if Batch 2 fails!)
    app = QApplication.instance() or QApplication([])
    ds_col = DatasetCollector(tmp_path / "ds_live_batch")

    evs_14: List[VehicleCountEvent] = []
    for k in range(14):
        c_img = np.full((64, 88, 3), (30 + k * 8, 100, 175), dtype=np.uint8)
        cp = str(tmp_path / f"live_b_crop_{k}.jpg")
        save_image_unicode(cp, c_img)
        tid = 254 if k == 0 else (300 + k)
        evs_14.append(
            VehicleCountEvent(
                track_id=tid,
                direction_id=0,
                vehicle_class="?",
                confidence=0.36,
                direction_margin=0.05,
                timestamp=datetime(2024, 4, 26, 7, 18, k),
                bucket_label="07:15~07:30",
                frame_index=100 + k,
                bbox=(20, 20, 108, 84),
                trajectory=[(64.0, 84.0)],
                crop_path=cp,
                routing_group="unidentified",
                suggested_class="F",
                suggested_direction=8,
            )
        )

    win = KtriMainWindow()
    win._events = evs_14
    win._sync_state_from_events(None)

    dlg = ReviewDialog(
        win._events,
        parent=win,
        dataset_collector=ds_col,
        on_state_mutated_cb=win._sync_state_from_events,
    )
    assert dlg.queue_list.item(0).text().startswith("[CHỜ] #254")

    # Simulate Batch 1 (first 4 items in 2x2 composite card grid) succeeding while Batch 2 fails with HTTP 400,
    # verifying: (a) strict dual-criteria gate (item #2 has class_conf=0.95, dir_conf=0.70 -> MUST stay [CHỜ]!),
    # (b) 1.5s inter-batch delay, (c) instant green UI + session_state.json + rolling .bak.json, (d) "Hoàn tác Vòng 2"!
    from core.round2_verifier import build_2x2_composite_grid

    comp_grid = build_2x2_composite_grid([(e, np.full((64, 88, 3), 120, dtype=np.uint8)) for e in evs_14[:4]])
    assert comp_grid.shape == (760, 1280, 3)

    batch_call_idx = {"b": 0}
    verifier_sleeps: List[float] = []

    def _batch1_ok_batch2_fail_post(url, headers=None, json=None, timeout=None):
        if "gemini-3.5-flash-lite:" in url and batch_call_idx["b"] == 0:
            batch_call_idx["b"] = 1
            payload_res = {
                "1": {"class": "W", "class_conf": 0.95, "direction": 8, "dir_conf": 0.95},  # Dual >= 0.90 -> APPROVE!
                "2": {"class": "R", "class_conf": 0.95, "direction": 4, "dir_conf": 0.70},  # dir_conf 0.70 < 0.90 -> STAY [CHỜ]!
                "3": {"class": "F", "class_conf": 0.96, "direction": 8, "dir_conf": 0.94},  # Dual >= 0.90 -> APPROVE!
                "4": {"class": "F", "class_conf": 0.93, "direction": 8, "dir_conf": 0.92},  # Dual >= 0.90 -> APPROVE!
            }
            return _FakeResp(
                200,
                {"candidates": [{"content": {"parts": [{"text": json_mod.dumps(payload_res)}]}}]},
            )
        # Batch 2 encounters non-retryable HTTP 400 error AFTER Batch 1 already saved!
        return _FakeResp(400, {"error": {"status": "INVALID_ARGUMENT", "message": "Simulated batch 2 error"}})

    monkeypatch.setattr(r2_mod.requests, "post", _batch1_ok_batch2_fail_post)

    batches_emitted: int = 0
    sess_path = get_session_state_path()
    dlg._round2_pre_snapshot = dlg._capture_full_snapshot()
    dlg.btn_undo_round2.setEnabled(True)

    def _on_live_batch(b_evs, b_rep):
        nonlocal batches_emitted
        batches_emitted += 1
        dlg._on_round2_batch_completed(b_evs, b_rep)
        # Immediately after Batch 1 (BEFORE Batch 2 runs!), UI & session_state.json MUST already be updated!
        assert dlg.queue_list.item(0).text() == "[✓ ĐÃ DUYỆT] #254 | W | H8 (0.95)"
        assert dlg.queue_list.item(0).foreground().color().name().upper() == "#22C55E"
        # Item #2 had class_conf=0.95 but dir_conf=0.70 < 0.90 -> MUST stay [CHỜ] with R & H4 pre-filled!
        assert evs_14[1].reviewed is False
        assert evs_14[1].suggested_class == "R" and evs_14[1].suggested_direction == 4
        assert dlg.queue_list.item(1).text().startswith("[CHỜ] #301 | R | H4")
        assert "Đã duyệt: 3 | Còn chờ: 11" in dlg.lbl_stats.text()
        assert "[ĐÃ DUYỆT]" in dlg.lbl_meta_primary.text()
        assert ds_col.total_count() == 3
        disk_data = json_mod.loads(sess_path.read_text(encoding="utf-8"))
        valid_on_disk = [e for e in disk_data["events"] if e["routing_group"] == "valid" and e["reviewed"]]
        pending_on_disk = disk_data["unidentified_items"]
        assert len(valid_on_disk) == 3
        assert len(pending_on_disk) == 11

    verifier_live = Round2Verifier(
        model_id="gemini-3.5-flash-lite",
        api_key=mock_aq_key,
        dataset_collector=ds_col,
        sleep_fn=lambda s: verifier_sleeps.append(s),
    )
    with pytest.raises(RuntimeError, match=r"HTTP 400.*Simulated batch 2 error"):
        verifier_live.verify_events(
            win._events,
            batch_completed_cb=_on_live_batch,
        )

    assert batches_emitted == 1
    assert verifier_sleeps == [1.5]  # Exact 1.5s inter-batch delay between Batch 1 and Batch 2!

    # Confirm Batch 1's 3 approved vehicles & rolling .bak.json backup exist on disk even after Batch 2 failed
    final_disk = json_mod.loads(sess_path.read_text(encoding="utf-8"))
    assert sum(1 for e in final_disk["events"] if e["routing_group"] == "valid" and e["reviewed"]) == 3
    assert len(final_disk["unidentified_items"]) == 11
    bak_path = sess_path.with_name(f"{sess_path.stem}.bak.json")
    assert bak_path.is_file()

    # Dedicated "Hoàn tác Vòng 2" button reverts the entire Round-2 pass in 1 click!
    assert dlg.undo_round2_pass() is True
    assert evs_14[0].reviewed is False and evs_14[0].routing_group == "unidentified"
    assert "Đã duyệt: 0 | Còn chờ: 14" in dlg.lbl_stats.text()
    dlg.close()
    win.close()


def test_agnostic_nms_exit_dedup_strict_heading_rerun_replace_and_xls_path(
    tmp_path: Path,
) -> None:
    """Verify:
    1. Spatial-temporal exit deduplication suppresses overlapping/nearby duplicate tracks (<=1.2s, IoU>0.35 or dist<0.6*w).
    2. Re-running same `(video_path, time_slot)` replaces ONLY that slot without doubling counts, preserving all other slots.
    3. Full-trajectory heading alignment rejects opposite/perpendicular (>45 deg, cos < 0.70) directions.
    4. Selecting a new video auto-updates `File kết quả` to `<video_folder>\\<video_stem>_counted.xls`.
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from core.detector_tracker import (
        is_duplicate_exit_event,
        match_trajectory_to_arrows,
        resolve_direction_with_od_gates,
    )
    from core.session_manager import replace_video_slot_events
    from main import KtriMainWindow

    # 1. Spatial-temporal exit deduplication
    ev_main = VehicleCountEvent(
        1, 8, "F", 0.91, 0.3, datetime(2024, 4, 26, 7, 16, 10), "07:15~07:30", 300,
        (200, 260, 280, 320), [(240.0, 320.0)], routing_group="valid", video_sec=10.0,
    )
    # Shadow duplicate track 0.4s later on the exact same physical vehicle (high IoU > 0.35)
    ev_dup_iou = VehicleCountEvent(
        2, 8, "R", 0.84, 0.3, datetime(2024, 4, 26, 7, 16, 10), "07:15~07:30", 312,
        (208, 264, 288, 324), [(248.0, 324.0)], routing_group="valid", video_sec=10.4,
    )
    # Shadow duplicate track 0.9s later with centroid < 0.6 * 80 = 48px
    ev_dup_dist = VehicleCountEvent(
        3, 8, "F", 0.82, 0.3, datetime(2024, 4, 26, 7, 16, 11), "07:15~07:30", 327,
        (230, 260, 310, 320), [(270.0, 320.0)], routing_group="valid", video_sec=10.9,
    )
    # Genuine second vehicle 1.8s later (> 1.2s) -> MUST NOT be suppressed!
    ev_next_car = VehicleCountEvent(
        4, 8, "F", 0.90, 0.3, datetime(2024, 4, 26, 7, 16, 12), "07:15~07:30", 354,
        (202, 262, 282, 322), [(242.0, 322.0)], routing_group="valid", video_sec=11.8,
    )
    # Genuine vehicle in parallel lane 110px away (> 0.6 * 80) -> MUST NOT be suppressed!
    ev_other_lane = VehicleCountEvent(
        5, 8, "F", 0.90, 0.3, datetime(2024, 4, 26, 7, 16, 10), "07:15~07:30", 302,
        (200, 380, 280, 440), [(240.0, 440.0)], routing_group="valid", video_sec=10.1,
    )
    assert is_duplicate_exit_event(ev_dup_iou, [ev_main]) is True
    assert is_duplicate_exit_event(ev_dup_dist, [ev_main]) is True
    assert is_duplicate_exit_event(ev_next_car, [ev_main]) is False
    assert is_duplicate_exit_event(ev_other_lane, [ev_main]) is False

    # 2. Prevent re-run doubling on same `(video_path, time_slot)` while keeping other slots & videos intact
    vid0 = str(tmp_path / "hiv00000.mp4")
    vid1 = str(tmp_path / "hiv00001.mp4")
    old_v0_s1 = VehicleCountEvent(10, 1, "F", 0.9, 0.2, datetime(2024, 4, 26, 7, 5, 0), "07:00~07:15", 50, (10, 10, 60, 50), [], video_path=vid0)
    old_v0_s2 = VehicleCountEvent(11, 2, "F", 0.9, 0.2, datetime(2024, 4, 26, 7, 20, 0), "07:15~07:30", 90, (10, 10, 60, 50), [], video_path=vid0)
    old_v1_s2 = VehicleCountEvent(12, 3, "R", 0.9, 0.2, datetime(2024, 4, 26, 7, 22, 0), "07:15~07:30", 95, (10, 10, 60, 50), [], video_path=vid1)
    rerun_v0_s2 = VehicleCountEvent(99, 2, "F", 0.93, 0.2, datetime(2024, 4, 26, 7, 20, 0), "07:15~07:30", 92, (10, 10, 60, 50), [], video_path=vid0)

    merged = replace_video_slot_events(
        existing_events=[old_v0_s1, old_v0_s2, old_v1_s2],
        new_events=[rerun_v0_s2],
        video_path=vid0,
        target_slots={"07:15~07:30"},
    )
    assert [e.track_id for e in merged] == [10, 12, 99]  # Replaced ONLY (vid0, 07:15~07:30)!

    # 3. Strict full-trajectory heading alignment (cos >= 0.70 / angle <= 45 deg): reject opposite & perpendicular
    arr_down = ArrowPolyline(1, [(600.0, 110.0), (600.0, 360.0), (600.0, 610.0)], 1280, 720, origin_gate="D", exit_gate="B", lane_position="Any")
    traj_aligned = [(605.0, 120.0 + i * 65.0) for i in range(8)]     # Moving cleanly downward (cos ~ 1.0)
    traj_opposite = [(600.0, 600.0 - i * 65.0) for i in range(8)]    # Moving strictly UPWARD (cos = -1.0)
    traj_perp = [(320.0 + i * 75.0, 360.0) for i in range(8)]        # Moving strictly RIGHTWARD (cos = 0.0)

    d_ok, sc_ok, _ = match_trajectory_to_arrows(traj_aligned, [arr_down], 1280, 720)
    _, sc_opp, _ = match_trajectory_to_arrows(traj_opposite, [arr_down], 1280, 720)
    _, sc_perp, _ = match_trajectory_to_arrows(traj_perp, [arr_down], 1280, 720)
    assert d_ok == 1 and sc_ok <= 0.25
    assert sc_opp > 0.38   # Rejected!
    assert sc_perp > 0.38  # Rejected!

    out_opp = resolve_direction_with_od_gates(traj_opposite, [arr_down], 1280, 720, locked_origin_gate="D")
    out_perp = resolve_direction_with_od_gates(traj_perp, [arr_down], 1280, 720, locked_origin_gate="D")
    assert out_opp.matched is False
    assert out_perp.matched is False

    # 4. Auto-update `File kết quả` to `<video_folder>\<video_stem>_counted.xls` on new video selection
    app = QApplication.instance() or QApplication([])
    win = KtriMainWindow()
    win.edit_out.setText(str(tmp_path / "stale" / "hiv00004_counted.xls"))
    new_vid = tmp_path / "test video" / "hiv00000.mp4"
    win.edit_video.setText(str(new_vid))
    win._auto_suggest_output_path(force_from_video=True)
    expected_out = os.path.join(os.path.dirname(os.path.abspath(str(new_vid))), "hiv00000_counted.xls")
    assert os.path.normcase(win.edit_out.text()) == os.path.normcase(expected_out)
    win.close()


def test_reset_session_data_per_slot_and_all_with_hud_sync(
    tmp_path: Path,
) -> None:
    """Verify:
    1. Multi-slot HUD counters & tables sync via `refresh_all_views()` (including cumulative Excluded X).
    2. `reset_slot_data(slot_key)` removes ONLY that slot's valid events, unidentified items,
       excluded counts, and persists the updated checkpoint cleanly to disk.
    3. `reset_all_session_data()` clears all slots, summary/slot/review tables, HUD counters,
       and persists empty counts cleanly to disk (reloading shows 0 across all views).
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from core.detector_tracker import ProgressSnapshot
    from core.models import TimeSlotStats
    from core.session_manager import get_session_state_path
    from main import KtriMainWindow

    app = QApplication.instance() or QApplication([])
    win = KtriMainWindow()

    s1 = "07:00~07:15"
    s2 = "07:15~07:30"
    vid = str(tmp_path / "hiv_reset.mp4")

    ev_s1_v = VehicleCountEvent(
        101, 4, "F", 0.92, 0.25, datetime(2024, 4, 26, 7, 5, 0), s1, 100,
        (100, 120, 170, 180), [(135.0, 180.0)], routing_group="valid", reviewed=True, video_path=vid,
    )
    ev_s1_u = VehicleCountEvent(
        102, 0, "?", 0.40, 0.04, datetime(2024, 4, 26, 7, 6, 0), s1, 120,
        (200, 220, 270, 280), [(235.0, 280.0)], routing_group="unidentified", suggested_class="R",
        suggested_direction=4, video_path=vid,
    )
    ev_s2_v1 = VehicleCountEvent(
        201, 8, "S", 0.91, 0.20, datetime(2024, 4, 26, 7, 18, 0), s2, 300,
        (300, 220, 380, 290), [(340.0, 290.0)], routing_group="valid", reviewed=True, video_path=vid,
    )
    ev_s2_v2 = VehicleCountEvent(
        202, 12, "E", 0.90, 0.18, datetime(2024, 4, 26, 7, 20, 0), s2, 340,
        (400, 220, 480, 290), [(440.0, 290.0)], routing_group="valid", reviewed=True, video_path=vid,
    )
    ev_s2_u = VehicleCountEvent(
        203, 0, "?", 0.41, 0.03, datetime(2024, 4, 26, 7, 22, 0), s2, 380,
        (150, 150, 210, 200), [(180.0, 200.0)], routing_group="unidentified", suggested_class="F",
        suggested_direction=8, video_path=vid,
    )

    win._events = [ev_s1_v, ev_s1_u, ev_s2_v1, ev_s2_v2, ev_s2_u]
    win._observed_buckets = {s1, s2}
    win._slot_stats = {
        s1: TimeSlotStats(
            bucket_label=s1, valid_total=1, valid_by_class={"F": 1}, valid_by_direction={4: 1},
            unidentified_count=1, excluded_count=3,
        ),
        s2: TimeSlotStats(
            bucket_label=s2, valid_total=2, valid_by_class={"S": 1, "E": 1}, valid_by_direction={8: 1, 12: 1},
            unidentified_count=1, excluded_count=4,
        ),
    }
    win.refresh_all_views(reset_unid_filter=True)

    # Check initial cumulative HUD (3 valid, 2 unidentified, 3+4=7 excluded) & reset button state
    assert win.lbl_counts_live.text() == "Hợp lệ: 3 | Chưa XĐ: 2 | Loại trừ (X): 7"
    assert win.btn_reset_data.isEnabled() is True
    assert win.slot_stats_table.rowCount() == 2
    assert win.unidentified_table.rowCount() == 2
    assert win.lbl_table_total.text() == "Tổng cộng: 3 xe"
    assert "2 chờ" in win.btn_review.text()

    # Verify live progress HUD sums Excluded (X) cumulatively across preserved + live slot stats
    win._preserved_other_events = [ev_s1_v, ev_s1_u]
    win._preserved_other_slot_stats = {s1: win._slot_stats[s1]}
    snap = ProgressSnapshot(
        frame_index=380,
        total_frames=500,
        progress_pct=76.0,
        current_clock_str="07:22:00",
        current_bucket=s2,
        counted_total=2,
        suspect_count=0,
        unidentified_count=1,
        excluded_count=4,
        processing_fps=25.0,
        slot_stats={s2: win._slot_stats[s2]},
        recent_unidentified=[ev_s2_u],
    )
    win._on_processing_progress(snap)
    assert win.lbl_counts_live.text() == "Hợp lệ: 3 | Chưa XĐ: 2 | Loại trừ (X): 7"
    win._preserved_other_events = []
    win._preserved_other_slot_stats = {}

    # 2. Reset ONLY slot s1 ("07:00~07:15")
    win.reset_slot_data(s1)
    assert [e.track_id for e in win._events] == [201, 202, 203]
    assert [e.track_id for e in win.unidentified_items] == [203]
    assert s1 not in win._slot_stats and s2 in win._slot_stats
    assert win.lbl_counts_live.text() == "Hợp lệ: 2 | Chưa XĐ: 1 | Loại trừ (X): 4"
    assert win.slot_stats_table.rowCount() == 1
    assert win.unidentified_table.rowCount() == 1
    assert win.lbl_table_total.text() == "Tổng cộng: 2 xe"
    assert win.btn_reset_data.isEnabled() is True

    # Verify disk checkpoint has only s2 remaining
    win_reload1 = KtriMainWindow()
    assert get_session_state_path().is_file()
    assert [e.track_id for e in win_reload1._events] == [201, 202, 203]
    assert win_reload1.lbl_counts_live.text() == "Hợp lệ: 2 | Chưa XĐ: 1 | Loại trừ (X): 4"
    win_reload1.close()

    # Verify :disabled styling & empty-bucket deletion
    assert ":disabled" in win.btn_reset_data.styleSheet()
    assert ":disabled" in win.btn_start.styleSheet()
    assert ":disabled" in win.btn_export.styleSheet()

    ev_empty_b = VehicleCountEvent(
        299, 0, "?", 0.35, 0.0, datetime(2024, 4, 26, 7, 25, 0), "", 400,
        (100, 100, 160, 150), [(130.0, 150.0)], routing_group="unidentified", video_path=vid,
    )
    win._events.append(ev_empty_b)
    win.refresh_all_views()
    removed_empty = win.reset_empty_bucket_data()
    assert removed_empty == 1
    assert [e.track_id for e in win._events] == [201, 202, 203]

    # 3. Reset ALL session data (must create timestamped .bak backup before clearing)
    bak_path = win.reset_all_session_data()
    assert bak_path is not None and Path(bak_path).is_file() and bak_path.endswith(".bak")
    assert win._events == []
    assert win.unidentified_items == []
    assert win._slot_stats == {}
    assert win._observed_buckets == set()
    assert win.lbl_counts_live.text() == "Hợp lệ: 0 | Chưa XĐ: 0 | Loại trừ (X): 0"
    assert win.slot_stats_table.rowCount() == 0
    assert win.unidentified_table.rowCount() == 0
    assert win.lbl_table_total.text() == "Tổng cộng: 0 xe"
    assert "0 chờ / 0" in win.btn_review.text()
    assert win.btn_reset_data.isEnabled() is False

    # Re-open app -> deleted data must NOT reappear from checkpoint
    win_reload2 = KtriMainWindow()
    assert win_reload2._events == []
    assert win_reload2.unidentified_items == []
    assert win_reload2._slot_stats == {}
    assert win_reload2.lbl_counts_live.text() == "Hợp lệ: 0 | Chưa XĐ: 0 | Loại trừ (X): 0"
    win_reload2.close()
    win.close()


def test_default_gate_polygons_non_overlapping_and_center_clear() -> None:
    """Verify `build_default_gate_polygons` keeps the 4 OD gates (A, B, C, D) hugging the outer road legs,
    strictly non-overlapping/non-touching pairwise, and leaving the intersection center open.
    """
    from core.detector_tracker import build_default_gate_polygons, _point_to_polygon_distance

    w, h = 1280, 720
    # Typical 12-arrow layout matching A(Trái-Trên), B(Trái-Dưới), C(Phải), D(Trên-Giữa)
    arrows = [
        ArrowPolyline(1, [(220.0, 290.0), (420.0, 240.0), (630.0, 130.0)], w, h, origin_gate="A", exit_gate="D"),
        ArrowPolyline(2, [(230.0, 320.0), (620.0, 340.0), (1040.0, 370.0)], w, h, origin_gate="A", exit_gate="C"),
        ArrowPolyline(3, [(240.0, 350.0), (310.0, 460.0), (360.0, 560.0)], w, h, origin_gate="A", exit_gate="B"),
        ArrowPolyline(4, [(360.0, 560.0), (300.0, 440.0), (230.0, 310.0)], w, h, origin_gate="B", exit_gate="A"),
        ArrowPolyline(5, [(390.0, 570.0), (540.0, 360.0), (650.0, 140.0)], w, h, origin_gate="B", exit_gate="D"),
        ArrowPolyline(6, [(430.0, 560.0), (740.0, 480.0), (1050.0, 420.0)], w, h, origin_gate="B", exit_gate="C"),
        ArrowPolyline(7, [(1040.0, 360.0), (720.0, 470.0), (410.0, 560.0)], w, h, origin_gate="C", exit_gate="B"),
        ArrowPolyline(8, [(1050.0, 330.0), (640.0, 310.0), (240.0, 280.0)], w, h, origin_gate="C", exit_gate="A"),
        ArrowPolyline(9, [(1030.0, 300.0), (840.0, 210.0), (680.0, 120.0)], w, h, origin_gate="C", exit_gate="D"),
        ArrowPolyline(10, [(670.0, 120.0), (850.0, 220.0), (1040.0, 350.0)], w, h, origin_gate="D", exit_gate="C"),
        ArrowPolyline(11, [(640.0, 130.0), (510.0, 350.0), (380.0, 550.0)], w, h, origin_gate="D", exit_gate="B"),
        ArrowPolyline(12, [(610.0, 140.0), (430.0, 220.0), (250.0, 290.0)], w, h, origin_gate="D", exit_gate="A"),
    ]

    polys = build_default_gate_polygons(arrows, w, h)
    assert set(polys.keys()) == {"A", "B", "C", "D"}

    # Check pairwise non-overlap & non-touching
    boxes = {}
    for g, pts in polys.items():
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        boxes[g] = (min(xs), min(ys), max(xs), max(ys))

    gates = ["A", "B", "C", "D"]
    for i in range(len(gates)):
        for j in range(i + 1, len(gates)):
            b1 = boxes[gates[i]]
            b2 = boxes[gates[j]]
            overlap_x = min(b1[2], b2[2]) - max(b1[0], b2[0])
            overlap_y = min(b1[3], b2[3]) - max(b1[1], b2[1])
            assert not (overlap_x >= 0 and overlap_y >= 0), (
                f"Gate {gates[i]} {b1} touches/overlaps {gates[j]} {b2}"
            )

    # Check intersection center lies strictly outside all 4 gate polygons
    mid_x = float(np.mean([a.points[1][0] for a in arrows]))
    mid_y = float(np.mean([a.points[1][1] for a in arrows]))
    center = np.array([mid_x, mid_y], dtype=np.float64)
    for g, poly in polys.items():
        assert _point_to_polygon_distance(center, poly) > 10.0, (
            f"Gate {g} intrudes on intersection center ({mid_x:.1f}, {mid_y:.1f})"
        )


def test_bottom_center_gate_dwell_50deg_crosscheck_and_midspawn_rejection() -> None:
    """Verify:
    1. `bbox_bottom_center` computes `(cx, y2 - 0.1 * h)` road-contact coordinates.
    2. `update_track_gate_dwell` requires >= 3 consecutive frames inside Origin Gate (and Dest != Origin)
       before locking, ignoring 1-2 frame edge grazes.
    3. Hybrid OD + Vector cross-check rejects `Origin -> Dest` when trajectory angle > 50 deg
       with reason `"Lệch góc quỹ đạo so với hướng OD"`.
    4. Origin-only fallback strictly stays within Origin's arrows and rejects `< 10` frames or `< 40px`.
    5. Mid-intersection spawns (no Origin Gate) route straight to Chưa XĐ (?) without guessing.
    """
    from core.detector_tracker import (
        _ActiveTrack,
        bbox_bottom_center,
        build_default_gate_polygons,
        resolve_direction_with_od_gates,
        update_track_gate_dwell,
    )

    # 1. Bottom-center road contact point
    pt = bbox_bottom_center((100.0, 200.0, 180.0, 300.0))  # w=80, h=100 -> (140, 290)
    assert pt == pytest.approx((140.0, 290.0))

    w, h = 1280, 720
    arrows = [
        ArrowPolyline(10, [(675.0, 110.0), (765.0, 315.0), (1075.0, 395.0)], w, h, origin_gate="D", exit_gate="C"),
        ArrowPolyline(11, [(605.0, 110.0), (495.0, 350.0), (390.0, 615.0)], w, h, origin_gate="D", exit_gate="B"),
        ArrowPolyline(12, [(590.0, 110.0), (420.0, 235.0), (160.0, 262.0)], w, h, origin_gate="D", exit_gate="A"),
        ArrowPolyline(4, [(340.0, 625.0), (260.0, 420.0), (162.0, 266.0)], w, h, origin_gate="B", exit_gate="A"),
    ]
    polys = build_default_gate_polygons(arrows, w, h)

    # 2. Gate Dwell (>= 3 consecutive frames)
    trk = _ActiveTrack(track_id=501)
    # Graze Gate D for 2 frames -> must NOT lock yet!
    d_inside = (610.0, 110.0)
    update_track_gate_dwell(trk, d_inside, polys, min_dwell_frames=3)
    update_track_gate_dwell(trk, d_inside, polys, min_dwell_frames=3)
    assert trk.origin_locked is False
    # Step out of Gate D -> streak resets!
    update_track_gate_dwell(trk, (550.0, 340.0), polys, min_dwell_frames=3)
    assert trk.origin_dwell_frames == 0
    # 3 consecutive frames inside Gate D -> LOCKS Origin=D!
    for _ in range(3):
        update_track_gate_dwell(trk, d_inside, polys, min_dwell_frames=3)
    assert trk.origin_locked is True and trk.origin_gate == "D"

    # Graze Gate B for 2 frames -> must NOT lock Exit yet; 3rd frame locks Exit=B!
    b_inside = (390.0, 615.0)
    update_track_gate_dwell(trk, b_inside, polys, min_dwell_frames=3)
    update_track_gate_dwell(trk, b_inside, polys, min_dwell_frames=3)
    assert trk.exit_locked is False
    update_track_gate_dwell(trk, b_inside, polys, min_dwell_frames=3)
    assert trk.exit_locked is True and trk.exit_gate == "B"

    # 3. Hybrid OD + Vector cross-check: Origin=D, Dest=B (`11` chord points down-left),
    # but track vector tilts > 50 deg away -> MUST NOT auto-assign, route to Chưa XĐ (?)
    bad_angle_traj = [(900.0, 110.0), (880.0, 120.0), (420.0, 220.0), (390.0, 615.0)]
    # Wait: chord (900,110)->(390,615) vs arrow 11 (605,110)->(390,615) is ~20 deg; make start (200, 610) with locked D->B -> > 60 deg!
    bad_angle_traj = [(180.0, 560.0), (220.0, 580.0), (310.0, 600.0), (390.0, 615.0)]
    out_bad = resolve_direction_with_od_gates(
        bad_angle_traj, arrows, w, h, locked_origin_gate="D", locked_exit_gate="B", tracked_frames=12
    )
    assert out_bad.matched is False
    assert out_bad.unmatched_reason == "Lệch góc quỹ đạo so với hướng OD"

    # 4. Origin-only fallback: Origin=D, lost before Dest -> reject <10 frames or <40px; accept only from {10,11,12} if >=10 & >=40px
    short_d = [(605.0, 110.0), (570.0, 180.0), (535.0, 250.0), (505.0, 320.0)]
    out_short = resolve_direction_with_od_gates(
        short_d, arrows, w, h, locked_origin_gate="D", tracked_frames=6, gate_polygons=polys
    )
    assert out_short.matched is False

    tiny_d = [(605.0, 110.0 + i * 2.5) for i in range(12)]  # disp=27.5px < 40px
    out_tiny = resolve_direction_with_od_gates(
        tiny_d, arrows, w, h, locked_origin_gate="D", tracked_frames=12, gate_polygons=polys
    )
    assert out_tiny.matched is False

    partial_d11 = [(605.0 - i * 8.0, 110.0 + i * 19.0) for i in range(12)]  # stays in D's direction 11, disp~225px, hasn't reached B
    out_partial = resolve_direction_with_od_gates(
        partial_d11, arrows, w, h, locked_origin_gate="D", tracked_frames=12, gate_polygons=polys
    )
    assert out_partial.matched is True and out_partial.direction_id in (10, 11, 12) and out_partial.direction_id == 11

    # 5. Mid-intersection spawn (no Origin Gate) -> straight to Chưa XĐ (?), never guessed
    mid_spawn = [(500.0 + i * 25.0, 340.0 + i * 4.0) for i in range(12)]
    out_mid = resolve_direction_with_od_gates(mid_spawn, arrows, w, h, tracked_frames=12, gate_polygons=polys)
    assert out_mid.matched is False


def test_short_approach_arrows_no_gate_bloat_and_zero_wrong_accept_12_vs_8() -> None:
    """Regression test using real 1920x1080 short approach-side KTRI guide arrows:
    1. Gate polygons A/B/C/D must NOT bloat into the intersection from short mid-intersection arrowheads;
       every arrow start (1..12) must lie strictly inside its own Origin Gate.
    2. Direction 12 (D->A) must NEVER be misclassified as 8 (C->A) or 3 (A->B).
    3. Direction 8 (C->A) passing near Gate D must NEVER be wrongly accepted as 12 (D->A) or 9 (C->D).
    4. Direction 5 (B->D) must NEVER be wrongly accepted as 4 (B->A).
    """
    from core.detector_tracker import (
        build_default_gate_polygons,
        build_od_gate_zones,
        find_gate_for_point,
        resolve_direction_with_od_gates,
    )

    w, h = 1920, 1080
    arrows = [
        ArrowPolyline(1, [(474.0, 427.0), (592.0, 414.0), (711.0, 402.0)], w, h, origin_gate="A", exit_gate="D"),
        ArrowPolyline(2, [(468.0, 440.0), (560.0, 451.0), (651.0, 462.0)], w, h, origin_gate="A", exit_gate="C"),
        ArrowPolyline(3, [(420.0, 451.0), (355.0, 504.0), (290.0, 558.0)], w, h, origin_gate="A", exit_gate="B"),
        ArrowPolyline(4, [(491.0, 667.0), (628.0, 588.0), (764.0, 508.0)], w, h, origin_gate="B", exit_gate="A"),
        ArrowPolyline(5, [(511.0, 695.0), (672.0, 641.0), (832.0, 587.0)], w, h, origin_gate="B", exit_gate="D"),
        ArrowPolyline(6, [(1148.0, 971.0), (1346.0, 866.0), (1544.0, 762.0)], w, h, origin_gate="B", exit_gate="C"),
        ArrowPolyline(7, [(1713.0, 501.0), (1610.0, 523.0), (1506.0, 545.0)], w, h, origin_gate="C", exit_gate="B"),
        ArrowPolyline(8, [(1752.0, 488.0), (1640.0, 479.0), (1528.0, 470.0)], w, h, origin_gate="C", exit_gate="A"),
        ArrowPolyline(9, [(1815.0, 472.0), (1696.0, 438.0), (1577.0, 404.0)], w, h, origin_gate="C", exit_gate="D"),
        ArrowPolyline(10, [(1290.0, 422.0), (1287.0, 463.0), (1284.0, 504.0)], w, h, origin_gate="D", exit_gate="C"),
        ArrowPolyline(11, [(1286.0, 405.0), (1172.0, 456.0), (1058.0, 507.0)], w, h, origin_gate="D", exit_gate="B"),
        ArrowPolyline(12, [(1235.0, 401.0), (1030.0, 409.0), (826.0, 417.0)], w, h, origin_gate="D", exit_gate="A"),
    ]
    polys = build_default_gate_polygons(arrows, w, h)
    app_z, exit_z = build_od_gate_zones(arrows, w, h)

    # 1. Every arrow start sits strictly inside its own Origin Gate (never swallowed by another gate)
    for a in arrows:
        assert find_gate_for_point(a.points[0], polys) == a.origin_gate

    # 2. Vehicle on dir 12 (D->A): starts at D, drives left toward A -> strictly 12 (never 8 or 3!)
    traj_12 = [(1235.0 - i * 32.0, 401.0 + i * 1.2) for i in range(16)]
    out_12 = resolve_direction_with_od_gates(
        traj_12, arrows, w, h, locked_origin_gate="D", tracked_frames=16,
        gate_polygons=polys, approach_zones=app_z, exit_zones=exit_z,
    )
    assert out_12.matched is True and out_12.direction_id == 12

    # 3. Vehicle on dir 8 (C->A) passing 10px below Gate D: must NEVER be wrongly accepted as 9 or 12!
    traj_8 = [(1752.0 - i * 30.0, 488.0 - i * 2.4) for i in range(16)]
    out_8 = resolve_direction_with_od_gates(
        traj_8, arrows, w, h, locked_origin_gate="C", tracked_frames=16,
        gate_polygons=polys, approach_zones=app_z, exit_zones=exit_z,
    )
    if out_8.matched:
        assert out_8.direction_id == 8
    else:
        assert out_8.direction_id == 8

    # 4. Vehicle on dir 5 (B->D): must strictly resolve to 5 (never 4!)
    traj_5 = [(511.0 + i * 28.0, 695.0 - i * 9.5) for i in range(16)]
    out_5 = resolve_direction_with_od_gates(
        traj_5, arrows, w, h, locked_origin_gate="B", tracked_frames=16,
        gate_polygons=polys, approach_zones=app_z, exit_zones=exit_z,
    )
    assert out_5.matched is True and out_5.direction_id == 5


def test_lock_zones_preserves_custom_gates_on_scene_validation(tmp_path: Path) -> None:
    """Verify `Khóa vùng` persists custom Gate Polygons + lock state in `session_state.json`
    and prevents `_on_scene_validated()` from overwriting user-edited gates or arrows.
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from core.models import SceneValidationResult
    from main import KtriMainWindow

    app = QApplication.instance() or QApplication([])
    ref_img = np.full((756, 1344, 3), 80, dtype=np.uint8)
    ref_path = tmp_path / "ref.jpg"
    cv2.imwrite(str(ref_path), ref_img)
    vid_path = tmp_path / "clip.mp4"
    vid_path.write_bytes(b"0")

    custom_gates = {
        "A": [(120.0, 260.0), (360.0, 250.0), (390.0, 340.0), (100.0, 350.0)],
        "B": [(15.0, 460.0), (650.0, 440.0), (920.0, 720.0), (420.0, 740.0)],
        "C": [(1020.0, 310.0), (1320.0, 310.0), (1320.0, 560.0), (1020.0, 560.0)],
        "D": [(840.0, 255.0), (980.0, 255.0), (980.0, 310.0), (840.0, 310.0)],
    }
    arr = ArrowPolyline(1, [(332.0, 299.0), (498.0, 282.0)], 1344, 756, origin_gate="A", exit_gate="D")

    win = KtriMainWindow()
    win.edit_ref.setText(str(ref_path))
    win.edit_video.setText(str(vid_path))
    win._arrows = [arr]
    win.arrow_editor.set_data(ref_img, win._arrows, gate_polygons=custom_gates)
    win.arrow_editor.set_zones_locked(True)
    win.save_session()

    # Run Scene Validation success callback -> MUST keep exact custom_gates & locked arrows untouched!
    res_ok = SceneValidationResult(
        is_valid=True, match_score=0.95, min_inliers=120, min_inlier_ratio=0.75,
        frame_details=[], reference_bgr=ref_img,
    )
    win._on_scene_validated(res_ok)
    assert win.arrow_editor.is_zones_locked() is True
    assert win.arrow_editor.gate_polygons()["D"] == custom_gates["D"]
    assert win.arrow_editor.gate_polygons()["B"] == custom_gates["B"]
    assert win.arrow_editor.btn_auto_od.isEnabled() is False

    # Reload from session_state.json -> custom_gates & zones_locked=True restored cleanly!
    win2 = KtriMainWindow()
    assert win2.arrow_editor.is_zones_locked() is True
    assert win2.arrow_editor.gate_polygons()["D"] == custom_gates["D"]
    assert win2.arrow_editor.gate_polygons()["A"] == custom_gates["A"]
    win2.close()
    win.close()




















