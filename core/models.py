"""Shared domain models, constants, and KTRI spreadsheet mappings."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# KTRI Vehicle Classification Rules (strictly 6 classes; ignore 2-wheelers/peds)
# ---------------------------------------------------------------------------
VEHICLE_CLASSES: Tuple[str, ...] = ("F", "D", "S", "R", "E", "W")
INTERSECTION_GATES: Tuple[str, ...] = ("A", "B", "C", "D")
INTERSECTION_LEGS: Tuple[str, ...] = INTERSECTION_GATES  # Backwards-compatible alias
GATE_LABELS_VI: Dict[str, str] = {
    "A": "A (Trái-Trên)",
    "B": "B (Trái-Dưới)",
    "C": "C (Phải)",
    "D": "D (Trên-Giữa)",
}
GATE_COLORS_HEX: Dict[str, str] = {
    "A": "#A855F7",
    "B": "#F97316",
    "C": "#06B6D4",
    "D": "#EC4899",
}
LANE_POSITIONS: Tuple[str, ...] = ("Any", "Inner", "Middle", "Outer")
LANE_LABELS_VI: Dict[str, str] = {
    "Any": "Mọi làn",
    "Inner": "Làn trong",
    "Middle": "Làn giữa",
    "Outer": "Làn ngoài",
}

_LEGACY_GATE_MAP: Dict[str, str] = {
    "WEST": "A",
    "SOUTH": "B",
    "EAST": "C",
    "NORTH": "D",
}


def normalize_gate_id(raw: str) -> str:
    """Normalize a gate label (including legacy North/South/East/West) to A, B, C, or D."""
    up = str(raw or "").strip().upper()
    if up in INTERSECTION_GATES:
        return up
    if up in _LEGACY_GATE_MAP:
        return _LEGACY_GATE_MAP[up]
    if up and up[0] in INTERSECTION_GATES:
        return up[0]
    return ""

# Official symmetric KTRI right-hand keypad mapping (J..O -> F..W)
KTRI_RIGHT_HAND_KEYMAP: Dict[str, str] = {
    "J": "F",
    "K": "D",
    "L": "S",
    "U": "R",
    "I": "E",
    "O": "W",
}

VEHICLE_CLASS_INFO: Dict[str, Dict[str, str]] = {
    "F": {
        "short": "Xe hơi / Passenger",
        "detail": "Sedan, SUV, taxi, ambulance, sliding-door vans (Starex/Carnival, Ray)",
        "color": "#3B82F6",
    },
    "D": {
        "short": "Xe buýt nhỏ / Mini-Bus",
        "detail": "Mini-buses (~16 seats), short yellow/white school/kindergarten buses",
        "color": "#F59E0B",
    },
    "S": {
        "short": "Xe buýt lớn / Large Bus",
        "detail": "Large city buses, coaches, tour buses (>16 seats)",
        "color": "#8B5CF6",
    },
    "R": {
        "short": "Xe tải nhỏ / Light Truck",
        "detail": "Light trucks < 2.5t (Porter/Bongo) sloped cab, small construction",
        "color": "#10B981",
    },
    "E": {
        "short": "Xe tải trung / Medium Truck",
        "detail": "Medium 2-axle trucks 2.5-8.5t (Mighty) boxy/flat cab, garbage, car carrier",
        "color": "#F97316",
    },
    "W": {
        "short": "Xe tải lớn / Heavy Truck",
        "detail": "Heavy trucks > 8.5t with >=3 axles (incl. lifted), dump, tanker, semi",
        "color": "#EF4444",
    },
}

SUSPECT_CLASSES = frozenset({"D", "R", "E", "W"})
DEFAULT_SUSPECT_CONFIDENCE = 0.50
DEFAULT_MARGINAL_ARROW_GAP = 0.035

# ---------------------------------------------------------------------------
# KTRI Legacy .xls Workbook Structure & Protection Rules
# ---------------------------------------------------------------------------
TARGET_SHEETS = frozenset({"8,4,12", "11,7,3", "2,10,6", "5,1,9"})
PROTECTED_SHEETS = frozenset({"U턴", "임시", "result"})

SHEET_DIRECTION_MAP: Dict[str, Tuple[int, int, int]] = {
    "8,4,12": (8, 4, 12),
    "11,7,3": (11, 7, 3),
    "2,10,6": (2, 10, 6),
    "5,1,9": (5, 1, 9),
}

# 1-based starting column for Left (B..G), Middle (L..Q), Right (U..Z) blocks
BLOCK_START_COLUMNS: Tuple[int, int, int] = (2, 12, 21)

# Exact 1-based Excel row indices for the 24 survey buckets (skipping subtotal rows 9,14,19,24,29,34)
TIME_BUCKET_ROWS: Dict[str, int] = {
    "07:00~07:15": 5,
    "07:15~07:30": 6,
    "07:30~07:45": 7,
    "07:45~08:00": 8,
    "08:00~08:15": 10,
    "08:15~08:30": 11,
    "08:30~08:45": 12,
    "08:45~09:00": 13,
    "12:00~12:15": 15,
    "12:15~12:30": 16,
    "12:30~12:45": 17,
    "12:45~13:00": 18,
    "13:00~13:15": 20,
    "13:15~13:30": 21,
    "13:30~13:45": 22,
    "13:45~14:00": 23,
    "17:00~17:15": 25,
    "17:15~17:30": 26,
    "17:30~17:45": 27,
    "17:45~18:00": 28,
    "18:00~18:15": 30,
    "18:15~18:30": 31,
    "18:30~18:45": 32,
    "18:45~19:00": 33,
}

SUBTOTAL_ROWS = frozenset({9, 14, 19, 24, 29, 34})

SCENE_MISMATCH_MESSAGE = (
    "LỖI NGHIÊM TRỌNG: Ảnh hướng dẫn và Video không cùng một khung đường / góc camera! "
    "Đã dừng tool để tránh sai lệch số liệu."
)


def format_15min_bucket(dt: datetime) -> str:
    """Format a datetime into its 15-minute KTRI bucket label (e.g. '07:00~07:15')."""
    start_min = (dt.minute // 15) * 15
    end_total_min = dt.hour * 60 + start_min + 15
    end_hour = end_total_min // 60
    end_min = end_total_min % 60
    return f"{dt.hour:02d}:{start_min:02d}~{end_hour:02d}:{end_min:02d}"


def load_image_unicode(path: str) -> Optional[np.ndarray]:
    """Read an image safely from Unicode Windows paths."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2_imdecode(data)
    except OSError:
        return None


def cv2_imdecode(data: np.ndarray) -> Optional[np.ndarray]:
    """Decode raw bytes into a BGR image using OpenCV."""
    import cv2

    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def save_image_unicode(path: str, image_bgr: np.ndarray) -> bool:
    """Write a BGR image safely to Unicode Windows paths."""
    import os
    import cv2

    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, image_bgr)
    if not ok:
        return False
    buf.tofile(path)
    return True


@dataclass
class ArrowPolyline:
    """Represents one of the 12 KTRI directional arrows ordered tail -> arrowhead."""

    direction_id: int
    points: List[Tuple[float, float]]
    ref_width: int
    ref_height: int
    label_pos: Optional[Tuple[float, float]] = None
    ocr_confidence: float = 0.0
    manual_verified: bool = False
    origin_gate: str = ""
    exit_gate: str = ""
    lane_position: str = "Any"
    decision_zone: List[Tuple[float, float]] = field(default_factory=list)

    def scaled_points(self, target_width: int, target_height: int) -> np.ndarray:
        """Return polyline points scaled to target image dimensions as (N, 2) float32."""
        if not self.points:
            return np.zeros((0, 2), dtype=np.float32)
        sx = target_width / max(1, self.ref_width)
        sy = target_height / max(1, self.ref_height)
        pts = np.asarray(self.points, dtype=np.float32)
        pts[:, 0] *= sx
        pts[:, 1] *= sy
        return pts

    def scaled_decision_zone(self, target_width: int, target_height: int) -> np.ndarray:
        """Return optional post-split Decision Zone (2-pt line or >=3-pt polygon) scaled to target dims."""
        if not self.decision_zone:
            return np.zeros((0, 2), dtype=np.float32)
        sx = target_width / max(1, self.ref_width)
        sy = target_height / max(1, self.ref_height)
        pts = np.asarray(self.decision_zone, dtype=np.float32)
        pts[:, 0] *= sx
        pts[:, 1] *= sy
        return pts

    @property
    def tail(self) -> Tuple[float, float]:
        return self.points[0]

    @property
    def head(self) -> Tuple[float, float]:
        return self.points[-1]


@dataclass
class FrameValidationDetail:
    """Scene verification metrics for a single sampled video frame."""

    frame_index: int
    timestamp_sec: float
    num_keypoints_ref: int
    num_keypoints_frame: int
    num_good_matches: int
    num_inliers: int
    inlier_ratio: float
    reproj_error: float
    ncc_score: float
    ssim_score: float
    match_score: float
    passed: bool
    failure_reason: str = ""
    frame_bgr: Optional[np.ndarray] = field(default=None, repr=False)


@dataclass
class SceneValidationResult:
    """Aggregate result of Scene Match Validation across sampled video frames."""

    is_valid: bool
    match_score: float
    min_inliers: int
    min_inlier_ratio: float
    frame_details: List[FrameValidationDetail] = field(default_factory=list)
    worst_frame: Optional[FrameValidationDetail] = None
    reference_bgr: Optional[np.ndarray] = field(default=None, repr=False)
    error_message: str = ""


@dataclass
class VehicleCountEvent:
    """A single counted/tracked event with 3-tier KTRI routing ('valid', 'unidentified', 'excluded')."""

    track_id: int
    direction_id: int
    vehicle_class: str
    confidence: float
    direction_margin: float
    timestamp: datetime
    bucket_label: str
    frame_index: int
    bbox: Tuple[int, int, int, int]
    trajectory: List[Tuple[float, float]]
    needs_review: bool = False
    review_reasons: List[str] = field(default_factory=list)
    crop_path: Optional[str] = None
    deleted: bool = False
    reviewed: bool = False
    routing_group: str = "valid"  # "valid" (Group 1), "excluded" (Group 2), "unidentified" (Group 3)
    video_sec: float = 0.0
    suggested_class: Optional[str] = None
    suggested_direction: Optional[int] = None
    start_frame: int = 0
    end_frame: int = 0
    best_frame_index: int = 0
    best_pos_msec: float = 0.0
    video_path: str = ""
    # Per-frame history: (frame_idx, (x1, y1, x2, y2), (foot_x, foot_y)) or 4-tuple with pos_msec
    frame_history: List[Tuple[Any, ...]] = field(
        default_factory=list
    )


@dataclass
class TimeSlotStats:
    """Real-time per-15-minute-slot summary across the 3 routing groups."""

    bucket_label: str
    valid_total: int = 0
    valid_by_class: Dict[str, int] = field(
        default_factory=lambda: {c: 0 for c in VEHICLE_CLASSES}
    )
    valid_by_direction: Dict[int, int] = field(default_factory=dict)
    unidentified_count: int = 0
    excluded_count: int = 0


@dataclass
class VideoTimeSlot:
    """A discovered 15-minute KTRI time slot mapped to video frame boundaries."""

    slot_label: str
    start_frame: int
    end_frame: int
    start_ocr_time: str = ""
    end_ocr_time: str = ""


def aggregate_counts(
    events: List[VehicleCountEvent],
) -> Dict[str, Dict[int, Dict[str, int]]]:
    """Aggregate ONLY Group 1 ('valid') non-deleted events by bucket -> direction -> class."""
    summary: Dict[str, Dict[int, Dict[str, int]]] = {}
    for ev in events:
        if ev.deleted or ev.routing_group != "valid":
            continue
        if ev.vehicle_class not in VEHICLE_CLASSES:
            continue
        if not (1 <= ev.direction_id <= 12):
            continue
        bucket_map = summary.setdefault(ev.bucket_label, {})
        dir_map = bucket_map.setdefault(ev.direction_id, {c: 0 for c in VEHICLE_CLASSES})
        dir_map[ev.vehicle_class] += 1
    return summary
