"""Active Self-Learning Dataset Collector for KTRI 6-Class Vehicle Crops.

Automatically saves verified `best_crop` images into `dataset_ktri/{F,D,S,R,E,W}/`
deduplicated by SHA-256 image content hash whenever a vehicle is manually approved
or auto-approved by Round-2 Gemini (`conf >= 0.85`).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

from core.models import (
    VEHICLE_CLASSES,
    VehicleCountEvent,
    load_image_unicode,
    save_image_unicode,
)
from core.session_manager import get_app_dir

_VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_dataset_ktri_dir(explicit_dir: Optional[str | Path] = None) -> Path:
    """Resolve the writable `dataset_ktri/` directory (honoring `KTRI_DATASET_DIR` for tests)."""
    if explicit_dir:
        p = Path(explicit_dir)
    else:
        env_override = os.environ.get("KTRI_DATASET_DIR", "").strip()
        p = Path(env_override) if env_override else (get_app_dir() / "dataset_ktri")
    p.mkdir(parents=True, exist_ok=True)
    for cls_code in VEHICLE_CLASSES:
        (p / cls_code).mkdir(parents=True, exist_ok=True)
    return p


def extract_event_crop_bgr(
    ev: VehicleCountEvent,
    fallback_video_path: str = "",
    pad: int = 15,
) -> Optional[np.ndarray]:
    """Load the clean `best_crop` for `ev` from `crop_path` or extract directly from its video."""
    if ev.crop_path and os.path.isfile(ev.crop_path):
        bgr = load_image_unicode(ev.crop_path)
        if bgr is not None and bgr.size > 0:
            return bgr

    vid_path = ev.video_path if (ev.video_path and os.path.isfile(ev.video_path)) else fallback_video_path
    if not vid_path or not os.path.isfile(vid_path):
        return None

    bx1, by1, bx2, by2 = ev.bbox
    if bx2 <= bx1 + 4 or by2 <= by1 + 4:
        return None

    target_frame = int(ev.best_frame_index if ev.best_frame_index > 0 else ev.frame_index)
    cap = cv2.VideoCapture(vid_path)
    if not cap.isOpened():
        return None
    try:
        if target_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        fh, fw = frame.shape[:2]
        cx1 = max(0, int(bx1) - pad)
        cy1 = max(0, int(by1) - pad)
        cx2 = min(fw, int(bx2) + pad)
        cy2 = min(fh, int(by2) + pad)
        if cx2 <= cx1 + 4 or cy2 <= cy1 + 4:
            return None
        return frame[cy1:cy2, cx1:cx2].copy()
    finally:
        cap.release()


def compute_crop_sha16(crop_bgr: np.ndarray) -> str:
    """Compute a deterministic 16-hex SHA-256 content digest of a BGR crop's pixels & shape."""
    h = hashlib.sha256()
    h.update(f"{crop_bgr.shape[0]}x{crop_bgr.shape[1]}x{crop_bgr.shape[2]}:".encode("ascii"))
    h.update(np.ascontiguousarray(crop_bgr).tobytes())
    return h.hexdigest()[:16]


class DatasetCollector:
    """Manages deduplicated saving and live counting of verified crops in `dataset_ktri/`."""

    def __init__(self, dataset_dir: Optional[str | Path] = None) -> None:
        self.dataset_dir = get_dataset_ktri_dir(dataset_dir)
        self._hash_to_path: Dict[str, Path] = {}
        self._index_loaded = False

    def _ensure_index(self) -> None:
        if self._index_loaded:
            return
        self._hash_to_path.clear()
        for cls_code in VEHICLE_CLASSES:
            cls_dir = self.dataset_dir / cls_code
            if not cls_dir.is_dir():
                continue
            for p in cls_dir.iterdir():
                if not p.is_file() or p.suffix.lower() not in _VALID_EXTS:
                    continue
                parts = p.stem.split("_")
                # Recognize `{CLS}_{sha16}_...` or hash file pixels for legacy exported crops
                if len(parts) >= 2 and len(parts[1]) == 16 and all(c in "0123456789abcdef" for c in parts[1].lower()):
                    self._hash_to_path[parts[1].lower()] = p
                else:
                    bgr = load_image_unicode(str(p))
                    if bgr is not None and bgr.size > 0:
                        self._hash_to_path[compute_crop_sha16(bgr)] = p
        self._index_loaded = True

    def save_verified_crop(
        self,
        cls_code: str,
        crop_bgr: np.ndarray,
        track_id: int = 0,
        frame_idx: int = 0,
    ) -> Optional[Path]:
        """Save `crop_bgr` into `dataset_ktri/<cls_code>/`, deduplicating by content SHA-256."""
        code = str(cls_code or "").strip().upper()
        if code not in VEHICLE_CLASSES:
            return None
        if crop_bgr is None or crop_bgr.size == 0:
            return None
        h, w = crop_bgr.shape[:2]
        if h < 16 or w < 16:
            return None

        self._ensure_index()
        sha16 = compute_crop_sha16(crop_bgr)
        existing = self._hash_to_path.get(sha16)
        if existing is not None and existing.is_file():
            # If already stored under the exact same class, skip duplicate write
            if existing.parent.name.upper() == code:
                return existing
            # If user corrected the class label, remove old-class copy before saving under new class
            try:
                existing.unlink()
            except OSError:
                pass

        cls_dir = self.dataset_dir / code
        cls_dir.mkdir(parents=True, exist_ok=True)
        out_path = cls_dir / f"{code}_{sha16}_t{int(track_id)}_f{int(frame_idx)}.jpg"
        if save_image_unicode(str(out_path), crop_bgr):
            self._hash_to_path[sha16] = out_path
            return out_path
        return None

    def save_verified_event(
        self,
        ev: VehicleCountEvent,
        crop_bgr: Optional[np.ndarray] = None,
        fallback_video_path: str = "",
    ) -> Optional[Path]:
        """Auto-save a verified `VehicleCountEvent` crop into `dataset_ktri/{F,D,S,R,E,W}/`."""
        if ev.deleted or ev.vehicle_class not in VEHICLE_CLASSES:
            return None
        bgr = crop_bgr if (crop_bgr is not None and crop_bgr.size > 0) else extract_event_crop_bgr(
            ev, fallback_video_path=fallback_video_path
        )
        if bgr is None:
            return None
        best_f = int(ev.best_frame_index if ev.best_frame_index > 0 else ev.frame_index)
        return self.save_verified_crop(
            cls_code=ev.vehicle_class,
            crop_bgr=bgr,
            track_id=ev.track_id,
            frame_idx=best_f,
        )

    def get_counts(self) -> Dict[str, int]:
        """Count saved training images per KTRI class `{F, D, S, R, E, W}`."""
        counts: Dict[str, int] = {c: 0 for c in VEHICLE_CLASSES}
        for cls_code in VEHICLE_CLASSES:
            cls_dir = self.dataset_dir / cls_code
            if not cls_dir.is_dir():
                continue
            counts[cls_code] = sum(
                1 for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in _VALID_EXTS
            )
        return counts

    def total_count(self) -> int:
        return sum(self.get_counts().values())

    def format_status(self) -> str:
        """Format live UI counter, e.g. `Dataset tự học: 420 ảnh (F:180 D:35 S:40 R:85 E:50 W:30)`."""
        counts = self.get_counts()
        total = sum(counts.values())
        detail = " ".join(f"{c}:{counts[c]}" for c in VEHICLE_CLASSES)
        return f"Dataset tự học: {total} ảnh ({detail})"
