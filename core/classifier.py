"""Two-Stage KTRI 6-Class Vehicle Classifier & Training Crop Exporter.

Stage 1 (in `core/detector_tracker.py`) runs YOLO object detection + BoT-SORT tracking.
Stage 2 (this module) classifies each vehicle track into the 6 KTRI survey categories:
  F (Passenger Car), D (Small Bus), S (Large Bus),
  R (Small Truck), E (Medium Truck), W (Large Truck).

When a dedicated local Ultralytics classification model (`models/ktri_cls.pt`) is present,
Stage 2 runs CNN/ViT inference on the track's top-K clearest crops and aggregates class
probabilities temporally. Otherwise it falls back cleanly to a multi-feature geometric +
perspective-calibrated heuristic classifier with temporal majority voting.
"""

from __future__ import annotations

import math
import os
import shutil
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.models import VEHICLE_CLASSES, VehicleCountEvent, save_image_unicode
from core.session_manager import get_app_dir, get_resource_path

# Mapping when a user trains `ktri_cls.pt` using folder labels a, b, c, d, e, f
_ABCDEF_TO_KTRI: Dict[str, str] = {
    "A": "F",
    "B": "D",
    "C": "S",
    "D": "R",
    "E": "E",
    "F": "W",
}


class PerspectiveCarScaleEstimator:
    """Perspective-aware passenger-car size model across the road plane (y2 vertical axis)."""

    def __init__(self, frame_w: int, frame_h: int, num_bands: int = 8) -> None:
        self.frame_w = max(1, frame_w)
        self.frame_h = max(1, frame_h)
        self.num_bands = num_bands
        self._diag_samples: List[List[float]] = [[] for _ in range(num_bands)]
        self._area_samples: List[List[float]] = [[] for _ in range(num_bands)]
        self._regression_samples: List[Tuple[float, float, float]] = []

    def _band_index(self, y2: float) -> int:
        frac = max(0.0, min(0.999, y2 / self.frame_h))
        return int(frac * self.num_bands)

    def observe_car(self, bbox: Tuple[float, float, float, float], conf: float) -> None:
        if conf < 0.55:
            return
        x1, y1, x2, y2 = bbox
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        diag = math.hypot(w, h)
        area = w * h
        band = self._band_index(y2)
        diags = self._diag_samples[band]
        areas = self._area_samples[band]
        diags.append(diag)
        areas.append(area)
        if len(diags) > 120:
            diags.pop(0)
            areas.pop(0)

        y_frac = max(0.0, min(1.0, y2 / self.frame_h))
        self._regression_samples.append((y_frac, diag, area))
        if len(self._regression_samples) > 300:
            self._regression_samples.pop(0)

    def expected_car_size(self, y2: float) -> Tuple[float, float]:
        y_frac = max(0.0, min(1.0, y2 / self.frame_h))
        band = self._band_index(y2)
        if len(self._diag_samples[band]) >= 4:
            return (
                float(np.median(self._diag_samples[band])),
                float(np.median(self._area_samples[band])),
            )

        if len(self._regression_samples) >= 8:
            ys = np.array([s[0] for s in self._regression_samples], dtype=np.float64)
            ds = np.array([s[1] for s in self._regression_samples], dtype=np.float64)
            ars = np.array([s[2] for s in self._regression_samples], dtype=np.float64)
            if float(ys.std()) > 0.05:
                slope_d, intercept_d = np.polyfit(ys, ds, 1)
                slope_d = max(0.2 * max(10.0, float(intercept_d)), float(slope_d))
                est_diag = max(16.0, float(slope_d * y_frac + intercept_d))
                slope_a, intercept_a = np.polyfit(ys, ars, 1)
                est_area = max(200.0, float(slope_a * y_frac + intercept_a))
                return est_diag, est_area

        # Recalibrated perspective curve: foreground cars near bottom edge (y_frac->1)
        # appear ~3.2x larger in linear pixels than near the horizon (y_frac->0.15).
        depth_factor = 0.42 + 1.85 * (y_frac ** 1.35)
        est_diag = 0.088 * self.frame_h * depth_factor * 1.45
        est_area = (est_diag * 0.68) ** 2
        return est_diag, est_area


def estimate_axle_clusters(crop_bgr: np.ndarray) -> int:
    """Estimate visible axle / wheel clusters along the undercarriage of a vehicle crop."""
    if crop_bgr is None or crop_bgr.size == 0:
        return 2
    h, w = crop_bgr.shape[:2]
    if h < 16 or w < 24:
        return 2

    undercarriage = crop_bgr[int(0.58 * h) :, :]
    gray = cv2.cvtColor(undercarriage, cv2.COLOR_BGR2GRAY)
    inv = 255.0 - gray.astype(np.float32)
    profile = inv.mean(axis=0)
    ksize = max(3, (w // 22) | 1)
    profile = cv2.GaussianBlur(profile.reshape(1, -1), (ksize, 1), 0).ravel()

    p_min = float(profile.min())
    p_max = float(profile.max())
    if p_max - p_min < 12.0:
        return 2

    norm = (profile - p_min) / (p_max - p_min)
    min_spacing = max(4, int(0.12 * w))
    peaks: List[int] = []
    for x in range(2, len(norm) - 2):
        if norm[x] >= 0.52 and norm[x] >= norm[x - 1] and norm[x] >= norm[x + 1]:
            if not peaks or (x - peaks[-1]) >= min_spacing:
                peaks.append(x)
            elif norm[x] > norm[peaks[-1]]:
                peaks[-1] = x

    return max(2, min(5, len(peaks)))


def estimate_cab_boxiness(crop_bgr: np.ndarray) -> float:
    """Measure verticality/boxiness of cab edges (distinguishes Mighty 'E' vs Porter 'R')."""
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.5
    h, w = crop_bgr.shape[:2]
    if h < 16 or w < 16:
        return 0.5

    gray = cv2.cvtColor(crop_bgr[: int(0.75 * h), :], cv2.COLOR_BGR2GRAY)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    mag = np.hypot(gx, gy)
    strong = mag > np.percentile(mag, 75)
    if int(strong.sum()) < 10:
        return 0.5

    vertical = strong & (gx > 1.8 * (gy + 1e-3))
    return float(vertical.sum()) / float(strong.sum())


def estimate_yellow_bus_ratio(crop_bgr: Optional[np.ndarray]) -> float:
    """Detect yellow/amber school-bus body color signature for KTRI mini-bus ('D')."""
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0
    h, w = crop_bgr.shape[:2]
    if h < 14 or w < 14:
        return 0.0
    body = crop_bgr[int(0.15 * h) : int(0.82 * h), int(0.08 * w) : int(0.92 * w)]
    if body.size == 0:
        return 0.0
    hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
    # Korean yellow kindergarten/school mini-buses: H in [15..36], S >= 95, V >= 100
    mask = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 36) & (hsv[:, :, 1] >= 95) & (hsv[:, :, 2] >= 100)
    return float(mask.mean())


def estimate_crop_sharpness(crop_bgr: Optional[np.ndarray]) -> float:
    """Fast Laplacian variance sharpness metric for ranking top-K clearest track crops."""
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0
    h, w = crop_bgr.shape[:2]
    if h < 12 or w < 12:
        return 0.0
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def classify_vehicle_ktri(
    raw_label: str,
    bbox: Tuple[float, float, float, float],
    conf: float,
    crop_bgr: Optional[np.ndarray],
    scale_estimator: PerspectiveCarScaleEstimator,
) -> str:
    """Multi-feature geometric + perspective-calibrated classifier for all 6 KTRI codes (F, D, S, R, E, W).

    Aligned with KTRI 6-vehicle guide:
      - F: Passenger car, SUV, taxi, ambulance, sliding-door van (Starex/Carnival)
      - D: Small bus (~16 seats, often yellow school/kindergarten bus)
      - S: Large bus, city bus, tour coach
      - R: Light truck < 2.5t (2-axle, sloped/rounded cab like Porter/Bongo)
      - E: Medium truck 2.5-8.5t (2-axle, boxy/flat cab like Mighty)
      - W: Heavy truck > 8.5t (>= 3 axles incl. lifted axle, dump/semi/trailer)
    """
    upper = raw_label.strip().upper()
    if upper in VEHICLE_CLASSES:
        return upper

    lower = raw_label.strip().lower()
    x1, y1, x2, y2 = bbox
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    diag = math.hypot(w, h)
    area = w * h
    aspect = max(w / h, h / w)
    h_over_w = h / w

    exp_diag, exp_area = scale_estimator.expected_car_size(y2)
    rel_diag = diag / max(1.0, exp_diag)
    rel_area = area / max(1.0, exp_area)
    yellow_ratio = estimate_yellow_bus_ratio(crop_bgr)

    if lower in ("bus", "train"):
        # Elongated wheelbase / high aspect ratio + large perspective-adjusted scale -> Large Bus (S)
        # Note: side-profile yellow/long buses in CCTV are frequently labeled 'train' (COCO class 6) by YOLO.
        if yellow_ratio >= 0.24 and rel_diag < 1.90:
            return "D"
        if rel_diag >= 1.72 or rel_area >= 2.65 or (rel_diag >= 1.55 and aspect >= 1.90):
            return "S"
        return "D"

    if lower == "truck":
        axles = estimate_axle_clusters(crop_bgr) if crop_bgr is not None else 2
        # Heavy 3+ axle truck (W): require BOTH large normalized size AND multi-axle/heavy cues
        is_very_large = rel_diag >= 2.20 or rel_area >= 3.80 or (rel_diag >= 1.95 and aspect >= 2.20)
        if is_very_large and (axles >= 3 or (rel_diag >= 2.45 and conf >= 0.45)):
            return "W"
        boxiness = estimate_cab_boxiness(crop_bgr) if crop_bgr is not None else 0.5
        # 2-axle light truck (R: Porter/Bongo sloped cab) vs medium 2-axle square-cab truck (E: Mighty)
        if rel_diag < 1.52 or (rel_diag < 1.70 and rel_area < 2.60 and boxiness < 0.58):
            return "R"
        return "E"

    # COCO 'car': sedans/SUVs/Starex stay strictly 'F' (never escalate a car box to 'W').
    # Only catch clear yellow tall-roof minibuses ('D').
    if yellow_ratio >= 0.30 and rel_diag >= 1.20 and h_over_w >= 0.74:
        return "D"

    # Default passenger car / SUV / van (Starex, Carnival, Ray, taxi, ambulance)
    scale_estimator.observe_car(bbox, conf)
    return "F"


@dataclass
class TrackCropCandidate:
    """High-clarity frame observation kept for Stage-2 temporal classification."""

    quality: float
    raw_label: str
    bbox: Tuple[float, float, float, float]
    conf: float
    crop_bgr: np.ndarray


def _map_cls_model_name(name: str, all_names: Sequence[str]) -> Optional[str]:
    """Map classification model label into canonical KTRI code (F, D, S, R, E, W)."""
    up = str(name).strip().upper()
    upper_all = {str(n).strip().upper() for n in all_names}
    # If the model uses a..f positional codes (contains A, B, or C)
    if upper_all & {"A", "B", "C"}:
        return _ABCDEF_TO_KTRI.get(up)
    if up in VEHICLE_CLASSES:
        return up
    return None


class TwoStageVehicleClassifier:
    """Stage-2 KTRI 6-class classifier supporting local `models/ktri_cls.pt` with geometric fallback."""

    def __init__(
        self,
        cls_model_path: Optional[str] = None,
        device: str = "cpu",
    ) -> None:
        self.device = device
        self.cls_model_path = self._resolve_cls_model_path(cls_model_path)
        self._cls_model = None
        self._load_attempted = False

    @staticmethod
    def _resolve_cls_model_path(explicit: Optional[str]) -> Optional[str]:
        if explicit:
            return explicit if (os.path.isfile(explicit) and os.path.getsize(explicit) > 0) else None
        env_override = os.environ.get("KTRI_CLS_MODEL_PATH")
        if env_override is not None:
            env_clean = env_override.strip()
            return env_clean if (env_clean and os.path.isfile(env_clean) and os.path.getsize(env_clean) > 0) else None
        candidates: List[str] = []
        for fname in ("ktri_6class.pt", "ktri_cls.pt"):
            candidates.append(str(get_app_dir() / "models" / fname))
            candidates.append(str(get_resource_path(os.path.join("models", fname))))
        for path in candidates:
            if path and os.path.isfile(path) and os.path.getsize(path) > 0:
                return path
        return None

    @property
    def has_dedicated_model(self) -> bool:
        return self.cls_model_path is not None

    def reload(self, cls_model_path: Optional[str] = None) -> bool:
        """Hot-reload `models/ktri_6class.pt` immediately after 1-click local GPU training."""
        self.cls_model_path = self._resolve_cls_model_path(cls_model_path)
        self._cls_model = None
        self._load_attempted = False
        return self._get_cls_model() is not None

    def predict_single_crop(
        self,
        crop_bgr: np.ndarray,
        bbox: Tuple[float, float, float, float] = (0.0, 0.0, 100.0, 80.0),
        raw_label: str = "car",
        fallback_conf: float = 0.70,
        scale_estimator: Optional[PerspectiveCarScaleEstimator] = None,
    ) -> Tuple[str, float, bool]:
        """Classify a single crop for Round-2 Local AI offline verification.

        Returns `(ktri_class, confidence, used_dedicated_model)`.
        """
        cls_model = self._get_cls_model()
        if cls_model is not None and crop_bgr is not None and crop_bgr.size > 0:
            names_map = getattr(cls_model, "names", {})
            all_names = list(names_map.values()) if isinstance(names_map, dict) else list(names_map)
            res = cls_model.predict(
                crop_bgr,
                imgsz=224,
                verbose=False,
                device=self.device,
            )
            if res and getattr(res[0], "probs", None) is not None:
                probs = res[0].probs.data.cpu().numpy()
                mapped_probs: Dict[str, float] = {c: 0.0 for c in VEHICLE_CLASSES}
                for idx, p_val in enumerate(probs):
                    raw_n = names_map.get(idx, str(idx)) if isinstance(names_map, dict) else str(idx)
                    mapped = _map_cls_model_name(raw_n, all_names)
                    if mapped is not None:
                        mapped_probs[mapped] += float(p_val)
                best_c = max(VEHICLE_CLASSES, key=lambda c: mapped_probs[c])
                return best_c, float(mapped_probs[best_c]), True

        est = scale_estimator or PerspectiveCarScaleEstimator(1280, 720)
        pred = classify_vehicle_ktri(
            raw_label=raw_label,
            bbox=bbox,
            conf=fallback_conf,
            crop_bgr=crop_bgr,
            scale_estimator=est,
        )
        return pred, float(min(0.82, max(0.45, fallback_conf))), False

    def _get_cls_model(self):
        if self._cls_model is None and not self._load_attempted and self.cls_model_path:
            self._load_attempted = True
            try:
                from ultralytics import YOLO

                self._cls_model = YOLO(self.cls_model_path)
            except Exception:
                self._cls_model = None
        return self._cls_model

    def classify_track(
        self,
        top_crops: Sequence[TrackCropCandidate],
        fallback_votes: Counter,
        scale_estimator: PerspectiveCarScaleEstimator,
    ) -> Tuple[str, Optional[float]]:
        """Classify a finalized track using its top-K clearest crops.

        Returns `(ktri_class, stage2_confidence_or_None)`.
        """
        cls_model = self._get_cls_model()
        if cls_model is not None and top_crops:
            agg_probs: Dict[str, float] = {c: 0.0 for c in VEHICLE_CLASSES}
            total_w = 0.0
            names_map = getattr(cls_model, "names", {})
            all_names = list(names_map.values()) if isinstance(names_map, dict) else list(names_map)
            for cand in top_crops:
                if cand.crop_bgr is None or cand.crop_bgr.size == 0:
                    continue
                try:
                    res = cls_model.predict(
                        cand.crop_bgr,
                        imgsz=224,
                        verbose=False,
                        device=self.device,
                    )
                except Exception:
                    continue
                if not res or getattr(res[0], "probs", None) is None:
                    continue
                probs = res[0].probs.data.cpu().numpy()
                # Weight by crop sharpness quality AND detection confidence
                w_cand = max(0.1, float(cand.quality)) * max(0.25, float(cand.conf))
                geo_cls = classify_vehicle_ktri(
                    raw_label=cand.raw_label,
                    bbox=cand.bbox,
                    conf=cand.conf,
                    crop_bgr=cand.crop_bgr,
                    scale_estimator=scale_estimator,
                )
                x1, y1, x2, y2 = cand.bbox
                diag = math.hypot(max(1.0, x2 - x1), max(1.0, y2 - y1))
                exp_diag, _ = scale_estimator.expected_car_size(y2)
                rel_diag = diag / max(1.0, exp_diag)

                frame_probs: Dict[str, float] = {c: 0.0 for c in VEHICLE_CLASSES}
                mapped_any = False
                for idx, p_val in enumerate(probs):
                    raw_n = names_map.get(idx, str(idx)) if isinstance(names_map, dict) else str(idx)
                    mapped = _map_cls_model_name(raw_n, all_names)
                    if mapped is not None:
                        frame_probs[mapped] += float(p_val)
                        mapped_any = True
                if mapped_any:
                    # Blend Stage-2 classifier (0.82) with Stage-1 perspective-normalized geometry prior (0.18)
                    for c in VEHICLE_CLASSES:
                        prior = 1.0 if c == geo_cls else 0.0
                        blended = 0.82 * frame_probs[c] + 0.18 * prior
                        # Perspective guard: never classify a compact sedan/car box (rel_diag < 1.75) as Heavy Truck 'W'
                        if c == "W" and str(cand.raw_label).strip().lower() == "car" and rel_diag < 1.75:
                            blended *= 0.15
                        agg_probs[c] += blended * w_cand
                    total_w += w_cand

            if total_w > 0.0:
                best_cls = max(VEHICLE_CLASSES, key=lambda c: agg_probs[c])
                best_prob = agg_probs[best_cls] / total_w
                return best_cls, float(min(1.0, best_prob))

        # Fallback: sharpness + confidence weighted majority voting across top-K clearest frames
        if top_crops:
            top_votes: Counter = Counter()
            for cand in top_crops:
                pred = classify_vehicle_ktri(
                    raw_label=cand.raw_label,
                    bbox=cand.bbox,
                    conf=cand.conf,
                    crop_bgr=cand.crop_bgr,
                    scale_estimator=scale_estimator,
                )
                weight = max(0.1, float(cand.quality)) * max(0.20, float(cand.conf)) * (1.15 if pred != "F" else 1.0)
                top_votes[pred] += weight
            if top_votes:
                return top_votes.most_common(1)[0][0], None

        if fallback_votes:
            return fallback_votes.most_common(1)[0][0], None
        return "F", None


def export_dataset_crops(
    events: Sequence[VehicleCountEvent],
    output_dir: str,
) -> Tuple[str, int]:
    """Export cropped vehicle images organized into `output_dir/<class>/` for fine-tuning `ktri_cls.pt`."""
    os.makedirs(output_dir, exist_ok=True)
    for cls_code in VEHICLE_CLASSES:
        os.makedirs(os.path.join(output_dir, cls_code), exist_ok=True)

    exported = 0
    for ev in events:
        if ev.deleted or ev.routing_group != "valid":
            continue
        cls_code = ev.vehicle_class.strip().upper()
        if cls_code not in VEHICLE_CLASSES:
            continue
        if not ev.crop_path or not os.path.isfile(ev.crop_path):
            continue
        dst_name = f"track_{ev.track_id}_f{ev.frame_index}_dir{ev.direction_id}.jpg"
        dst_path = os.path.join(output_dir, cls_code, dst_name)
        try:
            shutil.copy2(ev.crop_path, dst_path)
            exported += 1
        except OSError:
            continue
    return output_dir, exported
