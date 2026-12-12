"""Burned-in Surveillance Clock OCR & Temporal Sanity Filter.

Extracts `MM-DD-YYYY Day HH:MM:SS` timestamps from the top-left corner of
surveillance frames and assigns 15-minute KTRI buckets based strictly on the
OCR clock (handling abrupt forward time jumps while rejecting backward jumps
and single-frame OCR glitches).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

from core.models import format_15min_bucket

# Common patterns on Korean/KTRI CCTV burned-in OSD clocks:
#   "04-26-2024 Fri 11:57:15"
#   "2024-04-26 Fri 11:57:15"
#   "04/26/2024 11:57:15"
_RE_MDY = re.compile(
    r"(\d{1,2})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(20\d{2})\D+(\d{1,2})\s*[:.;]\s*(\d{2})\s*[:.;]\s*(\d{2})"
)
_RE_YMD = re.compile(
    r"(20\d{2})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{1,2})\D+(\d{1,2})\s*[:.;]\s*(\d{2})\s*[:.;]\s*(\d{2})"
)
_RE_TIME_ONLY = re.compile(r"(\d{1,2})\s*[:.;]\s*(\d{2})\s*[:.;]\s*(\d{2})")


def parse_clock_text(
    text: str,
    fallback_date: Optional[date] = None,
) -> Optional[datetime]:
    """Parse OCR timestamp string into a validated `datetime`, or None if invalid."""
    if not text:
        return None
    normalized = text.strip()

    m = _RE_MDY.search(normalized)
    if m:
        month, day, year, hour, minute, second = (int(g) for g in m.groups())
        return _safe_datetime(year, month, day, hour, minute, second)

    m = _RE_YMD.search(normalized)
    if m:
        year, month, day, hour, minute, second = (int(g) for g in m.groups())
        return _safe_datetime(year, month, day, hour, minute, second)

    if fallback_date is not None:
        m = _RE_TIME_ONLY.search(normalized)
        if m:
            hour, minute, second = (int(g) for g in m.groups())
            return _safe_datetime(
                fallback_date.year,
                fallback_date.month,
                fallback_date.day,
                hour,
                minute,
                second,
            )

    return None


def _safe_datetime(
    year: int,
    month: int,
    day: int,
    hour: int,
    minute: int,
    second: int,
) -> Optional[datetime]:
    try:
        return datetime(year, month, day, hour, minute, second)
    except ValueError:
        return None


@dataclass
class ClockSampleResult:
    """Result of evaluating a single video timestamp sample."""

    video_sec: float
    raw_text: str
    raw_dt: Optional[datetime]
    validated_dt: Optional[datetime]
    bucket_label: Optional[str]
    was_interpolated: bool
    jump_confirmed: bool


class TemporalClockFilter:
    """Rejects backward jumps & single-frame OCR glitches while accepting real forward jumps."""

    def __init__(
        self,
        max_jitter_sec: float = 4.0,
        jump_confirm_tolerance_sec: float = 3.5,
    ) -> None:
        self.max_jitter_sec = max_jitter_sec
        self.jump_confirm_tolerance_sec = jump_confirm_tolerance_sec

        self.last_valid_ts: Optional[datetime] = None
        self.last_valid_video_sec: Optional[float] = None
        self._startup_candidate: Optional[Tuple[datetime, float]] = None
        self._pending_jump: Optional[Tuple[datetime, float]] = None

    def reset(self) -> None:
        """Clear all cached OCR timestamp anchors so previous videos/runs never leak."""
        self.last_valid_ts = None
        self.last_valid_video_sec = None
        self._startup_candidate = None
        self._pending_jump = None

    @property
    def current_date(self) -> Optional[date]:
        if self.last_valid_ts is not None:
            return self.last_valid_ts.date()
        if self._startup_candidate is not None:
            return self._startup_candidate[0].date()
        return None

    def update(
        self,
        video_sec: float,
        raw_dt: Optional[datetime],
        raw_text: str = "",
    ) -> ClockSampleResult:
        """Validate/filter a clock sample and return an authoritative timestamp."""
        # Before initial lock: require 2 consistent samples when possible to reject frame-0 glitches
        if self.last_valid_ts is None or self.last_valid_video_sec is None:
            if raw_dt is None:
                return ClockSampleResult(
                    video_sec=video_sec,
                    raw_text=raw_text,
                    raw_dt=None,
                    validated_dt=None,
                    bucket_label=None,
                    was_interpolated=False,
                    jump_confirmed=False,
                )
            if self._startup_candidate is None:
                self._startup_candidate = (raw_dt, video_sec)
                return ClockSampleResult(
                    video_sec=video_sec,
                    raw_text=raw_text,
                    raw_dt=raw_dt,
                    validated_dt=raw_dt,
                    bucket_label=format_15min_bucket(raw_dt),
                    was_interpolated=False,
                    jump_confirmed=False,
                )

            cand_dt, cand_vsec = self._startup_candidate
            dt_v = max(0.0, video_sec - cand_vsec)
            expected = cand_dt + timedelta(seconds=dt_v)
            if (
                raw_dt >= cand_dt
                and abs((raw_dt - expected).total_seconds()) <= self.max_jitter_sec
            ):
                self.last_valid_ts = raw_dt
                self.last_valid_video_sec = video_sec
                self._startup_candidate = None
                return ClockSampleResult(
                    video_sec=video_sec,
                    raw_text=raw_text,
                    raw_dt=raw_dt,
                    validated_dt=raw_dt,
                    bucket_label=format_15min_bucket(raw_dt),
                    was_interpolated=False,
                    jump_confirmed=False,
                )

            # Startup candidate did not progress smoothly; replace candidate
            self._startup_candidate = (raw_dt, video_sec)
            return ClockSampleResult(
                video_sec=video_sec,
                raw_text=raw_text,
                raw_dt=raw_dt,
                validated_dt=raw_dt,
                bucket_label=format_15min_bucket(raw_dt),
                was_interpolated=False,
                jump_confirmed=False,
            )

        dt_video = max(0.0, video_sec - self.last_valid_video_sec)
        expected_ts = self.last_valid_ts + timedelta(seconds=dt_video)

        if raw_dt is None:
            return ClockSampleResult(
                video_sec=video_sec,
                raw_text=raw_text,
                raw_dt=None,
                validated_dt=expected_ts,
                bucket_label=format_15min_bucket(expected_ts),
                was_interpolated=True,
                jump_confirmed=False,
            )

        diff_from_last = (raw_dt - self.last_valid_ts).total_seconds()
        err_from_expected = abs((raw_dt - expected_ts).total_seconds())

        # Reject any backward jump strictly
        if diff_from_last < -0.5:
            self._pending_jump = None
            return ClockSampleResult(
                video_sec=video_sec,
                raw_text=raw_text,
                raw_dt=raw_dt,
                validated_dt=expected_ts,
                bucket_label=format_15min_bucket(expected_ts),
                was_interpolated=True,
                jump_confirmed=False,
            )

        # Normal steady progression
        if err_from_expected <= self.max_jitter_sec:
            self.last_valid_ts = raw_dt
            self.last_valid_video_sec = video_sec
            self._pending_jump = None
            return ClockSampleResult(
                video_sec=video_sec,
                raw_text=raw_text,
                raw_dt=raw_dt,
                validated_dt=raw_dt,
                bucket_label=format_15min_bucket(raw_dt),
                was_interpolated=False,
                jump_confirmed=False,
            )

        # Large forward gap: require 1 confirmation sample to distinguish abrupt video cuts from OCR glitches
        if self._pending_jump is not None:
            p_dt, p_vsec = self._pending_jump
            p_dt_v = max(0.0, video_sec - p_vsec)
            p_expected = p_dt + timedelta(seconds=p_dt_v)
            if (
                raw_dt >= p_dt
                and abs((raw_dt - p_expected).total_seconds())
                <= self.jump_confirm_tolerance_sec
            ):
                self.last_valid_ts = raw_dt
                self.last_valid_video_sec = video_sec
                self._pending_jump = None
                return ClockSampleResult(
                    video_sec=video_sec,
                    raw_text=raw_text,
                    raw_dt=raw_dt,
                    validated_dt=raw_dt,
                    bucket_label=format_15min_bucket(raw_dt),
                    was_interpolated=False,
                    jump_confirmed=True,
                )

        # Hold as unconfirmed forward jump candidate and interpolate for now
        self._pending_jump = (raw_dt, video_sec)
        return ClockSampleResult(
            video_sec=video_sec,
            raw_text=raw_text,
            raw_dt=raw_dt,
            validated_dt=expected_ts,
            bucket_label=format_15min_bucket(expected_ts),
            was_interpolated=True,
            jump_confirmed=False,
        )

    def current_time(self, video_sec: float) -> Optional[datetime]:
        """Interpolate exact clock time for an intermediate frame between ~1s OCR samples."""
        if self.last_valid_ts is not None and self.last_valid_video_sec is not None:
            dt_v = max(0.0, video_sec - self.last_valid_video_sec)
            return self.last_valid_ts + timedelta(seconds=dt_v)
        if self._startup_candidate is not None:
            cand_dt, cand_vsec = self._startup_candidate
            dt_v = max(0.0, video_sec - cand_vsec)
            return cand_dt + timedelta(seconds=dt_v)
        return None


class ClockOCRReader:
    """Crops, binarizes, reads, and temporally filters top-left burned-in CCTV clocks."""

    def __init__(
        self,
        roi_frac: Tuple[float, float, float, float] = (0.0, 0.0, 0.48, 0.105),
        gpu: bool = False,
        ocr_fn: Optional[Callable[[np.ndarray], str]] = None,
    ) -> None:
        self.roi_frac = roi_frac
        # Default EasyOCR to CPU (gpu=False) so ~1GB VRAM stays reserved for YOLO + ktri_6class.pt
        self._gpu = bool(gpu)
        self._ocr_fn = ocr_fn
        self._reader = None
        self.filter = TemporalClockFilter()

    def reset(self) -> None:
        self.filter = TemporalClockFilter()

    def _get_reader(self):
        if self._reader is None:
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
            self._reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
        return self._reader

    def extract_roi(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Crop the top-left timestamp ROI from a full video frame."""
        h, w = frame_bgr.shape[:2]
        fx0, fy0, fx1, fy1 = self.roi_frac
        x0 = max(0, min(w - 1, int(round(fx0 * w))))
        y0 = max(0, min(h - 1, int(round(fy0 * h))))
        x1 = max(x0 + 1, min(w, int(round(fx1 * w))))
        y1 = max(y0 + 1, min(h, int(round(fy1 * h))))
        return frame_bgr[y0:y1, x0:x1]

    @staticmethod
    def preprocess_variants(roi_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply luminance CLAHE + 2x bicubic upscaling + unsharp mask for blurry CCTV timestamps."""
        # Luminance CLAHE on LAB L-channel boosts dim/compressed timestamp contrast cleanly
        lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe_l = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 4))
        l_enh = clahe_l.apply(l_ch)
        enh_bgr = cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

        up = cv2.resize(enh_bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)

        # Light unsharp mask to sharpen compressed digit edges
        blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
        sharp = cv2.addWeighted(gray, 1.45, blur, -0.45, 0)

        # Variant 1: Bright white OSD digits isolated on white background (black text)
        _, bright_bin = cv2.threshold(sharp, 185, 255, cv2.THRESH_BINARY)
        bright_inv = 255 - bright_bin

        # Variant 2: Otsu binary (auto-invert so text tends to dark-on-light)
        _, otsu = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if float(otsu.mean()) < 127.0:
            otsu = 255 - otsu

        # Variant 3: Sharpened CLAHE grayscale
        return bright_inv, otsu, sharp

    def read_raw_text_and_datetime(
        self,
        frame_bgr: np.ndarray,
    ) -> Tuple[str, Optional[datetime]]:
        """Run OCR on the top-left ROI and parse a timestamp without filtering."""
        roi = self.extract_roi(frame_bgr)
        fallback_date = self.filter.current_date

        if self._ocr_fn is not None:
            for variant in self.preprocess_variants(roi):
                txt = self._ocr_fn(variant)
                dt = parse_clock_text(txt, fallback_date=fallback_date)
                if dt is not None:
                    return txt, dt
            txt = self._ocr_fn(roi)
            return txt, parse_clock_text(txt, fallback_date=fallback_date)

        reader = self._get_reader()
        best_text = ""
        for variant in self.preprocess_variants(roi):
            results = reader.readtext(
                variant,
                allowlist="0123456789:-/. ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
                detail=1,
                paragraph=False,
            )
            if not results:
                continue
            # Sort fragments left-to-right to preserve "MM-DD-YYYY Day HH:MM:SS"
            results.sort(key=lambda item: float(item[0][0][0]))
            joined = " ".join(str(item[1]).strip() for item in results if str(item[1]).strip())
            if not best_text:
                best_text = joined
            dt = parse_clock_text(joined, fallback_date=fallback_date)
            if dt is not None:
                return joined, dt

        return best_text, None

    def sample(self, video_sec: float, frame_bgr: np.ndarray) -> ClockSampleResult:
        """Read and temporally validate the burned-in clock at `video_sec`."""
        raw_text, raw_dt = self.read_raw_text_and_datetime(frame_bgr)
        return self.filter.update(video_sec=video_sec, raw_dt=raw_dt, raw_text=raw_text)

    def current_time(self, video_sec: float) -> Optional[datetime]:
        """Get interpolated clock timestamp for any frame at `video_sec`."""
        return self.filter.current_time(video_sec)
