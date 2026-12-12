"""Interactive Targeted Video Clip & Single-Vehicle Spotlight Player for Manual Review.

Supports:
  - Sequential decoding from slightly before `start_msec` + nearest-`pos_msec` bbox/trail sync
    (eliminates H.264 GOP keyframe drift where yellow boxes ran ahead of vehicles).
  - Overlay visibility toggle (`H` — "Hiện khung đánh dấu (Phím H)") for unobstructed inspection.
  - Smooth 2.5x auto-zoom centered on the active vehicle (`Z` — "Phóng to xe 2.5x (Phím Z)").
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PyQt6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from core.models import ArrowPolyline, VehicleCountEvent, load_image_unicode
from ui.arrow_editor import bgr_to_qpixmap


def _bgr_to_qpixmap_fast(bgr: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class _SpotlightCanvas(QWidget):
    """Renders a CCTV frame with optional 2.5x vehicle-centered zoom (`Z`),
    optional unobstructed raw view (`H`), 46% dimmed spotlight cutout, pulsing bbox,
    historical path trail, pointer badge, and subtle 12-direction reference arrows.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(440, 230)
        self._pixmap: Optional[QPixmap] = None
        self._frame_size: Tuple[int, int] = (1280, 720)
        self._arrows: List[ArrowPolyline] = []
        self._target_bbox: Optional[Tuple[int, int, int, int]] = None
        self._anchor_bbox: Optional[Tuple[int, int, int, int]] = None
        self._trail_points: List[Tuple[float, float]] = []
        self._badge_text: str = ""
        self._pulse_phase: float = 0.0
        self._show_overlay: bool = True
        self._zoom_enabled: bool = False
        self._zoom_factor: float = 2.5
        self._zoom_center: Optional[Tuple[float, float]] = None
        self._fallback_text: str = "Chọn một xe nghi ngờ / chưa xác định để phát đoạn video spotlight."

    def reset_zoom_anchor(self) -> None:
        self._zoom_center = None

    def set_show_overlay(self, visible: bool) -> None:
        self._show_overlay = bool(visible)
        self.update()

    def show_overlay(self) -> bool:
        return self._show_overlay

    def set_zoom_enabled(self, enabled: bool) -> None:
        self._zoom_enabled = bool(enabled)
        if not self._zoom_enabled:
            self._zoom_center = None
        self.update()

    def zoom_enabled(self) -> bool:
        return self._zoom_enabled

    def set_frame_state(
        self,
        pixmap: Optional[QPixmap],
        frame_size: Tuple[int, int],
        arrows: List[ArrowPolyline],
        target_bbox: Optional[Tuple[int, int, int, int]],
        trail_points: List[Tuple[float, float]],
        badge_text: str,
        pulse_phase: float,
        fallback_text: str = "",
        anchor_bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        self._pixmap = pixmap
        self._frame_size = (max(1, frame_size[0]), max(1, frame_size[1]))
        self._arrows = arrows
        self._target_bbox = target_bbox
        self._anchor_bbox = anchor_bbox or target_bbox
        self._trail_points = trail_points
        self._badge_text = badge_text
        self._pulse_phase = pulse_phase
        if fallback_text:
            self._fallback_text = fallback_text

        # Update smooth EMA zoom center when a target/anchor box or trail is available
        focus_box = target_bbox or anchor_bbox
        target_pt: Optional[Tuple[float, float]] = None
        if focus_box is not None and focus_box[2] > focus_box[0] and focus_box[3] > focus_box[1]:
            target_pt = (0.5 * (focus_box[0] + focus_box[2]), 0.5 * (focus_box[1] + focus_box[3]))
        elif trail_points:
            target_pt = trail_points[-1]

        if target_pt is not None:
            if self._zoom_center is None:
                self._zoom_center = target_pt
            else:
                self._zoom_center = (
                    0.62 * self._zoom_center[0] + 0.38 * target_pt[0],
                    0.62 * self._zoom_center[1] + 0.38 * target_pt[1],
                )
        self.update()

    def _display_rect(self) -> QRectF:
        if self._pixmap is None or self._pixmap.isNull():
            return QRectF(self.rect())
        pw = max(1.0, float(self._pixmap.width()))
        ph = max(1.0, float(self._pixmap.height()))
        aw = max(1.0, float(self.width() - 4))
        ah = max(1.0, float(self.height() - 4))
        scale = min(aw / pw, ah / ph)
        dw, dh = pw * scale, ph * scale
        return QRectF((self.width() - dw) * 0.5, (self.height() - dh) * 0.5, dw, dh)

    def _compute_source_rect(self) -> Tuple[float, float, float, float]:
        fw, fh = float(self._frame_size[0]), float(self._frame_size[1])
        if not self._zoom_enabled or self._zoom_center is None:
            return 0.0, 0.0, fw, fh
        zf = max(1.1, float(self._zoom_factor))
        src_w = max(32.0, fw / zf)
        src_h = max(32.0, fh / zf)
        cx, cy = self._zoom_center
        sx = max(0.0, min(fw - src_w, cx - 0.5 * src_w))
        sy = max(0.0, min(fh - src_h, cy - 0.5 * src_h))
        return sx, sy, src_w, src_h

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        painter.fillRect(self.rect(), QColor("#0B1120"))
        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor("#94A3B8"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._fallback_text)
            return

        rect = self._display_rect()
        fw, fh = self._frame_size
        src_x, src_y, src_w, src_h = self._compute_source_rect()

        # Scale source crop from logical frame coordinates to pixmap pixel coordinates
        pm_sx = float(self._pixmap.width()) / max(1.0, float(fw))
        pm_sy = float(self._pixmap.height()) / max(1.0, float(fh))
        pm_src_rect = QRectF(src_x * pm_sx, src_y * pm_sy, src_w * pm_sx, src_h * pm_sy)

        painter.save()
        painter.setClipRect(rect)
        painter.drawPixmap(rect, self._pixmap, pm_src_rect)

        # Unobstructed inspection mode (`H` toggled OFF): show clean raw/zoomed video only
        if not self._show_overlay:
            if self._zoom_enabled:
                self._draw_zoom_pill(painter, rect, "ZOOM 2.5x | ẨN KHUNG (H)")
            painter.restore()
            return

        sx = rect.width() / max(1.0, src_w)
        sy = rect.height() / max(1.0, src_h)

        def _map_pt(px: float, py: float) -> QPointF:
            return QPointF(rect.left() + (px - src_x) * sx, rect.top() + (py - src_y) * sy)

        # 1. Single-Vehicle Spotlight Isolation (dim rest of frame ~46%, keep vehicle 100% bright)
        spotlight_rect: Optional[QRectF] = None
        if self._target_bbox is not None:
            bx1, by1, bx2, by2 = self._target_bbox
            p1 = _map_pt(float(bx1), float(by1))
            p2 = _map_pt(float(bx2), float(by2))
            spotlight_rect = QRectF(
                p1.x(), p1.y(), max(4.0, p2.x() - p1.x()), max(4.0, p2.y() - p1.y())
            )

            mask_path = QPainterPath()
            mask_path.setFillRule(Qt.FillRule.OddEvenFill)
            mask_path.addRect(rect)
            cutout = spotlight_rect.adjusted(-6.0, -6.0, 6.0, 6.0).intersected(rect)
            mask_path.addRoundedRect(cutout, 6.0, 6.0)
            painter.fillPath(mask_path, QColor(0, 0, 0, 118))

        # 2. Subtle reference overlay of the 12 calibrated direction arrows (1..12)
        if self._arrows:
            arr_pen = QPen(QColor(56, 189, 248, 105), 1.9)
            arr_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            arr_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            badge_font = QFont("Segoe UI", 8, QFont.Weight.Bold)
            painter.setFont(badge_font)

            for arrow in self._arrows:
                pts = arrow.scaled_points(fw, fh)
                if len(pts) < 2:
                    continue
                c_pts = [_map_pt(float(px), float(py)) for px, py in pts]
                path = QPainterPath(c_pts[0])
                for cp in c_pts[1:]:
                    path.lineTo(cp)
                painter.setPen(arr_pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(path)

                mid = c_pts[len(c_pts) // 2]
                painter.setBrush(QColor(15, 23, 42, 160))
                painter.setPen(QPen(QColor(56, 189, 248, 150), 1.0))
                painter.drawEllipse(mid, 9.0, 9.0)
                painter.setPen(QColor(224, 242, 254, 210))
                painter.drawText(
                    QRectF(mid.x() - 9, mid.y() - 9, 18, 18),
                    Qt.AlignmentFlag.AlignCenter,
                    str(arrow.direction_id),
                )

        # 3. Historical path trail up to current frame
        if len(self._trail_points) >= 2:
            t_pts = [_map_pt(float(px), float(py)) for px, py in self._trail_points]
            t_path = QPainterPath(t_pts[0])
            for tp in t_pts[1:]:
                t_path.lineTo(tp)
            glow_pen = QPen(QColor(250, 204, 21, 90), 5.5)
            glow_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            glow_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(glow_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(t_path)

            core_pen = QPen(QColor("#FACC15"), 2.4)
            core_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            core_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(core_pen)
            painter.drawPath(t_path)

            painter.setBrush(QColor("#38BDF8"))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(t_pts[0], 4.0, 4.0)
            painter.setBrush(QColor("#FACC15"))
            painter.drawEllipse(t_pts[-1], 4.5, 4.5)

        # 4. Pulsing high-contrast bounding box + pointer arrow + badge for ONLY this vehicle
        if spotlight_rect is not None:
            pulse = 0.5 + 0.5 * math.sin(self._pulse_phase)
            box_pen_w = 2.4 + 1.6 * pulse
            outer_alpha = int(110 + 110 * pulse)

            painter.setPen(QPen(QColor(250, 204, 21, outer_alpha), box_pen_w + 2.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(spotlight_rect.adjusted(-2, -2, 2, 2), 4.0, 4.0)

            painter.setPen(QPen(QColor("#FDE047"), box_pen_w))
            painter.drawRoundedRect(spotlight_rect, 3.0, 3.0)

            if self._badge_text:
                font = QFont("Segoe UI", 9, QFont.Weight.Bold)
                painter.setFont(font)
                fm = QFontMetrics(font)
                tw = fm.horizontalAdvance(self._badge_text) + 16
                th = fm.height() + 8

                anchor_x = spotlight_rect.center().x()
                if spotlight_rect.top() - th - 22 >= rect.top():
                    by = spotlight_rect.top() - th - 20
                    target_tip = QPointF(anchor_x, spotlight_rect.top() - 3)
                    badge_anchor_y = by + th
                else:
                    by = min(rect.bottom() - th - 4, spotlight_rect.bottom() + 20)
                    target_tip = QPointF(anchor_x, spotlight_rect.bottom() + 3)
                    badge_anchor_y = by

                bx = max(rect.left() + 4, min(rect.right() - tw - 4, anchor_x - tw * 0.5))
                badge_rect = QRectF(bx, by, tw, th)

                ptr_start = QPointF(badge_rect.center().x(), badge_anchor_y)
                painter.setPen(QPen(QColor("#FDE047"), 2.2))
                painter.drawLine(ptr_start, target_tip)

                dx = target_tip.x() - ptr_start.x()
                dy = target_tip.y() - ptr_start.y()
                norm = math.hypot(dx, dy)
                if norm > 1e-3:
                    ux, uy = dx / norm, dy / norm
                    px_n, py_n = -uy, ux
                    b1 = QPointF(
                        target_tip.x() - ux * 8 + px_n * 4.5,
                        target_tip.y() - uy * 8 + py_n * 4.5,
                    )
                    b2 = QPointF(
                        target_tip.x() - ux * 8 - px_n * 4.5,
                        target_tip.y() - uy * 8 - py_n * 4.5,
                    )
                    tri = QPainterPath(target_tip)
                    tri.lineTo(b1)
                    tri.lineTo(b2)
                    tri.closeSubpath()
                    painter.setBrush(QColor("#FDE047"))
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.drawPath(tri)

                painter.setBrush(QColor(15, 23, 42, 230))
                painter.setPen(QPen(QColor("#FDE047"), 1.6))
                painter.drawRoundedRect(badge_rect, 5.0, 5.0)
                painter.setPen(QColor("#FEF08A"))
                painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, self._badge_text)

        if self._zoom_enabled:
            self._draw_zoom_pill(painter, rect, "ZOOM 2.5x (Z)")
        painter.restore()

    @staticmethod
    def _draw_zoom_pill(painter: QPainter, rect: QRectF, text: str) -> None:
        font = QFont("Segoe UI", 8, QFont.Weight.Bold)
        painter.setFont(font)
        fm = QFontMetrics(font)
        w = fm.horizontalAdvance(text) + 14
        h = fm.height() + 6
        pill = QRectF(rect.right() - w - 8, rect.top() + 8, w, h)
        painter.setBrush(QColor(15, 23, 42, 215))
        painter.setPen(QPen(QColor("#38BDF8"), 1.4))
        painter.drawRoundedRect(pill, 4.0, 4.0)
        painter.setPen(QColor("#E0F2FE"))
        painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, text)


class SpotlightClipPlayer(QWidget):
    """Targeted 2-second looping clip player isolating a single vehicle in CCTV footage."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._video_path: str = ""
        self._cap: Optional[cv2.VideoCapture] = None
        self._total_frames: int = 0
        self._fps: float = 25.0
        self._frame_size: Tuple[int, int] = (1280, 720)
        self._last_read_idx: int = -999

        self._event: Optional[VehicleCountEvent] = None
        self._arrows: List[ArrowPolyline] = []
        self._history_map: Dict[int, Tuple[Tuple[int, int, int, int], Tuple[float, float]]] = {}
        self._history_frames: List[int] = []
        # Sorted (pos_msec, frame_idx, bbox, footpoint) for drift-free H.264 sequential overlay sync
        self._msec_records: List[Tuple[float, int, Tuple[int, int, int, int], Tuple[float, float]]] = []
        self._has_pos_msec: bool = False
        # Sequentially pre-decoded clip frames: frame_idx -> (actual_pos_msec, frame_bgr)
        self._decoded_clip: Dict[int, Tuple[float, np.ndarray]] = {}

        self._clip_start: int = 0
        self._clip_end: int = 0
        self._current_frame: int = 0
        self._best_frame: int = 0
        self._best_bbox: Optional[Tuple[int, int, int, int]] = None
        self._best_crop_bgr: Optional[np.ndarray] = None
        self._playing: bool = False
        self._pulse_phase: float = 0.0

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_tick)

        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)

        self.canvas = _SpotlightCanvas()
        layout.addWidget(self.canvas, 1)

        # Toggle strip for `H` (overlay visibility) & `Z` (2.5x distant-vehicle auto-zoom)
        toggles_row = QHBoxLayout()
        toggles_row.setSpacing(12)
        self.chk_show_overlay = QCheckBox("Hiện khung đánh dấu (Phím H)")
        self.chk_show_overlay.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.chk_show_overlay.setChecked(True)
        self.chk_show_overlay.setStyleSheet("color: #FDE047; font-weight: bold; font-size: 11px;")
        self.chk_show_overlay.toggled.connect(self.canvas.set_show_overlay)
        toggles_row.addWidget(self.chk_show_overlay)

        self.chk_zoom_25x = QCheckBox("Phóng to xe 2.5x (Phím Z)")
        self.chk_zoom_25x.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.chk_zoom_25x.setChecked(False)
        self.chk_zoom_25x.setStyleSheet("color: #38BDF8; font-weight: bold; font-size: 11px;")
        self.chk_zoom_25x.toggled.connect(self.canvas.set_zoom_enabled)
        toggles_row.addWidget(self.chk_zoom_25x)
        toggles_row.addStretch(1)
        layout.addLayout(toggles_row)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(6)

        self.btn_play = QPushButton("Tạm dừng")
        self.btn_play.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_play.setFixedWidth(82)
        self.btn_play.clicked.connect(self.toggle_play)
        ctrl.addWidget(self.btn_play)

        self.btn_prev_f = QPushButton("-1 Frame")
        self.btn_prev_f.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_prev_f.setFixedWidth(72)
        self.btn_prev_f.clicked.connect(lambda: self.step_frame(-1))
        ctrl.addWidget(self.btn_prev_f)

        self.btn_next_f = QPushButton("+1 Frame")
        self.btn_next_f.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_next_f.setFixedWidth(72)
        self.btn_next_f.clicked.connect(lambda: self.step_frame(1))
        ctrl.addWidget(self.btn_next_f)

        self.btn_best_f = QPushButton("Ảnh cắt #--")
        self.btn_best_f.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_best_f.setToolTip("Nhảy tới đúng Frame gốc đã cắt ảnh Thumbnail bên dưới")
        self.btn_best_f.clicked.connect(self.jump_to_best_frame)
        ctrl.addWidget(self.btn_best_f)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slider.sliderPressed.connect(self.pause)
        self.slider.valueChanged.connect(self._on_slider_changed)
        ctrl.addWidget(self.slider, 1)

        self.lbl_frame = QLabel("Frame: -- / --")
        self.lbl_frame.setStyleSheet("color: #CBD5E1; font-size: 11px; min-width: 175px;")
        ctrl.addWidget(self.lbl_frame)

        layout.addLayout(ctrl)

    def toggle_overlay(self) -> bool:
        nxt = not self.chk_show_overlay.isChecked()
        self.chk_show_overlay.setChecked(nxt)
        return nxt

    def toggle_zoom(self) -> bool:
        nxt = not self.chk_zoom_25x.isChecked()
        self.chk_zoom_25x.setChecked(nxt)
        return nxt

    def _ensure_video_open(self, video_path: str) -> bool:
        if not video_path or not os.path.isfile(video_path):
            self._release_capture()
            return False
        abs_vp = os.path.abspath(video_path)
        if self._cap is not None and self._cap.isOpened() and self._video_path == abs_vp:
            return True
        self._release_capture()
        cap = cv2.VideoCapture(abs_vp)
        if not cap.isOpened():
            return False
        self._cap = cap
        self._video_path = abs_vp
        self._total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        self._fps = fps if (5.0 <= fps <= 120.0) else 25.0
        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        self._frame_size = (max(1, fw), max(1, fh))
        self._last_read_idx = -999
        return True

    def _release_capture(self) -> None:
        self._decoded_clip.clear()
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self._video_path = ""
        self._last_read_idx = -999

    def release(self) -> None:
        self.pause()
        self._release_capture()

    def _decode_clip_sequentially(self) -> None:
        """Seek slightly before `start_msec` / `_clip_start` and decode sequentially so
        H.264 GOP keyframes never shift the drawn yellow bbox ahead of the moving vehicle.
        """
        self._decoded_clip.clear()
        if self._cap is None or not self._cap.isOpened():
            return
        span = self._clip_end - self._clip_start + 1
        if span <= 0 or span > 180:
            return

        frame_dur_ms = 1000.0 / max(1.0, self._fps)
        if self._has_pos_msec:
            start_track_ms = self._msec_records[0][0]
            end_track_ms = self._msec_records[-1][0]
            pre_pad_ms = 15.0 * frame_dur_ms
            target_start_ms = max(0.0, start_track_ms - pre_pad_ms)
            target_end_ms = end_track_ms + pre_pad_ms + frame_dur_ms
            warmup_ms = max(0.0, target_start_ms - 900.0)

            self._cap.set(cv2.CAP_PROP_POS_MSEC, warmup_ms)
            collected: List[Tuple[float, np.ndarray]] = []
            guard_reads = 0
            max_reads = span + int(round(1.6 * self._fps)) + 45
            while guard_reads < max_reads:
                ok, frm = self._cap.read()
                if not ok or frm is None:
                    break
                guard_reads += 1
                cur_ms = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                if cur_ms <= 0.0 and guard_reads > 1:
                    cur_ms = warmup_ms + guard_reads * frame_dur_ms
                if cur_ms + 0.5 * frame_dur_ms < target_start_ms:
                    continue
                collected.append((cur_ms, frm))
                if cur_ms > target_end_ms or len(collected) >= span:
                    break

            if collected:
                for offset, (ms_val, frm_bgr) in enumerate(collected):
                    fi = self._clip_start + offset
                    if fi <= self._clip_end:
                        self._decoded_clip[fi] = (ms_val, frm_bgr)
                # Trim/align _clip_end if video ended slightly earlier
                last_loaded = self._clip_start + len(collected) - 1
                if self._clip_start <= last_loaded < self._clip_end:
                    self._clip_end = last_loaded
                self._last_read_idx = -999
                return

        # Frame-indexed sequential warm-up fallback (for synthetic AVI / MJPG clips without pos_msec)
        warmup_f = max(0, self._clip_start - 12)
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, warmup_f)
        cur_f = warmup_f - 1
        while cur_f < self._clip_end:
            ok, frm = self._cap.read()
            if not ok or frm is None:
                break
            cur_f += 1
            if cur_f < self._clip_start:
                continue
            ms_val = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or ((cur_f / self._fps) * 1000.0))
            self._decoded_clip[cur_f] = (ms_val, frm)
        self._last_read_idx = -999

    def _extract_best_crop_from_decoded(self, best_pos_msec: float) -> None:
        if self._best_bbox is None or not self._decoded_clip:
            return
        bx1, by1, bx2, by2 = self._best_bbox
        if bx2 <= bx1 + 4 or by2 <= by1 + 4:
            return

        chosen_fi = self._best_frame
        if self._has_pos_msec and best_pos_msec > 0.0:
            chosen_fi = min(
                self._decoded_clip.keys(),
                key=lambda fi: abs(self._decoded_clip[fi][0] - best_pos_msec),
            )
            self._best_frame = chosen_fi

        entry = self._decoded_clip.get(chosen_fi)
        if entry is None:
            return
        frm = entry[1]
        fh, fw = frm.shape[:2]
        pad = 15
        cx1 = max(0, int(bx1) - pad)
        cy1 = max(0, int(by1) - pad)
        cx2 = min(fw, int(bx2) + pad)
        cy2 = min(fh, int(by2) + pad)
        if cx2 > cx1 + 4 and cy2 > cy1 + 4:
            self._best_crop_bgr = frm[cy1:cy2, cx1:cx2].copy()

    def load_event(
        self,
        event: Optional[VehicleCountEvent],
        video_path: str,
        arrows: List[ArrowPolyline],
        auto_play: bool = True,
    ) -> None:
        self.pause()
        self._event = event
        self._arrows = list(arrows)
        self._history_map.clear()
        self._history_frames = []
        self._msec_records = []
        self._has_pos_msec = False
        self._decoded_clip.clear()
        self._best_crop_bgr = None
        self._best_bbox = None
        self._best_frame = 0
        self.canvas.reset_zoom_anchor()

        if event is None:
            self.canvas.set_frame_state(None, (1280, 720), [], None, [], "", 0.0)
            self.lbl_frame.setText("Frame: -- / --")
            self.btn_best_f.setText("Ảnh cắt #--")
            return

        for rec in event.frame_history:
            if len(rec) >= 3:
                fi = int(rec[0])
                bb = (int(rec[1][0]), int(rec[1][1]), int(rec[1][2]), int(rec[1][3]))
                fp = (float(rec[2][0]), float(rec[2][1]))
                self._history_map[fi] = (bb, fp)
                if len(rec) >= 4 and rec[3] is not None and float(rec[3]) > 0.0:
                    self._msec_records.append((float(rec[3]), fi, bb, fp))

        self._history_frames = sorted(self._history_map.keys())
        self._msec_records.sort(key=lambda r: r[0])
        self._has_pos_msec = (
            len(self._msec_records) >= 2
            and (self._msec_records[-1][0] - self._msec_records[0][0]) >= 20.0
        )

        if self._history_frames:
            s_frame = self._history_frames[0]
            e_frame = self._history_frames[-1]
        else:
            s_frame = event.start_frame if event.start_frame > 0 else event.frame_index
            e_frame = event.end_frame if event.end_frame > 0 else event.frame_index

        if event.best_frame_index > 0 and (
            not self._history_frames or int(s_frame) <= int(event.best_frame_index) <= int(e_frame)
        ):
            raw_best_f = int(event.best_frame_index)
        elif self._history_frames and int(event.frame_index) in self._history_map:
            raw_best_f = int(event.frame_index)
        elif self._history_frames:
            raw_best_f = int(self._history_frames[len(self._history_frames) // 2])
        else:
            raw_best_f = int(event.frame_index)

        ev_bx1, ev_by1, ev_bx2, ev_by2 = event.bbox
        if raw_best_f in self._history_map and (
            event.best_frame_index <= 0 or ev_bx2 <= ev_bx1 + 4 or ev_by2 <= ev_by1 + 4
        ):
            self._best_bbox = self._history_map[raw_best_f][0]
        else:
            self._best_bbox = event.bbox

        # Prefer exact per-event video_path so multi-video sessions always open the right file
        eff_video_path = (
            event.video_path
            if (event.video_path and os.path.isfile(event.video_path))
            else video_path
        )

        if not self._ensure_video_open(eff_video_path):
            self._best_frame = raw_best_f
            self.btn_best_f.setText(f"Ảnh cắt #{self._best_frame}")
            pix = None
            if event.crop_path and os.path.isfile(event.crop_path):
                bgr = load_image_unicode(event.crop_path)
                if bgr is not None:
                    pix = bgr_to_qpixmap(bgr)
            self.canvas.set_frame_state(
                pix,
                (pix.width(), pix.height()) if pix else (640, 360),
                [],
                None,
                [],
                "",
                0.0,
                fallback_text="Không tìm thấy file Video CCTV để phát Spotlight Clip.",
            )
            self.lbl_frame.setText(f"Video offline (Ảnh cắt: #{self._best_frame})")
            return

        self._clip_start = max(0, int(s_frame) - 15)
        self._clip_end = min(self._total_frames - 1, max(self._clip_start, int(e_frame) + 15))
        self._best_frame = max(self._clip_start, min(self._clip_end, raw_best_f))

        self._decode_clip_sequentially()
        self._best_frame = max(self._clip_start, min(self._clip_end, self._best_frame))
        self._extract_best_crop_from_decoded(float(event.best_pos_msec))

        self._current_frame = self._best_frame
        self.btn_best_f.setText(f"Ảnh cắt #{self._best_frame}")

        self.slider.blockSignals(True)
        self.slider.setRange(self._clip_start, self._clip_end)
        self.slider.setValue(self._best_frame)
        self.slider.blockSignals(False)

        self._show_frame(self._current_frame)
        if auto_play and self._clip_end > self._clip_start:
            self.play()

    def best_frame_index(self) -> int:
        return int(self._best_frame)

    def best_crop_bgr(self) -> Optional[np.ndarray]:
        return self._best_crop_bgr

    def jump_to_best_frame(self) -> None:
        if self._cap is None or self._event is None:
            return
        self.pause()
        self.seek_frame(self._best_frame)

    def play(self) -> None:
        if self._cap is None or not self._cap.isOpened() or self._event is None:
            return
        self._playing = True
        self.btn_play.setText("Tạm dừng")
        interval_ms = max(20, min(60, int(round(1000.0 / self._fps))))
        self._timer.start(interval_ms)

    def pause(self) -> None:
        self._playing = False
        self._timer.stop()
        self.btn_play.setText("Phát")

    def toggle_play(self) -> None:
        if self._playing:
            self.pause()
        else:
            self.play()

    def step_frame(self, delta: int) -> None:
        if self._cap is None or self._event is None:
            return
        self.pause()
        nxt = max(self._clip_start, min(self._clip_end, self._current_frame + delta))
        self.seek_frame(nxt)

    def seek_frame(self, frame_idx: int) -> None:
        self._current_frame = max(self._clip_start, min(self._clip_end, int(frame_idx)))
        self.slider.blockSignals(True)
        self.slider.setValue(self._current_frame)
        self.slider.blockSignals(False)
        self._show_frame(self._current_frame)

    def _on_slider_changed(self, val: int) -> None:
        if self._event is None or self._cap is None:
            return
        self._current_frame = int(val)
        self._show_frame(self._current_frame)

    def _on_tick(self) -> None:
        if not self._playing or self._event is None:
            return
        self._pulse_phase += 0.38
        nxt = self._current_frame + 1
        if nxt > self._clip_end:
            nxt = self._clip_start
        self.seek_frame(nxt)

    def _lookup_bbox_and_trail(
        self,
        frame_idx: int,
        pos_msec: Optional[float] = None,
    ) -> Tuple[Optional[Tuple[int, int, int, int]], List[Tuple[float, float]]]:
        if self._event is None:
            return None, []

        # Drift-free nearest-pos_msec matching when exact millisecond timestamps were recorded
        if pos_msec is not None and pos_msec > 0.0 and self._has_pos_msec:
            trail_ms = [
                rec[3] for rec in self._msec_records if rec[0] <= pos_msec + 25.0
            ]
            best_rec = min(self._msec_records, key=lambda r: abs(r[0] - pos_msec))
            tol_ms = max(180.0, 4500.0 / max(1.0, self._fps))
            if abs(best_rec[0] - pos_msec) <= tol_ms:
                return best_rec[2], trail_ms
            return None, trail_ms

        if not self._history_frames:
            if abs(frame_idx - self._event.frame_index) <= 15:
                return self._event.bbox, list(self._event.trajectory)
            return None, list(self._event.trajectory)

        trail = [
            self._history_map[fi][1]
            for fi in self._history_frames
            if fi <= frame_idx
        ]
        if frame_idx in self._history_map:
            return self._history_map[frame_idx][0], trail

        best_fi = None
        best_dist = 5
        for fi in self._history_frames:
            d = abs(fi - frame_idx)
            if d < best_dist:
                best_dist = d
                best_fi = fi
        if best_fi is not None:
            return self._history_map[best_fi][0], trail
        return None, trail

    def _show_frame(self, frame_idx: int) -> None:
        if self._cap is None or not self._cap.isOpened() or self._event is None:
            return

        actual_msec: Optional[float] = None
        cached = self._decoded_clip.get(frame_idx)
        if cached is not None:
            actual_msec, frame = cached
        else:
            if frame_idx != self._last_read_idx + 1:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._last_read_idx = -999
                return
            self._last_read_idx = frame_idx
            raw_ms = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if raw_ms > 0.0:
                actual_msec = raw_ms

        if (
            self._best_crop_bgr is None
            and frame_idx == self._best_frame
            and self._best_bbox is not None
        ):
            fh, fw = frame.shape[:2]
            bx1, by1, bx2, by2 = self._best_bbox
            pad = 15
            cx1 = max(0, int(bx1) - pad)
            cy1 = max(0, int(by1) - pad)
            cx2 = min(fw, int(bx2) + pad)
            cy2 = min(fh, int(by2) + pad)
            if cx2 > cx1 + 4 and cy2 > cy1 + 4:
                self._best_crop_bgr = frame[cy1:cy2, cx1:cx2].copy()

        pix = _bgr_to_qpixmap_fast(frame)
        bbox, trail = self._lookup_bbox_and_trail(
            frame_idx, pos_msec=(actual_msec if self._has_pos_msec else None)
        )
        if frame_idx == self._best_frame and bbox is None and self._best_bbox is not None:
            bx1, by1, bx2, by2 = self._best_bbox
            if bx2 > bx1 + 4 and by2 > by1 + 4:
                bbox = self._best_bbox
        ocr_str = self._event.timestamp.strftime("%H:%M:%S")
        tag = " [ẢNH CẮT]" if frame_idx == self._best_frame else ""
        badge = f"Track #{self._event.track_id} | Frame #{frame_idx}{tag} | OCR: {ocr_str}"
        self.canvas.set_frame_state(
            pixmap=pix,
            frame_size=self._frame_size,
            arrows=self._arrows,
            target_bbox=bbox,
            trail_points=trail,
            badge_text=badge,
            pulse_phase=self._pulse_phase,
            anchor_bbox=self._best_bbox,
        )
        self.lbl_frame.setText(
            f"Frame: {frame_idx} / {self._clip_end} (Ảnh cắt: #{self._best_frame})"
        )
