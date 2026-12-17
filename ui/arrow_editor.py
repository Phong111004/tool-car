"""Interactive PyQt6 Arrow Verification & Scene Match Status Canvas."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.arrow_extractor import resample_polyline
from core.detector_tracker import build_default_gate_polygons, infer_arrow_od_metadata
from core.models import (
    ArrowPolyline,
    GATE_COLORS_HEX,
    GATE_LABELS_VI,
    INTERSECTION_GATES,
    LANE_LABELS_VI,
    LANE_POSITIONS,
    SceneValidationResult,
    normalize_gate_id,
)

# Distinct high-contrast colors for arrows 1..12
ARROW_PALETTE: Tuple[str, ...] = (
    "#FFD60A",
    "#00E5FF",
    "#FF6B6B",
    "#4ADE80",
    "#FF9F1C",
    "#C084FC",
    "#38BDF8",
    "#FB7185",
    "#A3E635",
    "#FACC15",
    "#2DD4BF",
    "#F472B6",
)

CONTROL_HANDLE_INDICES = (0, 6, 12, 18, 23)


def bgr_to_qpixmap(bgr: np.ndarray) -> QPixmap:
    """Convert an OpenCV BGR ndarray safely to QPixmap."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class _ArrowCanvas(QWidget):
    """Interactive painting surface for inspecting and adjusting the 12 arrow polylines."""

    selection_changed = pyqtSignal(int)  # index in arrows list, or -1
    arrows_modified = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(520, 340)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._pixmap: Optional[QPixmap] = None
        self._img_w: int = 1
        self._img_h: int = 1
        self._arrows: List[ArrowPolyline] = []
        self._selected_idx: int = -1
        self._swap_mode: bool = False
        self._redraw_mode: bool = False
        self._adding_new_arrow: bool = False
        self._drawing_decision_zone: bool = False
        self._redraw_points: List[Tuple[float, float]] = []

        self._dragging_handle: Optional[int] = None
        self._dragging_gate_vertex: Optional[Tuple[str, int]] = None
        self._gate_polygons: Dict[str, List[Tuple[float, float]]] = {}
        self._show_gates: bool = True
        self._zones_locked: bool = False
        self._row_highlight_active: bool = False
        self._display_rect = QRectF()

    def gate_polygons(self) -> Dict[str, List[Tuple[float, float]]]:
        return {k: list(v) for k, v in self._gate_polygons.items()}

    def gate_polygons_ref_size(self) -> Tuple[int, int]:
        return (int(self._img_w), int(self._img_h))

    def set_zones_locked(self, locked: bool) -> None:
        self._zones_locked = bool(locked)
        if self._zones_locked:
            self._dragging_gate_vertex = None
            self._dragging_handle = None
            self.cancel_redraw()
        self.update()

    def is_zones_locked(self) -> bool:
        return self._zones_locked

    def set_show_gates(self, visible: bool) -> None:
        self._show_gates = bool(visible)
        self.update()

    def set_row_highlight_direction(self, direction_id: int) -> None:
        for idx, arr in enumerate(self._arrows):
            if arr.direction_id == direction_id:
                self._selected_idx = idx
                self._row_highlight_active = True
                self.selection_changed.emit(idx)
                self.update()
                return

    def set_image_and_arrows(
        self,
        image_bgr: Optional[np.ndarray],
        arrows: List[ArrowPolyline],
        gate_polygons: Optional[Dict[str, List[Tuple[float, float]]]] = None,
        preserve_existing_gates: bool = False,
    ) -> None:
        prev_w, prev_h = self._img_w, self._img_h
        if image_bgr is not None:
            self._pixmap = bgr_to_qpixmap(image_bgr)
            self._img_h, self._img_w = image_bgr.shape[:2]
        else:
            self._pixmap = None
            self._img_w = 1
            self._img_h = 1
        self._arrows = arrows
        self._selected_idx = 0 if arrows else -1
        self._redraw_mode = False
        self._adding_new_arrow = False
        self._drawing_decision_zone = False
        self._redraw_points = []
        self._dragging_handle = None
        self._dragging_gate_vertex = None
        self._row_highlight_active = False
        if gate_polygons:
            self._gate_polygons = {k: list(v) for k, v in gate_polygons.items() if len(v) >= 3}
        elif (preserve_existing_gates or self._zones_locked) and self._gate_polygons:
            if prev_w > 1 and prev_h > 1 and (prev_w != self._img_w or prev_h != self._img_h):
                sx = self._img_w / float(prev_w)
                sy = self._img_h / float(prev_h)
                self._gate_polygons = {
                    k: [(px * sx, py * sy) for px, py in v]
                    for k, v in self._gate_polygons.items()
                }
        elif self._img_w > 1 and self._img_h > 1:
            self._gate_polygons = build_default_gate_polygons(arrows, self._img_w, self._img_h)
        else:
            self._gate_polygons = {}
        self.selection_changed.emit(self._selected_idx)
        self.update()

    def set_arrows(self, arrows: List[ArrowPolyline]) -> None:
        self._arrows = arrows
        if self._selected_idx >= len(arrows):
            self._selected_idx = 0 if arrows else -1
        self.selection_changed.emit(self._selected_idx)
        self.update()

    def set_swap_mode(self, enabled: bool) -> None:
        self._swap_mode = enabled
        self.update()

    def start_redraw_selected(self) -> bool:
        if not (0 <= self._selected_idx < len(self._arrows)):
            return False
        self._redraw_mode = True
        self._adding_new_arrow = False
        self._redraw_points = []
        self.setFocus()
        self.update()
        return True

    def start_add_new_arrow(self) -> bool:
        if self._pixmap is None or self._pixmap.isNull():
            return False
        self._redraw_mode = True
        self._adding_new_arrow = True
        self._redraw_points = []
        self.setFocus()
        self.update()
        return True

    def _next_available_id(self) -> int:
        used = {a.direction_id for a in self._arrows}
        for d in range(1, 13):
            if d not in used:
                return d
        return len(self._arrows) + 1

    def start_draw_decision_zone(self) -> bool:
        if not (0 <= self._selected_idx < len(self._arrows)):
            return False
        self._redraw_mode = True
        self._adding_new_arrow = False
        self._drawing_decision_zone = True
        self._redraw_points = []
        self.setFocus()
        self.update()
        return True

    def clear_selected_decision_zone(self) -> bool:
        if not (0 <= self._selected_idx < len(self._arrows)):
            return False
        arr = self._arrows[self._selected_idx]
        if not arr.decision_zone:
            return False
        arr.decision_zone = []
        self.update()
        self.arrows_modified.emit()
        return True

    def finish_redraw(self) -> None:
        if self._redraw_mode and len(self._redraw_points) >= 2:
            if self._drawing_decision_zone and 0 <= self._selected_idx < len(self._arrows):
                arr = self._arrows[self._selected_idx]
                arr.decision_zone = [(float(x), float(y)) for x, y in self._redraw_points]
                arr.manual_verified = True
                self.arrows_modified.emit()
            elif self._adding_new_arrow:
                resampled = resample_polyline(self._redraw_points, 24)
                new_id = self._next_available_id()
                new_arrow = ArrowPolyline(
                    direction_id=new_id,
                    points=resampled,
                    ref_width=self._img_w,
                    ref_height=self._img_h,
                    label_pos=resampled[-1],
                    ocr_confidence=1.0,
                    manual_verified=True,
                )
                self._arrows.append(new_arrow)
                self._selected_idx = len(self._arrows) - 1
                self.selection_changed.emit(self._selected_idx)
                self.arrows_modified.emit()
            elif 0 <= self._selected_idx < len(self._arrows):
                resampled = resample_polyline(self._redraw_points, 24)
                arr = self._arrows[self._selected_idx]
                arr.points = resampled
                arr.label_pos = resampled[-1]
                arr.manual_verified = True
                self.arrows_modified.emit()

        self._redraw_mode = False
        self._adding_new_arrow = False
        self._drawing_decision_zone = False
        self._redraw_points = []
        self.update()

    def cancel_redraw(self) -> None:
        self._redraw_mode = False
        self._adding_new_arrow = False
        self._drawing_decision_zone = False
        self._redraw_points = []
        self.update()

    def delete_index(self, arrow_idx: int) -> bool:
        if not (0 <= arrow_idx < len(self._arrows)):
            return False
        self._arrows.pop(arrow_idx)
        if not self._arrows:
            self._selected_idx = -1
        elif self._selected_idx >= len(self._arrows):
            self._selected_idx = len(self._arrows) - 1
        self._redraw_mode = False
        self._adding_new_arrow = False
        self._redraw_points = []
        self.selection_changed.emit(self._selected_idx)
        self.arrows_modified.emit()
        self.update()
        return True

    def delete_selected(self) -> bool:
        return self.delete_index(self._selected_idx)

    def selected_index(self) -> int:
        return self._selected_idx

    def select_index(self, idx: int) -> None:
        if 0 <= idx < len(self._arrows):
            self._selected_idx = idx
            self.selection_changed.emit(idx)
            self.update()

    def _compute_display_rect(self) -> QRectF:
        if self._pixmap is None or self._pixmap.isNull():
            return QRectF(self.rect())
        avail_w = max(1.0, float(self.width() - 8))
        avail_h = max(1.0, float(self.height() - 8))
        scale = min(avail_w / self._img_w, avail_h / self._img_h)
        disp_w = self._img_w * scale
        disp_h = self._img_h * scale
        ox = (self.width() - disp_w) * 0.5
        oy = (self.height() - disp_h) * 0.5
        return QRectF(ox, oy, disp_w, disp_h)

    def _img_to_canvas(self, x: float, y: float) -> QPointF:
        r = self._display_rect
        cx = r.left() + (x / max(1, self._img_w)) * r.width()
        cy = r.top() + (y / max(1, self._img_h)) * r.height()
        return QPointF(cx, cy)

    def _canvas_to_img(self, pt: QPointF) -> Tuple[float, float]:
        r = self._display_rect
        ix = ((pt.x() - r.left()) / max(1.0, r.width())) * self._img_w
        iy = ((pt.y() - r.top()) / max(1.0, r.height())) * self._img_h
        ix = max(0.0, min(float(self._img_w - 1), ix))
        iy = max(0.0, min(float(self._img_h - 1), iy))
        return ix, iy

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#111827"))

        self._display_rect = self._compute_display_rect()
        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor("#9CA3AF"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Chọn Ảnh hướng dẫn (12 mũi tên KTRI) và Video để kiểm tra & xem trước",
            )
            return

        painter.drawPixmap(self._display_rect.toRect(), self._pixmap)

        sel_arrow = (
            self._arrows[self._selected_idx]
            if 0 <= self._selected_idx < len(self._arrows)
            else None
        )
        hl_origin = normalize_gate_id(sel_arrow.origin_gate) if (self._row_highlight_active and sel_arrow) else ""
        hl_exit = normalize_gate_id(sel_arrow.exit_gate) if (self._row_highlight_active and sel_arrow) else ""

        # 0. Draw interactive color-coded Gate Polygons (A, B, C, D) with draggable corners
        if self._show_gates and self._gate_polygons:
            for gid in INTERSECTION_GATES:
                poly = self._gate_polygons.get(gid)
                if not poly or len(poly) < 3:
                    continue
                is_origin_hl = gid == hl_origin
                is_exit_hl = gid == hl_exit
                if is_origin_hl and is_exit_hl:
                    base_col = QColor("#38BDF8")  # U-turn same gate
                    fill_alpha = 105
                    pen_w = 3.2
                    role_tag = "VÀO / RA"
                elif is_origin_hl:
                    base_col = QColor("#3B82F6")  # Bright Blue = Origin Gate
                    fill_alpha = 115
                    pen_w = 3.4
                    role_tag = "CỔNG VÀO"
                elif is_exit_hl:
                    base_col = QColor("#22C55E")  # Bright Green = Exit Gate
                    fill_alpha = 115
                    pen_w = 3.4
                    role_tag = "CỔNG RA"
                else:
                    base_col = QColor(GATE_COLORS_HEX.get(gid, "#38BDF8"))
                    fill_alpha = 42 if self._row_highlight_active else 58
                    pen_w = 1.8 if self._row_highlight_active else 2.2
                    role_tag = ""

                c_poly = [self._img_to_canvas(px, py) for px, py in poly]
                g_path = QPainterPath(c_poly[0])
                for gp in c_poly[1:]:
                    g_path.lineTo(gp)
                g_path.closeSubpath()

                fill_col = QColor(base_col)
                fill_col.setAlpha(fill_alpha)
                painter.setBrush(fill_col)
                painter.setPen(QPen(base_col, pen_w, Qt.PenStyle.DashLine if not role_tag else Qt.PenStyle.SolidLine))
                painter.drawPath(g_path)

                # Draggable corner vertices
                for vp in c_poly:
                    painter.setBrush(QColor("#FFFFFF"))
                    painter.setPen(QPen(base_col, 2.0))
                    painter.drawEllipse(vp, 5.0, 5.0)

                # Large crisp Gate badge at polygon centroid
                cx = sum(p.x() for p in c_poly) / len(c_poly)
                cy = sum(p.y() for p in c_poly) / len(c_poly)
                lbl_txt = GATE_LABELS_VI.get(gid, gid)
                if role_tag:
                    lbl_txt = f"{lbl_txt} • {role_tag}"
                g_font = QFont("Segoe UI", 9, QFont.Weight.Bold)
                painter.setFont(g_font)
                tw = painter.fontMetrics().horizontalAdvance(lbl_txt) + 16
                th = painter.fontMetrics().height() + 8
                b_rect = QRectF(cx - tw * 0.5, cy - th * 0.5, tw, th)
                painter.setBrush(QColor(15, 23, 42, 215))
                painter.setPen(QPen(base_col, 2.0))
                painter.drawRoundedRect(b_rect, 6.0, 6.0)
                painter.setPen(QColor("#F8FAFC"))
                painter.drawText(b_rect, Qt.AlignmentFlag.AlignCenter, lbl_txt)

        # Draw saved Decision Zones (post-split lines/polygons) for calibrated arrows
        for idx, arrow in enumerate(self._arrows):
            dz = getattr(arrow, "decision_zone", None)
            if not dz or len(dz) < 2:
                continue
            dz_pts = [self._img_to_canvas(px, py) for px, py in dz]
            dz_col = QColor("#10B981") if idx == self._selected_idx else QColor("#06B6D4")
            dz_path = QPainterPath(dz_pts[0])
            for dp in dz_pts[1:]:
                dz_path.lineTo(dp)
            if len(dz_pts) >= 3:
                dz_path.closeSubpath()
                fill_dz = QColor(dz_col)
                fill_dz.setAlpha(65 if idx == self._selected_idx else 32)
                painter.setBrush(fill_dz)
            else:
                painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(dz_col, 2.8 if idx == self._selected_idx else 1.8, Qt.PenStyle.DashDotLine))
            painter.drawPath(dz_path)
            dz_tag = f"DZ{arrow.direction_id}"
            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            painter.setPen(dz_col)
            painter.drawText(dz_pts[0] + QPointF(4, -4), dz_tag)

        # Draw each arrow polyline
        for idx, arrow in enumerate(self._arrows):
            if len(arrow.points) < 2:
                continue
            is_selected = idx == self._selected_idx
            dim_other = self._row_highlight_active and not is_selected
            color = QColor(ARROW_PALETTE[(arrow.direction_id - 1) % len(ARROW_PALETTE)])
            if dim_other:
                color.setAlpha(75)

            c_pts = [self._img_to_canvas(px, py) for px, py in arrow.points]
            path = QPainterPath(c_pts[0])
            for cp in c_pts[1:]:
                path.lineTo(cp)

            # Dark outline for visibility over bright road markings
            outline_pen = QPen(
                QColor(0, 0, 0, 75 if dim_other else 210),
                7.5 if is_selected else 5.0,
            )
            outline_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            outline_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(outline_pen)
            painter.drawPath(path)

            sel_stroke = QColor("#FACC15") if self._row_highlight_active else QColor("#FFFFFF")
            line_pen = QPen(
                sel_stroke if is_selected else color,
                4.2 if (is_selected and self._row_highlight_active) else (3.6 if is_selected else 2.4),
            )
            line_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            line_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(line_pen)
            painter.drawPath(path)

            # Tail dot
            painter.setBrush(QColor("#E5E7EB"))
            painter.setPen(QPen(QColor("#111827"), 1.5))
            painter.drawEllipse(c_pts[0], 4.5, 4.5)

            # Arrowhead triangle at final point
            p_prev = c_pts[-2]
            p_tip = c_pts[-1]
            dx = p_tip.x() - p_prev.x()
            dy = p_tip.y() - p_prev.y()
            norm = math.hypot(dx, dy)
            if norm > 1e-3:
                ux, uy = dx / norm, dy / norm
                px_n, py_n = -uy, ux
                head_len = 13.0 if is_selected else 10.5
                half_w = 6.5 if is_selected else 5.0
                b1 = QPointF(
                    p_tip.x() - ux * head_len + px_n * half_w,
                    p_tip.y() - uy * head_len + py_n * half_w,
                )
                b2 = QPointF(
                    p_tip.x() - ux * head_len - px_n * half_w,
                    p_tip.y() - uy * head_len - py_n * half_w,
                )
                tri = QPainterPath(p_tip)
                tri.lineTo(b1)
                tri.lineTo(b2)
                tri.closeSubpath()
                painter.setBrush(QColor("#FFFFFF") if is_selected else color)
                painter.setPen(QPen(QColor("#111827"), 1.5))
                painter.drawPath(tri)

            # Editable control handles on selected arrow
            if is_selected and not self._redraw_mode:
                for h_idx in self._handle_indices(len(c_pts)):
                    hp = c_pts[h_idx]
                    painter.setBrush(QColor("#38BDF8"))
                    painter.setPen(QPen(QColor("#0F172A"), 2.0))
                    painter.drawEllipse(hp, 6.0, 6.0)

            # Circular ID badge (1..12)
            badge_pos = self._badge_canvas_pos(arrow, c_pts)
            radius = 15.0 if is_selected else 13.0
            badge_bg = (
                QColor("#16A34A")
                if arrow.manual_verified
                else (QColor("#DC2626") if arrow.ocr_confidence > 0 else QColor("#D97706"))
            )
            border_col = QColor("#FFFFFF") if is_selected else QColor("#111827")
            painter.setBrush(badge_bg)
            painter.setPen(QPen(border_col, 2.5 if is_selected else 1.8))
            painter.drawEllipse(badge_pos, radius, radius)

            painter.setPen(QColor("#FFFFFF"))
            font = QFont("Segoe UI", 10 if is_selected else 9, QFont.Weight.Bold)
            painter.setFont(font)
            badge_rect = QRectF(
                badge_pos.x() - radius,
                badge_pos.y() - radius,
                radius * 2,
                radius * 2,
            )
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, str(arrow.direction_id))

        # Redraw / Add-new preview overlay
        if self._redraw_mode and self._redraw_points:
            r_pts = [self._img_to_canvas(px, py) for px, py in self._redraw_points]
            r_path = QPainterPath(r_pts[0])
            for rp in r_pts[1:]:
                r_path.lineTo(rp)
            painter.setPen(QPen(QColor("#22D3EE"), 3.0, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(r_path)
            for rp in r_pts:
                painter.setBrush(QColor("#22D3EE"))
                painter.drawEllipse(rp, 4.5, 4.5)

    @staticmethod
    def _handle_indices(n_pts: int) -> List[int]:
        if n_pts <= 2:
            return list(range(n_pts))
        idxs = sorted({0, n_pts // 4, n_pts // 2, (3 * n_pts) // 4, n_pts - 1})
        return idxs

    def _badge_canvas_pos(
        self, arrow: ArrowPolyline, c_pts: List[QPointF]
    ) -> QPointF:
        if arrow.label_pos is not None:
            return self._img_to_canvas(arrow.label_pos[0], arrow.label_pos[1])
        return c_pts[len(c_pts) // 2]

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if not self._redraw_mode and 0 <= self._selected_idx < len(self._arrows):
                self.delete_selected()
                event.accept()
                return
        elif event.key() == Qt.Key.Key_Escape and self._redraw_mode:
            self.cancel_redraw()
            self.arrows_modified.emit()
            event.accept()
            return
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self._redraw_mode:
            self.finish_redraw()
            event.accept()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.setFocus()
        if self._pixmap is None or not self._display_rect.contains(event.position()):
            return

        pos = event.position()
        if self._redraw_mode:
            if event.button() == Qt.MouseButton.LeftButton:
                self._redraw_points.append(self._canvas_to_img(pos))
                self.update()
            elif event.button() == Qt.MouseButton.RightButton:
                self.finish_redraw()
            return

        # 0. Check draggable corner vertices of Gate Polygons (A, B, C, D)
        if (
            not self._zones_locked
            and event.button() == Qt.MouseButton.LeftButton
            and self._show_gates
            and self._gate_polygons
        ):
            for gid in INTERSECTION_GATES:
                poly = self._gate_polygons.get(gid)
                if not poly:
                    continue
                for v_idx, (px, py) in enumerate(poly):
                    vp = self._img_to_canvas(px, py)
                    if math.hypot(pos.x() - vp.x(), pos.y() - vp.y()) <= 10.0:
                        self._dragging_gate_vertex = (gid, v_idx)
                        return

        # 1. Check draggable control handles of currently selected arrow
        if (
            not self._zones_locked
            and event.button() == Qt.MouseButton.LeftButton
            and 0 <= self._selected_idx < len(self._arrows)
        ):
            sel_arrow = self._arrows[self._selected_idx]
            c_pts = [self._img_to_canvas(px, py) for px, py in sel_arrow.points]
            for h_idx in self._handle_indices(len(c_pts)):
                hp = c_pts[h_idx]
                if math.hypot(pos.x() - hp.x(), pos.y() - hp.y()) <= 10.0:
                    self._dragging_handle = h_idx
                    return

        # 2. Hit-test arrow badges & polylines
        hit_idx = self._hit_test_arrow(pos)
        if hit_idx >= 0:
            if (
                event.button() == Qt.MouseButton.LeftButton
                and self._swap_mode
                and 0 <= self._selected_idx < len(self._arrows)
                and hit_idx != self._selected_idx
            ):
                a1 = self._arrows[self._selected_idx]
                a2 = self._arrows[hit_idx]
                a1.direction_id, a2.direction_id = a2.direction_id, a1.direction_id
                a1.manual_verified = True
                a2.manual_verified = True
                self._selected_idx = hit_idx
                self.selection_changed.emit(hit_idx)
                self.arrows_modified.emit()
                self.update()
                return

            self._selected_idx = hit_idx
            self._row_highlight_active = False
            self.selection_changed.emit(hit_idx)
            self.update()

            if event.button() == Qt.MouseButton.RightButton:
                self._show_context_menu(event.globalPosition().toPoint(), hit_idx)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging_gate_vertex is not None:
            gid, v_idx = self._dragging_gate_vertex
            poly = self._gate_polygons.get(gid)
            if poly is not None and 0 <= v_idx < len(poly):
                ix, iy = self._canvas_to_img(event.position())
                poly[v_idx] = (
                    max(0.0, min(float(self._img_w), ix)),
                    max(0.0, min(float(self._img_h), iy)),
                )
                self.update()
            return

        if (
            self._dragging_handle is not None
            and 0 <= self._selected_idx < len(self._arrows)
        ):
            ix, iy = self._canvas_to_img(event.position())
            arrow = self._arrows[self._selected_idx]
            pts = list(arrow.points)
            n = len(pts)
            h_idx = self._dragging_handle
            old_x, old_y = pts[h_idx]
            dx = ix - old_x
            dy = iy - old_y
            # Smooth local falloff across neighboring polyline samples
            handles = self._handle_indices(n)
            pos_in_h = handles.index(h_idx)
            left_bound = handles[pos_in_h - 1] if pos_in_h > 0 else 0
            right_bound = handles[pos_in_h + 1] if pos_in_h + 1 < len(handles) else n - 1

            for k in range(left_bound, right_bound + 1):
                if k == h_idx:
                    w = 1.0
                elif k < h_idx:
                    span = max(1, h_idx - left_bound)
                    w = (k - left_bound) / span
                else:
                    span = max(1, right_bound - h_idx)
                    w = (right_bound - k) / span
                pts[k] = (pts[k][0] + dx * w, pts[k][1] + dy * w)

            arrow.points = pts
            arrow.manual_verified = True
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging_gate_vertex is not None:
            self._dragging_gate_vertex = None
            self.update()
            return
        if self._dragging_handle is not None and 0 <= self._selected_idx < len(self._arrows):
            arrow = self._arrows[self._selected_idx]
            arrow.points = resample_polyline(arrow.points, 24)
            arrow.label_pos = arrow.points[len(arrow.points) // 2]
            self._dragging_handle = None
            self.arrows_modified.emit()
            self.update()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self._redraw_mode:
            self.finish_redraw()

    def _hit_test_arrow(self, pos: QPointF) -> int:
        best_idx = -1
        best_dist = 18.0
        for idx, arrow in enumerate(self._arrows):
            if not arrow.points:
                continue
            c_pts = [self._img_to_canvas(px, py) for px, py in arrow.points]
            badge = self._badge_canvas_pos(arrow, c_pts)
            d_badge = math.hypot(pos.x() - badge.x(), pos.y() - badge.y())
            if d_badge <= 17.0:
                return idx
            for i in range(len(c_pts) - 1):
                d = _seg_dist(pos, c_pts[i], c_pts[i + 1])
                if d < best_dist:
                    best_dist = d
                    best_idx = idx
        return best_idx

    def _show_context_menu(self, global_pos, arrow_idx: int) -> None:
        menu = QMenu(self)
        id_menu = menu.addMenu("Gán nhanh ID hướng (1..12)")
        actions_map = {}
        for d_id in range(1, 13):
            act = id_menu.addAction(f"Hướng {d_id}")
            actions_map[act] = d_id

        reverse_act = menu.addAction("Đảo chiều mũi tên (Tail <-> Head)")
        redraw_act = menu.addAction("Vẽ lại đường mũi tên này")
        menu.addSeparator()
        delete_act = menu.addAction("Xóa mũi tên này (Delete)")

        chosen = menu.exec(global_pos)
        if chosen is None:
            return
        if chosen in actions_map:
            self.assign_id_to_index(arrow_idx, actions_map[chosen])
        elif chosen == reverse_act:
            arr = self._arrows[arrow_idx]
            arr.points = list(reversed(arr.points))
            arr.manual_verified = True
            self.arrows_modified.emit()
            self.update()
        elif chosen == redraw_act:
            self._selected_idx = arrow_idx
            self.start_redraw_selected()
        elif chosen == delete_act:
            self.delete_index(arrow_idx)

    def assign_id_to_index(self, arrow_idx: int, new_id: int) -> None:
        if not (0 <= arrow_idx < len(self._arrows)):
            return
        target = self._arrows[arrow_idx]
        old_id = target.direction_id
        if old_id == new_id:
            target.manual_verified = True
            self.arrows_modified.emit()
            self.update()
            return

        # Auto-swap with any existing arrow carrying new_id to preserve 1..12 uniqueness
        for other in self._arrows:
            if other is not target and other.direction_id == new_id:
                other.direction_id = old_id
                break
        target.direction_id = new_id
        target.manual_verified = True
        self.arrows_modified.emit()
        self.update()


def _seg_dist(p: QPointF, a: QPointF, b: QPointF) -> float:
    vx = b.x() - a.x()
    vy = b.y() - a.y()
    wx = p.x() - a.x()
    wy = p.y() - a.y()
    len2 = vx * vx + vy * vy
    if len2 < 1e-6:
        return math.hypot(wx, wy)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / len2))
    proj_x = a.x() + t * vx
    proj_y = a.y() + t * vy
    return math.hypot(p.x() - proj_x, p.y() - proj_y)


class ArrowEditorWidget(QWidget):
    """Full Arrow Verification & Scene Match Status panel."""

    arrows_changed = pyqtSignal(list)
    zones_changed = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._arrows: List[ArrowPolyline] = []
        self._id_buttons: Dict[int, QPushButton] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # Header status strip with Scene Match Badge
        header = QFrame()
        header.setStyleSheet(
            "QFrame { background-color: #1F2937; border-radius: 6px; padding: 4px; }"
        )
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(10, 6, 10, 6)

        self.scene_badge = QLabel("CHƯA KIỂM TRA CẢNH")
        self.scene_badge.setStyleSheet(
            "background-color: #4B5563; color: #F9FAFB; font-weight: bold; "
            "padding: 5px 12px; border-radius: 4px;"
        )
        h_layout.addWidget(self.scene_badge)

        self.scene_metrics_lbl = QLabel("Chọn Video và Ảnh hướng dẫn để xác thực camera.")
        self.scene_metrics_lbl.setStyleSheet("color: #D1D5DB; font-size: 12px;")
        h_layout.addWidget(self.scene_metrics_lbl, 1)

        self.arrow_count_lbl = QLabel("Mũi tên: 0 / 12")
        self.arrow_count_lbl.setStyleSheet("color: #FCD34D; font-weight: bold;")
        h_layout.addWidget(self.arrow_count_lbl)

        layout.addWidget(header)

        # Interactive Canvas + compact Direction Mapping Table (1..12) split view
        body_split = QSplitter(Qt.Orientation.Horizontal)

        self.canvas = _ArrowCanvas()
        self.canvas.selection_changed.connect(self._on_canvas_selection)
        self.canvas.arrows_modified.connect(self._on_arrows_modified)
        body_split.addWidget(self.canvas)

        map_panel = QWidget()
        map_panel.setMinimumWidth(300)
        map_panel.setMaximumWidth(400)
        map_layout = QVBoxLayout(map_panel)
        map_layout.setContentsMargins(4, 0, 0, 0)
        map_layout.setSpacing(5)
        map_hdr = QLabel("Bản đồ Cổng OD (1..12 -> Sheet .xls)")
        map_hdr.setStyleSheet("font-weight: bold; color: #38BDF8; font-size: 12px;")
        map_layout.addWidget(map_hdr)

        gate_ctrl = QHBoxLayout()
        gate_ctrl.setSpacing(4)
        self.chk_show_gates = QCheckBox("Hiện vùng Cổng A/B/C/D")
        self.chk_show_gates.setChecked(True)
        self.chk_show_gates.toggled.connect(self.canvas.set_show_gates)
        gate_ctrl.addWidget(self.chk_show_gates, 1)

        self.btn_auto_od = QPushButton("Tự động gán lại từ 12 mũi tên")
        self.btn_auto_od.setToolTip("Tính lại Cổng Vào / Cổng Ra (A,B,C,D) theo vị trí các vùng cổng hiện tại")
        self.btn_auto_od.setStyleSheet(
            "QPushButton { background-color: #0284C7; color: white; font-weight: bold; padding: 3px 8px; font-size: 11px; border-radius: 4px; }"
            "QPushButton:disabled { background-color: #374151; color: #9CA3AF; }"
        )
        self.btn_auto_od.clicked.connect(self._auto_reassign_od_gates)
        gate_ctrl.addWidget(self.btn_auto_od)
        map_layout.addLayout(gate_ctrl)

        self.btn_lock_zones = QPushButton("🔓 Khóa vùng (Giữ nguyên khi khớp cảnh)")
        self.btn_lock_zones.setCheckable(True)
        self.btn_lock_zones.setToolTip(
            "Khi bật, bấm '1. Kiểm tra Khớp Cảnh' sẽ KHÔNG ghi đè lại 4 vùng Cổng OD, 12 mũi tên và Decision Zone bạn đã chỉnh"
        )
        self.btn_lock_zones.setStyleSheet(
            "QPushButton { background-color: #334155; color: #E2E8F0; font-weight: bold; padding: 4px 8px; font-size: 11px; border-radius: 4px; }"
            "QPushButton:checked { background-color: #B45309; color: #FEF3C7; border: 1px solid #F59E0B; }"
        )
        self.btn_lock_zones.toggled.connect(self._on_lock_zones_toggled)
        map_layout.addWidget(self.btn_lock_zones)

        self.od_table = QTableWidget(0, 4)
        self.od_table.setHorizontalHeaderLabels(["ID", "Cổng Vào", "Cổng Ra", "Làn"])
        self.od_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.od_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.od_table.verticalHeader().setVisible(False)
        self.od_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.od_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.od_table.cellClicked.connect(self._on_od_row_clicked)
        map_layout.addWidget(self.od_table, 1)
        body_split.addWidget(map_panel)
        body_split.setStretchFactor(0, 3)
        body_split.setStretchFactor(1, 1)

        layout.addWidget(body_split, 1)

        # 1-Click ID reassignment strip + polyline tools
        tools_row = QHBoxLayout()
        tools_row.setSpacing(4)

        lbl_assign = QLabel("Gán ID (1-click):")
        lbl_assign.setStyleSheet("font-weight: bold; color: #E5E7EB;")
        tools_row.addWidget(lbl_assign)

        for d_id in range(1, 13):
            btn = QPushButton(str(d_id))
            btn.setFixedSize(30, 28)
            btn.setCheckable(True)
            btn.setToolTip(f"Gán ID {d_id} cho mũi tên đang chọn (tự hoán đổi nếu trùng)")
            btn.clicked.connect(lambda _checked, did=d_id: self._on_quick_id_clicked(did))
            self._id_buttons[d_id] = btn
            tools_row.addWidget(btn)

        tools_row.addStretch(1)

        self.btn_swap = QPushButton("Hoán đổi 2 mũi tên")
        self.btn_swap.setCheckable(True)
        self.btn_swap.toggled.connect(self.canvas.set_swap_mode)
        tools_row.addWidget(self.btn_swap)

        self.btn_reverse = QPushButton("Đảo chiều")
        self.btn_reverse.clicked.connect(self._reverse_selected)
        tools_row.addWidget(self.btn_reverse)

        self.btn_redraw = QPushButton("Vẽ lại mũi tên")
        self.btn_redraw.setCheckable(True)
        self.btn_redraw.clicked.connect(self._toggle_redraw)
        tools_row.addWidget(self.btn_redraw)

        self.btn_add = QPushButton("+ Thêm mũi tên")
        self.btn_add.setCheckable(True)
        self.btn_add.setToolTip("Vẽ thêm mũi tên mới từ đuôi tới đầu (tự gán ID còn thiếu)")
        self.btn_add.clicked.connect(self._toggle_add_new)
        tools_row.addWidget(self.btn_add)

        self.btn_draw_dz = QPushButton("Vẽ Decision Zone")
        self.btn_draw_dz.setCheckable(True)
        self.btn_draw_dz.setToolTip(
            "Vẽ vạch (2 điểm) hoặc vùng (3+ điểm) Decision Zone SAU điểm tách của mũi tên đang chọn"
        )
        self.btn_draw_dz.setStyleSheet("background-color: #0F766E; color: #FFFFFF;")
        self.btn_draw_dz.clicked.connect(self._toggle_draw_decision_zone)
        tools_row.addWidget(self.btn_draw_dz)

        self.btn_clear_dz = QPushButton("Xóa DZ")
        self.btn_clear_dz.setToolTip("Xóa Decision Zone của mũi tên đang chọn (dùng fallback tự động)")
        self.btn_clear_dz.clicked.connect(self._clear_selected_decision_zone)
        tools_row.addWidget(self.btn_clear_dz)

        self.btn_delete = QPushButton("Xóa mũi tên")
        self.btn_delete.setStyleSheet("background-color: #991B1B; color: #FFFFFF;")
        self.btn_delete.setToolTip("Xóa mũi tên đang chọn (phím tắt: Delete)")
        self.btn_delete.clicked.connect(self._delete_selected)
        tools_row.addWidget(self.btn_delete)

        layout.addLayout(tools_row)

        hint = QLabel(
            "Mẹo: Click mũi tên -> bấm 1..12 để đổi ID • Bấm Delete hoặc nút 'Xóa mũi tên' để xóa đường thừa • "
            "Bấm '+ Thêm mũi tên' để vẽ bổ sung (Double-click hoặc Chuột phải để chốt)."
        )
        hint.setStyleSheet("color: #9CA3AF; font-size: 11px;")
        layout.addWidget(hint)

    def set_scene_validation_result(self, result: Optional[SceneValidationResult]) -> None:
        if result is None:
            self.scene_badge.setText("CHƯA KIỂM TRA CẢNH")
            self.scene_badge.setStyleSheet(
                "background-color: #4B5563; color: #F9FAFB; font-weight: bold; "
                "padding: 5px 12px; border-radius: 4px;"
            )
            self.scene_metrics_lbl.setText("Chưa chạy xác thực ORB + RANSAC.")
            return

        if result.is_valid:
            self.scene_badge.setText("MATCHED")
            self.scene_badge.setStyleSheet(
                "background-color: #16A34A; color: #FFFFFF; font-weight: bold; "
                "padding: 5px 12px; border-radius: 4px;"
            )
            worst = result.worst_frame
            if worst is not None:
                self.scene_metrics_lbl.setText(
                    f"Score: {result.match_score:.2f} | Min Inliers: {result.min_inliers} | "
                    f"Inlier Ratio: {result.min_inlier_ratio:.1%} | NCC: {worst.ncc_score:.2f}"
                )
            else:
                self.scene_metrics_lbl.setText(f"Score: {result.match_score:.2f}")
        else:
            self.scene_badge.setText("MISMATCH - BLOCKED")
            self.scene_badge.setStyleSheet(
                "background-color: #DC2626; color: #FFFFFF; font-weight: bold; "
                "padding: 5px 12px; border-radius: 4px;"
            )
            worst = result.worst_frame
            if worst is not None:
                self.scene_metrics_lbl.setText(
                    f"CHẶN XỬ LÝ: Inliers={worst.num_inliers}, Ratio={worst.inlier_ratio:.1%}, "
                    f"Lý do: {worst.failure_reason}"
                )
            else:
                self.scene_metrics_lbl.setText("Cảnh không khớp! Đã khóa xử lý và xuất Excel.")

    def set_data(
        self,
        ref_image_bgr: Optional[np.ndarray],
        arrows: List[ArrowPolyline],
        gate_polygons: Optional[Dict[str, List[Tuple[float, float]]]] = None,
        preserve_existing_gates: bool = False,
    ) -> None:
        self._arrows = arrows
        self.canvas.set_image_and_arrows(
            ref_image_bgr,
            self._arrows,
            gate_polygons=gate_polygons,
            preserve_existing_gates=preserve_existing_gates,
        )
        if arrows:
            h, w = ref_image_bgr.shape[:2] if ref_image_bgr is not None else (720, 1280)
            infer_arrow_od_metadata(
                self._arrows, w, h, overwrite=False, gate_polygons=self.canvas.gate_polygons()
            )
        self._refresh_od_table()
        self._update_arrow_summary()

    def is_zones_locked(self) -> bool:
        return bool(self.btn_lock_zones.isChecked())

    def set_zones_locked(self, locked: bool) -> None:
        self.btn_lock_zones.setChecked(bool(locked))

    def gate_polygons(self) -> Dict[str, List[Tuple[float, float]]]:
        return self.canvas.gate_polygons()

    def gate_polygons_ref_size(self) -> Tuple[int, int]:
        return self.canvas.gate_polygons_ref_size()

    def _on_lock_zones_toggled(self, locked: bool) -> None:
        self.canvas.set_zones_locked(locked)
        self.btn_lock_zones.setText(
            "🔒 Đã khóa vùng (AI không ghi đè khi khớp cảnh)"
            if locked
            else "🔓 Khóa vùng (Giữ nguyên khi khớp cảnh)"
        )
        for btn in (
            self.btn_auto_od,
            self.btn_swap,
            self.btn_reverse,
            self.btn_redraw,
            self.btn_add,
            self.btn_draw_dz,
            self.btn_clear_dz,
            self.btn_delete,
        ):
            btn.setEnabled(not locked)
        self.zones_changed.emit()

    def _auto_reassign_od_gates(self) -> None:
        if not self._arrows:
            return
        w = max(1, self.canvas._img_w)
        h = max(1, self.canvas._img_h)
        infer_arrow_od_metadata(
            self._arrows, w, h, overwrite=True, gate_polygons=self.canvas.gate_polygons()
        )
        self._refresh_od_table()
        self.canvas.update()
        self.arrows_changed.emit(self._arrows)

    def _on_od_row_clicked(self, row: int, _col: int) -> None:
        id_item = self.od_table.item(row, 0)
        if id_item is None:
            return
        try:
            did = int(id_item.text())
        except ValueError:
            return
        self.canvas.set_row_highlight_direction(did)

    def _refresh_od_table(self) -> None:
        ordered = sorted(self._arrows, key=lambda a: a.direction_id)
        self.od_table.setRowCount(len(ordered))
        for r, arr in enumerate(ordered):
            id_item = QTableWidgetItem(str(arr.direction_id))
            id_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.od_table.setItem(r, 0, id_item)

            cb_origin = QComboBox()
            for gid in INTERSECTION_GATES:
                cb_origin.addItem(GATE_LABELS_VI[gid], gid)
            cur_o = normalize_gate_id(arr.origin_gate) or "A"
            o_idx = cb_origin.findData(cur_o)
            if o_idx >= 0:
                cb_origin.setCurrentIndex(o_idx)
            cb_origin.currentIndexChanged.connect(
                lambda idx, a=arr, cb=cb_origin: self._on_od_field_changed(a, "origin_gate", str(cb.itemData(idx)))
            )
            self.od_table.setCellWidget(r, 1, cb_origin)

            cb_exit = QComboBox()
            for gid in INTERSECTION_GATES:
                cb_exit.addItem(GATE_LABELS_VI[gid], gid)
            cur_x = normalize_gate_id(arr.exit_gate) or "B"
            x_idx = cb_exit.findData(cur_x)
            if x_idx >= 0:
                cb_exit.setCurrentIndex(x_idx)
            cb_exit.currentIndexChanged.connect(
                lambda idx, a=arr, cb=cb_exit: self._on_od_field_changed(a, "exit_gate", str(cb.itemData(idx)))
            )
            self.od_table.setCellWidget(r, 2, cb_exit)

            cb_lane = QComboBox()
            for lp in LANE_POSITIONS:
                cb_lane.addItem(LANE_LABELS_VI.get(lp, lp), lp)
            l_idx = cb_lane.findData(arr.lane_position)
            if l_idx >= 0:
                cb_lane.setCurrentIndex(l_idx)
            cb_lane.currentIndexChanged.connect(
                lambda idx, a=arr, cb=cb_lane: self._on_od_field_changed(a, "lane_position", str(cb.itemData(idx)))
            )
            self.od_table.setCellWidget(r, 3, cb_lane)

    def _on_od_field_changed(self, arrow: ArrowPolyline, attr: str, value: str) -> None:
        setattr(arrow, attr, value)
        arrow.manual_verified = True
        self.canvas.set_row_highlight_direction(arrow.direction_id)
        self.arrows_changed.emit(self._arrows)

    def get_arrows(self) -> List[ArrowPolyline]:
        return list(self._arrows)

    def _on_canvas_selection(self, idx: int) -> None:
        selected_id = (
            self._arrows[idx].direction_id if 0 <= idx < len(self._arrows) else -1
        )
        for did, btn in self._id_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(did == selected_id)
            btn.blockSignals(False)

    def _on_quick_id_clicked(self, new_id: int) -> None:
        idx = self.canvas.selected_index()
        if idx >= 0:
            self.canvas.assign_id_to_index(idx, new_id)
            self._on_canvas_selection(idx)

    def _reverse_selected(self) -> None:
        idx = self.canvas.selected_index()
        if 0 <= idx < len(self._arrows):
            arr = self._arrows[idx]
            arr.points = list(reversed(arr.points))
            arr.manual_verified = True
            self.canvas.update()
            self._on_arrows_modified()

    def _delete_selected(self) -> None:
        self.canvas.delete_selected()

    def _toggle_redraw(self, checked: bool) -> None:
        if checked:
            if self.btn_add.isChecked():
                self.btn_add.blockSignals(True)
                self.btn_add.setChecked(False)
                self.btn_add.setText("+ Thêm mũi tên")
                self.btn_add.blockSignals(False)
            started = self.canvas.start_redraw_selected()
            if not started:
                self.btn_redraw.setChecked(False)
            else:
                self.btn_redraw.setText("Hoàn tất vẽ (Click phải / Double-click)")
        else:
            self.canvas.finish_redraw()
            self.btn_redraw.setText("Vẽ lại mũi tên")

    def _toggle_add_new(self, checked: bool) -> None:
        if checked:
            if self.btn_redraw.isChecked():
                self.btn_redraw.blockSignals(True)
                self.btn_redraw.setChecked(False)
                self.btn_redraw.setText("Vẽ lại mũi tên")
                self.btn_redraw.blockSignals(False)
            started = self.canvas.start_add_new_arrow()
            if not started:
                self.btn_add.setChecked(False)
            else:
                self.btn_add.setText("Đang thêm (Click phải / Double-click)")
        else:
            self.canvas.finish_redraw()
            self.btn_add.setText("+ Thêm mũi tên")

    def _toggle_draw_decision_zone(self, checked: bool) -> None:
        if checked:
            for b, txt in ((self.btn_redraw, "Vẽ lại mũi tên"), (self.btn_add, "+ Thêm mũi tên")):
                if b.isChecked():
                    b.blockSignals(True)
                    b.setChecked(False)
                    b.setText(txt)
                    b.blockSignals(False)
            started = self.canvas.start_draw_decision_zone()
            if not started:
                self.btn_draw_dz.setChecked(False)
            else:
                self.btn_draw_dz.setText("Đang vẽ DZ (Click phải để chốt)")
        else:
            self.canvas.finish_redraw()
            self.btn_draw_dz.setText("Vẽ Decision Zone")

    def _clear_selected_decision_zone(self) -> None:
        self.canvas.clear_selected_decision_zone()

    def _on_arrows_modified(self) -> None:
        if self.btn_redraw.isChecked():
            self.btn_redraw.blockSignals(True)
            self.btn_redraw.setChecked(False)
            self.btn_redraw.setText("Vẽ lại mũi tên")
            self.btn_redraw.blockSignals(False)
        if self.btn_add.isChecked():
            self.btn_add.blockSignals(True)
            self.btn_add.setChecked(False)
            self.btn_add.setText("+ Thêm mũi tên")
            self.btn_add.blockSignals(False)
        if hasattr(self, "btn_draw_dz") and self.btn_draw_dz.isChecked():
            self.btn_draw_dz.blockSignals(True)
            self.btn_draw_dz.setChecked(False)
            self.btn_draw_dz.setText("Vẽ Decision Zone")
            self.btn_draw_dz.blockSignals(False)
        self._on_canvas_selection(self.canvas.selected_index())
        if self._arrows:
            infer_arrow_od_metadata(self._arrows, overwrite=False)
        self._refresh_od_table()
        self._update_arrow_summary()
        self.arrows_changed.emit(self._arrows)

    def _update_arrow_summary(self) -> None:
        count = len(self._arrows)
        ids = sorted(a.direction_id for a in self._arrows if 1 <= a.direction_id <= 12)
        color = "#4ADE80" if len(ids) == 12 else "#FBBF24"
        self.arrow_count_lbl.setStyleSheet(f"color: {color}; font-weight: bold;")
        self.arrow_count_lbl.setText(f"Mũi tên: {count} / 12 (IDs hợp lệ: {len(set(ids))})")