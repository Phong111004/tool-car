"""High-DPI Crisp Live Video Preview Widget with Vector QPainter Overlays."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

from PyQt6.QtCore import QPointF, QRectF, Qt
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
from PyQt6.QtWidgets import QWidget

from core.detector_tracker import PreviewBoxOverlay
from core.models import ArrowPolyline

COLOR_VALID_Q = QColor("#22C55E")
COLOR_COUNTED_Q = QColor("#94A3B8")  # Light blue-gray for already-counted vehicles still in frame
COLOR_EXCLUDED_Q = QColor("#EF4444")
COLOR_UNIDENTIFIED_Q = QColor("#F59E0B")
COLOR_ARROW_Q = QColor(0, 235, 255, 110)  # Subtle semi-transparent cyan-yellow overlay


class LiveVideoOverlayWidget(QWidget):
    """Renders native-resolution CCTV frames with SmoothPixmapTransform and vector QPainter overlays."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(640, 320)
        self._pixmap: Optional[QPixmap] = None
        self._frame_size: Tuple[int, int] = (1280, 720)
        self._arrows: List[ArrowPolyline] = []
        self._boxes: List[PreviewBoxOverlay] = []
        self._placeholder = "Chế độ xem trước AI (Vector Live Overlay 12 hướng) sẽ hiển thị tại đây khi xử lý video."

    def set_arrows(self, arrows: List[ArrowPolyline]) -> None:
        self._arrows = list(arrows)
        self.update()

    def clear_frame(self) -> None:
        self._pixmap = None
        self._boxes = []
        self.update()

    def update_frame(
        self,
        qimg: QImage,
        boxes: List[PreviewBoxOverlay],
        frame_size: Tuple[int, int],
    ) -> None:
        self._pixmap = QPixmap.fromImage(qimg)
        self._boxes = boxes
        self._frame_size = (max(1, frame_size[0]), max(1, frame_size[1]))
        self.update()

    def _compute_display_rect(self) -> QRectF:
        if self._pixmap is None or self._pixmap.isNull():
            return QRectF(self.rect())
        pw = max(1.0, float(self._pixmap.width()))
        ph = max(1.0, float(self._pixmap.height()))
        avail_w = max(1.0, float(self.width() - 4))
        avail_h = max(1.0, float(self.height() - 4))
        scale = min(avail_w / pw, avail_h / ph)
        dw = pw * scale
        dh = ph * scale
        ox = (self.width() - dw) * 0.5
        oy = (self.height() - dh) * 0.5
        return QRectF(ox, oy, dw, dh)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        painter.fillRect(self.rect(), QColor("#0F172A"))
        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor("#94A3B8"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._placeholder)
            return

        rect = self._compute_display_rect()
        painter.drawPixmap(rect, self._pixmap, QRectF(self._pixmap.rect()))

        fw, fh = self._frame_size
        sx = rect.width() / fw
        sy = rect.height() / fh

        # 1. Draw subtle semi-transparent 12 calibrated direction polylines (vector anti-aliased)
        if self._arrows:
            arrow_pen = QPen(COLOR_ARROW_Q, 2.4)
            arrow_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            arrow_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            badge_font = QFont("Segoe UI", 8, QFont.Weight.Bold)
            painter.setFont(badge_font)

            for arrow in self._arrows:
                pts = arrow.scaled_points(fw, fh)
                if len(pts) < 2:
                    continue
                c_pts = [
                    QPointF(rect.left() + float(px) * sx, rect.top() + float(py) * sy)
                    for px, py in pts
                ]
                path = QPainterPath(c_pts[0])
                for cp in c_pts[1:]:
                    path.lineTo(cp)
                painter.setPen(arrow_pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(path)

                # Vector arrowhead
                p_prev, p_tip = c_pts[-2], c_pts[-1]
                dx, dy = p_tip.x() - p_prev.x(), p_tip.y() - p_prev.y()
                norm = math.hypot(dx, dy)
                if norm > 1e-3:
                    ux, uy = dx / norm, dy / norm
                    px_n, py_n = -uy, ux
                    b1 = QPointF(p_tip.x() - ux * 9.5 + px_n * 4.5, p_tip.y() - uy * 9.5 + py_n * 4.5)
                    b2 = QPointF(p_tip.x() - ux * 9.5 - px_n * 4.5, p_tip.y() - uy * 9.5 - py_n * 4.5)
                    tri = QPainterPath(p_tip)
                    tri.lineTo(b1)
                    tri.lineTo(b2)
                    tri.closeSubpath()
                    painter.setBrush(COLOR_ARROW_Q)
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.drawPath(tri)

                # Subtle direction ID pill
                mid = c_pts[len(c_pts) // 2]
                painter.setBrush(QColor(15, 23, 42, 165))
                painter.setPen(QPen(QColor(0, 235, 255, 160), 1.0))
                painter.drawEllipse(mid, 10.0, 10.0)
                painter.setPen(QColor(224, 242, 254, 215))
                painter.drawText(
                    QRectF(mid.x() - 10, mid.y() - 10, 20, 20),
                    Qt.AlignmentFlag.AlignCenter,
                    str(arrow.direction_id),
                )

        # 2. Draw crisp vector per-vehicle bounding boxes, labels & 'X' marks
        label_font = QFont("Segoe UI", 9, QFont.Weight.Bold)
        painter.setFont(label_font)
        fm = QFontMetrics(label_font)

        for box in self._boxes:
            x1, y1, x2, y2 = box.bbox
            rx1 = rect.left() + x1 * sx
            ry1 = rect.top() + y1 * sy
            rx2 = rect.left() + x2 * sx
            ry2 = rect.top() + y2 * sy
            box_rect = QRectF(rx1, ry1, max(2.0, rx2 - rx1), max(2.0, ry2 - ry1))

            if box.group == "valid":
                col = COLOR_VALID_Q
            elif box.group == "counted":
                col = COLOR_COUNTED_Q
            elif box.group == "excluded":
                col = COLOR_EXCLUDED_Q
            else:
                col = COLOR_UNIDENTIFIED_Q

            painter.setPen(QPen(col, 2.2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(box_rect)

            if box.group == "excluded":
                painter.drawLine(box_rect.topLeft(), box_rect.bottomRight())
                painter.drawLine(box_rect.topRight(), box_rect.bottomLeft())

            if box.wheel_pt is not None:
                wx = rect.left() + box.wheel_pt[0] * sx
                wy = rect.top() + box.wheel_pt[1] * sy
                painter.setBrush(QColor("#FFFFFF"))
                painter.setPen(QPen(col, 1.2))
                painter.drawEllipse(QPointF(wx, wy), 3.0, 3.0)

            if box.label:
                tw = fm.horizontalAdvance(box.label) + 10
                th = fm.height() + 4
                ty = max(rect.top(), ry1 - th)
                tag_rect = QRectF(rx1, ty, tw, th)
                painter.setBrush(col)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawRoundedRect(tag_rect, 3.0, 3.0)
                painter.setPen(QColor("#FFFFFF"))
                painter.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, box.label)
