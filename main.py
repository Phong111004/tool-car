"""KTRI Traffic Counter AI - Main PyQt6 Desktop Application.

Orchestrates:
  1. Input Selection (Video, KTRI Reference Image, Legacy .xls Template, Output .xls)
  2. Automatic Scene Match Safety Gate (ORB + RANSAC Homography + Hard Stop Dialog)
  3. 12-Arrow & 1..12 Red ID Extraction + Interactive Verification Editor
  4. Background QThread AI Processing (YOLOv8/v11 + BoT-SORT + Burned-in Clock OCR)
  5. Keyboard-Driven Human-in-the-Loop Suspect Review Gallery
  6. Protected Legacy .xls Export via win32com.client (pywin32)
"""

from __future__ import annotations

from datetime import datetime
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Dict, List, Optional, Set, Tuple

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QPalette, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.arrow_extractor import (
    ArrowExtractor,
    load_arrow_preset,
    load_arrow_preset_with_gates,
    save_arrow_preset,
)
from core.classifier import TwoStageVehicleClassifier, export_dataset_crops
from core.dataset_collector import DatasetCollector
from core.detector_tracker import (
    ProgressSnapshot,
    TrafficDetectorTracker,
    export_tensorrt_engine,
    export_unidentified_report,
    parse_hhmmss,
    scan_video_time_slots,
)
from core.excel_exporter import ExcelCOMExporter, ExportReport
from core.models import (
    ArrowPolyline,
    SCENE_MISMATCH_MESSAGE,
    SceneValidationResult,
    TimeSlotStats,
    VEHICLE_CLASSES,
    VehicleCountEvent,
    VideoTimeSlot,
    aggregate_counts,
    load_image_unicode,
)
from core.ocr_clock import ClockOCRReader
from core.round2_verifier import DEFAULT_GEMINI_API_KEY, DEFAULT_ROUND2_MODEL
from core.scene_validator import SceneValidator
from core.session_manager import (
    SessionManager,
    SessionState,
    event_dedup_key,
    get_app_dir,
    get_crops_dir,
    get_presets_dir,
    make_video_cache_key,
    replace_video_slot_events,
    sanitize_session_paths,
)
from ui.arrow_editor import ArrowEditorWidget, bgr_to_qpixmap
from ui.live_preview import LiveVideoOverlayWidget
from ui.review_dialog import LocalClassifierTrainWorker, ReviewDialog


# ---------------------------------------------------------------------------
# Background QThread Workers (keep GUI responsive at all times)
# ---------------------------------------------------------------------------

class SceneValidationWorker(QThread):
    finished_validation = pyqtSignal(object)  # SceneValidationResult
    failed = pyqtSignal(str)

    def __init__(self, ref_path: str, video_path: str) -> None:
        super().__init__()
        self.ref_path = ref_path
        self.video_path = video_path

    def run(self) -> None:
        try:
            validator = SceneValidator()
            result = validator.validate(self.ref_path, self.video_path, extra_samples=2)
            self.finished_validation.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class ArrowExtractionWorker(QThread):
    finished_extraction = pyqtSignal(object, object)  # ref_bgr, List[ArrowPolyline]
    failed = pyqtSignal(str)

    def __init__(self, ref_path: str) -> None:
        super().__init__()
        self.ref_path = ref_path

    def run(self) -> None:
        try:
            ref_bgr = load_image_unicode(self.ref_path)
            if ref_bgr is None:
                raise RuntimeError(f"Không thể đọc ảnh hướng dẫn: {self.ref_path}")
            extractor = ArrowExtractor()
            arrows = extractor.extract(ref_bgr)
            self.finished_extraction.emit(ref_bgr, arrows)
        except Exception as exc:
            self.failed.emit(str(exc))


def _bgr_to_qimage(bgr) -> QImage:
    import cv2

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()


class TimeSlotScanWorker(QThread):
    scan_progress = pyqtSignal(int, int)  # current_sample, total_samples
    finished_scan = pyqtSignal(str, object)  # video_path, List[VideoTimeSlot]
    failed = pyqtSignal(str)

    def __init__(self, video_path: str, sample_interval_sec: float = 30.0) -> None:
        super().__init__()
        self.video_path = video_path
        self.sample_interval_sec = sample_interval_sec
        self._cancelled = False

    def request_cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            slots = scan_video_time_slots(
                video_path=self.video_path,
                sample_interval_sec=self.sample_interval_sec,
                progress_cb=lambda cur, tot: self.scan_progress.emit(cur, tot),
                is_cancelled_cb=lambda: self._cancelled,
            )
            self.finished_scan.emit(self.video_path, slots)
        except Exception as exc:
            self.failed.emit(str(exc))


class TensorRTExportWorker(QThread):
    finished_export = pyqtSignal(str)  # exported .engine path
    failed = pyqtSignal(str)

    def __init__(self, model_path: str, imgsz: int = 1280) -> None:
        super().__init__()
        self.model_path = model_path
        self.imgsz = imgsz

    def run(self) -> None:
        try:
            out_path = export_tensorrt_engine(self.model_path, imgsz=self.imgsz)
            self.finished_export.emit(out_path)
        except Exception as exc:
            self.failed.emit(str(exc))


class ProcessingWorker(QThread):
    progress_updated = pyqtSignal(object)  # ProgressSnapshot (without heavy ndarray)
    preview_image_ready = pyqtSignal(object, object, object)  # (QImage, boxes, frame_size)
    finished_processing = pyqtSignal(object, object, float, bool, float)  # events, slot_stats, avg_fps, was_cancelled, final_pct
    failed = pyqtSignal(str)

    def __init__(
        self,
        video_path: str,
        arrows: List[ArrowPolyline],
        crops_dir: str,
        model_path: str,
        device: str,
        frame_stride: int,
        suspect_conf: float,
        enhance_preview: bool = False,
        turbo_mode: bool = False,
        start_frame: Optional[int] = None,
        end_frame: Optional[int] = None,
        target_start_hms: Optional[Tuple[int, int, int]] = None,
        target_end_hms: Optional[Tuple[int, int, int]] = None,
        custom_gate_polygons: Optional[Dict[str, List[Tuple[float, float]]]] = None,
        custom_gate_ref_size: Optional[Tuple[int, int]] = None,
    ) -> None:
        super().__init__()
        self.video_path = video_path
        self.arrows = arrows
        self.crops_dir = crops_dir
        self.model_path = model_path
        self.device = device
        self.frame_stride = frame_stride
        self.suspect_conf = suspect_conf
        self.enhance_preview = bool(enhance_preview)
        self.turbo_mode = bool(turbo_mode)
        self.start_frame = start_frame
        self.end_frame = end_frame
        self.target_start_hms = target_start_hms
        self.target_end_hms = target_end_hms
        self.custom_gate_polygons = custom_gate_polygons
        self.custom_gate_ref_size = custom_gate_ref_size
        self._tracker: Optional[TrafficDetectorTracker] = None
        self._cancelled = False
        self._preview_lock = threading.Lock()
        self._ui_painting = False

    def request_cancel(self) -> None:
        self._cancelled = True

    def set_enhance_preview(self, enabled: bool) -> None:
        self.enhance_preview = bool(enabled)
        if self._tracker is not None:
            self._tracker.enhance_preview = bool(enabled)

    def set_turbo_mode(self, enabled: bool) -> None:
        self.turbo_mode = bool(enabled)
        if self._tracker is not None:
            self._tracker.turbo_mode = bool(enabled)

    def mark_preview_done(self) -> None:
        with self._preview_lock:
            self._ui_painting = False

    def _handle_progress(self, snap: ProgressSnapshot) -> None:
        if snap.preview_bgr is not None:
            should_emit = False
            with self._preview_lock:
                if not self._ui_painting:
                    self._ui_painting = True
                    should_emit = True
            if should_emit:
                qimg = _bgr_to_qimage(snap.preview_bgr)
                boxes = list(snap.preview_boxes)
                frame_size = snap.preview_frame_size
                snap.preview_bgr = None
                self.preview_image_ready.emit(qimg, boxes, frame_size)
            else:
                # Frame-drop protection: skip stale preview if GUI is still painting previous frame
                snap.preview_bgr = None
        self.progress_updated.emit(snap)

    def run(self) -> None:
        try:
            tracker = TrafficDetectorTracker(
                model_path=self.model_path,
                device=self.device,
                suspect_conf_threshold=self.suspect_conf,
                frame_stride=self.frame_stride,
                enhance_preview=self.enhance_preview,
                turbo_mode=self.turbo_mode,
            )
            self._tracker = tracker
            # Keep EasyOCR strictly on CPU to preserve 4GB RTX 3050 VRAM for YOLO
            clock_reader = ClockOCRReader(gpu=False)
            events = tracker.process_video(
                video_path=self.video_path,
                arrows=self.arrows,
                crops_dir=self.crops_dir,
                clock_reader=clock_reader,
                progress_cb=self._handle_progress,
                is_cancelled_cb=lambda: self._cancelled,
                start_frame=self.start_frame,
                end_frame=self.end_frame,
                target_start_hms=self.target_start_hms,
                target_end_hms=self.target_end_hms,
                custom_gate_polygons=self.custom_gate_polygons,
                custom_gate_ref_size=self.custom_gate_ref_size,
            )
            self.finished_processing.emit(
                events,
                dict(tracker.last_slot_stats),
                float(tracker.last_avg_fps),
                bool(tracker.last_was_cancelled),
                float(tracker.last_progress_pct),
            )
        except Exception as exc:
            self.failed.emit(str(exc))


class ExcelExportWorker(QThread):
    finished_export = pyqtSignal(object)  # ExportReport
    failed = pyqtSignal(str)

    def __init__(
        self,
        template_path: str,
        output_path: str,
        events: List[VehicleCountEvent],
        observed_buckets: Optional[Set[str]],
        zero_fill_unobserved: bool,
    ) -> None:
        super().__init__()
        self.template_path = template_path
        self.output_path = output_path
        self.events = events
        self.observed_buckets = observed_buckets
        self.zero_fill_unobserved = zero_fill_unobserved

    def run(self) -> None:
        try:
            exporter = ExcelCOMExporter()
            report = exporter.export(
                template_path=self.template_path,
                output_path=self.output_path,
                events=self.events,
                observed_buckets=self.observed_buckets,
                zero_fill_unobserved=self.zero_fill_unobserved,
            )
            self.finished_export.emit(report)
        except Exception as exc:
            self.failed.emit(str(exc))


# ---------------------------------------------------------------------------
# Critical Hard-Stop Dialog with Side-by-Side Comparison
# ---------------------------------------------------------------------------

class SceneMismatchDialog(QDialog):
    """Critical error popup showing Reference Image vs Video Frame side by side."""

    def __init__(
        self,
        result: SceneValidationResult,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("CẢNH BÁO AN TOÀN - KHÔNG KHỚP KHUNG ĐƯỜNG / CAMERA")
        self.setModal(True)
        self.resize(980, 620)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        banner = QLabel(SCENE_MISMATCH_MESSAGE)
        banner.setWordWrap(True)
        banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        banner.setStyleSheet(
            "background-color: #991B1B; color: #FFFFFF; font-size: 15px; "
            "font-weight: bold; padding: 14px; border-radius: 6px; border: 2px solid #EF4444;"
        )
        layout.addWidget(banner)

        compare_row = QHBoxLayout()
        compare_row.setSpacing(12)

        # Left: Reference image
        ref_box = QGroupBox("Ảnh hướng dẫn (Reference Image)")
        ref_layout = QVBoxLayout(ref_box)
        ref_lbl = QLabel()
        ref_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ref_lbl.setMinimumSize(420, 290)
        if result.reference_bgr is not None:
            pix_ref = bgr_to_qpixmap(result.reference_bgr).scaled(
                440,
                300,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            ref_lbl.setPixmap(pix_ref)
        else:
            ref_lbl.setText("Không có ảnh hướng dẫn")
        ref_layout.addWidget(ref_lbl)
        compare_row.addWidget(ref_box)

        # Right: Failing video frame
        worst = result.worst_frame
        frm_title = (
            f"Video Frame #{worst.frame_index} ({worst.timestamp_sec:.1f}s)"
            if worst is not None
            else "Video Frame 1"
        )
        frm_box = QGroupBox(frm_title)
        frm_layout = QVBoxLayout(frm_box)
        frm_lbl = QLabel()
        frm_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        frm_lbl.setMinimumSize(420, 290)
        if worst is not None and worst.frame_bgr is not None:
            pix_frm = bgr_to_qpixmap(worst.frame_bgr).scaled(
                440,
                300,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            frm_lbl.setPixmap(pix_frm)
        else:
            frm_lbl.setText("Không trích xuất được khung hình video")
        frm_layout.addWidget(frm_lbl)
        compare_row.addWidget(frm_box)

        layout.addLayout(compare_row, 1)

        # Diagnostic details
        diag = QPlainTextEdit()
        diag.setReadOnly(True)
        diag.setMaximumHeight(130)
        lines = [result.error_message, "", "--- Chi tiết từng khung kiểm tra ---"]
        for d in result.frame_details:
            status = "PASS" if d.passed else "FAIL"
            lines.append(
                f"[{status}] Frame #{d.frame_index} ({d.timestamp_sec:.1f}s): "
                f"inliers={d.num_inliers}/{d.num_good_matches} ({d.inlier_ratio:.1%}), "
                f"reproj={d.reproj_error:.2f}px, NCC={d.ncc_score:.2f}, SSIM={d.ssim_score:.2f}"
                + (f" -> {d.failure_reason}" if d.failure_reason else "")
            )
        diag.setPlainText("\n".join(lines))
        layout.addWidget(diag)

        btn_ok = QPushButton("Đã hiểu — Dừng và Chọn lại Video / Ảnh đúng")
        btn_ok.setMinimumHeight(38)
        btn_ok.setStyleSheet(
            "background-color: #DC2626; color: white; font-weight: bold; border-radius: 4px;"
        )
        btn_ok.clicked.connect(self.accept)
        layout.addWidget(btn_ok)


# ---------------------------------------------------------------------------
# Main Application Window
# ---------------------------------------------------------------------------

class KtriMainWindow(QMainWindow):
    """Main desktop GUI for KTRI Traffic Counter AI."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("KTRI Traffic Counter AI — 12-Direction Survey Workstation")
        self.resize(1380, 860)

        self._validated_pair: Optional[Tuple[str, str]] = None
        self._scene_result: Optional[SceneValidationResult] = None
        self._arrows: List[ArrowPolyline] = []
        self._events: List[VehicleCountEvent] = []
        self.unidentified_items: List[VehicleCountEvent] = []
        self._slot_stats: Dict[str, TimeSlotStats] = {}
        self._observed_buckets: Set[str] = set()
        self._all_unidentified: List[VehicleCountEvent] = []
        self._current_unidentified: List[VehicleCountEvent] = []
        self._preserved_other_events: List[VehicleCountEvent] = []
        self._preserved_other_slot_stats: Dict[str, TimeSlotStats] = {}
        self._video_slots_cache: Dict[str, List[VideoTimeSlot]] = {}
        self._current_video_slots: List[VideoTimeSlot] = []
        self._active_run_slot_label: Optional[str] = None
        self._active_run_video_path: str = ""
        self._session_mgr = SessionManager()
        self._crops_dir: str = str(get_crops_dir())
        self._dataset_collector = DatasetCollector()
        self._gemini_api_key: str = DEFAULT_GEMINI_API_KEY
        self._round2_model: str = DEFAULT_ROUND2_MODEL
        self._cls_model_path: Optional[str] = None

        self._scene_worker: Optional[SceneValidationWorker] = None
        self._arrow_worker: Optional[ArrowExtractionWorker] = None
        self._slot_scan_worker: Optional[TimeSlotScanWorker] = None
        self._trt_worker: Optional[TensorRTExportWorker] = None
        self._train_cls_worker: Optional[LocalClassifierTrainWorker] = None
        self._proc_worker: Optional[ProcessingWorker] = None
        self._export_worker: Optional[ExcelExportWorker] = None

        self._build_ui()
        self.load_session()
        self._refresh_dataset_status_ui()
        self._refresh_button_states()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 8)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        # Left Panel: Inputs, Settings & Workflow Actions
        left_panel = QWidget()
        left_panel.setMinimumWidth(360)
        left_panel.setMaximumWidth(440)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(10)

        title_lbl = QLabel("KTRI Traffic Counter AI")
        title_lbl.setFont(QFont("Segoe UI", 15, QFont.Weight.Bold))
        title_lbl.setStyleSheet("color: #38BDF8;")
        left_layout.addWidget(title_lbl)

        # 1. File Inputs
        grp_files = QGroupBox("1. Dữ liệu đầu vào & Mẫu .xls")
        form_files = QFormLayout(grp_files)
        form_files.setSpacing(6)

        self.edit_video, row_video = self._make_file_row("Chọn Video (.mp4/.avi)...", self._browse_video)
        self.edit_ref, row_ref = self._make_file_row("Chọn Ảnh 12 mũi tên...", self._browse_ref)
        self.edit_tpl, row_tpl = self._make_file_row("Chọn File mẫu .xls...", self._browse_template)
        self.edit_out, row_out = self._make_file_row("Đường dẫn xuất .xls...", self._browse_output)

        form_files.addRow("Video CCTV:", row_video)
        form_files.addRow("Ảnh hướng dẫn:", row_ref)
        form_files.addRow("Template .xls:", row_tpl)
        form_files.addRow("File kết quả:", row_out)
        left_layout.addWidget(grp_files)

        # 2. AI & Tracking Parameters
        grp_cfg = QGroupBox("2. Cấu hình AI & OCR")
        form_cfg = QFormLayout(grp_cfg)

        model_row = QHBoxLayout()
        self.combo_model = QComboBox()
        self.combo_model.setEditable(True)
        self.combo_model.addItems(
            ["yolo11s.pt", "yolo11m.pt", "yolo11n.pt", "yolov8m.pt", "yolov8n.pt"]
        )
        # Prefer balanced high-accuracy yolo11s.pt on RTX 3050 (4GB VRAM), or yolo11n.pt on CPU
        try:
            import torch
            default_model = "yolo11s.pt" if torch.cuda.is_available() else "yolo11n.pt"
        except Exception:
            default_model = "yolo11n.pt"
        self.combo_model.setCurrentText(default_model)
        btn_model_browse = QPushButton("...")
        btn_model_browse.setFixedWidth(30)
        btn_model_browse.setToolTip("Chọn file trọng số YOLO (.pt hoặc TensorRT .engine)")
        btn_model_browse.clicked.connect(self._browse_model)
        self.btn_export_trt = QPushButton("TRT FP16")
        self.btn_export_trt.setFixedWidth(64)
        self.btn_export_trt.setToolTip("Xuất model .pt sang TensorRT FP16 (.engine) để tăng tốc 2-3x trên RTX 3050")
        self.btn_export_trt.clicked.connect(self._export_tensorrt_model)
        model_row.addWidget(self.combo_model, 1)
        model_row.addWidget(btn_model_browse)
        model_row.addWidget(self.btn_export_trt)
        form_cfg.addRow("Model YOLO:", model_row)

        self.combo_device = QComboBox()
        self.combo_device.addItems(["auto", "cpu", "cuda:0"])
        form_cfg.addRow("Thiết bị:", self.combo_device)

        self.spin_stride = QSpinBox()
        self.spin_stride.setRange(1, 5)
        self.spin_stride.setValue(1)
        form_cfg.addRow("Frame stride:", self.spin_stride)

        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.30, 0.95)
        self.spin_conf.setSingleStep(0.02)
        self.spin_conf.setValue(0.50)
        form_cfg.addRow("Ngưỡng duyệt nghi ngờ:", self.spin_conf)

        self.chk_zero_fill = QCheckBox("Điền 0 cho các khung giờ ngoài video")
        self.chk_zero_fill.setChecked(False)
        form_cfg.addRow("", self.chk_zero_fill)

        self.chk_enhance_preview = QCheckBox("Tăng nét / Tương phản CCTV (CLAHE)")
        self.chk_enhance_preview.setChecked(False)
        self.chk_enhance_preview.setToolTip(
            "Áp dụng CLAHE + Unsharp Mask nhẹ giúp video CCTV mờ/nén hiển thị sắc nét hơn"
        )
        self.chk_enhance_preview.toggled.connect(self._on_enhance_preview_toggled)
        form_cfg.addRow("", self.chk_enhance_preview)

        self.chk_turbo_mode = QCheckBox("Chế độ Tăng tốc (Turbo — giảm vẽ preview)")
        self.chk_turbo_mode.setChecked(False)
        self.chk_turbo_mode.setToolTip(
            "Giữ nguyên Frame stride = 1 (xử lý 100% khung hình) nhưng chỉ vẽ lại preview mỗi 10 frame để tăng FPS tối đa"
        )
        self.chk_turbo_mode.toggled.connect(self._on_turbo_mode_toggled)
        form_cfg.addRow("", self.chk_turbo_mode)

        # Time-Slot Discovery & Targeted Execution Selector
        slot_row = QHBoxLayout()
        slot_row.setSpacing(4)
        self.combo_time_slot = QComboBox()
        self.combo_time_slot.addItem("Toàn bộ video (Từ đầu đến cuối)", None)
        self.btn_scan_slots = QPushButton("Quét khung giờ")
        self.btn_scan_slots.setFixedWidth(96)
        self.btn_scan_slots.setToolTip("Quét nhanh đồng hồ OCR trong video để liệt kê các khung 15 phút")
        self.btn_scan_slots.clicked.connect(lambda: self.scan_video_slots(force=True))
        slot_row.addWidget(self.combo_time_slot, 1)
        slot_row.addWidget(self.btn_scan_slots)
        form_cfg.addRow("Khung giờ chạy:", slot_row)

        custom_t_row = QHBoxLayout()
        custom_t_row.setSpacing(4)
        self.edit_custom_start = QLineEdit()
        self.edit_custom_start.setPlaceholderText("HH:MM:SS")
        self.edit_custom_start.setToolTip("Giờ OCR bắt đầu tùy chỉnh (tùy chọn)")
        self.edit_custom_end = QLineEdit()
        self.edit_custom_end.setPlaceholderText("HH:MM:SS")
        self.edit_custom_end.setToolTip("Giờ OCR kết thúc tùy chỉnh (tùy chọn)")
        custom_t_row.addWidget(self.edit_custom_start, 1)
        custom_t_row.addWidget(QLabel("~"))
        custom_t_row.addWidget(self.edit_custom_end, 1)
        form_cfg.addRow("Tùy chỉnh giờ:", custom_t_row)

        left_layout.addWidget(grp_cfg)

        # 3. Workflow Action Pipeline
        grp_actions = QGroupBox("3. Quy trình thực thi (An toàn Scene Gate)")
        act_layout = QVBoxLayout(grp_actions)
        act_layout.setSpacing(7)

        self.btn_validate = QPushButton("1. Kiểm tra Khớp Cảnh & Trích xuất 12 Mũi tên")
        self.btn_validate.setMinimumHeight(36)
        self.btn_validate.setStyleSheet(
            "QPushButton { background-color: #0284C7; color: white; font-weight: bold; border-radius: 4px; }"
            "QPushButton:disabled { background-color: #374151; color: #9CA3AF; }"
        )
        self.btn_validate.clicked.connect(self.run_scene_validation)
        act_layout.addWidget(self.btn_validate)

        run_row = QHBoxLayout()
        self.btn_start = QPushButton("2. Bắt đầu Đếm Xe AI")
        self.btn_start.setMinimumHeight(38)
        self.btn_start.setStyleSheet(
            "QPushButton { background-color: #16A34A; color: white; font-weight: bold; border-radius: 4px; }"
            "QPushButton:disabled { background-color: #374151; color: #9CA3AF; }"
        )
        self.btn_start.clicked.connect(self.start_processing)

        self.btn_stop = QPushButton("Dừng")
        self.btn_stop.setMinimumHeight(38)
        self.btn_stop.setFixedWidth(74)
        self.btn_stop.setStyleSheet(
            "QPushButton { background-color: #B91C1C; color: white; font-weight: bold; border-radius: 4px; }"
            "QPushButton:disabled { background-color: #374151; color: #9CA3AF; }"
        )
        self.btn_stop.clicked.connect(self.stop_processing)
        run_row.addWidget(self.btn_start, 1)
        run_row.addWidget(self.btn_stop)
        act_layout.addLayout(run_row)

        self.btn_review = QPushButton("3. Duyệt Xe Nghi ngờ (0)")
        self.btn_review.setMinimumHeight(36)
        self.btn_review.setStyleSheet(
            "QPushButton { background-color: #D97706; color: white; font-weight: bold; border-radius: 4px; }"
            "QPushButton:disabled { background-color: #374151; color: #9CA3AF; }"
        )
        self.btn_review.clicked.connect(self.open_review_dialog)
        act_layout.addWidget(self.btn_review)

        self.btn_export = QPushButton("4. Xuất Kết quả ra File .xls (COM)")
        self.btn_export.setMinimumHeight(38)
        self.btn_export.setStyleSheet(
            "QPushButton { background-color: #7C3AED; color: white; font-weight: bold; border-radius: 4px; }"
            "QPushButton:disabled { background-color: #374151; color: #9CA3AF; }"
        )
        self.btn_export.clicked.connect(self.export_to_excel)
        act_layout.addWidget(self.btn_export)

        left_layout.addWidget(grp_actions)

        # Log Console
        grp_log = QGroupBox("Nhật ký hệ thống")
        log_layout = QVBoxLayout(grp_log)
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(400)
        log_layout.addWidget(self.log_box)
        left_layout.addWidget(grp_log, 1)

        splitter.addWidget(left_panel)

        # Right Workspace Tabs
        self.tabs = QTabWidget()

        # Tab 1: Scene Validation & Interactive Arrow Editor
        self.arrow_editor = ArrowEditorWidget()
        self.arrow_editor.arrows_changed.connect(self._on_arrows_edited)
        self.arrow_editor.zones_changed.connect(self._save_session)
        self.tabs.addTab(self.arrow_editor, "Khớp Cảnh & 12 Mũi tên")

        # Tab 2: Live Video Processing, 3-Tier Overlay, Per-Slot Counters & Unidentified Notes
        tab_proc = QWidget()
        proc_layout = QVBoxLayout(tab_proc)
        proc_layout.setSpacing(6)

        hud = QFrame()
        hud.setStyleSheet("QFrame { background-color: #1E293B; border-radius: 6px; padding: 6px; }")
        hud_layout = QHBoxLayout(hud)
        self.lbl_clock = QLabel("Đồng hồ OCR: --:--:--")
        self.lbl_clock.setStyleSheet("color: #38BDF8; font-size: 13px; font-weight: bold;")
        self.lbl_bucket = QLabel("Khung 15p: --:--~--:--")
        self.lbl_bucket.setStyleSheet("color: #FBBF24; font-size: 13px; font-weight: bold;")
        self.lbl_counts_live = QLabel("Hợp lệ: 0 | Chưa XĐ: 0 | Loại trừ (X): 0")
        self.lbl_counts_live.setStyleSheet("color: #4ADE80; font-size: 13px; font-weight: bold;")
        self.lbl_fps = QLabel("FPS: --")
        self.lbl_fps.setStyleSheet("color: #C084FC; font-size: 13px; font-weight: bold;")
        hud_layout.addWidget(self.lbl_clock, 1)
        hud_layout.addWidget(self.lbl_bucket, 1)
        hud_layout.addWidget(self.lbl_counts_live)
        hud_layout.addWidget(self.lbl_fps)
        proc_layout.addWidget(hud)

        legend_lbl = QLabel(
            "Chú thích khung hình:  "
            "<span style='color:#22C55E;font-weight:bold;'>[Xanh lá] Hợp lệ (&lt;loại&gt;,&lt;hướng&gt; -> Xuất .xls)</span>   |   "
            "<span style='color:#94A3B8;font-weight:bold;'>[Xám xanh] Đã đếm (✓&lt;loại&gt;,&lt;hướng&gt;)</span>   |   "
            "<span style='color:#F59E0B;font-weight:bold;'>[Vàng cam] Chưa xác định (?,&lt;hướng&gt; / &lt;loại&gt;,? -> Ghi chú)</span>   |   "
            "<span style='color:#EF4444;font-weight:bold;'>[Đỏ X] Ngoài biểu mẫu (Xe máy/Xe đạp/Người -> Không xuất)</span>"
        )
        legend_lbl.setTextFormat(Qt.TextFormat.RichText)
        legend_lbl.setStyleSheet("font-size: 11px; padding: 2px 4px;")
        proc_layout.addWidget(legend_lbl)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        proc_layout.addWidget(self.progress_bar)

        proc_splitter = QSplitter(Qt.Orientation.Vertical)

        self.preview_widget = LiveVideoOverlayWidget()
        proc_splitter.addWidget(self.preview_widget)

        # Lower Panel: Live Per-Time-Slot Counters (Left) + Unidentified Manual Notes (Right)
        bottom_splitter = QSplitter(Qt.Orientation.Horizontal)

        slot_box = QGroupBox("Thống kê theo Khung giờ OCR (Thời gian thực)")
        slot_layout = QVBoxLayout(slot_box)
        slot_layout.setContentsMargins(6, 6, 6, 6)
        slot_hdr = QHBoxLayout()
        slot_hdr.addStretch(1)
        self.btn_reset_data = QPushButton("Reset dữ liệu ▾")
        self.btn_reset_data.setToolTip("Xóa dữ liệu đếm & checkpoint theo từng khung giờ hoặc toàn bộ phiên")
        self.btn_reset_data.setStyleSheet(
            "QPushButton { background-color: #7F1D1D; color: #FEE2E2; font-weight: bold; padding: 3px 10px; border-radius: 4px; }"
            "QPushButton:disabled { background-color: #374151; color: #9CA3AF; }"
        )
        self.reset_data_menu = QMenu(self.btn_reset_data)
        self.act_reset_slot = self.reset_data_menu.addAction("Reset theo khung giờ...")
        self.act_reset_slot.triggered.connect(self._prompt_reset_single_slot)
        self.act_reset_empty_bucket = self.reset_data_menu.addAction("Xóa dữ liệu không có khung giờ")
        self.act_reset_empty_bucket.triggered.connect(self._prompt_reset_empty_bucket_data)
        self.act_reset_all = self.reset_data_menu.addAction("Reset tất cả (All)")
        self.act_reset_all.triggered.connect(self._prompt_reset_all_data)
        self.btn_reset_data.setMenu(self.reset_data_menu)
        slot_hdr.addWidget(self.btn_reset_data)
        slot_layout.addLayout(slot_hdr)
        self.slot_stats_table = QTableWidget(0, 6)
        self.slot_stats_table.setHorizontalHeaderLabels([
            "Khung giờ",
            "Hợp lệ (Xuất .xls)",
            "Chi tiết Loại (F/D/S/R/E/W)",
            "Hướng chính",
            "Chưa XĐ (Ghi chú)",
            "Loại trừ (X)",
        ])
        self.slot_stats_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.slot_stats_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.slot_stats_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.slot_stats_table.cellClicked.connect(self._on_slot_stats_row_clicked)
        slot_layout.addWidget(self.slot_stats_table)
        bottom_splitter.addWidget(slot_box)

        unid_box = QGroupBox("Ghi chú Xe Chưa xác định / Nhập tay (Không xuất .xls)")
        unid_layout = QVBoxLayout(unid_box)
        unid_layout.setContentsMargins(6, 6, 6, 6)
        unid_hdr = QHBoxLayout()
        unid_hdr.addWidget(QLabel("Khung giờ duyệt:"))
        self.combo_unid_slot = QComboBox()
        self.combo_unid_slot.setMinimumWidth(165)
        self.combo_unid_slot.addItem("Tất cả khung giờ (0 chờ)", None)
        self.combo_unid_slot.currentIndexChanged.connect(self._apply_unidentified_slot_filter)
        unid_hdr.addWidget(self.combo_unid_slot)
        unid_hdr.addStretch(1)
        self.btn_quick_review_unid = QPushButton("Duyệt nhanh & Gộp Sheet (1s)")
        self.btn_quick_review_unid.setStyleSheet(
            "QPushButton { background-color: #D97706; color: white; font-weight: bold; padding: 3px 8px; border-radius: 4px; }"
            "QPushButton:disabled { background-color: #374151; color: #9CA3AF; }"
        )
        self.btn_quick_review_unid.clicked.connect(lambda: self.open_review_dialog())
        unid_hdr.addWidget(self.btn_quick_review_unid)
        self.btn_export_unid = QPushButton("Xuất HTML / CSV")
        self.btn_export_unid.setToolTip("Xuất danh sách xe chưa xác định kèm thumbnail để nhập tay")
        self.btn_export_unid.clicked.connect(self._export_unidentified_notes)
        unid_hdr.addWidget(self.btn_export_unid)
        unid_layout.addLayout(unid_hdr)
        self.unidentified_table = QTableWidget(0, 5)
        self.unidentified_table.setHorizontalHeaderLabels([
            "Giờ OCR",
            "Frame / Video",
            "Track",
            "Gợi ý (Loại/Hướng)",
            "Lý do",
        ])
        self.unidentified_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.unidentified_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.unidentified_table.cellDoubleClicked.connect(self._preview_unidentified_row)
        unid_layout.addWidget(self.unidentified_table)
        bottom_splitter.addWidget(unid_box)

        bottom_splitter.setStretchFactor(0, 3)
        bottom_splitter.setStretchFactor(1, 2)
        proc_splitter.addWidget(bottom_splitter)
        proc_splitter.setStretchFactor(0, 3)
        proc_splitter.setStretchFactor(1, 2)

        proc_layout.addWidget(proc_splitter, 1)
        self.tabs.addTab(tab_proc, "Xử lý Video & OCR Clock")

        # Tab 3: Live Count Summary Table
        tab_table = QWidget()
        tbl_layout = QVBoxLayout(tab_table)

        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Xem khung 15 phút:"))
        self.bucket_filter = QComboBox()
        self.bucket_filter.addItem("Tất cả khung giờ")
        self.bucket_filter.currentIndexChanged.connect(self._refresh_summary_table)
        filter_row.addWidget(self.bucket_filter)
        self.lbl_dataset_main = QLabel("Dataset tự học: 0 ảnh")
        self.lbl_dataset_main.setStyleSheet("font-weight: bold; color: #38BDF8; font-size: 12px;")
        filter_row.addWidget(self.lbl_dataset_main)
        filter_row.addStretch(1)
        self.btn_train_local_main = QPushButton("Train lại AI Local (RTX 3050)")
        self.btn_train_local_main.setStyleSheet(
            "background-color: #7C3AED; color: white; font-weight: bold; padding: 4px 10px; border-radius: 4px;"
        )
        self.btn_train_local_main.setToolTip(
            "Fine-tune yolo11n-cls.pt trên dataset_ktri/ bằng GPU RTX 3050 và nạp nóng models/ktri_6class.pt"
        )
        self.btn_train_local_main.clicked.connect(self._run_local_classifier_training)
        filter_row.addWidget(self.btn_train_local_main)
        self.btn_export_dataset = QPushButton("Xuất ảnh huấn luyện (dataset_ktri/)")
        self.btn_export_dataset.setToolTip(
            "Xuất ảnh cắt các xe hợp lệ chia theo thư mục F/D/S/R/E/W để huấn luyện models/ktri_6class.pt"
        )
        self.btn_export_dataset.clicked.connect(self._export_training_crops)
        filter_row.addWidget(self.btn_export_dataset)
        self.lbl_table_total = QLabel("Tổng cộng: 0 xe")
        self.lbl_table_total.setStyleSheet("font-weight: bold; color: #4ADE80; font-size: 13px;")
        filter_row.addWidget(self.lbl_table_total)
        tbl_layout.addLayout(filter_row)

        self.summary_table = QTableWidget(13, 8)
        self.summary_table.setHorizontalHeaderLabels(
            ["Hướng", "F (Xe hơi)", "D (Buýt nhỏ)", "S (Buýt lớn)", "R (Tải nhỏ)", "E (Tải trung)", "W (Tải lớn)", "Tổng"]
        )
        self.summary_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.summary_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        tbl_layout.addWidget(self.summary_table, 1)
        self.tabs.addTab(tab_table, "Bảng Tổng hợp (12 Hướng x 6 Loại)")

        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        self._refresh_summary_table()

    @staticmethod
    def _make_file_row(placeholder: str, slot) -> Tuple[QLineEdit, QWidget]:
        container = QWidget()
        row = QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        edit = QLineEdit()
        edit.setPlaceholderText(placeholder)
        btn = QPushButton("Chọn")
        btn.setFixedWidth(56)
        btn.clicked.connect(slot)
        row.addWidget(edit, 1)
        row.addWidget(btn)
        return edit, container

    def _log(self, msg: str) -> None:
        self.log_box.appendPlainText(msg)

    def _invalidate_scene_state(self) -> None:
        self._validated_pair = None
        self._scene_result = None
        self._arrows = []
        self.arrow_editor.set_scene_validation_result(None)
        self.arrow_editor.set_data(None, [])
        self.preview_widget.set_arrows([])
        self.preview_widget.clear_frame()
        self._refresh_button_states()

    def _browse_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Chọn Video Giám sát", "", "Video Files (*.mp4 *.avi *.mkv *.mov);;All Files (*)"
        )
        if path:
            self.edit_video.setText(path)
            # Reset live OCR clock HUD so stale timestamps from a previous video never linger
            self.lbl_clock.setText("Đồng hồ OCR: --:--:--")
            self.lbl_bucket.setText("Khung 15p: --:--~--:--")
            self._invalidate_scene_state()
            self._auto_suggest_output_path(force_from_video=True)
            self._load_or_scan_video_slots(path)
            self._maybe_auto_validate()

    def _browse_ref(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Chọn Ảnh Hướng dẫn 12 Mũi tên", "", "Images (*.jpg *.jpeg *.png *.bmp);;All Files (*)"
        )
        if path:
            self.edit_ref.setText(path)
            self._invalidate_scene_state()
            ref_bgr = load_image_unicode(path)
            if ref_bgr is not None:
                self.arrow_editor.set_data(ref_bgr, [])
            self._maybe_auto_validate()

    def _browse_template(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Chọn File Mẫu KTRI (.xls)", "", "Legacy Excel (*.xls);;All Files (*)"
        )
        if path:
            self.edit_tpl.setText(path)
            self._auto_suggest_output_path()
            self._refresh_button_states()

    def _browse_output(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Chọn Đường dẫn Lưu Kết quả .xls", self.edit_out.text().strip(), "Legacy Excel (*.xls)"
        )
        if path:
            if not path.lower().endswith(".xls"):
                path += ".xls"
            self.edit_out.setText(path)
            self._refresh_button_states()

    def _browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Chọn File Trọng số YOLO (.pt / TensorRT .engine)", "", "YOLO Models (*.pt *.engine);;All Files (*)"
        )
        if path:
            self.combo_model.setCurrentText(path)

    def _export_tensorrt_model(self) -> None:
        if self._is_busy() or (self._trt_worker is not None and self._trt_worker.isRunning()):
            return
        model_path = self.combo_model.currentText().strip() or "yolo11s.pt"
        if model_path.lower().endswith(".engine"):
            QMessageBox.information(self, "TensorRT", "Model hiện tại đã là file TensorRT (.engine).")
            return
        self._log(f"[TRT] Đang xuất TensorRT FP16 (.engine, imgsz=1280) cho {model_path}...")
        self.btn_export_trt.setEnabled(False)
        self._trt_worker = TensorRTExportWorker(model_path, imgsz=1280)
        self._trt_worker.finished_export.connect(self._on_trt_exported)
        self._trt_worker.failed.connect(self._on_trt_failed)
        self._trt_worker.start()

    def _on_trt_exported(self, engine_path: str) -> None:
        self.btn_export_trt.setEnabled(True)
        self.combo_model.setCurrentText(engine_path)
        self._save_session()
        self._log(f"[TRT OK] Đã xuất TensorRT FP16: {engine_path}")
        QMessageBox.information(
            self,
            "Xuất TensorRT Thành công",
            f"Đã xuất model TensorRT FP16 và tự động chọn:\n{engine_path}",
        )

    def _on_trt_failed(self, err: str) -> None:
        self.btn_export_trt.setEnabled(True)
        self._log(f"[TRT LỖI] {err}")
        QMessageBox.warning(self, "Không thể xuất TensorRT", err)

    def _auto_suggest_output_path(self, force_from_video: bool = False) -> None:
        """Suggest `<video_folder>\\<video_stem>_counted.xls` whenever a new video is selected."""
        vid = self.edit_video.text().strip()
        tpl = self.edit_tpl.text().strip()
        if vid and (force_from_video or not self.edit_out.text().strip()):
            vid_dir = os.path.dirname(os.path.abspath(vid))
            stem = os.path.splitext(os.path.basename(vid))[0] or "KTRI_output"
            self.edit_out.setText(os.path.join(vid_dir, f"{stem}_counted.xls"))
        elif tpl and not self.edit_out.text().strip():
            base_dir = os.path.dirname(os.path.abspath(tpl))
            self.edit_out.setText(os.path.join(base_dir, "KTRI_output_counted.xls"))

    def _maybe_auto_validate(self) -> None:
        if self.edit_video.text().strip() and self.edit_ref.text().strip():
            self.run_scene_validation()

    def _is_busy(self) -> bool:
        return any(
            w is not None and w.isRunning()
            for w in (self._scene_worker, self._arrow_worker, self._proc_worker, self._export_worker)
        )

    def _describe_busy_task(self) -> str:
        """Return a human-readable Vietnamese label of the currently running background task."""
        running: List[str] = []
        if self._proc_worker is not None and self._proc_worker.isRunning():
            running.append("xử lý video AI")
        if self._scene_worker is not None and self._scene_worker.isRunning():
            running.append("quét kiểm tra khớp cảnh")
        if self._arrow_worker is not None and self._arrow_worker.isRunning():
            running.append("trích xuất 12 mũi tên")
        if self._export_worker is not None and self._export_worker.isRunning():
            running.append("xuất file Excel (.xls)")
        return ", ".join(running) if running else "một tác vụ nền"

    def _warn_if_busy(self, action_desc: str = "thao tác này") -> bool:
        if not self._is_busy():
            return False
        task_name = self._describe_busy_task()
        QMessageBox.information(
            self,
            "Hệ thống đang bận",
            f"Không thể thực hiện {action_desc} lúc này vì hệ thống đang chạy tác vụ: {task_name}.\n"
            f"Vui lòng chờ tác vụ hoàn tất hoặc bấm 'Dừng' trước.",
        )
        return True

    def _is_scene_currently_valid(self) -> bool:
        vid = os.path.abspath(self.edit_video.text().strip()) if self.edit_video.text().strip() else ""
        ref = os.path.abspath(self.edit_ref.text().strip()) if self.edit_ref.text().strip() else ""
        return (
            self._scene_result is not None
            and self._scene_result.is_valid
            and self._validated_pair == (ref, vid)
        )

    def _refresh_button_states(self) -> None:
        busy = self._is_busy()
        proc_running = self._proc_worker is not None and self._proc_worker.isRunning()
        has_inputs = bool(self.edit_video.text().strip() and self.edit_ref.text().strip())
        scene_ok = self._is_scene_currently_valid()
        has_arrows = len(self._arrows) > 0
        has_events = len(self._events) > 0
        has_excel_paths = bool(self.edit_tpl.text().strip() and self.edit_out.text().strip())

        self.btn_validate.setEnabled(has_inputs and not busy)
        self.btn_scan_slots.setEnabled(
            bool(self.edit_video.text().strip())
            and not (self._slot_scan_worker is not None and self._slot_scan_worker.isRunning())
            and not proc_running
        )
        self.btn_start.setEnabled(scene_ok and has_arrows and not busy)
        self.btn_stop.setEnabled(proc_running)
        self.btn_review.setEnabled(has_events and not busy)
        self.btn_export.setEnabled(scene_ok and has_events and has_excel_paths and not busy)
        has_any_data = bool(self._events or self._slot_stats or self._observed_buckets)
        if hasattr(self, "btn_reset_data"):
            self.btn_reset_data.setEnabled((not proc_running) and (not busy) and has_any_data)

        pending_suspects = sum(
            1
            for e in self._events
            if (e.needs_review or e.routing_group == "unidentified")
            and not e.reviewed
            and not e.deleted
        )
        total_suspects = sum(
            1 for e in self._events if e.needs_review or e.routing_group == "unidentified"
        )
        self.btn_review.setText(
            f"3. Duyệt Xe Nghi ngờ / Chưa XĐ ({pending_suspects} chờ / {total_suspects})"
        )

    # -----------------------------------------------------------------------
    # Step 1: Automatic Scene Match Gate & 12-Arrow Extraction
    # -----------------------------------------------------------------------

    def run_scene_validation(self) -> None:
        vid = self.edit_video.text().strip()
        ref = self.edit_ref.text().strip()
        if not vid or not ref:
            QMessageBox.warning(self, "Thiếu đầu vào", "Vui lòng chọn cả Video và Ảnh hướng dẫn.")
            return
        if self._is_busy():
            return

        # Immediately stop background time-slot scanner so EasyOCR never starves YOLO inference
        if self._slot_scan_worker is not None and self._slot_scan_worker.isRunning():
            self._slot_scan_worker.request_cancel()
            self._slot_scan_worker.wait(1500)
            self._log("[TIME SLOTS] Đã tạm dừng quét khung giờ nền để ưu tiên tốc độ đếm xe AI.")

        self._validated_pair = None
        self._scene_result = None
        self._refresh_button_states()
        self.tabs.setCurrentIndex(0)
        self._log("Đang chạy Scene Match Validation (ORB + RANSAC Homography)...")

        self._scene_worker = SceneValidationWorker(ref, vid)
        self._scene_worker.finished_validation.connect(self._on_scene_validated)
        self._scene_worker.failed.connect(self._on_worker_error)
        self._scene_worker.start()

    def _on_scene_validated(self, result: SceneValidationResult) -> None:
        self._scene_result = result
        self.arrow_editor.set_scene_validation_result(result)

        vid = os.path.abspath(self.edit_video.text().strip())
        ref = os.path.abspath(self.edit_ref.text().strip())

        if not result.is_valid:
            # HARD STOP: block processing & Excel export and show side-by-side critical popup
            self._validated_pair = None
            self._arrows = []
            self.arrow_editor.set_data(result.reference_bgr, [])
            self._refresh_button_states()
            self._log(f"[BỊ CHẶN] {SCENE_MISMATCH_MESSAGE}")
            dlg = SceneMismatchDialog(result, parent=self)
            dlg.exec()
            return

        self._validated_pair = (ref, vid)
        self._log(
            f"[MATCHED] Xác thực cảnh thành công! Score={result.match_score:.2f}, "
            f"Min Inliers={result.min_inliers}, Min Ratio={result.min_inlier_ratio:.1%}."
        )

        # If user locked zones, NEVER overwrite their calibrated 12 arrows, Decision Zones, or 4 OD Gate polygons!
        if self.arrow_editor.is_zones_locked() and self._arrows:
            self.arrow_editor.set_data(
                result.reference_bgr, self._arrows, preserve_existing_gates=True
            )
            self.preview_widget.set_arrows(self._arrows)
            self._save_session()
            self._refresh_button_states()
            self._log(
                "[KHÓA VÙNG] Đã giữ nguyên 12 mũi tên, Decision Zone và 4 vùng Cổng OD bạn đã chỉnh."
            )
            return

        # Auto-load saved calibration preset (arrows + user-drawn 4 OD gates) if previously calibrated
        presets_dir = str(get_presets_dir())
        cached_arrows, cached_gates, cached_gate_ref = load_arrow_preset_with_gates(
            ref, presets_dir=presets_dir
        )
        if cached_arrows:
            self._arrows = cached_arrows
            self.arrow_editor.set_data(
                result.reference_bgr, self._arrows, preserve_existing_gates=bool(self.arrow_editor.gate_polygons())
            )
            if cached_gates and not self.arrow_editor.gate_polygons():
                self.arrow_editor.set_gate_polygons(
                    cached_gates,
                    ref_size=cached_gate_ref if cached_gate_ref != (0, 0) else None,
                )
            self.preview_widget.set_arrows(self._arrows)
            self._save_session()
            self._refresh_button_states()
            gate_msg = f" + {len(cached_gates)} vùng Cổng OD" if cached_gates else ""
            self._log(
                f"[PRESET] Đã tự động nạp {len(cached_arrows)} mũi tên{gate_msg} đã lưu cho ảnh này."
            )
            return

        self._log("Đang tự động trích xuất 12 mũi tên vàng và nhãn số đỏ 1..12...")
        self._arrow_worker = ArrowExtractionWorker(ref)
        self._arrow_worker.finished_extraction.connect(self._on_arrows_extracted)
        self._arrow_worker.failed.connect(self._on_worker_error)
        self._arrow_worker.start()

    def _on_arrows_extracted(self, ref_bgr, arrows: List[ArrowPolyline]) -> None:
        self._arrows = arrows
        self.arrow_editor.set_data(ref_bgr, self._arrows)
        self.preview_widget.set_arrows(self._arrows)
        self._auto_save_arrow_preset()
        self._save_session()
        self._refresh_button_states()
        self._log(f"Đã trích xuất {len(arrows)} mũi tên. Kiểm tra hoặc chỉnh ID trên bản đồ nếu cần.")

    def _on_arrows_edited(self, arrows: List[ArrowPolyline]) -> None:
        self._arrows = arrows
        self.preview_widget.set_arrows(self._arrows)
        self._auto_save_arrow_preset()
        self._save_session()
        self._refresh_button_states()

    def _on_enhance_preview_toggled(self, checked: bool) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            self._proc_worker.set_enhance_preview(checked)

    def _on_turbo_mode_toggled(self, checked: bool) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            self._proc_worker.set_turbo_mode(checked)

    def _auto_save_arrow_preset(self) -> None:
        ref = self.edit_ref.text().strip()
        if ref and os.path.isfile(ref) and self._arrows:
            presets_dir = str(get_presets_dir())
            try:
                save_arrow_preset(
                    ref,
                    self._arrows,
                    presets_dir=presets_dir,
                    gate_polygons=self.arrow_editor.gate_polygons(),
                    gate_polygons_ref_size=self.arrow_editor.gate_polygons_ref_size(),
                )
            except OSError:
                pass

    @staticmethod
    def _same_video_source(path_a: str, path_b: str) -> bool:
        a = os.path.normcase(os.path.abspath(path_a)) if path_a else ""
        b = os.path.normcase(os.path.abspath(path_b)) if path_b else ""
        if not a or not b:
            return True
        return a == b

    def _refresh_live_hud_from_events(self) -> None:
        valid_n = sum(
            1 for e in self._events if e.routing_group == "valid" and not e.deleted
        )
        unid_n = len(self.unidentified_items)
        excl_n = sum(st.excluded_count for st in self._slot_stats.values())
        self.lbl_counts_live.setText(
            f"Hợp lệ: {valid_n} | Chưa XĐ: {unid_n} | Loại trừ (X): {excl_n}"
        )

    def save_session(self) -> None:
        """Persist complete multi-slot `events` and pending `unidentified_items` to `session_state.json`."""
        try:
            self.unidentified_items = [
                e for e in self._events if e.routing_group == "unidentified" and not e.deleted
            ]
            state = SessionState(
                ref_image_path=self.edit_ref.text().strip(),
                video_path=self.edit_video.text().strip(),
                excel_template_path=self.edit_tpl.text().strip(),
                excel_output_path=self.edit_out.text().strip(),
                model_path=self.combo_model.currentText().strip() or "yolo11n.pt",
                device=self.combo_device.currentText().strip() or "auto",
                frame_stride=int(self.spin_stride.value()),
                suspect_conf=float(self.spin_conf.value()),
                zero_fill_unobserved=self.chk_zero_fill.isChecked(),
                validated_pair=self._validated_pair,
                arrows=list(self._arrows),
                observed_buckets=sorted(self._observed_buckets),
                events=list(self._events),
                unidentified_items=list(self.unidentified_items),
                slot_stats=dict(self._slot_stats),
                video_time_slots_cache=dict(self._video_slots_cache),
                gemini_api_key=str(self._gemini_api_key or DEFAULT_GEMINI_API_KEY),
                round2_model=str(self._round2_model or DEFAULT_ROUND2_MODEL),
                gate_polygons=self.arrow_editor.gate_polygons(),
                gate_polygons_ref_size=self.arrow_editor.gate_polygons_ref_size(),
                zones_locked=self.arrow_editor.is_zones_locked(),
            )
            self._session_mgr.save(state)
        except Exception:
            pass

    def _save_session(self) -> None:
        self.save_session()

    def _populate_time_slot_combo(self, slots: List[VideoTimeSlot]) -> None:
        self._current_video_slots = list(slots)
        self.combo_time_slot.blockSignals(True)
        self.combo_time_slot.clear()
        self.combo_time_slot.addItem("Toàn bộ video (Từ đầu đến cuối)", None)
        for s in slots:
            lbl = f"{s.slot_label.replace('~', ' ~ ')} (Frame {s.start_frame:,} -> {s.end_frame:,})"
            self.combo_time_slot.addItem(lbl, s)
        self.combo_time_slot.blockSignals(False)

    def _load_or_scan_video_slots(self, video_path: str) -> None:
        key = make_video_cache_key(video_path)
        cached = self._video_slots_cache.get(key)
        if cached:
            self._populate_time_slot_combo(cached)
            self._log(f"[TIME SLOTS] Đã nạp nhanh {len(cached)} khung giờ từ bộ nhớ đệm session.")
            return
        self._populate_time_slot_combo([])
        self.scan_video_slots(force=False)

    def scan_video_slots(self, force: bool = True) -> None:
        vid = self.edit_video.text().strip()
        if not vid or not os.path.isfile(vid):
            if force:
                QMessageBox.warning(self, "Thiếu video", "Vui lòng chọn file Video CCTV trước khi quét khung giờ.")
            return
        if self._slot_scan_worker is not None and self._slot_scan_worker.isRunning():
            return
        if not force:
            key = make_video_cache_key(vid)
            if key in self._video_slots_cache:
                self._populate_time_slot_combo(self._video_slots_cache[key])
                return

        self._log("Đang quét nhanh các khung giờ 15 phút (OCR Clock ROI) trong video...")
        self.btn_scan_slots.setEnabled(False)
        self._slot_scan_worker = TimeSlotScanWorker(vid, sample_interval_sec=30.0)
        self._slot_scan_worker.scan_progress.connect(
            lambda cur, tot: self.statusBar().showMessage(f"Đang quét khung giờ video: {cur}/{tot} mẫu...")
        )
        self._slot_scan_worker.finished_scan.connect(self._on_time_slots_scanned)
        self._slot_scan_worker.failed.connect(self._on_slot_scan_failed)
        self._slot_scan_worker.start()

    def _on_time_slots_scanned(self, video_path: str, slots: List[VideoTimeSlot]) -> None:
        if slots:
            key = make_video_cache_key(video_path)
            self._video_slots_cache[key] = list(slots)
            if os.path.abspath(video_path) == os.path.abspath(self.edit_video.text().strip()):
                self._populate_time_slot_combo(slots)
            self._save_session()
            self._log(
                f"[TIME SLOTS] Tìm thấy {len(slots)} khung giờ: "
                + ", ".join(s.slot_label for s in slots)
            )
            self.statusBar().showMessage(f"Đã quét xong {len(slots)} khung giờ trong video.")
        else:
            self._log("[TIME SLOTS] Không đọc được đồng hồ OCR khi quét mẫu — bạn có thể chạy Toàn bộ video hoặc nhập giờ thủ công.")
        self._refresh_button_states()

    def _on_slot_scan_failed(self, err: str) -> None:
        self._log(f"[TIME SLOTS LỖI] {err}")
        self._refresh_button_states()

    def load_session(self) -> None:
        """Load `session_state.json` on startup and immediately hydrate all valid & pending review UI."""
        state = self._session_mgr.load()
        if state is None:
            return
        state = sanitize_session_paths(state)
        if state.video_path and os.path.isfile(state.video_path):
            self.edit_video.setText(state.video_path)
        if state.ref_image_path and os.path.isfile(state.ref_image_path):
            self.edit_ref.setText(state.ref_image_path)
        if state.excel_template_path and os.path.isfile(state.excel_template_path):
            self.edit_tpl.setText(state.excel_template_path)
        if state.excel_output_path:
            self.edit_out.setText(state.excel_output_path)
        if state.model_path:
            self.combo_model.setCurrentText(state.model_path)
        if state.device:
            idx = self.combo_device.findText(state.device)
            if idx >= 0:
                self.combo_device.setCurrentIndex(idx)
        self.spin_stride.setValue(max(1, min(5, state.frame_stride)))
        restored_conf = state.suspect_conf
        if restored_conf > 0.65:
            restored_conf = 0.50
        self.spin_conf.setValue(max(0.30, min(0.95, restored_conf)))
        self.chk_zero_fill.setChecked(state.zero_fill_unobserved)
        self._gemini_api_key = str(state.gemini_api_key or DEFAULT_GEMINI_API_KEY)
        self._round2_model = str(state.round2_model or DEFAULT_ROUND2_MODEL)

        if state.video_time_slots_cache:
            self._video_slots_cache = dict(state.video_time_slots_cache)
            if state.video_path and os.path.isfile(state.video_path):
                cached = self._video_slots_cache.get(make_video_cache_key(state.video_path))
                if cached:
                    self._populate_time_slot_combo(cached)

        if state.arrows:
            self._arrows = list(state.arrows)
            self.preview_widget.set_arrows(self._arrows)
            ref_bgr = (
                load_image_unicode(state.ref_image_path)
                if state.ref_image_path and os.path.isfile(state.ref_image_path)
                else None
            )
            if ref_bgr is not None or state.gate_polygons:
                self.arrow_editor.set_data(
                    ref_bgr,
                    self._arrows,
                    gate_polygons=state.gate_polygons or None,
                )
        self.arrow_editor.set_zones_locked(bool(state.zones_locked))

        merged_events: List[VehicleCountEvent] = []
        seen_keys: Set[Tuple[str, str, int, int]] = set()
        for ev in state.events:
            k = event_dedup_key(ev)
            if k not in seen_keys:
                seen_keys.add(k)
                merged_events.append(ev)
        for u_ev in state.unidentified_items:
            if u_ev.deleted:
                continue
            k = event_dedup_key(u_ev)
            if k not in seen_keys:
                seen_keys.add(k)
                merged_events.append(u_ev)

        self._events = merged_events
        self.unidentified_items = [
            e for e in self._events if e.routing_group == "unidentified" and not e.deleted
        ]
        self._slot_stats = dict(state.slot_stats)
        self._observed_buckets = set(state.observed_buckets)
        for ev in self._events:
            if not ev.deleted and ev.routing_group == "valid" and ev.bucket_label:
                self._observed_buckets.add(ev.bucket_label)

        # Reset slot filter to "Tất cả khung giờ" on startup so pending items are never hidden
        self.refresh_all_views(reset_unid_filter=True)
        if self._events or self.unidentified_items or self._slot_stats:
            self._log(
                f"[SESSION] Đã khôi phục phiên làm việc trước "
                f"({len(self._events)} sự kiện, {len(self.unidentified_items)} xe Chưa XĐ chờ duyệt, "
                f"{len(self._arrows)} mũi tên)."
            )

    def _restore_session(self) -> None:
        self.load_session()

    def closeEvent(self, event) -> None:
        self._save_session()
        super().closeEvent(event)

    # -----------------------------------------------------------------------
    # Step 2: Background QThread AI Processing
    # -----------------------------------------------------------------------

    def start_processing(self) -> None:
        # Unbypassable safety gate re-check
        if not self._is_scene_currently_valid():
            QMessageBox.critical(self, "Bị chặn bởi Scene Gate", SCENE_MISMATCH_MESSAGE)
            self._refresh_button_states()
            return
        if not self._arrows:
            QMessageBox.warning(self, "Chưa có mũi tên", "Chưa trích xuất được mũi tên hướng đi.")
            return
        if self._is_busy():
            return

        # Immediately stop background time-slot scanner so EasyOCR never starves YOLO inference
        if self._slot_scan_worker is not None and self._slot_scan_worker.isRunning():
            self._slot_scan_worker.request_cancel()
            self._slot_scan_worker.wait(1500)
            self._log("[TIME SLOTS] Đã tạm dừng quét khung giờ nền để ưu tiên tốc độ đếm xe AI.")

        selected_slot: Optional[VideoTimeSlot] = self.combo_time_slot.currentData()
        custom_start_hms = parse_hhmmss(self.edit_custom_start.text())
        custom_end_hms = parse_hhmmss(self.edit_custom_end.text())

        start_f: Optional[int] = None
        end_f: Optional[int] = None
        target_start_hms: Optional[Tuple[int, int, int]] = custom_start_hms
        target_end_hms: Optional[Tuple[int, int, int]] = custom_end_hms

        vid = self.edit_video.text().strip()
        self._active_run_video_path = vid

        if selected_slot is not None:
            start_f = selected_slot.start_frame
            end_f = selected_slot.end_frame
            if target_start_hms is None:
                target_start_hms = parse_hhmmss(selected_slot.start_ocr_time)
            if target_end_hms is None and "~" in selected_slot.slot_label:
                target_end_hms = parse_hhmmss(selected_slot.slot_label.split("~", 1)[1] + ":00")
            self._active_run_slot_label = selected_slot.slot_label
            # Preserve all previously collected valid & unidentified items from other time slots / videos
            self._preserved_other_events = [
                e
                for e in self._events
                if not (
                    self._same_video_source(e.video_path, vid)
                    and e.bucket_label == selected_slot.slot_label
                )
            ]
            self._preserved_other_slot_stats = {
                k: v for k, v in self._slot_stats.items() if k != selected_slot.slot_label
            }
        else:
            # Full-video run (e.g. next CCTV clip hiv00001.mp4 -> hiv00002.mp4):
            # NEVER wipe existing valid counts or unreviewed `unidentified_items` from earlier slots!
            self._active_run_slot_label = None
            self._preserved_other_events = list(self._events)
            self._preserved_other_slot_stats = dict(self._slot_stats)

        self.progress_bar.setValue(0)
        self.lbl_clock.setText("Đồng hồ OCR: Đang khởi tạo...")
        self.lbl_bucket.setText("Khung 15p: --:--~--:--")
        self.tabs.setCurrentIndex(1)
        self._refresh_summary_table()
        self._refresh_slot_stats_table()
        preserved_unid = [
            e for e in self._preserved_other_events if e.routing_group == "unidentified" and not e.deleted
        ]
        self._refresh_unidentified_table(preserved_unid)

        model_path = self.combo_model.currentText().strip() or "yolo11n.pt"
        device = self.combo_device.currentText().strip() or "auto"
        stride = int(self.spin_stride.value())
        conf = float(self.spin_conf.value())

        seg_desc = (
            f"khung {selected_slot.slot_label} (Frame {start_f:,}->{end_f:,})"
            if selected_slot is not None
            else "toàn bộ video"
        )
        self._log(f"Bắt đầu xử lý AI ({seg_desc}, {model_path}, device={device}, stride={stride})...")
        self.preview_widget.set_arrows(self._arrows)
        self.preview_widget.clear_frame()
        self._proc_worker = ProcessingWorker(
            video_path=vid,
            arrows=self._arrows,
            crops_dir=self._crops_dir,
            model_path=model_path,
            device=device,
            frame_stride=stride,
            suspect_conf=conf,
            enhance_preview=self.chk_enhance_preview.isChecked(),
            turbo_mode=self.chk_turbo_mode.isChecked(),
            start_frame=start_f,
            end_frame=end_f,
            target_start_hms=target_start_hms,
            target_end_hms=target_end_hms,
            custom_gate_polygons=self.arrow_editor.gate_polygons() or None,
            custom_gate_ref_size=self.arrow_editor.gate_polygons_ref_size(),
        )
        self._proc_worker.preview_image_ready.connect(self._on_preview_image_ready)
        self._proc_worker.progress_updated.connect(self._on_processing_progress)
        self._proc_worker.finished_processing.connect(self._on_processing_finished)
        self._proc_worker.failed.connect(self._on_worker_error)
        self._proc_worker.start()
        self._refresh_button_states()

    def stop_processing(self) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            self._proc_worker.request_cancel()
            self._log("Đang gửi lệnh dừng xử lý video...")

    def _on_preview_image_ready(self, qimg: QImage, boxes, frame_size) -> None:
        try:
            self.preview_widget.update_frame(qimg, boxes, frame_size)
        finally:
            if self._proc_worker is not None:
                self._proc_worker.mark_preview_done()

    def _on_processing_progress(self, snap: ProgressSnapshot) -> None:
        self.progress_bar.setValue(int(round(snap.progress_pct)))
        self.lbl_clock.setText(f"Đồng hồ OCR: {snap.current_clock_str}")
        self.lbl_bucket.setText(f"Khung 15p: {snap.current_bucket}")
        # Merge live stats with preserved other time slots so earlier slots stay visible
        merged_slot_stats = dict(self._preserved_other_slot_stats)
        if snap.slot_stats:
            merged_slot_stats.update(snap.slot_stats)

        preserved_valid = sum(
            1 for e in self._preserved_other_events if e.routing_group == "valid" and not e.deleted
        )
        preserved_suspect = sum(
            1 for e in self._preserved_other_events if e.routing_group == "valid" and e.needs_review and not e.reviewed and not e.deleted
        )
        preserved_unid = [
            e for e in self._preserved_other_events if e.routing_group == "unidentified" and not e.deleted
        ]
        live_unid = list(snap.recent_unidentified) if snap.recent_unidentified is not None else []
        combined_unid = preserved_unid + live_unid

        total_valid_live = preserved_valid + snap.counted_total
        total_unid_live = len(combined_unid)
        if merged_slot_stats:
            total_excl_live = sum(int(st.excluded_count) for st in merged_slot_stats.values())
        else:
            preserved_excl = sum(int(st.excluded_count) for st in self._preserved_other_slot_stats.values())
            total_excl_live = preserved_excl + int(snap.excluded_count)
        self.lbl_counts_live.setText(
            f"Hợp lệ: {total_valid_live} | Chưa XĐ: {total_unid_live} | Loại trừ (X): {total_excl_live}"
        )
        flagged_live = preserved_suspect + snap.suspect_count + total_unid_live
        self.btn_review.setText(
            f"3. Duyệt Xe Nghi ngờ / Chưa XĐ ({flagged_live} chờ / {flagged_live})"
        )
        self.lbl_fps.setText(f"FPS: {snap.processing_fps:.1f}")
        self.statusBar().showMessage(
            f"Đang xử lý: {snap.progress_pct:.1f}% | Tốc độ trung bình: {snap.processing_fps:.1f} FPS"
        )
        if snap.current_bucket and "~" in snap.current_bucket and "--" not in snap.current_bucket:
            self._observed_buckets.add(snap.current_bucket)

        if merged_slot_stats:
            self._slot_stats = merged_slot_stats
            self._refresh_slot_stats_table()
        if snap.recent_unidentified is not None or preserved_unid:
            self._refresh_unidentified_table(combined_unid)

    def _on_processing_finished(
        self,
        events: List[VehicleCountEvent],
        slot_stats: Dict[str, TimeSlotStats],
        avg_fps: float,
        was_cancelled: bool = False,
        final_pct: float = 100.0,
    ) -> None:
        was_targeted_slot = self._active_run_slot_label is not None
        run_vid = self._active_run_video_path or self.edit_video.text().strip()
        new_buckets = {e.bucket_label for e in events if e.bucket_label} | set(slot_stats.keys())
        if was_targeted_slot and not was_cancelled and self._active_run_slot_label:
            replaced_buckets = new_buckets | {self._active_run_slot_label}
        else:
            replaced_buckets = new_buckets

        # Replace ONLY this specific (video_path, time_slot) to prevent re-run doubling,
        # while preserving 100% of counts and pending review items from all other slots/videos.
        self._events = replace_video_slot_events(
            existing_events=self._preserved_other_events,
            new_events=list(events),
            video_path=run_vid,
            target_slots=replaced_buckets,
        )
        self.unidentified_items = [
            e for e in self._events if e.routing_group == "unidentified" and not e.deleted
        ]

        # Recompute _slot_stats cleanly across ALL merged slots while preserving excluded_count
        excl_by_bucket: Dict[str, int] = {
            k: int(v.excluded_count) for k, v in self._preserved_other_slot_stats.items()
        }
        for k, v in slot_stats.items():
            excl_by_bucket[k] = int(v.excluded_count)

        rebuilt_stats: Dict[str, TimeSlotStats] = {
            k: TimeSlotStats(bucket_label=k, excluded_count=exc)
            for k, exc in excl_by_bucket.items()
        }
        for b in replaced_buckets:
            if b and b not in rebuilt_stats:
                rebuilt_stats[b] = TimeSlotStats(bucket_label=b)

        for ev in self._events:
            if ev.deleted or not ev.bucket_label:
                continue
            st = rebuilt_stats.get(ev.bucket_label)
            if st is None:
                st = TimeSlotStats(bucket_label=ev.bucket_label)
                rebuilt_stats[ev.bucket_label] = st
            if ev.routing_group == "valid":
                self._observed_buckets.add(ev.bucket_label)
                st.valid_total += 1
                if ev.vehicle_class in st.valid_by_class:
                    st.valid_by_class[ev.vehicle_class] += 1
                if 1 <= int(ev.direction_id) <= 12:
                    st.valid_by_direction[int(ev.direction_id)] = (
                        st.valid_by_direction.get(int(ev.direction_id), 0) + 1
                    )
            elif ev.routing_group == "unidentified":
                st.unidentified_count += 1

        self._slot_stats = {
            b: st
            for b, st in rebuilt_stats.items()
            if st.valid_total > 0
            or st.unidentified_count > 0
            or st.excluded_count > 0
            or b in self._observed_buckets
        }

        self._preserved_other_events = []
        self._preserved_other_slot_stats = {}
        self._active_run_slot_label = None
        self._active_run_video_path = ""
        if was_cancelled:
            self.progress_bar.setValue(min(99, max(0, int(round(final_pct)))))
            self.lbl_fps.setText(f"FPS: {avg_fps:.1f}")
            self.statusBar().showMessage(
                f"Đã dừng xử lý tại {final_pct:.1f}% — Tốc độ trung bình: {avg_fps:.1f} FPS"
            )
        else:
            self.progress_bar.setValue(100)
            self.lbl_fps.setText(f"FPS: {avg_fps:.1f}")
            self.statusBar().showMessage(
                f"Hoàn tất — Tốc độ xử lý trung bình: {avg_fps:.1f} FPS"
            )
        self.refresh_all_views()
        self.save_session()

        valid_n = sum(1 for e in self._events if e.routing_group == "valid" and not e.deleted)
        suspect_n = sum(1 for e in self._events if e.routing_group == "valid" and e.needs_review)
        prefix = f"Đã dừng tại {final_pct:.1f}%" if was_cancelled else "Hoàn tất đếm AI"
        self._log(
            f"{prefix} ({avg_fps:.1f} FPS)! Hợp lệ (xuất .xls): {valid_n} | "
            f"Chưa xác định (ghi chú): {len(self.unidentified_items)} | Cần duyệt nhanh: {suspect_n}."
        )
        if self._proc_worker is not None and self._proc_worker._tracker is not None:
            sg_summary = getattr(self._proc_worker._tracker, "last_uncertain_summary", "")
            if sg_summary:
                self._log(sg_summary)
        # Never block or force-popup review after a targeted slot run so user can run multiple slots freely
        if not was_cancelled and not was_targeted_slot and suspect_n > 0:
            self.open_review_dialog()

    def _refresh_slot_stats_table(self) -> None:
        buckets = sorted(self._slot_stats.keys())
        self.slot_stats_table.setRowCount(len(buckets))
        for r, bucket in enumerate(buckets):
            st = self._slot_stats[bucket]
            cls_summary = " ".join(
                f"{c.lower()}:{st.valid_by_class.get(c, 0)}"
                for c in VEHICLE_CLASSES
                if st.valid_by_class.get(c, 0) > 0
            ) or "-"
            dir_summary = " ".join(
                f"H{d}:{cnt}"
                for d, cnt in sorted(st.valid_by_direction.items())
                if cnt > 0
            ) or "-"

            vals = [
                bucket,
                str(st.valid_total),
                cls_summary,
                dir_summary,
                str(st.unidentified_count),
                str(st.excluded_count),
            ]
            for c_idx, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if c_idx in (1, 4, 5):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if c_idx == 1:
                    item.setForeground(QColor("#4ADE80"))
                elif c_idx == 4:
                    item.setForeground(QColor("#FBBF24"))
                elif c_idx == 5:
                    item.setForeground(QColor("#F87171"))
                self.slot_stats_table.setItem(r, c_idx, item)

    def _on_slot_stats_row_clicked(self, row: int, _col: int) -> None:
        item = self.slot_stats_table.item(row, 0)
        if item is None:
            return
        bucket = item.text().strip()
        idx = self.combo_unid_slot.findData(bucket)
        if idx >= 0:
            self.combo_unid_slot.setCurrentIndex(idx)
        else:
            # Slot has 0 unidentified items -> show empty filtered view for that slot
            self.combo_unid_slot.blockSignals(True)
            self.combo_unid_slot.addItem(f"{bucket} (0 chờ)", bucket)
            self.combo_unid_slot.setCurrentIndex(self.combo_unid_slot.count() - 1)
            self.combo_unid_slot.blockSignals(False)
            self._apply_unidentified_slot_filter()

    def _refresh_unidentified_table(
        self, unid_events: List[VehicleCountEvent], reset_filter: bool = False
    ) -> None:
        clean_unid = [e for e in unid_events if not e.deleted]
        self.unidentified_items = list(clean_unid)
        self._all_unidentified = list(clean_unid)
        prev_bucket = None if reset_filter else self.combo_unid_slot.currentData()

        counts_by_bucket: Dict[str, int] = {}
        for ev in self._all_unidentified:
            counts_by_bucket[ev.bucket_label] = counts_by_bucket.get(ev.bucket_label, 0) + 1
        total_pending = sum(counts_by_bucket.values())

        self.combo_unid_slot.blockSignals(True)
        self.combo_unid_slot.clear()
        self.combo_unid_slot.addItem(f"Tất cả khung giờ ({total_pending} chờ)", None)
        for b in sorted(counts_by_bucket.keys()):
            self.combo_unid_slot.addItem(f"{b} ({counts_by_bucket[b]} chờ)", b)
        if prev_bucket is not None and prev_bucket in counts_by_bucket:
            idx = self.combo_unid_slot.findData(prev_bucket)
            if idx >= 0:
                self.combo_unid_slot.setCurrentIndex(idx)
        else:
            self.combo_unid_slot.setCurrentIndex(0)
        self.combo_unid_slot.blockSignals(False)
        self._apply_unidentified_slot_filter()

    def _apply_unidentified_slot_filter(self) -> None:
        selected_bucket = self.combo_unid_slot.currentData()
        if selected_bucket is None:
            filtered = list(self._all_unidentified)
        else:
            filtered = [e for e in self._all_unidentified if e.bucket_label == selected_bucket]
        self._current_unidentified = filtered
        self.unidentified_table.setRowCount(len(filtered))
        for r, ev in enumerate(filtered):
            s_cls = (ev.suggested_class or "?").lower()
            s_dir = f"H{ev.suggested_direction}" if ev.suggested_direction else "?"
            vals = [
                ev.timestamp.strftime("%H:%M:%S"),
                f"#{ev.frame_index} ({ev.video_sec:.1f}s)",
                f"#{ev.track_id}",
                f"{s_cls} / {s_dir}",
                "; ".join(ev.review_reasons) or "Mơ hồ",
            ]
            for c_idx, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                item.setForeground(QColor("#FBBF24"))
                self.unidentified_table.setItem(r, c_idx, item)

    def _preview_unidentified_row(self, row: int, _col: int) -> None:
        unid = getattr(self, "_current_unidentified", [])
        if not (0 <= row < len(unid)):
            return
        ev = unid[row]
        self.open_review_dialog(focus_track_id=ev.track_id, focus_event=ev)

    def _export_training_crops(self) -> None:
        if not self._events:
            QMessageBox.information(
                self, "Chưa có dữ liệu", "Vui lòng xử lý video trước khi xuất ảnh huấn luyện."
            )
            return
        out_dir = QFileDialog.getExistingDirectory(
            self, "Chọn thư mục lưu dataset_ktri (chia theo F/D/S/R/E/W)"
        )
        if not out_dir:
            return
        target = os.path.join(out_dir, "dataset_ktri")
        saved_dir, count = export_dataset_crops(self._events, target)
        self._log(f"[DATASET] Đã xuất {count} ảnh cắt theo loại xe vào: {saved_dir}")
        QMessageBox.information(
            self,
            "Xuất ảnh huấn luyện thành công",
            f"Đã xuất {count} ảnh cắt chia theo thư mục F, D, S, R, E, W tại:\n{saved_dir}\n\n"
            "Bạn có thể huấn luyện mô hình phân loại 6 lớp và lưu tại models/ktri_6class.pt.",
        )

    def _export_unidentified_notes(self) -> None:
        unid = [e for e in self._events if e.routing_group == "unidentified"]
        if not unid:
            QMessageBox.information(
                self, "Không có dữ liệu", "Chưa có xe chưa xác định (Group 3) để xuất."
            )
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Xuất Báo cáo Xe Chưa xác định",
            "ktri_unidentified_review.html",
            "HTML Visual Report (*.html);;CSV Table (*.csv)",
        )
        if not path:
            return
        out = export_unidentified_report(self._events, path)
        self._log(f"[UNIDENTIFIED EXPORT] Đã xuất {len(unid)} xe chưa xác định ra: {out}")
        QMessageBox.information(
            self,
            "Xuất Báo cáo Thành công",
            f"Đã xuất {len(unid)} xe chưa xác định kèm thông tin đối chiếu:\n{out}",
        )

    # -----------------------------------------------------------------------
    # Step 3: Human-in-the-Loop Suspect Review Gallery
    # -----------------------------------------------------------------------

    def _refresh_dataset_status_ui(self) -> None:
        if hasattr(self, "lbl_dataset_main"):
            self.lbl_dataset_main.setText(self._dataset_collector.format_status())

    def _run_local_classifier_training(self) -> None:
        if self._is_busy() or (self._train_cls_worker is not None and self._train_cls_worker.isRunning()):
            return
        total_imgs = self._dataset_collector.total_count()
        if total_imgs < 6:
            QMessageBox.warning(
                self,
                "Chưa đủ ảnh tự học",
                f"Thư mục dataset_ktri/ hiện có {total_imgs} ảnh (cần ít nhất 6 ảnh đã duyệt để huấn luyện).",
            )
            return
        out_weights = str(get_app_dir() / "models" / "ktri_6class.pt")
        self._log(f"[TRAIN] Bắt đầu fine-tune yolo11n-cls.pt trên {total_imgs} ảnh -> {out_weights}...")
        self.btn_train_local_main.setEnabled(False)
        self.btn_train_local_main.setText("Đang Train RTX 3050...")
        self._train_cls_worker = LocalClassifierTrainWorker(
            data_dir=str(self._dataset_collector.dataset_dir),
            output_weights=out_weights,
            epochs=30,
        )
        self._train_cls_worker.finished_training.connect(self._on_local_cls_trained)
        self._train_cls_worker.failed.connect(self._on_local_cls_train_failed)
        self._train_cls_worker.start()

    def _on_local_cls_trained(self, weights_path: str) -> None:
        self.btn_train_local_main.setEnabled(True)
        self.btn_train_local_main.setText("Train lại AI Local (RTX 3050)")
        self._handle_hot_reload_cls_model(weights_path)
        QMessageBox.information(
            self,
            "Huấn luyện AI Local Thành công",
            f"Đã fine-tune & nạp nóng mô hình phân loại 6 lớp KTRI:\n{weights_path}",
        )

    def _on_local_cls_train_failed(self, err: str) -> None:
        self.btn_train_local_main.setEnabled(True)
        self.btn_train_local_main.setText("Train lại AI Local (RTX 3050)")
        self._log(f"[TRAIN LỖI] {err}")
        QMessageBox.warning(self, "Không thể huấn luyện AI Local", err)

    def _handle_hot_reload_cls_model(self, weights_path: str) -> None:
        self._cls_model_path = weights_path
        clf = TwoStageVehicleClassifier(cls_model_path=weights_path)
        clf.reload(weights_path)
        self._log(f"[HOT-RELOAD] Đã nạp nóng model phân loại 6 lớp: {weights_path}")

    def _on_round2_config_changed(self, api_key: str, model_id: str) -> None:
        self._gemini_api_key = str(api_key or DEFAULT_GEMINI_API_KEY)
        self._round2_model = str(model_id or DEFAULT_ROUND2_MODEL)
        self._save_session()

    def _sync_state_from_events(self, removed_entire_bucket: Optional[str] = None) -> None:
        """Rebuild `_slot_stats`, `_observed_buckets`, tables, and `session_state.json` from `self._events`."""
        if removed_entire_bucket:
            self._slot_stats.pop(removed_entire_bucket, None)
            self._observed_buckets.discard(removed_entire_bucket)

        for st in self._slot_stats.values():
            st.valid_total = 0
            st.valid_by_class = {c: 0 for c in VEHICLE_CLASSES}
            st.valid_by_direction = {}
            st.unidentified_count = 0

        for ev in self._events:
            if ev.deleted:
                continue
            st = self._slot_stats.get(ev.bucket_label)
            if st is None:
                st = TimeSlotStats(bucket_label=ev.bucket_label)
                self._slot_stats[ev.bucket_label] = st
            if ev.routing_group == "valid":
                self._observed_buckets.add(ev.bucket_label)
                st.valid_total += 1
                if ev.vehicle_class in st.valid_by_class:
                    st.valid_by_class[ev.vehicle_class] += 1
                st.valid_by_direction[ev.direction_id] = (
                    st.valid_by_direction.get(ev.direction_id, 0) + 1
                )
            elif ev.routing_group == "unidentified":
                st.unidentified_count += 1

        # Prune completely empty buckets removed by slot deletion
        empty_unobserved = [
            b
            for b, st in self._slot_stats.items()
            if st.valid_total == 0
            and st.unidentified_count == 0
            and st.excluded_count == 0
            and b not in self._observed_buckets
        ]
        for b in empty_unobserved:
            self._slot_stats.pop(b, None)

        self._refresh_dataset_status_ui()
        self.refresh_all_views()
        self.save_session()

    def refresh_all_views(self, reset_unid_filter: bool = False) -> None:
        """Synchronize all summary tables, slot tables, review dropdowns/queues, and top HUD counters."""
        self.unidentified_items = [
            e for e in self._events if e.routing_group == "unidentified" and not e.deleted
        ]
        self._refresh_slot_stats_table()
        self._refresh_unidentified_table(self.unidentified_items, reset_filter=reset_unid_filter)
        self._update_bucket_filter()
        self._refresh_summary_table()
        self._refresh_live_hud_from_events()
        self._refresh_button_states()

    def _prompt_reset_single_slot(self) -> None:
        if self._warn_if_busy("Reset theo khung giờ"):
            return
        slots = sorted(
            {k for k in self._slot_stats.keys() if k}
            | {b for b in self._observed_buckets if b}
            | {e.bucket_label for e in self._events if e.bucket_label and not e.deleted}
        )
        if not slots:
            QMessageBox.information(
                self, "Chưa có dữ liệu", "Hiện chưa có dữ liệu khung giờ nào để reset."
            )
            return
        slot_key, ok = QInputDialog.getItem(
            self,
            "Reset theo khung giờ",
            "Chọn khung giờ cần xóa sạch dữ liệu:",
            slots,
            0,
            False,
        )
        if not ok or not slot_key:
            return
        reply = QMessageBox.question(
            self,
            "Xác nhận Reset theo khung giờ",
            (
                f"Bạn có chắc chắn muốn XÓA TOÀN BỘ dữ liệu của khung giờ:\n"
                f"  • {slot_key}\n\n"
                f"Phạm vi xóa bao gồm:\n"
                f"  - Tất cả xe Hợp lệ đã đếm của khung {slot_key}\n"
                f"  - Tất cả xe Chưa XĐ / Chờ duyệt của khung {slot_key}\n"
                f"  - Bộ đếm Loại trừ (X) và thống kê khung {slot_key}\n"
                f"  - Cập nhật & ghi đè trực tiếp vào file lưu phiên (checkpoint)."
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.reset_slot_data(slot_key)

    def reset_slot_data(self, slot_key: str) -> None:
        """Delete all counted events, pending review items, and counters for `slot_key` and persist."""
        if not slot_key:
            return
        self._slot_stats.pop(slot_key, None)
        self._observed_buckets.discard(slot_key)
        self._events = [e for e in self._events if e.bucket_label != slot_key]
        self.unidentified_items = [
            e for e in self._events if e.routing_group == "unidentified" and not e.deleted
        ]
        self.save_session()
        self.refresh_all_views()
        self._log(f"[RESET] Đã xóa dữ liệu khung giờ {slot_key} và cập nhật file lưu phiên.")

    def _prompt_reset_empty_bucket_data(self) -> None:
        if self._warn_if_busy("Xóa dữ liệu không có khung giờ"):
            return
        empty_evs = [e for e in self._events if not str(e.bucket_label or "").strip()]
        has_empty_stat = any(not str(k or "").strip() for k in self._slot_stats.keys())
        if not empty_evs and not has_empty_stat:
            QMessageBox.information(
                self,
                "Không có dữ liệu trống khung giờ",
                "Hiện không có sự kiện hoặc thống kê nào bị trống khung giờ (bucket_label rỗng).",
            )
            return
        reply = QMessageBox.question(
            self,
            "Xác nhận xóa dữ liệu không có khung giờ",
            (
                f"Bạn có chắc chắn muốn XÓA {len(empty_evs)} bản ghi không có khung giờ (bucket_label rỗng)?\n"
                f"Thao tác này sẽ cập nhật lại file lưu phiên (checkpoint)."
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.reset_empty_bucket_data()

    def reset_empty_bucket_data(self) -> int:
        """Delete all events and slot stats whose `bucket_label` is empty/whitespace and persist."""
        before = len(self._events)
        self._events = [e for e in self._events if str(e.bucket_label or "").strip()]
        removed = before - len(self._events)
        for k in [k for k in self._slot_stats.keys() if not str(k or "").strip()]:
            self._slot_stats.pop(k, None)
        self._observed_buckets = {b for b in self._observed_buckets if str(b or "").strip()}
        self.unidentified_items = [
            e for e in self._events if e.routing_group == "unidentified" and not e.deleted
        ]
        self.save_session()
        self.refresh_all_views()
        self._log(f"[RESET] Đã xóa {removed} bản ghi không có khung giờ và cập nhật file lưu phiên.")
        return removed

    def _backup_checkpoint_before_reset(self) -> Optional[str]:
        """Copy the current checkpoint file to a timestamped `.bak` file before Reset All."""
        src = self._session_mgr.session_path
        if not src.is_file():
            return None
        ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        bak_path = src.with_name(f"{src.stem}_{ts_tag}.bak")
        try:
            shutil.copy2(src, bak_path)
            return str(bak_path)
        except OSError:
            return None

    def _prompt_reset_all_data(self) -> None:
        if self._warn_if_busy("Reset tất cả (All)"):
            return
        reply = QMessageBox.question(
            self,
            "Xác nhận Reset Tất cả (All)",
            (
                "Bạn có chắc chắn muốn XÓA SẠCH TOÀN BỘ dữ liệu đếm của phiên hiện tại?\n\n"
                "Phạm vi xóa bao gồm:\n"
                "  - Toàn bộ xe Hợp lệ, Bảng Tổng hợp 12 Hướng x 6 Loại\n"
                "  - Toàn bộ danh sách Xe Chưa XĐ / Chờ duyệt\n"
                "  - Toàn bộ bộ đếm Loại trừ (X) của mọi khung giờ\n"
                "  - Tự động sao lưu checkpoint cũ sang file .bak kèm thời gian trước khi ghi rỗng."
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.reset_all_session_data()

    def reset_all_session_data(self) -> Optional[str]:
        """Backup checkpoint to a timestamped `.bak`, clear all session counts, and persist empty state."""
        bak_path = self._backup_checkpoint_before_reset()
        self._events.clear()
        self.unidentified_items.clear()
        self._slot_stats.clear()
        self._observed_buckets.clear()
        self._preserved_other_events.clear()
        self._preserved_other_slot_stats.clear()
        self.progress_bar.setValue(0)
        self.lbl_clock.setText("Đồng hồ OCR: --:--:--")
        self.lbl_bucket.setText("Khung 15p: --:--~--:--")
        self.save_session()
        self.refresh_all_views(reset_unid_filter=True)
        if bak_path:
            self._log(f"[RESET] Đã sao lưu checkpoint cũ tới: {bak_path}")
        self._log("[RESET] Đã xóa sạch toàn bộ dữ liệu đếm & cập nhật file lưu phiên.")
        return bak_path

    def open_review_dialog(
        self,
        focus_track_id: Optional[int] = None,
        focus_event: Optional[VehicleCountEvent] = None,
    ) -> None:
        if not self._events:
            return
        flagged_n = sum(
            1
            for e in self._events
            if e.needs_review or e.routing_group == "unidentified" or e.deleted
        )
        if flagged_n == 0:
            QMessageBox.information(
                self, "Không có xe cần duyệt", "Không có xe nghi ngờ hoặc chưa xác định nào trong hàng đợi."
            )
            return
        dlg = ReviewDialog(
            self._events,
            parent=self,
            focus_track_id=focus_track_id,
            video_path=self.edit_video.text().strip(),
            arrows=self._arrows,
            initial_bucket=self.combo_unid_slot.currentData(),
            focus_event=focus_event,
            initial_api_key=self._gemini_api_key,
            initial_round2_model=self._round2_model,
            dataset_collector=self._dataset_collector,
            on_state_mutated_cb=self._sync_state_from_events,
            on_config_changed_cb=self._on_round2_config_changed,
            on_model_retrained_cb=self._handle_hot_reload_cls_model,
        )
        dlg.exec()
        self._sync_state_from_events(None)
        self._log("Đã cập nhật & gộp kết quả duyệt nhanh vào bảng tổng hợp KTRI (.xls).")

    # -----------------------------------------------------------------------
    # Step 4: Legacy .xls Export via win32com.client
    # -----------------------------------------------------------------------

    def export_to_excel(self) -> None:
        if not self._is_scene_currently_valid():
            QMessageBox.critical(self, "Bị chặn xuất Excel", SCENE_MISMATCH_MESSAGE)
            self._refresh_button_states()
            return
        if not self._events:
            QMessageBox.warning(self, "Chưa có dữ liệu", "Vui lòng xử lý video trước khi xuất .xls.")
            return
        tpl = self.edit_tpl.text().strip()
        out = self.edit_out.text().strip()
        if not tpl or not out:
            QMessageBox.warning(self, "Thiếu đường dẫn", "Vui lòng chọn File mẫu .xls và Đường dẫn xuất.")
            return
        if self._is_busy():
            return

        # Immediately stop background time-slot scanner so EasyOCR never starves YOLO inference
        if self._slot_scan_worker is not None and self._slot_scan_worker.isRunning():
            self._slot_scan_worker.request_cancel()
            self._slot_scan_worker.wait(1500)
            self._log("[TIME SLOTS] Đã tạm dừng quét khung giờ nền để ưu tiên tốc độ đếm xe AI.")

        self._log(f"Đang xuất số liệu sang Excel COM (.xls): {out} ...")
        self._export_worker = ExcelExportWorker(
            template_path=tpl,
            output_path=out,
            events=self._events,
            observed_buckets=self._observed_buckets or None,
            zero_fill_unobserved=self.chk_zero_fill.isChecked(),
        )
        self._export_worker.finished_export.connect(self._on_export_finished)
        self._export_worker.failed.connect(self._on_worker_error)
        self._export_worker.start()
        self._refresh_button_states()

    @staticmethod
    def _open_output_in_explorer(out_path: str) -> None:
        full_p = os.path.abspath(out_path)
        try:
            if os.path.isfile(full_p):
                subprocess.Popen(["explorer", f"/select,{full_p}"])
            else:
                folder = os.path.dirname(full_p)
                if os.path.isdir(folder):
                    os.startfile(folder)
        except Exception:
            folder = os.path.dirname(full_p)
            if os.path.isdir(folder):
                try:
                    os.startfile(folder)
                except Exception:
                    pass

    def _on_export_finished(self, report: ExportReport) -> None:
        self._refresh_button_states()
        full_out = os.path.abspath(report.output_path)
        msg = (
            f"Xuất file .xls thành công!\n\n"
            f"Đường dẫn đầy đủ:\n{full_out}\n\n"
            f"Sheets đã ghi: {', '.join(report.sheets_written)}\n"
            f"Số ô đã cập nhật: {report.cells_updated}\n"
            f"Tổng số xe đã ghi vào biểu mẫu: {report.total_events_written}\n"
            f"(Các sheet 'result', '임시', 'U턴' và macro VBA được giữ nguyên vẹn 100%)"
        )
        if report.outside_template_buckets:
            extras = ", ".join(
                f"{k}: {v} xe" for k, v in sorted(report.outside_template_buckets.items())
            )
            msg += f"\n\nLưu ý khung giờ ngoài 24 slot mẫu KTRI: {extras}"

        self._log(f"[EXPORT OK] {full_out} ({report.total_events_written} xe).")
        box = QMessageBox(self)
        box.setWindowTitle("Xuất Excel Thành công")
        box.setIcon(QMessageBox.Icon.Information)
        box.setText(msg)
        btn_open_dir = box.addButton("Mở thư mục chứa file", QMessageBox.ButtonRole.ActionRole)
        btn_ok = box.addButton("Đóng", QMessageBox.ButtonRole.AcceptRole)
        box.setDefaultButton(btn_ok)
        box.exec()
        if box.clickedButton() == btn_open_dir:
            self._open_output_in_explorer(full_out)

    def _on_worker_error(self, err: str) -> None:
        self._refresh_button_states()
        self._log(f"[LỖI] {err}")
        QMessageBox.critical(self, "Lỗi thực thi", err)

    # -----------------------------------------------------------------------
    # Summary Table Helpers
    # -----------------------------------------------------------------------

    def _update_bucket_filter(self) -> None:
        self.bucket_filter.blockSignals(True)
        current = self.bucket_filter.currentText()
        self.bucket_filter.clear()
        self.bucket_filter.addItem("Tất cả khung giờ")
        all_known_buckets = sorted(set(self._observed_buckets) | set(self._slot_stats.keys()))
        for b in all_known_buckets:
            if b:
                self.bucket_filter.addItem(b)
        idx = self.bucket_filter.findText(current)
        if idx >= 0:
            self.bucket_filter.setCurrentIndex(idx)
        self.bucket_filter.blockSignals(False)

    def _refresh_summary_table(self) -> None:
        selected_bucket = (
            self.bucket_filter.currentText()
            if self.bucket_filter.currentIndex() > 0
            else None
        )
        agg = aggregate_counts(self._events)

        totals_by_dir: Dict[int, Dict[str, int]] = {
            d: {c: 0 for c in VEHICLE_CLASSES} for d in range(1, 13)
        }
        for bucket, dir_map in agg.items():
            if selected_bucket is not None and bucket != selected_bucket:
                continue
            for did, cls_map in dir_map.items():
                for c in VEHICLE_CLASSES:
                    totals_by_dir[did][c] += cls_map.get(c, 0)

        grand_cls = {c: 0 for c in VEHICLE_CLASSES}
        for row_idx, did in enumerate(range(1, 13)):
            self.summary_table.setItem(row_idx, 0, QTableWidgetItem(f"Hướng {did}"))
            row_sum = 0
            for col_idx, c in enumerate(VEHICLE_CLASSES, start=1):
                val = totals_by_dir[did][c]
                row_sum += val
                grand_cls[c] += val
                item = QTableWidgetItem(str(val))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.summary_table.setItem(row_idx, col_idx, item)
            sum_item = QTableWidgetItem(str(row_sum))
            sum_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.summary_table.setItem(row_idx, 7, sum_item)

        # Grand total row (row 12)
        tot_lbl = QTableWidgetItem("TỔNG")
        self.summary_table.setItem(12, 0, tot_lbl)
        grand_total = 0
        for col_idx, c in enumerate(VEHICLE_CLASSES, start=1):
            val = grand_cls[c]
            grand_total += val
            item = QTableWidgetItem(str(val))
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.summary_table.setItem(12, col_idx, item)
        gt_item = QTableWidgetItem(str(grand_total))
        gt_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.summary_table.setItem(12, 7, gt_item)

        self.lbl_table_total.setText(f"Tổng cộng: {grand_total} xe")


def _apply_dark_palette(app: QApplication) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#111827"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#F3F4F6"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#1F2937"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#111827"))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor("#1F2937"))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor("#F9FAFB"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#F9FAFB"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#374151"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#F9FAFB"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#2563EB"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
    app.setPalette(palette)


def main() -> int:
    try:
        import certifi

        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
    except ImportError:
        pass

    app = QApplication(sys.argv)
    _apply_dark_palette(app)
    win = KtriMainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
