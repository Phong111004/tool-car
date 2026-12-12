"""Pro Multi-Slot Spotlight Reviewer with Round-2 Gemini/Local AI & Active Self-Learning."""

from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional, Tuple

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QKeySequence, QPixmap, QShortcut
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QStyle,
    QVBoxLayout,
    QWidget,
)

from core.classifier import TwoStageVehicleClassifier
from core.dataset_collector import DatasetCollector
from core.models import (
    ArrowPolyline,
    KTRI_RIGHT_HAND_KEYMAP,
    VEHICLE_CLASSES,
    VEHICLE_CLASS_INFO,
    VehicleCountEvent,
    load_image_unicode,
)
from core.round2_verifier import (
    DEFAULT_GEMINI_API_KEY,
    DEFAULT_ROUND2_MODEL,
    ROUND2_MODEL_CHOICES,
    Round2BatchReport,
    Round2Verifier,
    normalize_round2_model,
)
from core.session_manager import get_app_dir
from train_ktri_cls import train_ktri_classifier
from ui.arrow_editor import bgr_to_qpixmap
from ui.spotlight_player import SpotlightClipPlayer


class Round2VerifyWorker(QThread):
    """Background worker running Round-2 Gemini 3x4 Grid / Local AI batch verification."""

    progress = pyqtSignal(int, int)
    batch_completed = pyqtSignal(object, object)  # (List[VehicleCountEvent], Round2BatchReport)
    status_message = pyqtSignal(str)
    finished_batch = pyqtSignal(object)  # Round2BatchReport
    failed = pyqtSignal(str)

    def __init__(
        self,
        events: List[VehicleCountEvent],
        model_id: str,
        api_key: str,
        fallback_video_path: str,
        dataset_collector: DatasetCollector,
        arrows: Optional[List[ArrowPolyline]] = None,
    ) -> None:
        super().__init__()
        self.events = events
        self.model_id = model_id
        self.api_key = api_key
        self.fallback_video_path = fallback_video_path
        self.dataset_collector = dataset_collector
        self.arrows = list(arrows or [])
        self._cancelled = False

    def request_cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            verifier = Round2Verifier(
                model_id=self.model_id,
                api_key=self.api_key,
                dataset_collector=self.dataset_collector,
            )
            report = verifier.verify_events(
                events=self.events,
                fallback_video_path=self.fallback_video_path,
                arrows=self.arrows,
                progress_cb=lambda cur, tot: self.progress.emit(cur, tot),
                batch_completed_cb=lambda b_evs, rep: self.batch_completed.emit(b_evs, rep),
                status_cb=lambda msg: self.status_message.emit(msg),
                is_cancelled_cb=lambda: self._cancelled,
            )
            self.finished_batch.emit(report)
        except Exception as exc:
            self.failed.emit(str(exc))


class LocalClassifierTrainWorker(QThread):
    """Background worker fine-tuning `yolo11n-cls.pt` on `dataset_ktri/` into `models/ktri_6class.pt`."""

    finished_training = pyqtSignal(str)  # saved weights path
    failed = pyqtSignal(str)

    def __init__(self, data_dir: str, output_weights: str, epochs: int = 30) -> None:
        super().__init__()
        self.data_dir = data_dir
        self.output_weights = output_weights
        self.epochs = epochs

    def run(self) -> None:
        try:
            out_pt = train_ktri_classifier(
                data_dir=self.data_dir,
                base_model="yolo11n-cls.pt",
                output_weights=self.output_weights,
                epochs=self.epochs,
            )
            self.finished_training.emit(str(out_pt))
        except Exception as exc:
            self.failed.emit(str(exc))


class ReviewDialog(QDialog):
    """Fast keyboard-driven Spotlight Reviewer with Round-2 AI, Active Self-Learning,
    Time-Slot Deletion, Multi-Select Bulk Delete, `Ctrl+Z` Undo, and `H` / `Z` Toggles.

    Keyboard Shortcuts:
      - F, D, S, R, E, W (or J, K, L, U, I, O): Change vehicle class & 1s merge
      - 1..9, 0 (10), - (11), = (12): Change direction ID 1..12
      - Space: Approve current item (auto-saves verified crop into `dataset_ktri/`)
      - Del / X: Delete current item or bulk-delete selected items (`Ctrl`/`Shift`+Click)
      - Ctrl + Z: Undo last approve / edit / delete / slot-delete action
      - H: Toggle yellow bounding box, ID badge & trajectory ON/OFF
      - Z: Toggle 2.5x distant-vehicle zoom ON/OFF
      - P: Play / Pause spotlight clip
      - Left / Right: Previous / Next item
    """

    def __init__(
        self,
        events: List[VehicleCountEvent],
        parent: Optional[QWidget] = None,
        focus_track_id: Optional[int] = None,
        video_path: str = "",
        arrows: Optional[List[ArrowPolyline]] = None,
        initial_bucket: Optional[str] = None,
        focus_event: Optional[VehicleCountEvent] = None,
        initial_api_key: str = DEFAULT_GEMINI_API_KEY,
        initial_round2_model: str = DEFAULT_ROUND2_MODEL,
        dataset_collector: Optional[DatasetCollector] = None,
        on_state_mutated_cb: Optional[Callable[[Optional[str]], None]] = None,
        on_config_changed_cb: Optional[Callable[[str, str], None]] = None,
        on_model_retrained_cb: Optional[Callable[[str], None]] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Duyệt Nhanh Xe Nghi ngờ & Chưa xác định (Pro Multi-Slot Spotlight Reviewer)")
        self.setWindowFlag(Qt.WindowType.WindowMinimizeButtonHint, True)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self._initial_fit_done: bool = False

        self._all_events = events
        self._video_path = video_path
        self._arrows: List[ArrowPolyline] = list(arrows or [])
        self._loaded_event_key: Optional[Tuple[int, int, str, int]] = None
        self._initial_bucket: Optional[str] = initial_bucket
        self._initial_api_key: str = str(initial_api_key or DEFAULT_GEMINI_API_KEY)
        self._initial_round2_model: str = normalize_round2_model(initial_round2_model)
        self._dataset_collector: DatasetCollector = dataset_collector or DatasetCollector()
        self._on_state_mutated_cb = on_state_mutated_cb
        self._on_config_changed_cb = on_config_changed_cb
        self._on_model_retrained_cb = on_model_retrained_cb

        self._round2_worker: Optional[Round2VerifyWorker] = None
        self._train_worker: Optional[LocalClassifierTrainWorker] = None
        self._round2_pre_snapshot: Optional[Tuple[List[Tuple[VehicleCountEvent, Tuple]], set[int]]] = None

        self._review_event_ids: set[int] = set()
        self._suspect_indices: List[int] = []
        self._rebuild_suspect_indices()

        # Full initial snapshot for "Hủy thay đổi" + Undo stack for `Ctrl + Z`
        self._initial_full_snapshot = self._capture_full_snapshot()
        self._undo_stack: List[Tuple[Tuple[List[Tuple[VehicleCountEvent, Tuple]], set[int]], Optional[str], int]] = []

        self._filtered_positions: List[int] = []
        self._current_pos: int = -1
        self._class_buttons: Dict[str, QPushButton] = {}
        self._dir_buttons: Dict[int, QPushButton] = {}

        self._build_ui()
        self._fit_within_available_screen()
        self._setup_shortcuts()
        self._refresh_dataset_label()
        self._refresh_slot_combo(select_bucket=self._initial_bucket)
        self._refresh_filter()
        if focus_event is not None:
            self._focus_event_obj(focus_event)
        elif focus_track_id is not None:
            self._focus_track(focus_track_id)

    def _fit_within_available_screen(self) -> None:
        """Size and center the Spotlight dialog strictly inside `availableGeometry()` (`<= 94%` height)."""
        screen = (
            self.screen()
            or (self.parentWidget().screen() if self.parentWidget() is not None else None)
            or QApplication.primaryScreen()
        )
        if screen is None:
            self.resize(1240, 740)
            return

        avail = screen.availableGeometry()
        max_outer_h = max(480, int(avail.height() * 0.94))
        max_outer_w = max(840, int(avail.width() * 0.96))

        style = self.style()
        frame_h = (
            style.pixelMetric(QStyle.PixelMetric.PM_TitleBarHeight)
            + 2 * style.pixelMetric(QStyle.PixelMetric.PM_DefaultFrameWidth)
            + 8
            if style is not None
            else 38
        )
        frame_w = (
            2 * style.pixelMetric(QStyle.PixelMetric.PM_DefaultFrameWidth) + 12
            if style is not None
            else 16
        )

        max_client_h = max(440, max_outer_h - frame_h)
        max_client_w = max(820, max_outer_w - frame_w)

        target_w = min(1280, max_client_w)
        target_h = min(760, max_client_h)
        self.resize(target_w, target_h)

        outer_w = target_w + frame_w
        outer_h = target_h + frame_h
        pos_x = avail.x() + max(0, (avail.width() - outer_w) // 2)
        pos_y = avail.y() + max(0, (avail.height() - outer_h) // 2)
        if pos_y + outer_h > avail.bottom() + 1:
            pos_y = max(avail.y(), avail.bottom() + 1 - outer_h)
        self.move(pos_x, pos_y)

    def _rebuild_suspect_indices(self) -> None:
        for ev in self._all_events:
            if ev.needs_review or ev.routing_group == "unidentified" or ev.deleted:
                self._review_event_ids.add(id(ev))
        self._suspect_indices = [
            i
            for i, ev in enumerate(self._all_events)
            if id(ev) in self._review_event_ids
        ]

    @staticmethod
    def _pack_event_fields(ev: VehicleCountEvent) -> Tuple:
        return (
            ev.vehicle_class,
            ev.direction_id,
            ev.deleted,
            ev.reviewed,
            ev.routing_group,
            ev.needs_review,
            list(ev.review_reasons),
            ev.suggested_class,
            ev.suggested_direction,
            float(ev.confidence),
        )

    @staticmethod
    def _unpack_event_fields(ev: VehicleCountEvent, fields: Tuple) -> None:
        (
            ev.vehicle_class,
            ev.direction_id,
            ev.deleted,
            ev.reviewed,
            ev.routing_group,
            ev.needs_review,
            reasons,
            ev.suggested_class,
            ev.suggested_direction,
            ev.confidence,
        ) = fields
        ev.review_reasons = list(reasons)

    def _capture_full_snapshot(self) -> Tuple[List[Tuple[VehicleCountEvent, Tuple]], set[int]]:
        return (
            [(ev, self._pack_event_fields(ev)) for ev in self._all_events],
            set(self._review_event_ids),
        )

    def _restore_full_snapshot(self, snap: Tuple[List[Tuple[VehicleCountEvent, Tuple]], set[int]]) -> None:
        ev_pairs, saved_ids = snap
        self._all_events[:] = [ev for (ev, _f) in ev_pairs]
        for ev, fields in ev_pairs:
            self._unpack_event_fields(ev, fields)
        self._review_event_ids = set(saved_ids)
        self._rebuild_suspect_indices()

    def _push_undo_snapshot(self) -> None:
        cur_bucket = self.slot_combo.currentData() if hasattr(self, "slot_combo") else None
        self._undo_stack.append((self._capture_full_snapshot(), cur_bucket, self._current_pos))
        if len(self._undo_stack) > 60:
            self._undo_stack.pop(0)
        if hasattr(self, "btn_undo"):
            self.btn_undo.setEnabled(True)

    def undo_last_action(self) -> bool:
        """Revert the most recent approve, edit, bulk-delete, Round-2, or slot-delete action (`Ctrl+Z`)."""
        if not self._undo_stack:
            return False
        snap, prev_bucket, prev_pos = self._undo_stack.pop()
        self._restore_full_snapshot(snap)
        self._refresh_slot_combo(select_bucket=prev_bucket)
        self._refresh_filter()
        if self._filtered_positions and 0 <= prev_pos < len(self._filtered_positions):
            self._current_pos = prev_pos
            self.queue_list.setCurrentRow(prev_pos)
            self._render_current()
        if hasattr(self, "btn_undo"):
            self.btn_undo.setEnabled(bool(self._undo_stack))
        self._notify_state_mutated(None)
        return True

    def _notify_state_mutated(self, deleted_Entire_bucket: Optional[str] = None) -> None:
        if self._on_state_mutated_cb is not None:
            self._on_state_mutated_cb(deleted_Entire_bucket)

    def _emit_config_changed(self) -> None:
        if self._on_config_changed_cb is not None:
            model_id = str(self.round2_model_combo.currentData() or DEFAULT_ROUND2_MODEL)
            api_key = self.api_key_edit.text().strip() or DEFAULT_GEMINI_API_KEY
            self._on_config_changed_cb(api_key, model_id)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 8)
        root.setSpacing(5)

        # Row 1: Stats, Time-Slot Selector, Delete Slot Button, Filter, Undo & Auto-Advance
        top_bar = QHBoxLayout()
        top_bar.setSpacing(6)
        self.lbl_stats = QLabel()
        self.lbl_stats.setStyleSheet("font-weight: bold; font-size: 13px; color: #F9FAFB;")
        top_bar.addWidget(self.lbl_stats, 1)

        top_bar.addWidget(QLabel("Khung giờ:"))
        self.slot_combo = QComboBox()
        self.slot_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slot_combo.setMinimumWidth(170)
        self.slot_combo.currentIndexChanged.connect(self._refresh_filter)
        top_bar.addWidget(self.slot_combo)

        self.btn_delete_slot = QPushButton("Xóa khung giờ...")
        self.btn_delete_slot.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_delete_slot.setStyleSheet(
            "background-color: #7F1D1D; color: #FECACA; font-weight: bold; padding: 3px 8px; border-radius: 4px;"
        )
        self.btn_delete_slot.setToolTip(
            "Xóa riêng hàng đợi Chưa XĐ hoặc xóa toàn bộ dữ liệu của một khung giờ không cần thiết"
        )
        self.btn_delete_slot.clicked.connect(self._prompt_delete_time_slot)
        top_bar.addWidget(self.btn_delete_slot)

        top_bar.addWidget(QLabel("Bộ lọc:"))
        self.filter_combo = QComboBox()
        self.filter_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.filter_combo.addItem("Chưa duyệt (Còn chờ)", "pending")
        self.filter_combo.addItem("Tất cả", "all")
        self.filter_combo.addItem("Đã duyệt", "approved")
        self.filter_combo.addItem("Đã xóa", "deleted")
        self.filter_combo.addItem("Chỉ Xe Chưa xác định (Group 3)", "unidentified")
        self.filter_combo.setCurrentIndex(0)  # Default strictly to "Chưa duyệt (Còn chờ)"
        self.filter_combo.currentIndexChanged.connect(self._refresh_filter)
        top_bar.addWidget(self.filter_combo)

        self.btn_undo = QPushButton("Hoàn tác (Ctrl+Z)")
        self.btn_undo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_undo.setEnabled(False)
        self.btn_undo.clicked.connect(self.undo_last_action)
        top_bar.addWidget(self.btn_undo)

        self.chk_auto_advance = QCheckBox("Tự chuyển sau phím loại xe")
        self.chk_auto_advance.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.chk_auto_advance.setChecked(True)
        top_bar.addWidget(self.chk_auto_advance)

        root.addLayout(top_bar)

        # Row 2: Round-2 Multi-Model Verifier (Gemini 3.5 Flash-Lite/Flash 3x4 Grid & Local AI) + Self-Learning Bar
        r2_frame = QFrame()
        r2_frame.setStyleSheet(
            "QFrame { background-color: #1E293B; border: 1px solid #334155; border-radius: 6px; padding: 2px 4px; }"
        )
        r2_bar = QHBoxLayout(r2_frame)
        r2_bar.setContentsMargins(6, 2, 6, 2)
        r2_bar.setSpacing(6)

        lbl_r2 = QLabel("Vòng 2 — Model duyệt:")
        lbl_r2.setStyleSheet("font-weight: bold; color: #38BDF8;")
        r2_bar.addWidget(lbl_r2)

        self.round2_model_combo = QComboBox()
        self.round2_model_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.round2_model_combo.setMinimumWidth(225)
        for label, model_id in ROUND2_MODEL_CHOICES:
            self.round2_model_combo.addItem(label, model_id)
        idx_m = self.round2_model_combo.findData(self._initial_round2_model)
        if idx_m >= 0:
            self.round2_model_combo.setCurrentIndex(idx_m)
        self.round2_model_combo.currentIndexChanged.connect(lambda _i: self._on_round2_model_changed())
        r2_bar.addWidget(self.round2_model_combo)

        r2_bar.addWidget(QLabel("API Key:"))
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("Gemini API Key (hỗ trợ cả khóa AQ... và AIza...)")
        self.api_key_edit.setText(self._initial_api_key)
        self.api_key_edit.setMinimumWidth(180)
        self.api_key_edit.editingFinished.connect(self._emit_config_changed)
        r2_bar.addWidget(self.api_key_edit, 1)

        self.btn_toggle_key = QPushButton("Hiện")
        self.btn_toggle_key.setCheckable(True)
        self.btn_toggle_key.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_toggle_key.setFixedWidth(46)
        self.btn_toggle_key.toggled.connect(
            lambda checked: self.api_key_edit.setEchoMode(
                QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
            )
        )
        r2_bar.addWidget(self.btn_toggle_key)

        self.btn_round2_verify = QPushButton("Duyệt tự động Vòng 2")
        self.btn_round2_verify.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_round2_verify.setStyleSheet(
            "background-color: #0284C7; color: white; font-weight: bold; padding: 4px 11px; border-radius: 4px;"
        )
        self.btn_round2_verify.setToolTip(
            "Đóng gói thẻ 2-trong-1 (2x2 = 4 xe/lượt) gửi Gemini REST API; chỉ tự động duyệt khi class_conf >= 0.90 và dir_conf >= 0.90"
        )
        self.btn_round2_verify.clicked.connect(self.run_round2_verification)
        r2_bar.addWidget(self.btn_round2_verify)

        self.btn_undo_round2 = QPushButton("Hoàn tác Vòng 2")
        self.btn_undo_round2.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_undo_round2.setEnabled(False)
        self.btn_undo_round2.setStyleSheet(
            "background-color: #B45309; color: white; font-weight: bold; padding: 4px 9px; border-radius: 4px;"
        )
        self.btn_undo_round2.setToolTip("Hoàn tác toàn bộ kết quả của lượt Duyệt tự động Vòng 2 gần nhất")
        self.btn_undo_round2.clicked.connect(self.undo_round2_pass)
        r2_bar.addWidget(self.btn_undo_round2)

        self.lbl_dataset_status = QLabel()
        self.lbl_dataset_status.setStyleSheet("color: #4ADE80; font-size: 11px; font-weight: bold;")
        r2_bar.addWidget(self.lbl_dataset_status)

        self.btn_retrain_local = QPushButton("Train lại AI Local (RTX 3050)")
        self.btn_retrain_local.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_retrain_local.setStyleSheet(
            "background-color: #7C3AED; color: white; font-weight: bold; padding: 4px 10px; border-radius: 4px;"
        )
        self.btn_retrain_local.setToolTip(
            "Huấn luyện yolo11n-cls.pt trên dataset_ktri/ bằng GPU RTX 3050 và nạp nóng models/ktri_6class.pt"
        )
        self.btn_retrain_local.clicked.connect(self.run_local_retraining)
        r2_bar.addWidget(self.btn_retrain_local)

        root.addWidget(r2_frame)

        # Main 3-column workspace: Queue (Extended Multi-Select) | Spotlight Clip + Crop | Controls
        body = QHBoxLayout()
        body.setSpacing(8)

        self.queue_list = QListWidget()
        self.queue_list.setFixedWidth(272)
        self.queue_list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.queue_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.queue_list.setStyleSheet(
            "QListWidget { background-color: #0F172A; border: 1px solid #334155; border-radius: 6px; padding: 2px; }"
            "QListWidget::item { padding: 4px 6px; border-radius: 4px; margin: 1px 0px; }"
            "QListWidget::item:selected { border: 1px solid #38BDF8; background-color: rgba(30, 58, 138, 135); }"
        )
        self.queue_list.setToolTip("Hỗ trợ Ctrl / Shift + Click để chọn nhiều dòng và nhấn Del/X xóa hàng loạt")
        self.queue_list.currentRowChanged.connect(self._on_queue_row_changed)
        self.queue_list.itemSelectionChanged.connect(self._update_delete_button_caption)
        body.addWidget(self.queue_list)

        # Center: Spotlight Video Clip Player + Compact Zoomed Crop & Metadata Strip
        center = QVBoxLayout()
        center.setSpacing(4)

        self.spotlight_player = SpotlightClipPlayer()
        center.addWidget(self.spotlight_player, 1)

        meta_row = QHBoxLayout()
        meta_row.setSpacing(8)

        crop_col = QVBoxLayout()
        crop_col.setSpacing(2)
        self.crop_label = QLabel("Ảnh cắt")
        self.crop_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.crop_label.setFixedSize(152, 84)
        self.crop_label.setCursor(Qt.CursorShape.PointingHandCursor)
        self.crop_label.setToolTip("Click để dừng video tại đúng Frame gốc của ảnh cắt này")
        self.crop_label.setStyleSheet(
            "background-color: #0F172A; border: 2px solid #334155; border-radius: 6px; color: #94A3B8;"
        )
        self.crop_label.mousePressEvent = lambda _e: self.spotlight_player.jump_to_best_frame()
        self.lbl_crop_frame = QLabel("Frame ảnh cắt: --")
        self.lbl_crop_frame.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_crop_frame.setStyleSheet("font-size: 11px; font-weight: bold; color: #38BDF8;")
        crop_col.addWidget(self.crop_label)
        crop_col.addWidget(self.lbl_crop_frame)
        meta_row.addLayout(crop_col)

        self.meta_frame = QFrame()
        self.meta_frame.setStyleSheet(
            "QFrame { background-color: #1E293B; border-radius: 6px; padding: 4px 6px; }"
        )
        meta_layout = QVBoxLayout(self.meta_frame)
        meta_layout.setContentsMargins(6, 4, 6, 4)
        meta_layout.setSpacing(3)
        self.lbl_meta_primary = QLabel()
        self.lbl_meta_primary.setStyleSheet("font-size: 12px; font-weight: bold; color: #F8FAFC;")
        self.lbl_meta_primary.setWordWrap(True)
        self.lbl_meta_reasons = QLabel()
        self.lbl_meta_reasons.setStyleSheet("font-size: 11px; color: #FBBF24;")
        self.lbl_meta_reasons.setWordWrap(True)
        meta_layout.addWidget(self.lbl_meta_primary)
        meta_layout.addWidget(self.lbl_meta_reasons)
        meta_row.addWidget(self.meta_frame, 1)

        center.addLayout(meta_row)
        body.addLayout(center, 1)

        # Right Keyboard-Driven Control Panel (compact spacing so bottom footer is never pushed under Taskbar)
        controls = QVBoxLayout()
        controls.setContentsMargins(2, 0, 2, 0)
        controls.setSpacing(4)

        lbl_cls = QLabel("Loại xe (Trái: F/D/S/R/E/W | Phải: J/K/L/U/I/O):")
        lbl_cls.setStyleSheet("font-weight: bold; font-size: 12px; color: #E2E8F0;")
        controls.addWidget(lbl_cls)

        rev_rkey = {v: k for k, v in KTRI_RIGHT_HAND_KEYMAP.items()}
        for code in VEHICLE_CLASSES:
            info = VEHICLE_CLASS_INFO[code]
            rkey = rev_rkey.get(code, "")
            key_badge = f"{code}/{rkey}" if rkey else code
            btn = QPushButton(f"[{key_badge}] {info['short']}")
            btn.setToolTip(info["detail"])
            btn.setCheckable(True)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setMinimumHeight(27)
            btn.clicked.connect(lambda _c, k=code: self._set_class(k, auto_next=False))
            self._class_buttons[code] = btn
            controls.addWidget(btn)

        lbl_dir = QLabel("Hướng di chuyển 1..12 (Phím 1-9, 0=10, -=11, ==12):")
        lbl_dir.setStyleSheet("font-weight: bold; font-size: 12px; color: #E2E8F0; margin-top: 2px;")
        controls.addWidget(lbl_dir)

        dir_grid = QGridLayout()
        dir_grid.setSpacing(3)
        for did in range(1, 13):
            dbtn = QPushButton(str(did))
            dbtn.setCheckable(True)
            dbtn.setFixedSize(64, 26)
            dbtn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            dbtn.clicked.connect(lambda _c, d=did: self._set_direction(d))
            self._dir_buttons[did] = dbtn
            row = (did - 1) // 4
            col = (did - 1) % 4
            dir_grid.addWidget(dbtn, row, col)
        controls.addLayout(dir_grid)

        self.dir_combo = QComboBox()
        self.dir_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.dir_combo.setMaximumHeight(25)
        for did in range(1, 13):
            self.dir_combo.addItem(f"Hướng {did}", did)
        self.dir_combo.currentIndexChanged.connect(
            lambda idx: self._set_direction(self.dir_combo.itemData(idx))
        )
        controls.addWidget(self.dir_combo)

        controls.addStretch(1)

        self.btn_approve = QPushButton("Space: Duyệt & Tự học (Approve)")
        self.btn_approve.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_approve.setMinimumHeight(32)
        self.btn_approve.setStyleSheet(
            "background-color: #16A34A; color: white; font-weight: bold; border-radius: 4px;"
        )
        self.btn_approve.clicked.connect(self._approve_and_next)
        controls.addWidget(self.btn_approve)

        self.btn_delete = QPushButton("Del / X: Loại trừ (X - Không xuất)")
        self.btn_delete.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_delete.setMinimumHeight(30)
        self.btn_delete.setStyleSheet(
            "background-color: #DC2626; color: white; font-weight: bold; border-radius: 4px;"
        )
        self.btn_delete.clicked.connect(self._toggle_delete_and_next)
        controls.addWidget(self.btn_delete)

        nav_row = QHBoxLayout()
        nav_row.setSpacing(4)
        btn_prev = QPushButton("<- Trước")
        btn_prev.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_prev.setMaximumHeight(26)
        btn_prev.clicked.connect(lambda: self._step(-1))
        btn_next = QPushButton("Tiếp ->")
        btn_next.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_next.setMaximumHeight(26)
        btn_next.clicked.connect(lambda: self._step(1))
        nav_row.addWidget(btn_prev)
        nav_row.addWidget(btn_next)
        controls.addLayout(nav_row)

        controls_widget = QWidget()
        controls_widget.setFixedWidth(288)
        controls_widget.setLayout(controls)
        body.addWidget(controls_widget)

        root.addLayout(body, 1)

        # Footer Apply / Cancel (always visible above Windows Taskbar)
        footer = QHBoxLayout()
        footer.setContentsMargins(0, 2, 0, 0)
        footer.setSpacing(8)
        lbl_help = QLabel(
            "Phím tắt: [F/D/S/R/E/W | J/K/L/U/I/O] Loại xe | [1-9,0,-,=] Hướng | [Space] Duyệt | [Del/X] Xóa (chọn nhiều) | "
            "[Ctrl+Z] Hoàn tác | [H] Ẩn/Hiện khung | [Z] Zoom 2.5x | [P] Phát/Dừng"
        )
        lbl_help.setStyleSheet("color: #94A3B8; font-size: 11px;")
        footer.addWidget(lbl_help, 1)

        self.btn_cancel = QPushButton("Hủy thay đổi")
        self.btn_cancel.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_cancel.setMinimumHeight(30)
        self.btn_cancel.clicked.connect(self._cancel_and_close)
        self.btn_done = QPushButton("Lưu & Đóng")
        self.btn_done.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_done.setMinimumHeight(30)
        self.btn_done.setStyleSheet(
            "background-color: #2563EB; color: white; font-weight: bold; padding: 5px 16px; border-radius: 4px;"
        )
        self.btn_done.clicked.connect(self.accept)
        footer.addWidget(self.btn_cancel)
        footer.addWidget(self.btn_done)
        root.addLayout(footer)
        self._on_round2_model_changed(emit_cfg=False)

    def _on_round2_model_changed(self, emit_cfg: bool = True) -> None:
        is_local = self.round2_model_combo.currentData() == "local"
        self.api_key_edit.setEnabled(not is_local)
        self.btn_toggle_key.setEnabled(not is_local)
        if emit_cfg:
            self._emit_config_changed()

    def _refresh_dataset_label(self) -> None:
        self.lbl_dataset_status.setText(self._dataset_collector.format_status())

    def _setup_shortcuts(self) -> None:
        for code in VEHICLE_CLASSES:
            sc = QShortcut(QKeySequence(code), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(
                lambda k=code: self._set_class(k, auto_next=self.chk_auto_advance.isChecked())
            )
        for rkey, code in KTRI_RIGHT_HAND_KEYMAP.items():
            sc = QShortcut(QKeySequence(rkey), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(
                lambda k=code: self._set_class(k, auto_next=self.chk_auto_advance.isChecked())
            )

        dir_keys = {
            "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6,
            "7": 7, "8": 8, "9": 9, "0": 10, "-": 11, "=": 12,
        }
        for key, did in dir_keys.items():
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(lambda d=did: self._set_direction(d))

        sc_space = QShortcut(QKeySequence(Qt.Key.Key_Space), self)
        sc_space.setContext(Qt.ShortcutContext.WindowShortcut)
        sc_space.activated.connect(self._approve_and_next)

        sc_x = QShortcut(QKeySequence("X"), self)
        sc_x.setContext(Qt.ShortcutContext.WindowShortcut)
        sc_x.activated.connect(self._toggle_delete_and_next)

        sc_del = QShortcut(QKeySequence(Qt.Key.Key_Delete), self)
        sc_del.setContext(Qt.ShortcutContext.WindowShortcut)
        sc_del.activated.connect(self._toggle_delete_and_next)

        sc_undo = QShortcut(QKeySequence.StandardKey.Undo, self)
        sc_undo.setContext(Qt.ShortcutContext.WindowShortcut)
        sc_undo.activated.connect(self.undo_last_action)

        sc_h = QShortcut(QKeySequence("H"), self)
        sc_h.setContext(Qt.ShortcutContext.WindowShortcut)
        sc_h.activated.connect(self.spotlight_player.toggle_overlay)

        sc_z = QShortcut(QKeySequence("Z"), self)
        sc_z.setContext(Qt.ShortcutContext.WindowShortcut)
        sc_z.activated.connect(self.spotlight_player.toggle_zoom)

        sc_left = QShortcut(QKeySequence(Qt.Key.Key_Left), self)
        sc_left.setContext(Qt.ShortcutContext.WindowShortcut)
        sc_left.activated.connect(lambda: self._step(-1))

        sc_right = QShortcut(QKeySequence(Qt.Key.Key_Right), self)
        sc_right.setContext(Qt.ShortcutContext.WindowShortcut)
        sc_right.activated.connect(lambda: self._step(1))

        sc_play = QShortcut(QKeySequence("P"), self)
        sc_play.setContext(Qt.ShortcutContext.WindowShortcut)
        sc_play.activated.connect(self.spotlight_player.toggle_play)

    def _current_event(self) -> Optional[VehicleCountEvent]:
        if not (0 <= self._current_pos < len(self._filtered_positions)):
            return None
        ev_idx = self._filtered_positions[self._current_pos]
        if not (0 <= ev_idx < len(self._all_events)):
            return None
        return self._all_events[ev_idx]

    def _focus_event_obj(self, target_ev: VehicleCountEvent) -> None:
        for pos, ev_idx in enumerate(self._filtered_positions):
            if self._all_events[ev_idx] is target_ev:
                self._current_pos = pos
                self.queue_list.setCurrentRow(pos)
                self._render_current()
                return
        self.filter_combo.setCurrentIndex(1)
        for pos, ev_idx in enumerate(self._filtered_positions):
            if self._all_events[ev_idx] is target_ev:
                self._current_pos = pos
                self.queue_list.setCurrentRow(pos)
                self._render_current()
                return

    def _focus_track(self, track_id: int) -> None:
        for pos, ev_idx in enumerate(self._filtered_positions):
            if self._all_events[ev_idx].track_id == track_id:
                self._current_pos = pos
                self.queue_list.setCurrentRow(pos)
                self._render_current()
                return
        self.filter_combo.setCurrentIndex(1)
        for pos, ev_idx in enumerate(self._filtered_positions):
            if self._all_events[ev_idx].track_id == track_id:
                self._current_pos = pos
                self.queue_list.setCurrentRow(pos)
                self._render_current()
                return

    def _refresh_slot_combo(self, select_bucket: Optional[str] = None) -> None:
        prev_bucket = select_bucket if select_bucket is not None else self.slot_combo.currentData()
        pending_by_bucket: Dict[str, int] = {}
        all_buckets: set[str] = set()
        for ev in self._all_events:
            if ev.bucket_label:
                all_buckets.add(ev.bucket_label)
        total_pending = 0
        for idx in self._suspect_indices:
            if idx >= len(self._all_events):
                continue
            ev = self._all_events[idx]
            b = ev.bucket_label or "--"
            all_buckets.add(b)
            if not ev.reviewed and not ev.deleted:
                pending_by_bucket[b] = pending_by_bucket.get(b, 0) + 1
                total_pending += 1

        self.slot_combo.blockSignals(True)
        self.slot_combo.clear()
        self.slot_combo.addItem(f"Tất cả khung giờ ({total_pending} chờ)", None)
        for b in sorted(all_buckets):
            cnt = pending_by_bucket.get(b, 0)
            self.slot_combo.addItem(f"{b} ({cnt} chờ)", b)
        if prev_bucket is not None:
            # Avoid hiding pending items behind a stale 0-pending slot on open when other slots still have pending items
            if select_bucket is not None and pending_by_bucket.get(prev_bucket, 0) == 0 and total_pending > 0:
                self.slot_combo.setCurrentIndex(0)
            else:
                idx_found = self.slot_combo.findData(prev_bucket)
                if idx_found >= 0:
                    self.slot_combo.setCurrentIndex(idx_found)
        self.slot_combo.blockSignals(False)

    @staticmethod
    def _style_queue_item(item: QListWidgetItem, ev: VehicleCountEvent) -> None:
        """Apply unmistakable status prefix, text color, row tint, and strikethrough font."""
        dir_txt = (
            f"H{ev.direction_id}"
            if ev.direction_id
            else f"H?({ev.suggested_direction or '?'})"
        )
        cls_txt = (
            ev.vehicle_class
            if (ev.vehicle_class and ev.vehicle_class != "?")
            else f"?({ev.suggested_class or '?'})"
        )
        font = item.font()
        if ev.deleted:
            prefix = "[✗ ĐÃ XÓA]"
            item.setForeground(QColor("#6B7280"))
            item.setBackground(QColor(31, 41, 55, 85))
            font.setStrikeOut(True)
            font.setBold(False)
        elif ev.reviewed:
            prefix = "[✓ ĐÃ DUYỆT]"
            item.setForeground(QColor("#22C55E"))
            item.setBackground(QColor(20, 83, 45, 115))
            font.setStrikeOut(False)
            font.setBold(True)
        else:
            prefix = "[CHỜ]"
            item.setForeground(QColor("#F59E0B"))
            item.setBackground(QColor(0, 0, 0, 0))
            font.setStrikeOut(False)
            font.setBold(False)

        item.setFont(font)
        item.setText(f"{prefix} #{ev.track_id} | {cls_txt} | {dir_txt} ({ev.confidence:.2f})")

    def _refresh_filter(self) -> None:
        self._rebuild_suspect_indices()
        mode_key = str(self.filter_combo.currentData() or "pending")
        selected_bucket = self.slot_combo.currentData()
        self._filtered_positions = []
        for idx in self._suspect_indices:
            ev = self._all_events[idx]
            if selected_bucket is not None and ev.bucket_label != selected_bucket:
                continue
            if mode_key == "pending" and (ev.reviewed or ev.deleted):
                continue
            if mode_key == "approved" and (not ev.reviewed or ev.deleted):
                continue
            if mode_key == "deleted" and not ev.deleted:
                continue
            if mode_key == "unidentified" and (ev.routing_group != "unidentified" or ev.deleted):
                continue
            self._filtered_positions.append(idx)

        self.queue_list.blockSignals(True)
        self.queue_list.clear()
        for ev_idx in self._filtered_positions:
            ev = self._all_events[ev_idx]
            item = QListWidgetItem()
            self._style_queue_item(item, ev)
            self.queue_list.addItem(item)
        self.queue_list.blockSignals(False)

        if self._filtered_positions:
            self._current_pos = min(
                max(0, self._current_pos), len(self._filtered_positions) - 1
            )
            self.queue_list.setCurrentRow(self._current_pos)
            self._render_current()
        else:
            self._current_pos = -1
            self._render_empty()

        self._update_stats_label()

    def _on_queue_row_changed(self, row: int) -> None:
        if 0 <= row < len(self._filtered_positions):
            self._current_pos = row
            self._render_current()

    def _update_delete_button_caption(self) -> None:
        sel_rows = self.queue_list.selectedIndexes()
        if len(sel_rows) >= 2:
            self.btn_delete.setText(f"Del / X: Xóa hàng loạt ({len(sel_rows)} xe đang chọn)")
            return
        ev = self._current_event()
        if ev is not None and ev.deleted:
            self.btn_delete.setText("Del / X: Khôi phục (Restore)")
        else:
            self.btn_delete.setText("Del / X: Loại trừ (X - Không xuất)")

    def _render_empty(self) -> None:
        self._loaded_event_key = None
        self.spotlight_player.load_event(None, "", [], auto_play=False)
        self.crop_label.setPixmap(QPixmap())
        self.crop_label.setText("Tất cả xe nghi ngờ trong bộ lọc này đã được xử lý!")
        self.lbl_crop_frame.setText("Frame ảnh cắt: --")
        self.lbl_meta_primary.setText("Không có mục nào đang chọn")
        self.lbl_meta_reasons.setText("")

    def _render_current(self) -> None:
        ev = self._current_event()
        if ev is None:
            self._render_empty()
            return

        eff_vid = (
            ev.video_path
            if (ev.video_path and os.path.isfile(ev.video_path))
            else self._video_path
        )
        ev_key = (
            id(ev),
            int(ev.track_id),
            str(ev.bucket_label),
            int(ev.best_frame_index or ev.frame_index),
        )
        if self._loaded_event_key != ev_key:
            self._loaded_event_key = ev_key
            self.spotlight_player.load_event(
                ev, eff_vid, self._arrows, auto_play=True
            )

        best_f = (
            self.spotlight_player.best_frame_index()
            or int(ev.best_frame_index)
            or int(ev.frame_index)
        )
        self.lbl_crop_frame.setText(f"Ảnh cắt @ Frame #{best_f}")

        bgr = self.spotlight_player.best_crop_bgr()
        if bgr is None and ev.crop_path and os.path.isfile(ev.crop_path):
            bgr = load_image_unicode(ev.crop_path)

        if bgr is not None:
            pix = bgr_to_qpixmap(bgr)
            scaled = pix.scaled(
                self.crop_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.crop_label.setPixmap(scaled)
        else:
            self.crop_label.setPixmap(QPixmap())
            self.crop_label.setText("Không có ảnh cắt cho track này")

        state_txt = (
            "ĐÃ XÓA (NHIỄU)"
            if ev.deleted
            else ("ĐÃ DUYỆT" if ev.reviewed else "CHỜ DUYỆT")
        )
        self.lbl_meta_primary.setText(
            f"Track #{ev.track_id} | Ảnh cắt: Frame #{best_f} | {ev.timestamp.strftime('%m-%d-%Y %H:%M:%S')} ({ev.bucket_label}) | "
            f"Loại: {ev.vehicle_class} | Hướng: {ev.direction_id} | Conf: {ev.confidence:.2f} | [{state_txt}]"
        )
        self.lbl_meta_reasons.setText(
            "Lý do nghi ngờ: " + (" ; ".join(ev.review_reasons) if ev.review_reasons else "Thủ công")
        )

        for code, btn in self._class_buttons.items():
            btn.blockSignals(True)
            active = code == ev.vehicle_class
            btn.setChecked(active)
            col = VEHICLE_CLASS_INFO[code]["color"]
            btn.setStyleSheet(
                f"background-color: {col}; color: white; font-weight: bold;"
                if active
                else ""
            )
            btn.blockSignals(False)

        for did, dbtn in self._dir_buttons.items():
            dbtn.blockSignals(True)
            active = did == ev.direction_id
            dbtn.setChecked(active)
            dbtn.setStyleSheet(
                "background-color: #2563EB; color: white; font-weight: bold;"
                if active
                else ""
            )
            dbtn.blockSignals(False)

        self.dir_combo.blockSignals(True)
        self.dir_combo.setCurrentIndex(max(0, min(11, ev.direction_id - 1)))
        self.dir_combo.blockSignals(False)
        self._update_delete_button_caption()

    def _promote_if_valid(self, ev: VehicleCountEvent) -> None:
        if ev.vehicle_class in VEHICLE_CLASSES and 1 <= ev.direction_id <= 12:
            ev.routing_group = "valid"
            ev.deleted = False

    def _auto_collect_verified(self, ev: VehicleCountEvent) -> None:
        """Auto-save verified crop into `dataset_ktri/{F,D,S,R,E,W}/` (deduplicated by hash)."""
        if ev.deleted or not ev.reviewed or ev.routing_group != "valid":
            return
        if ev.vehicle_class not in VEHICLE_CLASSES:
            return
        live_bgr = self.spotlight_player.best_crop_bgr()
        saved = self._dataset_collector.save_verified_event(
            ev,
            crop_bgr=live_bgr,
            fallback_video_path=self._video_path,
        )
        if saved is not None:
            self._refresh_dataset_label()

    def _set_class(self, code: str, auto_next: bool) -> None:
        ev = self._current_event()
        if ev is None:
            return
        self._push_undo_snapshot()
        ev.vehicle_class = code
        ev.deleted = False
        if ev.direction_id <= 0 and ev.suggested_direction and 1 <= ev.suggested_direction <= 12:
            ev.direction_id = int(ev.suggested_direction)
        self._promote_if_valid(ev)
        if auto_next and ev.routing_group == "valid":
            ev.reviewed = True
            self._auto_collect_verified(ev)
            self._after_item_update(advance=True)
            self._notify_state_mutated(None)
        else:
            self._update_current_row_and_view()

    def _set_direction(self, direction_id: int) -> None:
        ev = self._current_event()
        if ev is None or direction_id is None:
            return
        if 1 <= direction_id <= 12 and ev.direction_id != int(direction_id):
            self._push_undo_snapshot()
            ev.direction_id = int(direction_id)
            if ev.vehicle_class not in VEHICLE_CLASSES and ev.suggested_class in VEHICLE_CLASSES:
                ev.vehicle_class = ev.suggested_class
            self._promote_if_valid(ev)
            self._update_current_row_and_view()

    def _update_current_row_and_view(self) -> None:
        ev = self._current_event()
        if ev is None:
            return
        item = self.queue_list.item(self._current_pos)
        if item is not None:
            self._style_queue_item(item, ev)
        self._render_current()
        self._update_stats_label()

    def _approve_and_next(self) -> None:
        ev = self._current_event()
        if ev is None:
            return
        self._push_undo_snapshot()
        if ev.vehicle_class not in VEHICLE_CLASSES and ev.suggested_class in VEHICLE_CLASSES:
            ev.vehicle_class = ev.suggested_class
        if ev.direction_id <= 0 and ev.suggested_direction and 1 <= ev.suggested_direction <= 12:
            ev.direction_id = int(ev.suggested_direction)
        self._promote_if_valid(ev)
        ev.deleted = False
        ev.reviewed = True
        self._auto_collect_verified(ev)
        self._after_item_update(advance=True)
        self._notify_state_mutated(None)

    def _toggle_delete_and_next(self) -> None:
        selected_rows = sorted({idx.row() for idx in self.queue_list.selectedIndexes()})
        if len(selected_rows) >= 2:
            # Bulk delete all selected items in one undoable step
            self._push_undo_snapshot()
            for r in selected_rows:
                if 0 <= r < len(self._filtered_positions):
                    target_ev = self._all_events[self._filtered_positions[r]]
                    target_ev.deleted = True
                    target_ev.reviewed = True
            self._after_item_update(advance=True)
            self._notify_state_mutated(None)
            return

        ev = self._current_event()
        if ev is None:
            return
        self._push_undo_snapshot()
        ev.deleted = not ev.deleted
        ev.reviewed = True
        self._after_item_update(advance=True)
        self._notify_state_mutated(None)

    # -----------------------------------------------------------------------
    # Delete Time Slot (Queue-Only vs Entire Slot)
    # -----------------------------------------------------------------------

    def delete_time_slot(self, bucket_label: str, entire_slot: bool = False) -> int:
        """Delete either ONLY pending `Chưa XĐ`/review items or the ENTIRE time slot `bucket_label`.

        Returns number of affected/removed items. Supports `Ctrl + Z` Undo.
        """
        target = str(bucket_label or "").strip()
        if not target:
            return 0

        self._push_undo_snapshot()
        if entire_slot:
            for ev in self._all_events:
                if ev.bucket_label == target:
                    self._review_event_ids.discard(id(ev))
            before_n = len(self._all_events)
            self._all_events[:] = [e for e in self._all_events if e.bucket_label != target]
            removed = before_n - len(self._all_events)
            self._rebuild_suspect_indices()
            self._refresh_slot_combo(select_bucket=None)
            self._refresh_filter()
            self._notify_state_mutated(target)
            return removed

        # Option 1: Delete ONLY pending Chưa XĐ / unreviewed queue items in this time slot
        # while preserving all already-counted valid vehicles!
        removed_q = 0
        kept_events: List[VehicleCountEvent] = []
        for ev in self._all_events:
            if ev.bucket_label == target and (
                ev.routing_group == "unidentified" or (ev.needs_review and not ev.reviewed)
            ):
                self._review_event_ids.discard(id(ev))
                if ev.routing_group == "unidentified":
                    removed_q += 1
                    continue  # Drop pending Group-3 unidentified item from queue
                else:
                    # Keep counted valid vehicle in Excel table, just clear its pending review flag
                    ev.needs_review = False
                    ev.reviewed = True
                    removed_q += 1
            kept_events.append(ev)
        self._all_events[:] = kept_events
        self._rebuild_suspect_indices()
        self._refresh_slot_combo(select_bucket=target)
        self._refresh_filter()
        self._notify_state_mutated(None)
        return removed_q

    def _prompt_delete_time_slot(self) -> None:
        bucket = self.slot_combo.currentData()
        if not bucket:
            all_buckets = sorted({e.bucket_label for e in self._all_events if e.bucket_label})
            if not all_buckets:
                QMessageBox.information(self, "Không có khung giờ", "Hiện chưa có khung giờ nào để xóa.")
                return
            chosen, ok = QInputDialog.getItem(
                self,
                "Chọn Khung giờ cần xóa",
                "Chọn khung giờ 15 phút:",
                all_buckets,
                0,
                False,
            )
            if not ok or not chosen:
                return
            bucket = chosen

        valid_in_slot = sum(
            1 for e in self._all_events if e.bucket_label == bucket and e.routing_group == "valid" and not e.deleted
        )
        pending_in_slot = sum(
            1
            for e in self._all_events
            if e.bucket_label == bucket
            and (e.routing_group == "unidentified" or (e.needs_review and not e.reviewed))
            and not e.deleted
        )

        box = QMessageBox(self)
        box.setWindowTitle(f"Xác nhận xóa khung giờ {bucket}")
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText(
            f"Khung giờ [{bucket}] hiện có:\n"
            f"  • Xe hợp lệ đã đếm: {valid_in_slot} xe\n"
            f"  • Hàng đợi Chưa XĐ / Cần duyệt: {pending_in_slot} xe\n\n"
            "Bạn muốn xóa theo chế độ nào? (Có thể hoàn tác bằng Ctrl + Z)"
        )
        btn_queue_only = box.addButton(
            "Chỉ xóa hàng đợi Chưa XĐ của khung giờ này",
            QMessageBox.ButtonRole.AcceptRole,
        )
        btn_entire_slot = box.addButton(
            "Xóa toàn bộ khung giờ này",
            QMessageBox.ButtonRole.DestructiveRole,
        )
        btn_cancel = box.addButton("Hủy", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_cancel)
        box.exec()

        clicked = box.clickedButton()
        if clicked == btn_queue_only:
            n = self.delete_time_slot(bucket, entire_slot=False)
            QMessageBox.information(
                self,
                "Đã dọn hàng đợi Chưa XĐ",
                f"Đã xóa {n} mục chờ duyệt của khung [{bucket}] (giữ nguyên {valid_in_slot} xe hợp lệ).",
            )
        elif clicked == btn_entire_slot:
            n = self.delete_time_slot(bucket, entire_slot=True)
            QMessageBox.information(
                self,
                "Đã xóa toàn bộ khung giờ",
                f"Đã xóa toàn bộ {n} sự kiện của khung giờ [{bucket}] và cập nhật bảng tổng hợp.",
            )

    # -----------------------------------------------------------------------
    # Round-2 Gemini / Local AI Batch Verification & 1-Click GPU Retraining
    # -----------------------------------------------------------------------

    def run_round2_verification(self) -> None:
        if self._round2_worker is not None and self._round2_worker.isRunning():
            self._round2_worker.request_cancel()
            return

        selected_bucket = self.slot_combo.currentData()
        pending_targets = [
            self._all_events[idx]
            for idx in self._suspect_indices
            if idx < len(self._all_events)
            and not self._all_events[idx].deleted
            and not self._all_events[idx].reviewed
            and (selected_bucket is None or self._all_events[idx].bucket_label == selected_bucket)
        ]
        if not pending_targets:
            QMessageBox.information(
                self,
                "Hàng đợi trống",
                "Không còn xe chờ duyệt nào trong khung giờ hiện tại để chạy Vòng 2.",
            )
            return

        model_id = str(self.round2_model_combo.currentData() or DEFAULT_ROUND2_MODEL)
        api_key = self.api_key_edit.text().strip()
        if model_id != "local" and not api_key:
            QMessageBox.warning(self, "Thiếu API Key", "Vui lòng nhập Gemini API Key để chạy duyệt Vòng 2.")
            return

        self._emit_config_changed()
        self._push_undo_snapshot()
        self._round2_pre_snapshot = self._capture_full_snapshot()
        self.btn_undo_round2.setEnabled(True)
        self._round2_completed_batches: int = 0
        self._round2_last_report: Optional[Round2BatchReport] = None
        self.btn_round2_verify.setText(f"Đang duyệt Vòng 2 (0/{len(pending_targets)})...")
        self._round2_worker = Round2VerifyWorker(
            events=pending_targets,
            model_id=model_id,
            api_key=api_key,
            fallback_video_path=self._video_path,
            dataset_collector=self._dataset_collector,
            arrows=self._arrows,
        )
        self._round2_worker.progress.connect(
            lambda cur, tot: self.btn_round2_verify.setText(f"Đang duyệt Vòng 2 ({cur}/{tot})...")
        )
        self._round2_worker.status_message.connect(self.btn_round2_verify.setText)
        self._round2_worker.batch_completed.connect(self._on_round2_batch_completed)
        self._round2_worker.finished_batch.connect(self._on_round2_finished)
        self._round2_worker.failed.connect(self._on_round2_failed)
        self._round2_worker.start()

    def undo_round2_pass(self) -> bool:
        """Revert all changes applied by the most recent Round-2 automatic verification pass."""
        if self._round2_pre_snapshot is None:
            return False
        self._stop_background_workers()
        self.btn_round2_verify.setText("Duyệt tự động Vòng 2")
        self._restore_full_snapshot(self._round2_pre_snapshot)
        self._round2_pre_snapshot = None
        self.btn_undo_round2.setEnabled(False)
        self._refresh_dataset_label()
        self._refresh_slot_combo()
        self._refresh_filter()
        self._notify_state_mutated(None)
        return True

    def _on_round2_batch_completed(
        self, batch_events: List[VehicleCountEvent], report: Round2BatchReport
    ) -> None:
        """Immediately update left-list rows to green `[✓ ĐÃ DUYỆT]`, refresh counters/detail panel,
        and persist `session_state.json` after every 3x4 batch of 12 vehicles.
        """
        self._round2_completed_batches = getattr(self, "_round2_completed_batches", 0) + 1
        self._round2_last_report = report
        self._rebuild_suspect_indices()

        mode_key = str(self.filter_combo.currentData() or "pending")
        batch_ids = {id(ev) for ev in batch_events}

        if mode_key in ("approved", "deleted"):
            self._refresh_filter()
        else:
            # Update each evaluated row in-place so approved items turn green `[✓ ĐÃ DUYỆT] #id | CLS | Hdir (conf)` live
            for row_idx, ev_idx in enumerate(self._filtered_positions):
                if 0 <= ev_idx < len(self._all_events):
                    ev = self._all_events[ev_idx]
                    if id(ev) in batch_ids:
                        item = self.queue_list.item(row_idx)
                        if item is not None:
                            self._style_queue_item(item, ev)

        self._refresh_dataset_label()
        self._update_stats_label()

        cur_ev = self._current_event()
        if cur_ev is not None and id(cur_ev) in batch_ids:
            self._render_current()

        # Persist `session_state.json` immediately on disk so completed batches are never lost
        self._notify_state_mutated(None)

    def _on_round2_finished(self, report: Round2BatchReport) -> None:
        self.btn_round2_verify.setText("Duyệt tự động Vòng 2")
        self._refresh_dataset_label()
        self._update_stats_label()

        # Focus the first remaining pending `[CHỜ]` item in the visible list while keeping
        # all newly approved green `[✓ ĐÃ DUYỆT]` rows visible for instant visual confirmation.
        for row_idx, ev_idx in enumerate(self._filtered_positions):
            if 0 <= ev_idx < len(self._all_events):
                ev = self._all_events[ev_idx]
                if not ev.reviewed and not ev.deleted:
                    self._current_pos = row_idx
                    self.queue_list.setCurrentRow(row_idx)
                    self._render_current()
                    break
        else:
            if self._current_event() is not None:
                self._render_current()

        self._notify_state_mutated(None)
        fb_note = (
            f" (Dự phòng gemini-3.5-flash: {report.fallback_batches_used} lượt)"
            if getattr(report, "fallback_batches_used", 0) > 0
            else ""
        )
        QMessageBox.information(
            self,
            "Hoàn tất Duyệt tự động Vòng 2",
            f"Model: {report.used_model}{fb_note}\n"
            f"Số xe đã kiểm tra: {report.total_evaluated} (Thẻ 2x2 gửi API: {report.api_batches_sent} lượt)\n"
            f"  • Tự động duyệt & gộp Sheet (class & hướng >= 0.90): {report.auto_approved} xe\n"
            f"  • Tự động loại trừ nhiễu (X >= 0.90): {report.auto_excluded} xe\n"
            f"  • Gợi ý sẵn chờ bấm 1 phím (< 0.90): {report.preselected_pending} xe\n"
            f"  • Ảnh sạch mới lưu vào dataset_ktri/: {report.saved_to_dataset} ảnh",
        )

    def _on_round2_failed(self, err: str) -> None:
        self.btn_round2_verify.setText("Duyệt tự động Vòng 2")
        self._refresh_dataset_label()
        self._update_stats_label()
        if self._current_event() is not None:
            self._render_current()
        self._notify_state_mutated(None)

        done_batches = getattr(self, "_round2_completed_batches", 0)
        last_rep = getattr(self, "_round2_last_report", None)
        saved_note = ""
        if done_batches > 0 and last_rep is not None:
            saved_note = (
                f"\n\n(Đã lưu an toàn {done_batches} lô hoàn tất trước đó vào session_state.json: "
                f"{last_rep.auto_approved} xe đã duyệt, {last_rep.auto_excluded} xe loại trừ — "
                "bạn có thể bấm 'Duyệt tự động Vòng 2' để chạy tiếp phần còn chờ)."
            )
        QMessageBox.warning(self, "Lỗi Duyệt tự động Vòng 2", f"{err}{saved_note}")

    def run_local_retraining(self) -> None:
        if self._train_worker is not None and self._train_worker.isRunning():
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
        self.btn_retrain_local.setEnabled(False)
        self.btn_retrain_local.setText("Đang Train RTX 3050...")
        self._train_worker = LocalClassifierTrainWorker(
            data_dir=str(self._dataset_collector.dataset_dir),
            output_weights=out_weights,
            epochs=30,
        )
        self._train_worker.finished_training.connect(self._on_local_retrain_finished)
        self._train_worker.failed.connect(self._on_local_retrain_failed)
        self._train_worker.start()

    def _on_local_retrain_finished(self, weights_path: str) -> None:
        self.btn_retrain_local.setEnabled(True)
        self.btn_retrain_local.setText("Train lại AI Local (RTX 3050)")
        # Hot-reload verification
        clf = TwoStageVehicleClassifier(cls_model_path=weights_path)
        clf.reload(weights_path)
        if self._on_model_retrained_cb is not None:
            self._on_model_retrained_cb(weights_path)
        QMessageBox.information(
            self,
            "Huấn luyện AI Local Thành công",
            f"Đã fine-tune & nạp nóng mô hình phân loại 6 lớp KTRI:\n{weights_path}\n\n"
            "Model đã sẵn sàng cho cả Vòng 1 và Vòng 2 (Offline)!",
        )

    def _on_local_retrain_failed(self, err: str) -> None:
        self.btn_retrain_local.setEnabled(True)
        self.btn_retrain_local.setText("Train lại AI Local (RTX 3050)")
        QMessageBox.warning(self, "Không thể huấn luyện AI Local", err)

    def _after_item_update(self, advance: bool) -> None:
        prev_pos = self._current_pos
        mode_key = str(self.filter_combo.currentData() or "pending")
        self._refresh_filter()
        if advance and self._filtered_positions:
            # When the active filter removes the just-approved/deleted item from the list,
            # the next pending item shifts right into `prev_pos` automatically.
            if mode_key in ("pending", "approved", "deleted", "unidentified"):
                next_pos = min(prev_pos, len(self._filtered_positions) - 1)
            else:
                next_pos = min(prev_pos + 1, len(self._filtered_positions) - 1)
            self._current_pos = next_pos
            self.queue_list.setCurrentRow(next_pos)
            self._render_current()

    def _step(self, delta: int) -> None:
        if not self._filtered_positions:
            return
        nxt = max(0, min(len(self._filtered_positions) - 1, self._current_pos + delta))
        self._current_pos = nxt
        self.queue_list.setCurrentRow(nxt)
        self._render_current()

    def _update_stats_label(self) -> None:
        selected_bucket = self.slot_combo.currentData()
        scoped = [
            i
            for i in self._suspect_indices
            if i < len(self._all_events)
            and (selected_bucket is None or self._all_events[i].bucket_label == selected_bucket)
        ]
        total = len(scoped)
        deleted = sum(1 for i in scoped if self._all_events[i].deleted)
        reviewed = sum(
            1
            for i in scoped
            if self._all_events[i].reviewed and not self._all_events[i].deleted
        )
        pending = total - deleted - reviewed
        scope_txt = f"[{selected_bucket}] " if selected_bucket else ""
        self.lbl_stats.setText(
            f"{scope_txt}Tổng cần duyệt: {total} | Đã duyệt: {reviewed} | Còn chờ: {pending} | Đã xóa: {deleted}"
        )
        self._refresh_slot_combo()

    def _cancel_and_close(self) -> None:
        self._stop_background_workers()
        self.spotlight_player.release()
        self._restore_full_snapshot(self._initial_full_snapshot)
        self._notify_state_mutated(None)
        self.reject()

    def _stop_background_workers(self) -> None:
        if self._round2_worker is not None and self._round2_worker.isRunning():
            self._round2_worker.request_cancel()
            self._round2_worker.wait(1500)

    def accept(self) -> None:
        self._stop_background_workers()
        self.spotlight_player.release()
        super().accept()

    def reject(self) -> None:
        self._stop_background_workers()
        self.spotlight_player.release()
        super().reject()

    def closeEvent(self, event) -> None:
        self._stop_background_workers()
        self.spotlight_player.release()
        super().closeEvent(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._initial_fit_done:
            self._initial_fit_done = True
            self._fit_within_available_screen()
            screen = self.screen() or QApplication.primaryScreen()
            if screen is not None:
                avail = screen.availableGeometry()
                fg = self.frameGeometry()
                max_h = max(480, int(avail.height() * 0.94))
                if fg.height() > max_h:
                    shrink = fg.height() - max_h
                    self.resize(self.width(), max(440, self.height() - shrink))
                    fg = self.frameGeometry()
                nx = min(max(avail.left(), fg.left()), max(avail.left(), avail.right() + 1 - fg.width()))
                ny = min(max(avail.top(), fg.top()), max(avail.top(), avail.bottom() + 1 - fg.height()))
                if (nx, ny) != (fg.left(), fg.top()):
                    self.move(nx, ny)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._current_event() is not None:
            self._render_current()
