"""Persistent Session & Calibration State Manager with Frozen-App Path Resolution."""

from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.models import (
    ArrowPolyline,
    TimeSlotStats,
    VEHICLE_CLASSES,
    VehicleCountEvent,
    VideoTimeSlot,
)

_DEFAULT_GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
_DEFAULT_ROUND2_MODEL = "gemini-3.5-flash-lite"
_LEGACY_ROUND2_MODELS = {
    "gemini-2.5-flash": "gemini-3.5-flash-lite",
    "gemini-2.5-pro": "gemini-3.5-flash",
}


def _migrate_round2_model(model_id: Optional[str]) -> str:
    cleaned = str(model_id or "").strip()
    if not cleaned:
        return _DEFAULT_ROUND2_MODEL
    return _LEGACY_ROUND2_MODELS.get(cleaned, cleaned)


def event_dedup_key(e: VehicleCountEvent) -> Tuple[str, str, int, int]:
    """Stable deduplication key for a tracked vehicle across multi-slot / multi-video sessions."""
    vpath = os.path.normcase(os.path.abspath(e.video_path)) if e.video_path else ""
    return (vpath, str(e.bucket_label or ""), int(e.track_id), int(e.frame_index))


def replace_video_slot_events(
    existing_events: List[VehicleCountEvent],
    new_events: List[VehicleCountEvent],
    video_path: str,
    target_slots: set[str],
) -> List[VehicleCountEvent]:
    """Replace ONLY `(video_path, slot)` entries for `slot in target_slots` to prevent re-run doubling,
    while preserving 100% of counts and pending review items from all other videos and time slots.
    """
    norm_run = os.path.normcase(os.path.abspath(video_path)) if video_path else ""

    def _matches_run_video(ev_path: str) -> bool:
        norm_ev = os.path.normcase(os.path.abspath(ev_path)) if ev_path else ""
        if not norm_run or not norm_ev:
            return True
        return norm_ev == norm_run

    merged: List[VehicleCountEvent] = []
    seen_keys: set[Tuple[str, str, int, int]] = set()
    for prev_ev in existing_events:
        if _matches_run_video(prev_ev.video_path) and prev_ev.bucket_label in target_slots:
            continue  # Replaced cleanly by this re-run of the same (video_path, time_slot)
        k = event_dedup_key(prev_ev)
        if k not in seen_keys:
            seen_keys.add(k)
            merged.append(prev_ev)

    for new_ev in new_events:
        k = event_dedup_key(new_ev)
        if k not in seen_keys:
            seen_keys.add(k)
            merged.append(new_ev)

    return merged


def make_video_cache_key(video_path: str) -> str:
    """Stable cache key for a video file based on absolute path and byte size."""
    if not video_path:
        return ""
    abs_p = os.path.abspath(video_path)
    try:
        sz = os.path.getsize(abs_p)
    except OSError:
        sz = 0
    return f"{abs_p}|{sz}"


def get_app_dir() -> Path:
    """Return the writable application root directory (executable dir when frozen)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_resource_path(relative_path: str | Path) -> Path:
    """Resolve read-only bundled assets via sys._MEIPASS when frozen, else app dir."""
    rel = Path(relative_path)
    if rel.is_absolute():
        return rel
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidate = Path(meipass) / rel
        if candidate.exists():
            return candidate
    return get_app_dir() / rel


def get_presets_dir() -> Path:
    p = get_app_dir() / "presets"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_crops_dir() -> Path:
    p = get_app_dir() / "review_crops"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_logs_dir() -> Path:
    p = get_app_dir() / "logs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_persistent_data_dir() -> Path:
    """Return a persistent writable directory strictly outside `dist/` so `.exe` rebuilds
    never wipe `session_state.json` or unreviewed time slots.
    """
    app_dir = get_app_dir()
    if app_dir.name.lower() == "dist":
        parent = app_dir.parent
        if parent.is_dir() and os.access(str(parent), os.W_OK):
            return parent
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            p = Path(local_app) / "KTRI_Traffic_Counter"
            p.mkdir(parents=True, exist_ok=True)
            return p
    return app_dir


def get_session_state_path() -> Path:
    override = os.environ.get("KTRI_SESSION_STATE_PATH", "").strip()
    if override:
        return Path(override)
    return get_persistent_data_dir() / "session_state.json"


def is_pytest_temp_path(path: str) -> bool:
    """Return True if `path` looks like an ephemeral pytest/Temp artifact path."""
    if not path:
        return False
    low = path.replace("/", "\\").lower()
    return "pytest-of-" in low or "\\temp\\pytest-" in low


def sanitize_session_paths(state: "SessionState") -> "SessionState":
    """Strip stale pytest temp paths and reset invalid temp output paths safely."""
    if is_pytest_temp_path(state.ref_image_path):
        state.ref_image_path = ""
    if is_pytest_temp_path(state.video_path):
        state.video_path = ""
    if is_pytest_temp_path(state.excel_template_path):
        state.excel_template_path = ""
    if is_pytest_temp_path(state.excel_output_path):
        if state.video_path and os.path.isfile(state.video_path):
            vdir = os.path.dirname(os.path.abspath(state.video_path))
            vstem = os.path.splitext(os.path.basename(state.video_path))[0]
            state.excel_output_path = os.path.join(vdir, f"{vstem}_counted.xls")
        else:
            state.excel_output_path = ""
    if state.validated_pair and (
        is_pytest_temp_path(state.validated_pair[0]) or is_pytest_temp_path(state.validated_pair[1])
    ):
        state.validated_pair = None
    return state


@dataclass
class SessionState:
    """Serializable snapshot of the user's KTRI workspace & processing progress."""

    ref_image_path: str = ""
    video_path: str = ""
    excel_template_path: str = ""
    excel_output_path: str = ""
    model_path: str = "yolo11n.pt"
    device: str = "auto"
    frame_stride: int = 1
    suspect_conf: float = 0.50
    zero_fill_unobserved: bool = False
    validated_pair: Optional[Tuple[str, str]] = None
    arrows: List[ArrowPolyline] = field(default_factory=list)
    last_processed_frame: int = 0
    observed_buckets: List[str] = field(default_factory=list)
    events: List[VehicleCountEvent] = field(default_factory=list)
    unidentified_items: List[VehicleCountEvent] = field(default_factory=list)
    slot_stats: Dict[str, TimeSlotStats] = field(default_factory=dict)
    video_time_slots_cache: Dict[str, List[VideoTimeSlot]] = field(default_factory=dict)
    gemini_api_key: str = _DEFAULT_GEMINI_API_KEY
    round2_model: str = _DEFAULT_ROUND2_MODEL
    gate_polygons: Dict[str, List[Tuple[float, float]]] = field(default_factory=dict)
    gate_polygons_ref_size: Tuple[int, int] = (0, 0)
    zones_locked: bool = False


class SessionManager:
    """Auto-saves and restores complete KTRI working sessions to `session_state.json`."""

    def __init__(self, session_path: Optional[Path | str] = None) -> None:
        self.session_path = (
            Path(session_path) if session_path is not None else get_session_state_path()
        )

    def save(self, state: SessionState) -> Path:
        """Atomically persist `SessionState` (including full multi-slot `unidentified_items`) to JSON."""
        self.session_path.parent.mkdir(parents=True, exist_ok=True)

        # Guarantee every non-deleted item in `state.unidentified_items` is merged with `state.events`
        merged_events: List[VehicleCountEvent] = []
        seen_keys: Dict[Tuple[str, str, int, int], VehicleCountEvent] = {}
        for ev in state.events:
            k = event_dedup_key(ev)
            if k not in seen_keys:
                seen_keys[k] = ev
                merged_events.append(ev)
        for u_ev in state.unidentified_items:
            if u_ev.deleted:
                continue
            k = event_dedup_key(u_ev)
            if k not in seen_keys:
                seen_keys[k] = u_ev
                merged_events.append(u_ev)

        pending_unidentified = [
            e
            for e in merged_events
            if e.routing_group == "unidentified" and not e.deleted
        ]

        payload = {
            "ref_image_path": state.ref_image_path,
            "video_path": state.video_path,
            "excel_template_path": state.excel_template_path,
            "excel_output_path": state.excel_output_path,
            "model_path": state.model_path,
            "device": state.device,
            "frame_stride": int(state.frame_stride),
            "suspect_conf": float(state.suspect_conf),
            "zero_fill_unobserved": bool(state.zero_fill_unobserved),
            "validated_pair": list(state.validated_pair) if state.validated_pair else None,
            "last_processed_frame": int(state.last_processed_frame),
            "observed_buckets": list(state.observed_buckets),
            "arrows": [self._arrow_to_dict(a) for a in state.arrows],
            "events": [self._event_to_dict(e) for e in merged_events],
            "unidentified_items": [self._unidentified_to_dict(e) for e in pending_unidentified],
            "slot_stats": {
                k: self._slot_to_dict(v) for k, v in state.slot_stats.items()
            },
            "video_time_slots_cache": {
                k: [self._video_slot_to_dict(vs) for vs in v]
                for k, v in state.video_time_slots_cache.items()
            },
            "gemini_api_key": str(state.gemini_api_key or _DEFAULT_GEMINI_API_KEY),
            "round2_model": _migrate_round2_model(state.round2_model),
            "gate_polygons": {
                str(k): [[float(p[0]), float(p[1])] for p in v]
                for k, v in (state.gate_polygons or {}).items()
                if isinstance(v, list) and len(v) >= 3
            },
            "gate_polygons_ref_size": [
                int(state.gate_polygons_ref_size[0]),
                int(state.gate_polygons_ref_size[1]),
            ]
            if state.gate_polygons_ref_size and len(state.gate_polygons_ref_size) == 2
            else [0, 0],
            "zones_locked": bool(state.zones_locked),
        }
        tmp_path = self.session_path.with_suffix(".json.tmp")
        bak_path = self.session_path.with_name(f"{self.session_path.stem}.bak.json")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        if self.session_path.is_file():
            try:
                if self.session_path.stat().st_size > 2:
                    shutil.copy2(self.session_path, bak_path)
            except OSError:
                pass
        os.replace(tmp_path, self.session_path)
        return self.session_path

    def _load_from_file(self, target_path: Path) -> Optional[SessionState]:
        if not target_path.is_file():
            return None
        try:
            with open(target_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return None

            vp = data.get("validated_pair")
            validated_pair = (
                (str(vp[0]), str(vp[1]))
                if isinstance(vp, list) and len(vp) == 2
                else None
            )

            arrows: List[ArrowPolyline] = []
            for a_raw in data.get("arrows", []):
                if isinstance(a_raw, dict):
                    try:
                        arrows.append(self._dict_to_arrow(a_raw))
                    except (ValueError, KeyError, TypeError):
                        continue

            events: List[VehicleCountEvent] = []
            seen_keys: Dict[Tuple[str, str, int, int], VehicleCountEvent] = {}
            for e_raw in data.get("events", []):
                if isinstance(e_raw, dict):
                    try:
                        ev = self._dict_to_event(e_raw)
                        k = event_dedup_key(ev)
                        seen_keys[k] = ev
                        events.append(ev)
                    except (ValueError, KeyError, TypeError):
                        continue

            for u_raw in data.get("unidentified_items", []):
                if isinstance(u_raw, dict):
                    try:
                        u_ev = self._dict_to_event(u_raw, default_routing_group="unidentified")
                        if u_ev.deleted:
                            continue
                        k = event_dedup_key(u_ev)
                        if k not in seen_keys:
                            seen_keys[k] = u_ev
                            events.append(u_ev)
                    except (ValueError, KeyError, TypeError):
                        continue

            unidentified_items = [
                e for e in events if e.routing_group == "unidentified" and not e.deleted
            ]

            slot_stats: Dict[str, TimeSlotStats] = {}
            for k, v in data.get("slot_stats", {}).items():
                if isinstance(v, dict):
                    try:
                        slot_stats[str(k)] = self._dict_to_slot(v)
                    except (ValueError, KeyError, TypeError):
                        continue

            # Reconcile slot_stats against loaded events so pending unidentified slots are never missing
            recomputed_stats: Dict[str, TimeSlotStats] = {}
            for k, old_st in slot_stats.items():
                recomputed_stats[k] = TimeSlotStats(
                    bucket_label=k,
                    excluded_count=int(old_st.excluded_count),
                )
            observed_set = {str(b) for b in data.get("observed_buckets", []) if b}
            for ev in events:
                if ev.deleted or not ev.bucket_label:
                    continue
                st = recomputed_stats.get(ev.bucket_label)
                if st is None:
                    st = TimeSlotStats(bucket_label=ev.bucket_label)
                    recomputed_stats[ev.bucket_label] = st
                if ev.routing_group == "valid":
                    observed_set.add(ev.bucket_label)
                    st.valid_total += 1
                    if ev.vehicle_class in st.valid_by_class:
                        st.valid_by_class[ev.vehicle_class] += 1
                    if 1 <= int(ev.direction_id) <= 12:
                        st.valid_by_direction[int(ev.direction_id)] = (
                            st.valid_by_direction.get(int(ev.direction_id), 0) + 1
                        )
                elif ev.routing_group == "unidentified":
                    st.unidentified_count += 1

            # Drop empty zero-count buckets that aren't observed
            slot_stats = {
                b: st
                for b, st in recomputed_stats.items()
                if st.valid_total > 0
                or st.unidentified_count > 0
                or st.excluded_count > 0
                or b in observed_set
            }

            video_time_slots_cache = {
                str(k): [self._dict_to_video_slot(vs) for vs in v if isinstance(vs, dict)]
                for k, v in data.get("video_time_slots_cache", {}).items()
                if isinstance(v, list)
            }
            raw_gp = data.get("gate_polygons") or {}
            gate_polygons: Dict[str, List[Tuple[float, float]]] = {}
            if isinstance(raw_gp, dict):
                for gk, gv in raw_gp.items():
                    if isinstance(gv, list) and len(gv) >= 3:
                        pts_g = [
                            (float(p[0]), float(p[1]))
                            for p in gv
                            if isinstance(p, (list, tuple)) and len(p) >= 2
                        ]
                        if len(pts_g) >= 3:
                            gate_polygons[str(gk)] = pts_g
            raw_gp_sz = data.get("gate_polygons_ref_size")
            gate_polygons_ref_size = (
                (int(raw_gp_sz[0]), int(raw_gp_sz[1]))
                if isinstance(raw_gp_sz, list) and len(raw_gp_sz) == 2
                else (0, 0)
            )
            return SessionState(
                ref_image_path=str(data.get("ref_image_path", "")),
                video_path=str(data.get("video_path", "")),
                excel_template_path=str(data.get("excel_template_path", "")),
                excel_output_path=str(data.get("excel_output_path", "")),
                model_path=str(data.get("model_path", "yolo11n.pt")),
                device=str(data.get("device", "auto")),
                frame_stride=int(data.get("frame_stride", 1)),
                suspect_conf=float(data.get("suspect_conf", 0.50)),
                zero_fill_unobserved=bool(data.get("zero_fill_unobserved", False)),
                validated_pair=validated_pair,
                arrows=arrows,
                last_processed_frame=int(data.get("last_processed_frame", 0)),
                observed_buckets=sorted(observed_set),
                events=events,
                unidentified_items=unidentified_items,
                slot_stats=slot_stats,
                video_time_slots_cache=video_time_slots_cache,
                gemini_api_key=str(data.get("gemini_api_key") or _DEFAULT_GEMINI_API_KEY),
                round2_model=_migrate_round2_model(data.get("round2_model")),
                gate_polygons=gate_polygons,
                gate_polygons_ref_size=gate_polygons_ref_size,
                zones_locked=bool(data.get("zones_locked", False)),
            )
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def load(self) -> Optional[SessionState]:
        """Load `SessionState` from JSON if present and valid (with rolling `.bak.json` recovery)."""
        primary = self._load_from_file(self.session_path)
        if primary is None:
            bak_path = self.session_path.with_name(f"{self.session_path.stem}.bak.json")
            if bak_path.is_file():
                primary = self._load_from_file(bak_path)
        # When running the packaged `dist/KTRI_Traffic_Counter.exe` (not under isolated pytest),
        # if `dist/session_state.json` is missing or empty while parent workspace `session_state.json`
        # holds active work, seamlessly hydrate from parent workspace session.
        if not os.environ.get("KTRI_SESSION_STATE_PATH", "").strip():
            try:
                resolved_parent = self.session_path.resolve().parent
                if resolved_parent.name.lower() == "dist":
                    workspace_cand = resolved_parent.parent / "session_state.json"
                    if (primary is None or (not primary.events and not primary.unidentified_items)) and workspace_cand.is_file():
                        fallback = self._load_from_file(workspace_cand)
                        if fallback is not None and (fallback.events or fallback.unidentified_items):
                            return fallback
            except OSError:
                pass
        return primary

    def clear(self) -> None:
        """Delete the saved session file so the next run starts clean."""
        try:
            if self.session_path.is_file():
                self.session_path.unlink()
        except OSError:
            pass

    @staticmethod
    def _arrow_to_dict(a: ArrowPolyline) -> Dict[str, Any]:
        return {
            "direction_id": int(a.direction_id),
            "points": [[float(x), float(y)] for x, y in a.points],
            "ref_width": int(a.ref_width),
            "ref_height": int(a.ref_height),
            "label_pos": list(a.label_pos) if a.label_pos is not None else None,
            "ocr_confidence": float(a.ocr_confidence),
            "manual_verified": bool(a.manual_verified),
            "origin_gate": str(a.origin_gate or ""),
            "exit_gate": str(a.exit_gate or ""),
            "lane_position": str(a.lane_position or "Any"),
            "decision_zone": [[float(x), float(y)] for x, y in (a.decision_zone or [])],
        }

    @staticmethod
    def _dict_to_arrow(d: Dict[str, Any]) -> ArrowPolyline:
        lbl = d.get("label_pos")
        return ArrowPolyline(
            direction_id=int(d["direction_id"]),
            points=[(float(p[0]), float(p[1])) for p in d.get("points", [])],
            ref_width=int(d.get("ref_width", 1280)),
            ref_height=int(d.get("ref_height", 720)),
            label_pos=(float(lbl[0]), float(lbl[1])) if lbl is not None else None,
            ocr_confidence=float(d.get("ocr_confidence", 0.0)),
            manual_verified=bool(d.get("manual_verified", False)),
            origin_gate=str(d.get("origin_gate", "")),
            exit_gate=str(d.get("exit_gate", "")),
            lane_position=str(d.get("lane_position", "Any")),
            decision_zone=[
                (float(p[0]), float(p[1]))
                for p in (d.get("decision_zone") or [])
                if isinstance(p, (list, tuple)) and len(p) >= 2
            ],
        )

    @staticmethod
    def _serialize_frame_history(e: VehicleCountEvent) -> List[List[Any]]:
        return [
            (
                [
                    int(rec[0]),
                    [int(rec[1][0]), int(rec[1][1]), int(rec[1][2]), int(rec[1][3])],
                    [round(float(rec[2][0]), 1), round(float(rec[2][1]), 1)],
                    round(float(rec[3]), 1),
                ]
                if len(rec) >= 4
                else [
                    int(rec[0]),
                    [int(rec[1][0]), int(rec[1][1]), int(rec[1][2]), int(rec[1][3])],
                    [round(float(rec[2][0]), 1), round(float(rec[2][1]), 1)],
                ]
            )
            for rec in e.frame_history
        ]

    @classmethod
    def _event_to_dict(cls, e: VehicleCountEvent) -> Dict[str, Any]:
        status_str = "deleted" if e.deleted else ("approved" if e.reviewed else "pending")
        return {
            "track_id": int(e.track_id),
            "direction_id": int(e.direction_id),
            "vehicle_class": str(e.vehicle_class),
            "confidence": float(e.confidence),
            "direction_margin": float(e.direction_margin),
            "timestamp": e.timestamp.isoformat(),
            "bucket_label": str(e.bucket_label),
            "time_slot": str(e.bucket_label),
            "frame_index": int(e.frame_index),
            "bbox": list(e.bbox),
            "needs_review": bool(e.needs_review),
            "review_reasons": list(e.review_reasons),
            "reason": "; ".join(e.review_reasons),
            "crop_path": e.crop_path,
            "deleted": bool(e.deleted),
            "reviewed": bool(e.reviewed),
            "status": status_str,
            "routing_group": str(e.routing_group),
            "video_sec": float(e.video_sec),
            "suggested_class": e.suggested_class,
            "suggested_direction": e.suggested_direction,
            "start_frame": int(e.start_frame),
            "end_frame": int(e.end_frame),
            "best_frame_index": int(e.best_frame_index),
            "best_frame_idx": int(e.best_frame_index),
            "best_pos_msec": round(float(e.best_pos_msec), 1),
            "pos_msec": round(float(e.best_pos_msec), 1),
            "video_path": str(e.video_path or ""),
            "trajectory": [[round(float(x), 1), round(float(y), 1)] for x, y in e.trajectory],
            "frame_history": cls._serialize_frame_history(e),
        }

    @classmethod
    def _unidentified_to_dict(cls, e: VehicleCountEvent) -> Dict[str, Any]:
        """Serialize a pending unidentified vehicle item with explicit queue metadata & `history`."""
        d = cls._event_to_dict(e)
        d["history"] = d.pop("frame_history", [])
        return d

    @staticmethod
    def _dict_to_event(
        d: Dict[str, Any], default_routing_group: str = "valid"
    ) -> VehicleCountEvent:
        bbox_raw = d.get("bbox", [0, 0, 0, 0])
        if not isinstance(bbox_raw, (list, tuple)) or len(bbox_raw) < 4:
            bbox_raw = [0, 0, 0, 0]
        traj_raw = d.get("trajectory", [])
        trajectory = [
            (float(p[0]), float(p[1]))
            for p in traj_raw
            if isinstance(p, (list, tuple)) and len(p) >= 2
        ]
        fh_raw = d.get("frame_history") if "frame_history" in d else d.get("history", [])
        frame_history: List[Tuple[Any, ...]] = []
        for rec in fh_raw or []:
            if isinstance(rec, (list, tuple)) and len(rec) >= 3:
                bb = rec[1]
                fp = rec[2]
                if len(bb) >= 4 and len(fp) >= 2:
                    if len(rec) >= 4 and rec[3] is not None:
                        frame_history.append(
                            (
                                int(rec[0]),
                                (int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])),
                                (float(fp[0]), float(fp[1])),
                                float(rec[3]),
                            )
                        )
                    else:
                        frame_history.append(
                            (
                                int(rec[0]),
                                (int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])),
                                (float(fp[0]), float(fp[1])),
                            )
                        )

        status_raw = str(d.get("status", "")).strip().lower()
        deleted_flag = bool(d.get("deleted", status_raw == "deleted"))
        reviewed_flag = bool(d.get("reviewed", status_raw == "approved"))

        reasons_raw = d.get("review_reasons")
        if isinstance(reasons_raw, list) and reasons_raw:
            review_reasons = [str(r) for r in reasons_raw]
        elif d.get("reason"):
            review_reasons = [s.strip() for s in str(d["reason"]).split(";") if s.strip()]
        else:
            review_reasons = []

        bucket_str = str(d.get("bucket_label") or d.get("time_slot") or "")
        ts_raw = d.get("timestamp")
        try:
            ts_dt = datetime.fromisoformat(str(ts_raw)) if ts_raw else datetime.now()
        except ValueError:
            ts_dt = datetime.now()

        frame_idx_val = int(d.get("frame_index", d.get("best_frame_index", d.get("best_frame_idx", 0))))
        best_frame_val = int(d.get("best_frame_index", d.get("best_frame_idx", 0)))
        best_msec_val = float(d.get("best_pos_msec", d.get("pos_msec", 0.0)))

        return VehicleCountEvent(
            track_id=int(d.get("track_id", 0)),
            direction_id=int(d.get("direction_id", 0)),
            vehicle_class=str(d.get("vehicle_class", "?")),
            confidence=float(d.get("confidence", 0.0)),
            direction_margin=float(d.get("direction_margin", 0.0)),
            timestamp=ts_dt,
            bucket_label=bucket_str,
            frame_index=frame_idx_val,
            bbox=(int(bbox_raw[0]), int(bbox_raw[1]), int(bbox_raw[2]), int(bbox_raw[3])),
            trajectory=trajectory,
            needs_review=bool(d.get("needs_review", False)),
            review_reasons=review_reasons,
            crop_path=d.get("crop_path"),
            deleted=deleted_flag,
            reviewed=reviewed_flag,
            routing_group=str(d.get("routing_group", default_routing_group)),
            video_sec=float(d.get("video_sec", 0.0)),
            suggested_class=d.get("suggested_class"),
            suggested_direction=(
                int(d["suggested_direction"])
                if d.get("suggested_direction") not in (None, "")
                else None
            ),
            start_frame=int(d.get("start_frame", 0)),
            end_frame=int(d.get("end_frame", frame_idx_val)),
            best_frame_index=best_frame_val,
            best_pos_msec=best_msec_val,
            video_path=str(d.get("video_path", "")),
            frame_history=frame_history,
        )

    @staticmethod
    def _slot_to_dict(s: TimeSlotStats) -> Dict[str, Any]:
        return {
            "bucket_label": s.bucket_label,
            "valid_total": int(s.valid_total),
            "valid_by_class": {c: int(s.valid_by_class.get(c, 0)) for c in VEHICLE_CLASSES},
            "valid_by_direction": {str(k): int(v) for k, v in s.valid_by_direction.items()},
            "unidentified_count": int(s.unidentified_count),
            "excluded_count": int(s.excluded_count),
        }

    @staticmethod
    def _dict_to_slot(d: Dict[str, Any]) -> TimeSlotStats:
        return TimeSlotStats(
            bucket_label=str(d["bucket_label"]),
            valid_total=int(d.get("valid_total", 0)),
            valid_by_class={
                c: int(d.get("valid_by_class", {}).get(c, 0)) for c in VEHICLE_CLASSES
            },
            valid_by_direction={
                int(k): int(v) for k, v in d.get("valid_by_direction", {}).items()
            },
            unidentified_count=int(d.get("unidentified_count", 0)),
            excluded_count=int(d.get("excluded_count", 0)),
        )

    @staticmethod
    def _video_slot_to_dict(vs: VideoTimeSlot) -> Dict[str, Any]:
        return {
            "slot_label": str(vs.slot_label),
            "start_frame": int(vs.start_frame),
            "end_frame": int(vs.end_frame),
            "start_ocr_time": str(vs.start_ocr_time),
            "end_ocr_time": str(vs.end_ocr_time),
        }

    @staticmethod
    def _dict_to_video_slot(d: Dict[str, Any]) -> VideoTimeSlot:
        return VideoTimeSlot(
            slot_label=str(d["slot_label"]),
            start_frame=int(d.get("start_frame", 0)),
            end_frame=int(d.get("end_frame", 0)),
            start_ocr_time=str(d.get("start_ocr_time", "")),
            end_ocr_time=str(d.get("end_ocr_time", "")),
        )
