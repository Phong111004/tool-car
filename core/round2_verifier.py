"""Round-2 Multi-Model Batch Verifier (Gemini 3.5 Flash-Lite/Flash 3x4 Grid + Local AI Offline).

Packs pending vehicle crops into numbered 3x4 grids (12 vehicles per API call),
queries the Gemini REST API directly via `requests.post` (PyInstaller-safe, zero
`google.*` namespace-package conflicts) or offline `models/ktri_6class.pt`,
auto-approves high-confidence (`>= 0.85`) predictions into their exact 15-minute
time slots, and feeds verified crops into the Active Self-Learning dataset.
"""

from __future__ import annotations

import base64
import copy
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import requests

from core.classifier import TwoStageVehicleClassifier
from core.dataset_collector import DatasetCollector, extract_event_crop_bgr
from core.models import ArrowPolyline, VEHICLE_CLASSES, VehicleCountEvent

DEFAULT_GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "").strip()
DEFAULT_ROUND2_MODEL: str = "gemini-3.5-flash-lite"
FALLBACK_ROUND2_MODEL: str = "gemini-3.5-flash"
AUTO_APPROVE_CONF_THRESHOLD: float = 0.90
GRID_COLS: int = 2
GRID_ROWS: int = 2
GRID_BATCH_SIZE: int = GRID_COLS * GRID_ROWS  # 4 composite 2-in-1 cards per API call
RETRY_BACKOFF_SECONDS: Tuple[float, ...] = (3.0, 6.0, 12.0, 20.0)
INTER_BATCH_DELAY_SEC: float = 1.5
RETRYABLE_HTTP_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504})

ROUND2_MODEL_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("Gemini 3.5 Flash-Lite (Nhanh / Miễn phí)", "gemini-3.5-flash-lite"),
    ("Gemini 3.5 Flash (Chuẩn cao)", "gemini-3.5-flash"),
    ("Local AI (models/ktri_6class.pt — Offline)", "local"),
)

_LEGACY_ROUND2_MODEL_MAP: Dict[str, str] = {
    "gemini-2.5-flash": "gemini-3.5-flash-lite",
    "gemini-2.5-pro": "gemini-3.5-flash",
}


def normalize_round2_model(model_id: Optional[str]) -> str:
    """Normalize or migrate legacy `gemini-2.5-*` model IDs to supported `gemini-3.5-*` / `local` IDs."""
    cleaned = str(model_id or "").strip()
    if not cleaned:
        return DEFAULT_ROUND2_MODEL
    return _LEGACY_ROUND2_MODEL_MAP.get(cleaned, cleaned)

VALID_ROUND2_CODES = frozenset(set(VEHICLE_CLASSES) | {"X"})

_KTRI_GRID_PROMPT_TEMPLATE = """You are an expert Korean KTRI traffic survey verifier inspecting a numbered 2x2 grid of 2-in-1 composite verification cards (#1 to #{count}).
Each card has:
- LEFT main panel: full intersection view with numbered direction arrows (1..12) and the vehicle's tracked trajectory (GREEN dot = Start, YELLOW line = Path, RED dot = End).
- RIGHT inset panel: zoomed best crop of the target vehicle.

For each numbered card (#1 .. #{count}), determine BOTH:
1. Vehicle class (`class`) & confidence (`class_conf` in 0.00..1.00) from the 6 official KTRI classes or 'X':
   - "F": Passenger Car / Van — Sedans, hatchbacks, SUVs, MPVs / sliding-door vans (Kia Carnival, Hyundai Starex incl. yellow Starex), taxis, ambulances.
   - "D": Small Bus / Minibus (~16-29 seats) — Short-body minibuses (Hyundai County, tall boxy bus roof, folding passenger door, yellow school minibuses).
   - "S": Large Bus — Full-size city transit buses, intercity coaches, tour buses.
   - "R": Small Cargo Truck (2 axles, rounded/sloped cab) — Light 1-ton trucks (<2.5t, Hyundai Porter, Kia Bongo, sloped cab, pickup/flatbed/low box).
   - "E": Medium Cargo Truck (2 axles, tall square cab-over) — Medium 2-axle trucks (2.5-8.5t, Hyundai Mighty, flat square cab, medium box/dump/tanker/garbage).
   - "W": Heavy Cargo Truck (3+ axles) — Heavy trucks (>8.5t) with 3 or more wheel axles (incl. lifted/drop axles), 3/4-axle dump, semi-trailer, large tanker.
   - "X": Non-motorized / Excluded / False Positive — Motorcycles, bicycles, pedestrians, shadows, or non-vehicle noise.
2. Movement direction (`direction` in 1..12, or 0 if unclear/X) & confidence (`dir_conf` in 0.00..1.00) matching the GREEN->YELLOW->RED trajectory against the numbered arrows (1..12).

Return ONLY a strict JSON object mapping each card number "1" .. "{count}" to:
{{"1": {{"class": "R", "class_conf": 0.94, "direction": 4, "dir_conf": 0.92}}, "2": {{"class": "F", "class_conf": 0.96, "direction": 8, "dir_conf": 0.95}}}}
"""


def validate_gemini_api_key(api_key: str) -> str:
    """Validate and trim a Gemini / Google AI Studio API key (accepts `AQ.` and all non-empty keys)."""
    cleaned = str(api_key or "").strip()
    if not cleaned:
        raise ValueError("Chưa nhập Gemini API Key cho Vòng 2.")
    return cleaned


def build_3x4_crop_grid(
    crops_bgr: Sequence[np.ndarray],
    cols: int = 4,
    rows: int = 3,
    cell_w: int = 240,
    cell_h: int = 180,
) -> np.ndarray:
    """Pack up to 12 vehicle crops into a numbered 3x4 BGR grid image (`#1` .. `#N`)."""
    max_cells = cols * rows
    items = list(crops_bgr[:max_cells])
    grid = np.full((rows * cell_h, cols * cell_w, 3), (18, 24, 38), dtype=np.uint8)

    for idx, crop in enumerate(items):
        r = idx // cols
        c = idx % cols
        x0 = c * cell_w
        y0 = r * cell_h
        x1 = x0 + cell_w
        y1 = y0 + cell_h

        cv2.rectangle(grid, (x0 + 1, y0 + 1), (x1 - 2, y1 - 2), (55, 68, 92), 1)

        if crop is not None and crop.size > 0:
            ch, cw = crop.shape[:2]
            avail_w = cell_w - 10
            avail_h = cell_h - 30
            scale = min(avail_w / max(1, cw), avail_h / max(1, ch))
            nw = max(1, int(round(cw * scale)))
            nh = max(1, int(round(ch * scale)))
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            resized = cv2.resize(crop, (nw, nh), interpolation=interp)
            px = x0 + (cell_w - nw) // 2
            py = y0 + 24 + (avail_h - nh) // 2
            grid[py : py + nh, px : px + nw] = resized

        lbl = f"#{idx + 1}"
        cv2.rectangle(grid, (x0 + 2, y0 + 2), (x0 + 54, y0 + 23), (15, 195, 250), -1)
        cv2.putText(
            grid,
            lbl,
            (x0 + 7, y0 + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (10, 15, 25),
            2,
            cv2.LINE_AA,
        )

    return grid


def render_2in1_verification_card(
    ev: VehicleCountEvent,
    crop_bgr: np.ndarray,
    arrows: Sequence[ArrowPolyline] = (),
    context_frame_bgr: Optional[np.ndarray] = None,
    card_num: int = 1,
    card_w: int = 640,
    card_h: int = 380,
) -> np.ndarray:
    """Render a 2-in-1 composite verification card:
    - Left main panel (~68%): intersection frame + 12 numbered arrows + Green-Start -> Yellow-Path -> Red-End trajectory.
    - Right inset panel (~32%): zoomed `best_crop` + card badge `#N` + track metadata.
    """
    card = np.full((card_h, card_w, 3), (15, 23, 42), dtype=np.uint8)
    main_w = int(card_w * 0.68)
    inset_x0 = main_w + 4
    inset_w = card_w - inset_x0 - 4

    # 1. Left Main Panel: intersection context + 12 arrows + Green->Yellow->Red trajectory
    if context_frame_bgr is not None and context_frame_bgr.size > 0:
        src_h, src_w = context_frame_bgr.shape[:2]
        canvas_main = cv2.resize(context_frame_bgr, (main_w - 8, card_h - 32), interpolation=cv2.INTER_AREA)
    else:
        src_w = arrows[0].ref_width if arrows else 1280
        src_h = arrows[0].ref_height if arrows else 720
        canvas_main = np.full((card_h - 32, main_w - 8, 3), (24, 34, 54), dtype=np.uint8)

    mh, mw = canvas_main.shape[:2]
    sx = mw / max(1.0, float(src_w))
    sy = mh / max(1.0, float(src_h))

    # Draw 12 calibrated arrows with numbered badges
    for arr in arrows:
        pts = arr.scaled_points(src_w, src_h)
        if len(pts) < 2:
            continue
        i_pts = np.round(np.column_stack([pts[:, 0] * sx, pts[:, 1] * sy])).astype(np.int32)
        cv2.polylines(canvas_main, [i_pts], False, (248, 189, 56), 2, cv2.LINE_AA)
        cv2.arrowedLine(
            canvas_main,
            tuple(i_pts[-2]),
            tuple(i_pts[-1]),
            (248, 189, 56),
            2,
            tipLength=0.35,
        )
        mid = i_pts[len(i_pts) // 2]
        cv2.circle(canvas_main, (int(mid[0]), int(mid[1])), 9, (15, 23, 42), -1)
        cv2.circle(canvas_main, (int(mid[0]), int(mid[1])), 9, (248, 189, 56), 1)
        cv2.putText(
            canvas_main,
            str(arr.direction_id),
            (int(mid[0]) - (6 if arr.direction_id >= 10 else 4), int(mid[1]) + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Draw vehicle bbox
    bx1, by1, bx2, by2 = ev.bbox
    if bx2 > bx1 + 2 and by2 > by1 + 2:
        cv2.rectangle(
            canvas_main,
            (int(round(bx1 * sx)), int(round(by1 * sy))),
            (int(round(bx2 * sx)), int(round(by2 * sy))),
            (0, 220, 255),
            2,
        )

    # Draw tracked trajectory: Green Start -> Yellow Path -> Red End
    traj_pts = list(ev.trajectory or [])
    if not traj_pts and ev.frame_history:
        traj_pts = [(float(r[2][0]), float(r[2][1])) for r in ev.frame_history if len(r) >= 3]
    if len(traj_pts) >= 2:
        t_arr = np.round(
            np.array([[p[0] * sx, p[1] * sy] for p in traj_pts], dtype=np.float64)
        ).astype(np.int32)
        cv2.polylines(canvas_main, [t_arr], False, (21, 204, 250), 3, cv2.LINE_AA)  # Yellow path (BGR)
        cv2.circle(canvas_main, tuple(t_arr[0]), 6, (94, 197, 34), -1)   # Green Start (BGR)
        cv2.circle(canvas_main, tuple(t_arr[0]), 6, (255, 255, 255), 1)
        cv2.circle(canvas_main, tuple(t_arr[-1]), 6, (68, 68, 239), -1)  # Red End (BGR)
        cv2.circle(canvas_main, tuple(t_arr[-1]), 6, (255, 255, 255), 1)
    elif len(traj_pts) == 1:
        p0 = (int(round(traj_pts[0][0] * sx)), int(round(traj_pts[0][1] * sy)))
        cv2.circle(canvas_main, p0, 6, (94, 197, 34), -1)

    card[26 : 26 + mh, 4 : 4 + mw] = canvas_main

    # 2. Right Inset Panel: Zoomed best_crop
    cv2.rectangle(card, (inset_x0, 26), (card_w - 4, card_h - 6), (30, 41, 59), -1)
    if crop_bgr is not None and crop_bgr.size > 0:
        ch, cw = crop_bgr.shape[:2]
        avail_w = max(8, inset_w - 8)
        avail_h = max(8, card_h - 68)
        scale = min(avail_w / max(1, cw), avail_h / max(1, ch))
        nw = max(1, int(round(cw * scale)))
        nh = max(1, int(round(ch * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(crop_bgr, (nw, nh), interpolation=interp)
        px = inset_x0 + (inset_w - nw) // 2
        py = 34 + (avail_h - nh) // 2
        card[py : py + nh, px : px + nw] = resized

    # Header bar with card index badge (#1 .. #4) and track hints
    cv2.rectangle(card, (0, 0), (card_w, 24), (30, 41, 59), -1)
    cv2.rectangle(card, (2, 2), (56, 22), (15, 195, 250), -1)
    cv2.putText(card, f"#{card_num}", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 15, 25), 2, cv2.LINE_AA)
    hint_dir = ev.direction_id if ev.direction_id else (ev.suggested_direction or "?")
    hint_cls = ev.suggested_class or ev.vehicle_class or "?"
    cv2.putText(
        card,
        f"Track #{ev.track_id} | Hint: {hint_cls}, H{hint_dir} | Green=Start -> Yellow -> Red=End",
        (64, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (226, 232, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.rectangle(card, (1, 1), (card_w - 2, card_h - 2), (71, 85, 105), 1)
    return card


def build_2x2_composite_grid(
    batch_items: Sequence[Tuple[VehicleCountEvent, np.ndarray]],
    arrows: Sequence[ArrowPolyline] = (),
    fallback_video_path: str = "",
    card_w: int = 640,
    card_h: int = 380,
) -> np.ndarray:
    """Pack up to 4 vehicles into a 2x2 grid of 2-in-1 composite verification cards (1280x760)."""
    grid = np.full((2 * card_h, 2 * card_w, 3), (15, 23, 42), dtype=np.uint8)
    cap_cache: Dict[str, cv2.VideoCapture] = {}
    try:
        for idx, (ev, crop) in enumerate(batch_items[:4]):
            vid = ev.video_path if (ev.video_path and os.path.isfile(ev.video_path)) else fallback_video_path
            ctx_frame: Optional[np.ndarray] = None
            if vid and os.path.isfile(vid):
                cap = cap_cache.get(vid)
                if cap is None:
                    cap = cv2.VideoCapture(vid)
                    cap_cache[vid] = cap
                if cap.isOpened():
                    f_idx = int(ev.best_frame_index if ev.best_frame_index > 0 else ev.frame_index)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f_idx))
                    ok, frm = cap.read()
                    if ok and frm is not None:
                        ctx_frame = frm

            card = render_2in1_verification_card(
                ev=ev,
                crop_bgr=crop,
                arrows=arrows,
                context_frame_bgr=ctx_frame,
                card_num=idx + 1,
                card_w=card_w,
                card_h=card_h,
            )
            r = idx // 2
            c = idx % 2
            grid[r * card_h : (r + 1) * card_h, c * card_w : (c + 1) * card_w] = card
    finally:
        for cap in cap_cache.values():
            cap.release()
    return grid


def parse_round2_json(raw_text: str) -> Dict[int, Tuple[str, float, Optional[int], float]]:
    """Parse strict JSON returned by Gemini.

    Supports BOTH dual-criteria format:
      `{"1": {"class": "R", "class_conf": 0.94, "direction": 4, "dir_conf": 0.92}}`
    and legacy single-conf format:
      `{"1": {"class": "R", "conf": 0.92}}`
    Returns `{card_idx: (class_code, class_conf, direction_or_None, dir_conf)}`.
    """
    if not raw_text:
        return {}
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_start = cleaned.find("{")
        brace_end = cleaned.rfind("}")
        if brace_start >= 0 and brace_end > brace_start:
            cleaned = cleaned[brace_start : brace_end + 1]

    try:
        data = json.loads(cleaned)
    except ValueError:
        return {}
    if not isinstance(data, dict):
        return {}

    parsed: Dict[int, Tuple[str, float, Optional[int], float]] = {}
    for k, val in data.items():
        key_digits = "".join(ch for ch in str(k) if ch.isdigit())
        if not key_digits:
            continue
        cell_idx = int(key_digits)
        pred_dir: Optional[int] = None
        if isinstance(val, dict):
            cls_raw = str(val.get("class", "")).strip().upper()
            try:
                base_conf = float(val.get("conf", 0.0))
            except (TypeError, ValueError):
                base_conf = 0.0
            try:
                class_conf = float(val.get("class_conf", base_conf))
            except (TypeError, ValueError):
                class_conf = base_conf
            try:
                dir_conf = float(val.get("dir_conf", base_conf))
            except (TypeError, ValueError):
                dir_conf = base_conf
            raw_dir = val.get("direction")
            if raw_dir not in (None, ""):
                try:
                    d_int = int(raw_dir)
                    if 1 <= d_int <= 12:
                        pred_dir = d_int
                except (TypeError, ValueError):
                    pred_dir = None
        elif isinstance(val, str):
            cls_raw = val.strip().upper()
            class_conf = 0.80
            dir_conf = 0.80
        else:
            continue

        if cls_raw in VALID_ROUND2_CODES:
            parsed[cell_idx] = (
                cls_raw,
                max(0.0, min(1.0, class_conf)),
                pred_dir,
                max(0.0, min(1.0, dir_conf)),
            )
    return parsed


GEMINI_REST_ENDPOINT_TEMPLATE: str = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
)


class GeminiAPIError(RuntimeError):
    """Structured Gemini REST error carrying HTTP status and retryability metadata."""

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        is_connection_error: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.is_connection_error = bool(is_connection_error)

    @property
    def is_retryable(self) -> bool:
        if self.is_connection_error:
            return True
        if self.status_code in RETRYABLE_HTTP_STATUSES:
            return True
        msg_up = str(self).upper()
        return "10054" in msg_up or "CONNECTIONRESET" in msg_up or "UNAVAILABLE" in msg_up

    @property
    def is_service_unavailable_503(self) -> bool:
        if self.status_code == 503:
            return True
        return "HTTP 503" in str(self).upper() or "UNAVAILABLE" in str(self).upper()


def _cancellable_sleep(
    seconds: float,
    is_cancelled_cb: Optional[Callable[[], bool]] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
) -> bool:
    """Sleep `seconds` while remaining responsive to cancellation; returns False if cancelled."""
    total_s = max(0.0, float(seconds))
    if total_s <= 0.0:
        return not (is_cancelled_cb is not None and is_cancelled_cb())
    if is_cancelled_cb is not None and is_cancelled_cb():
        return False
    if sleep_fn is not None:
        sleep_fn(total_s)
        return not (is_cancelled_cb is not None and is_cancelled_cb())

    remaining = total_s
    while remaining > 0.0:
        if is_cancelled_cb is not None and is_cancelled_cb():
            return False
        step = min(0.25, remaining)
        time.sleep(step)
        remaining -= step
    return not (is_cancelled_cb is not None and is_cancelled_cb())


def _post_gemini_generate_content_once(
    model_name: str,
    clean_key: str,
    payload: dict,
    timeout_sec: float,
) -> str:
    """Execute one HTTP POST call against Gemini `:generateContent` and extract text."""
    url = GEMINI_REST_ENDPOINT_TEMPLATE.format(model_name=model_name)
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": clean_key,
    }
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=timeout_sec)
    except (requests.RequestException, OSError) as exc:
        raise GeminiAPIError(
            f"Không thể kết nối Gemini REST API ({model_name}): {exc}",
            status_code=None,
            is_connection_error=True,
        ) from exc

    if response.status_code >= 400:
        err_detail = ""
        try:
            err_body = response.json()
            if isinstance(err_body, dict):
                err_obj = err_body.get("error")
                if isinstance(err_obj, dict):
                    status_str = str(err_obj.get("status", "")).strip()
                    msg_str = str(err_obj.get("message", "")).strip()
                    err_detail = f"{status_str}: {msg_str}".strip(": ")
                else:
                    err_detail = json.dumps(err_body, ensure_ascii=False)
        except ValueError:
            err_detail = ""
        if not err_detail:
            err_detail = (response.text or "Lỗi không xác định từ máy chủ Gemini").strip()[:400]
        raise GeminiAPIError(
            f"Gemini API trả về lỗi HTTP {response.status_code}: {err_detail}",
            status_code=int(response.status_code),
            is_connection_error=False,
        )

    try:
        resp_json = response.json()
    except ValueError as exc:
        raise GeminiAPIError(
            f"Phản hồi Gemini không phải JSON hợp lệ (HTTP {response.status_code}): {response.text[:300]}",
            status_code=int(response.status_code),
        ) from exc

    candidates = resp_json.get("candidates") if isinstance(resp_json, dict) else None
    if not candidates or not isinstance(candidates, list):
        block_reason = ""
        if isinstance(resp_json, dict) and isinstance(resp_json.get("promptFeedback"), dict):
            block_reason = str(resp_json["promptFeedback"].get("blockReason", "")).strip()
        extra = f" (blockReason={block_reason})" if block_reason else ""
        raise GeminiAPIError(f"Gemini API không trả về ứng viên kết quả nào{extra}.")

    first_cand = candidates[0] if isinstance(candidates[0], dict) else {}
    content = first_cand.get("content") if isinstance(first_cand.get("content"), dict) else {}
    parts = content.get("parts") if isinstance(content.get("parts"), list) else []
    if parts and isinstance(parts[0], dict) and "text" in parts[0]:
        return str(parts[0]["text"] or "")

    texts = [str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("text")]
    return "\n".join(texts)


def query_gemini_grid_batch(
    grid_bgr: np.ndarray,
    item_count: int,
    model_id: str,
    api_key: str,
    timeout_sec: float = 60.0,
    retry_delays: Optional[Sequence[float]] = None,
    allow_model_fallback: bool = True,
    status_cb: Optional[Callable[[str], None]] = None,
    is_cancelled_cb: Optional[Callable[[], bool]] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
) -> str:
    """Send a single 3x4 grid image (up to 12 vehicles) to the Gemini REST API via `requests.post`.

    Automatically retries up to 4 times (`3s -> 6s -> 12s -> 20s`) on HTTP 503/429 or
    connection resets (e.g. WinError 10054), and automatically falls back from
    `gemini-3.5-flash-lite` to `gemini-3.5-flash` if HTTP 503 persists after retries.
    """
    clean_key = validate_gemini_api_key(api_key)
    model_name = normalize_round2_model(model_id)
    delays = tuple(RETRY_BACKOFF_SECONDS if retry_delays is None else retry_delays)

    ok, buf = cv2.imencode(".jpg", grid_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("Không thể nén ảnh lưới 3x4 JPEG để gửi Gemini API.")
    b64_str = base64.b64encode(buf.tobytes()).decode("ascii")

    prompt = _KTRI_GRID_PROMPT_TEMPLATE.format(count=int(item_count))
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": b64_str,
                        }
                    },
                ]
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.1,
        },
    }

    def _attempt_model_with_retries(target_model: str) -> str:
        last_err: Optional[GeminiAPIError] = None
        for attempt_idx in range(len(delays) + 1):
            if is_cancelled_cb is not None and is_cancelled_cb():
                raise GeminiAPIError("Đã hủy yêu cầu duyệt Vòng 2.")
            try:
                return _post_gemini_generate_content_once(
                    model_name=target_model,
                    clean_key=clean_key,
                    payload=payload,
                    timeout_sec=timeout_sec,
                )
            except GeminiAPIError as exc:
                last_err = exc
                if not exc.is_retryable or attempt_idx >= len(delays):
                    raise
                wait_s = float(delays[attempt_idx])
                code_lbl = f"HTTP {exc.status_code}" if exc.status_code else "Mất kết nối"
                if status_cb is not None:
                    status_cb(
                        f"Vòng 2 ({target_model} {code_lbl}) — thử lại {attempt_idx + 1}/{len(delays)} sau {int(round(wait_s))}s..."
                    )
                if not _cancellable_sleep(wait_s, is_cancelled_cb=is_cancelled_cb, sleep_fn=sleep_fn):
                    raise GeminiAPIError("Đã hủy yêu cầu duyệt Vòng 2 trong lúc chờ thử lại.") from exc
        assert last_err is not None
        raise last_err

    try:
        return _attempt_model_with_retries(model_name)
    except GeminiAPIError as primary_exc:
        if (
            allow_model_fallback
            and model_name == DEFAULT_ROUND2_MODEL
            and FALLBACK_ROUND2_MODEL != model_name
            and primary_exc.is_service_unavailable_503
            and not (is_cancelled_cb is not None and is_cancelled_cb())
        ):
            if status_cb is not None:
                status_cb(
                    f"{model_name} quá tải (503) — chuyển dự phòng sang {FALLBACK_ROUND2_MODEL}..."
                )
            return _attempt_model_with_retries(FALLBACK_ROUND2_MODEL)
        raise


@dataclass
class Round2BatchReport:
    """Summary of a Round-2 verification pass across a pending queue."""

    total_evaluated: int = 0
    auto_approved: int = 0
    auto_excluded: int = 0
    preselected_pending: int = 0
    saved_to_dataset: int = 0
    api_batches_sent: int = 0
    fallback_batches_used: int = 0
    used_model: str = ""


class Round2Verifier:
    """Executes Round-2 batch verification via Gemini 3.5 Flash-Lite/Flash (3x4 grids) or Local AI."""

    def __init__(
        self,
        model_id: str = DEFAULT_ROUND2_MODEL,
        api_key: str = DEFAULT_GEMINI_API_KEY,
        auto_approve_threshold: float = AUTO_APPROVE_CONF_THRESHOLD,
        dataset_collector: Optional[DatasetCollector] = None,
        local_classifier: Optional[TwoStageVehicleClassifier] = None,
        gemini_batch_fn: Optional[Callable[..., str]] = None,
        inter_batch_delay_sec: Optional[float] = None,
        retry_delays: Optional[Sequence[float]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.model_id = normalize_round2_model(model_id)
        self.api_key = str(api_key or DEFAULT_GEMINI_API_KEY).strip()
        self.auto_approve_threshold = float(auto_approve_threshold)
        self.dataset_collector = dataset_collector or DatasetCollector()
        self._local_classifier = local_classifier
        self._custom_batch_fn = gemini_batch_fn is not None
        self._gemini_batch_fn = gemini_batch_fn or query_gemini_grid_batch
        self.inter_batch_delay_sec = (
            float(inter_batch_delay_sec)
            if inter_batch_delay_sec is not None
            else (0.0 if self._custom_batch_fn else INTER_BATCH_DELAY_SEC)
        )
        self.retry_delays = retry_delays
        self._sleep_fn = sleep_fn

    def _get_local_classifier(self) -> TwoStageVehicleClassifier:
        if self._local_classifier is None:
            try:
                import torch

                dev = "cuda:0" if torch.cuda.is_available() else "cpu"
            except Exception:
                dev = "cpu"
            self._local_classifier = TwoStageVehicleClassifier(device=dev)
        return self._local_classifier

    @staticmethod
    def _tag_round2_reason(ev: VehicleCountEvent, tag: str) -> None:
        ev.review_reasons = [r for r in ev.review_reasons if not r.startswith("[Vòng 2:")]
        ev.review_reasons.append(tag)

    def _apply_prediction(
        self,
        ev: VehicleCountEvent,
        pred_cls: str,
        class_conf: float,
        crop_bgr: np.ndarray,
        report: Round2BatchReport,
        pred_dir: Optional[int] = None,
        dir_conf: Optional[float] = None,
    ) -> None:
        """Apply Round-2 prediction using the Strict Dual-Criteria Auto-Approval Gate:
        - `class == "X"`: auto-exclude ONLY if `class_conf >= 0.90`.
        - `class in F..W`: auto-approve ONLY if `class_conf >= 0.90` AND `dir_conf >= 0.90` AND `direction in 1..12`.
        - Otherwise keep `[CHỜ]` (`reviewed=False`) with suggestions pre-filled.
        """
        eff_dir_conf = float(class_conf if dir_conf is None else dir_conf)
        report.total_evaluated += 1
        dir_part = f" H{pred_dir}({eff_dir_conf:.2f})" if pred_dir else ""
        tag = f"[Vòng 2: {pred_cls}({class_conf:.2f}){dir_part}]"
        self._tag_round2_reason(ev, tag)

        if pred_cls == "X":
            if class_conf >= self.auto_approve_threshold:
                ev.deleted = True
                ev.reviewed = True
                report.auto_excluded += 1
            else:
                report.preselected_pending += 1
            return

        if pred_cls not in VEHICLE_CLASSES:
            report.preselected_pending += 1
            return

        ev.suggested_class = pred_cls
        ev.vehicle_class = pred_cls

        target_dir = (
            int(pred_dir)
            if (pred_dir is not None and 1 <= int(pred_dir) <= 12)
            else (
                int(ev.direction_id)
                if (1 <= int(ev.direction_id) <= 12)
                else (
                    int(ev.suggested_direction)
                    if (ev.suggested_direction and 1 <= int(ev.suggested_direction) <= 12)
                    else 0
                )
            )
        )
        if 1 <= target_dir <= 12:
            ev.suggested_direction = target_dir

        if (
            class_conf >= self.auto_approve_threshold
            and eff_dir_conf >= self.auto_approve_threshold
            and 1 <= target_dir <= 12
        ):
            ev.direction_id = target_dir
            ev.routing_group = "valid"
            ev.deleted = False
            ev.reviewed = True
            ev.confidence = float(min(class_conf, eff_dir_conf))
            report.auto_approved += 1
            saved = self.dataset_collector.save_verified_crop(
                cls_code=pred_cls,
                crop_bgr=crop_bgr,
                track_id=ev.track_id,
                frame_idx=int(ev.best_frame_index if ev.best_frame_index > 0 else ev.frame_index),
            )
            if saved is not None:
                report.saved_to_dataset += 1
        else:
            if 1 <= target_dir <= 12 and ev.direction_id <= 0:
                ev.direction_id = target_dir
            if class_conf > 0.0:
                ev.confidence = float(min(class_conf, eff_dir_conf))
            report.preselected_pending += 1

    def verify_events(
        self,
        events: Sequence[VehicleCountEvent],
        fallback_video_path: str = "",
        arrows: Sequence[ArrowPolyline] = (),
        progress_cb: Optional[Callable[[int, int], None]] = None,
        batch_completed_cb: Optional[Callable[[List[VehicleCountEvent], Round2BatchReport], None]] = None,
        status_cb: Optional[Callable[[str], None]] = None,
        is_cancelled_cb: Optional[Callable[[], bool]] = None,
    ) -> Round2BatchReport:
        """Run Round-2 verification on pending events using 2x2 composite cards & dual-criteria gate."""
        report = Round2BatchReport(used_model=self.model_id)
        valid_pairs: List[Tuple[VehicleCountEvent, np.ndarray]] = []
        for ev in events:
            if ev.deleted or ev.reviewed:
                continue
            crop = extract_event_crop_bgr(ev, fallback_video_path=fallback_video_path)
            if crop is not None and crop.size > 0:
                valid_pairs.append((ev, crop))

        total = len(valid_pairs)
        if total == 0:
            return report

        if self.model_id == "local":
            clf = self._get_local_classifier()
            chunk_evs: List[VehicleCountEvent] = []
            for idx, (ev, crop) in enumerate(valid_pairs):
                if is_cancelled_cb is not None and is_cancelled_cb():
                    break
                bx1, by1, bx2, by2 = ev.bbox
                bbox_f = (
                    (float(bx1), float(by1), float(bx2), float(by2))
                    if bx2 > bx1 + 4
                    else (0.0, 0.0, float(crop.shape[1]), float(crop.shape[0]))
                )
                pred_cls, conf, _used_pt = clf.predict_single_crop(
                    crop_bgr=crop,
                    bbox=bbox_f,
                    raw_label=ev.suggested_class or "car",
                    fallback_conf=max(0.50, float(ev.confidence)),
                )
                self._apply_prediction(ev, pred_cls, conf, crop, report)
                chunk_evs.append(ev)
                if progress_cb is not None:
                    progress_cb(idx + 1, total)
                if batch_completed_cb is not None and (
                    len(chunk_evs) >= GRID_BATCH_SIZE or idx + 1 == total
                ):
                    batch_completed_cb(list(chunk_evs), copy.copy(report))
                    chunk_evs.clear()
            if chunk_evs and batch_completed_cb is not None:
                batch_completed_cb(list(chunk_evs), copy.copy(report))
            return report

        # Gemini 3.5 Flash-Lite / Flash: pack into 2x2 composite 2-in-1 cards (4 vehicles per API call)
        validate_gemini_api_key(self.api_key)
        processed = 0
        for start in range(0, total, GRID_BATCH_SIZE):
            if is_cancelled_cb is not None and is_cancelled_cb():
                break
            batch = valid_pairs[start : start + GRID_BATCH_SIZE]
            grid_bgr = build_2x2_composite_grid(
                batch_items=batch,
                arrows=arrows,
                fallback_video_path=fallback_video_path,
            )

            used_fallback_for_batch = False

            def _wrapped_status(msg: str) -> None:
                nonlocal used_fallback_for_batch
                if "chuyển dự phòng sang" in msg:
                    used_fallback_for_batch = True
                if status_cb is not None:
                    status_cb(msg)

            if not self._custom_batch_fn and self._gemini_batch_fn is query_gemini_grid_batch:
                raw_json = query_gemini_grid_batch(
                    grid_bgr,
                    len(batch),
                    self.model_id,
                    self.api_key,
                    retry_delays=self.retry_delays,
                    allow_model_fallback=True,
                    status_cb=_wrapped_status,
                    is_cancelled_cb=is_cancelled_cb,
                    sleep_fn=self._sleep_fn,
                )
            else:
                raw_json = self._gemini_batch_fn(
                    grid_bgr, len(batch), self.model_id, self.api_key
                )

            report.api_batches_sent += 1
            if used_fallback_for_batch:
                report.fallback_batches_used += 1
            parsed = parse_round2_json(raw_json)

            batch_evs: List[VehicleCountEvent] = []
            for local_i, (ev, crop) in enumerate(batch):
                cell_num = local_i + 1
                if cell_num in parsed:
                    pred_cls, c_conf, p_dir, d_conf = parsed[cell_num]
                    self._apply_prediction(
                        ev,
                        pred_cls,
                        c_conf,
                        crop,
                        report,
                        pred_dir=p_dir,
                        dir_conf=d_conf,
                    )
                batch_evs.append(ev)
                processed += 1

            # Emit per-batch completion IMMEDIATELY before sleeping between batches
            if batch_completed_cb is not None:
                batch_completed_cb(batch_evs, copy.copy(report))
            if progress_cb is not None:
                progress_cb(processed, total)

            # Throttle 1.5s between consecutive Gemini API batches to avoid 503/429 spikes
            if start + GRID_BATCH_SIZE < total and self.inter_batch_delay_sec > 0.0:
                if not _cancellable_sleep(
                    self.inter_batch_delay_sec,
                    is_cancelled_cb=is_cancelled_cb,
                    sleep_fn=self._sleep_fn,
                ):
                    break

        return report
