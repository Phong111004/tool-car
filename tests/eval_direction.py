"""Direction & Classification Evaluation Harness for KTRI Traffic Counter AI.

Supports two modes:
1. Ground-Truth mode (`--gt-csv <path>` with columns: `video,time_exit_s,direction_true,class_true`):
   Prints 12x12 confusion matrix, per-direction Precision/Recall/F1, vehicle-class accuracy,
   overall uncertain rate, and uncertain breakdown by reason.
2. No-Ground-Truth mode (when `--gt-csv` is absent or contains only template/comment rows):
   Creates a sample CSV template (`debug/ground_truth_sample.csv`) with fill-in instructions,
   runs the tracker on the target video(s), and prints full statistics + uncertain breakdown by reason.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.arrow_extractor import load_arrow_preset
from core.models import ArrowPolyline, VEHICLE_CLASSES, VehicleCountEvent
from core.ocr_clock import ClockOCRReader
from core.session_manager import SessionManager

GT_COLUMNS = ("video", "time_exit_s", "direction_true", "class_true")

SAMPLE_GT_CONTENT = """# File mẫu Ground Truth cho eval_direction.py (các dòng bắt đầu bằng '#' sẽ được bỏ qua)
# Cách điền:
#   - video: tên file video (VD: hiv00000.mp4)
#   - time_exit_s: thời điểm (giây từ đầu video) xe rời giao lộ / hoàn tất hướng đi
#   - direction_true: hướng đúng từ 1 đến 12
#   - class_true: loại xe KTRI chuẩn (F, D, S, R, E, W)
# Sau khi điền dữ liệu thật, bỏ dấu '#' ở các dòng dữ liệu và chạy:
#   .\\.venv\\Scripts\\python.exe tests/eval_direction.py --video-dir "<thu_muc_video>" --gt-csv debug/ground_truth.csv
video,time_exit_s,direction_true,class_true
# hiv00000.mp4,12.5,4,F
# hiv00000.mp4,18.2,11,R
# hiv00000.mp4,24.0,12,S
"""


def write_sample_gt_csv(path: Path) -> Path:
    """Create a sample ground-truth CSV with Vietnamese instructions if not present."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(SAMPLE_GT_CONTENT, encoding="utf-8-sig")
    return path


def load_ground_truth_csv(path: Path) -> List[Dict[str, object]]:
    """Parse ground-truth rows from CSV, ignoring blank/comment lines."""
    if not path.is_file():
        return []
    lines = [
        ln
        for ln in path.read_text(encoding="utf-8-sig").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if len(lines) < 2:
        return []
    reader = csv.DictReader(lines)
    rows: List[Dict[str, object]] = []
    for raw in reader:
        try:
            vid = str(raw.get("video", "")).strip()
            t_sec = float(str(raw.get("time_exit_s", "")).strip())
            d_true = int(str(raw.get("direction_true", "")).strip())
            c_true = str(raw.get("class_true", "")).strip().upper()
            if vid and 1 <= d_true <= 12:
                rows.append(
                    {
                        "video": os.path.basename(vid).lower(),
                        "time_exit_s": t_sec,
                        "direction_true": d_true,
                        "class_true": c_true,
                    }
                )
        except (ValueError, TypeError):
            continue
    return rows


def load_calibrated_arrows(preset_path: Optional[Path] = None) -> List[ArrowPolyline]:
    """Load 12 calibrated arrows from explicit preset, `presets/*.json`, or `session_state.json`."""
    candidates: List[Path] = []
    if preset_path is not None:
        candidates.append(preset_path)
    presets_dir = PROJECT_ROOT / "presets"
    if presets_dir.is_dir():
        candidates.extend(sorted(presets_dir.glob("*.json")))

    for cand in candidates:
        if cand.is_file():
            try:
                loaded = load_arrow_preset(str(cand))
                if loaded:
                    return sorted(loaded, key=lambda a: a.direction_id)
            except Exception:
                pass

    sess_path = PROJECT_ROOT / "session_state.json"
    if sess_path.is_file():
        st = SessionManager(sess_path).load()
        if st is not None and st.arrows:
            return sorted(st.arrows, key=lambda a: a.direction_id)

    raise FileNotFoundError("Không tìm thấy preset 12 mũi tên nào trong presets/ hoặc session_state.json.")


def _extract_uncertain_reasons(events: Sequence[VehicleCountEvent]) -> Counter:
    counts: Counter = Counter()
    for ev in events:
        if ev.deleted or ev.routing_group != "unidentified":
            continue
        if ev.review_reasons:
            for r in ev.review_reasons:
                counts[str(r).strip() or "Không rõ lý do"] += 1
        else:
            counts["Không rõ lý do"] += 1
    return counts


def evaluate_predictions(
    events: Sequence[VehicleCountEvent],
    gt_rows: Sequence[Dict[str, object]],
    time_tol_sec: float = 3.0,
) -> str:
    """Compute metrics and return a formatted multi-line report string."""
    active_evs = [e for e in events if not e.deleted and e.routing_group != "excluded"]
    valid_evs = [e for e in active_evs if e.routing_group == "valid"]
    unid_evs = [e for e in active_evs if e.routing_group == "unidentified"]
    total_motor = len(active_evs)
    unid_rate = (100.0 * len(unid_evs) / total_motor) if total_motor > 0 else 0.0
    reason_counts = _extract_uncertain_reasons(active_evs)

    lines: List[str] = []
    lines.append("=" * 78)
    lines.append("KTRI TRAFFIC COUNTER AI — DIRECTION & CLASSIFICATION EVALUATION REPORT")
    lines.append("=" * 78)
    lines.append(
        f"Tong xe co gioi phat hien : {total_motor} "
        f"(Valid/Auto-Accept: {len(valid_evs)} | Uncertain/Review: {len(unid_evs)} [{unid_rate:.1f}%])"
    )

    # Distribution by direction & class
    dir_dist = Counter(e.direction_id for e in valid_evs)
    cls_dist = Counter(e.vehicle_class for e in valid_evs)
    lines.append(
        "Phan bo Valid theo huong  : "
        + (", ".join(f"H{d}:{dir_dist[d]}" for d in range(1, 13) if dir_dist[d] > 0) or "(rong)")
    )
    lines.append(
        "Phan bo Valid theo loai xe: "
        + (", ".join(f"{c}:{cls_dist[c]}" for c in VEHICLE_CLASSES if cls_dist[c] > 0) or "(rong)")
    )

    lines.append("")
    lines.append("--- THONG KE UNCERTAIN (CHUA XD) THEO TUNG LY DO ---")
    if reason_counts:
        for reason, cnt in reason_counts.most_common():
            pct_u = 100.0 * cnt / max(1, len(unid_evs))
            lines.append(f"  - {cnt:4d} ({pct_u:5.1f}% of uncertain) | {reason}")
    else:
        lines.append("  (Khong co xe uncertain)")

    if not gt_rows:
        lines.append("")
        lines.append("[CHE DO KHONG CO GROUND TRUTH]")
        lines.append("  Chua co du lieu ground truth thuc te.")
        lines.append("  Hay dien file mau: debug/ground_truth_sample.csv (cot: video,time_exit_s,direction_true,class_true)")
        lines.append("  Duoi day la danh sach cac su kien du doan (de tham khao khi gan nhan GT):")
        lines.append("  video,time_exit_s,group,dir_pred,class_pred,conf,reasons")
        for ev in sorted(active_evs, key=lambda e: (os.path.basename(e.video_path), e.video_sec)):
            vname = os.path.basename(ev.video_path) or "video"
            d_show = ev.direction_id if ev.routing_group == "valid" else (ev.suggested_direction or 0)
            c_show = ev.vehicle_class if ev.routing_group == "valid" else (ev.suggested_class or "?")
            rsn = "; ".join(ev.review_reasons)
            lines.append(
                f"  {vname},{ev.video_sec:.2f},{ev.routing_group},{d_show},{c_show},{ev.confidence:.2f},{rsn}"
            )
        return "\n".join(lines)

    # Ground-Truth 1-to-1 greedy temporal matching per video
    by_vid_gt: Dict[str, List[Tuple[int, Dict[str, object]]]] = defaultdict(list)
    for idx, r in enumerate(gt_rows):
        by_vid_gt[str(r["video"])].append((idx, r))

    by_vid_ev: Dict[str, List[Tuple[int, VehicleCountEvent]]] = defaultdict(list)
    for idx, ev in enumerate(active_evs):
        by_vid_ev[os.path.basename(ev.video_path).lower()].append((idx, ev))

    matched_pairs: List[Tuple[Dict[str, object], VehicleCountEvent]] = []
    used_gt: set[int] = set()
    used_ev: set[int] = set()

    for vname, gt_list in by_vid_gt.items():
        ev_list = by_vid_ev.get(vname, [])
        cand_pairs: List[Tuple[float, int, int, Dict[str, object], VehicleCountEvent]] = []
        for gi, gr in gt_list:
            t_gt = float(gr["time_exit_s"])
            for ei, ev in ev_list:
                dt = abs(float(ev.video_sec) - t_gt)
                if dt <= time_tol_sec:
                    # Prefer valid events slightly over uncertain at identical timestamp
                    prio = dt + (0.05 if ev.routing_group != "valid" else 0.0)
                    cand_pairs.append((prio, gi, ei, gr, ev))
        cand_pairs.sort(key=lambda x: x[0])
        for _prio, gi, ei, gr, ev in cand_pairs:
            if gi in used_gt or ei in used_ev:
                continue
            used_gt.add(gi)
            used_ev.add(ei)
            matched_pairs.append((gr, ev))

    # 12x12 Confusion Matrix (rows=true 1..12, cols=pred 1..12 + col 0=UNID/MISS)
    cm: Dict[int, Counter] = {d: Counter() for d in range(1, 13)}
    tp = Counter()
    fp = Counter()
    fn = Counter()
    cls_total = 0
    cls_correct = 0

    for gr, ev in matched_pairs:
        d_true = int(gr["direction_true"])
        c_true = str(gr["class_true"])
        if ev.routing_group == "valid" and 1 <= int(ev.direction_id) <= 12:
            d_pred = int(ev.direction_id)
            cm[d_true][d_pred] += 1
            if d_pred == d_true:
                tp[d_true] += 1
            else:
                fp[d_pred] += 1
                fn[d_true] += 1
            if c_true in VEHICLE_CLASSES:
                cls_total += 1
                if ev.vehicle_class == c_true:
                    cls_correct += 1
        else:
            cm[d_true][0] += 1  # Routed to uncertain
            fn[d_true] += 1

    # Unmatched GT rows count as missed (FN)
    for idx, gr in enumerate(gt_rows):
        if idx not in used_gt:
            d_true = int(gr["direction_true"])
            cm[d_true][0] += 1
            fn[d_true] += 1

    # Unmatched valid predictions count as FP
    for idx, ev in enumerate(active_evs):
        if idx not in used_ev and ev.routing_group == "valid" and 1 <= int(ev.direction_id) <= 12:
            fp[int(ev.direction_id)] += 1

    lines.append("")
    lines.append("--- MA TRAN NHAM LAN 12x12 (Hang = True, Cot = Pred 1..12, U/M = Uncertain/Miss) ---")
    hdr = "True\\Pred | " + " ".join(f"{d:3d}" for d in range(1, 13)) + " | U/M"
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for dt_id in range(1, 13):
        row_vals = " ".join(f"{cm[dt_id][dp]:3d}" for dp in range(1, 13))
        lines.append(f"  H{dt_id:2d}     | {row_vals} | {cm[dt_id][0]:3d}")

    lines.append("")
    lines.append("--- PRECISION / RECALL / F1 TUNG HUONG (1..12) ---")
    lines.append("Huong |  TP |  FP |  FN | Precision |  Recall |    F1")
    lines.append("-" * 55)
    tot_tp = tot_fp = tot_fn = 0
    for d in range(1, 13):
        t_i, f_p, f_n = tp[d], fp[d], fn[d]
        tot_tp += t_i
        tot_fp += f_p
        tot_fn += f_n
        prec = (t_i / (t_i + f_p)) if (t_i + f_p) > 0 else 0.0
        rec = (t_i / (t_i + f_n)) if (t_i + f_n) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if t_i + f_p + f_n > 0:
            lines.append(f"  H{d:2d} | {t_i:3d} | {f_p:3d} | {f_n:3d} |   {prec:6.1%}  | {rec:6.1%}  | {f1:6.1%}")
    micro_p = (tot_tp / (tot_tp + tot_fp)) if (tot_tp + tot_fp) > 0 else 0.0
    micro_r = (tot_tp / (tot_tp + tot_fn)) if (tot_tp + tot_fn) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0
    lines.append("-" * 55)
    lines.append(
        f"TONG  | {tot_tp:3d} | {tot_fp:3d} | {tot_fn:3d} |   {micro_p:6.1%}  | {micro_r:6.1%}  | {micro_f1:6.1%}"
    )

    cls_acc = (100.0 * cls_correct / cls_total) if cls_total > 0 else 0.0
    lines.append("")
    lines.append(f"Do chinh xac phan loai xe (6 lop KTRI): {cls_correct}/{cls_total} ({cls_acc:.1f}%)")
    lines.append(f"Ty le Uncertain (day sang Review)     : {len(unid_evs)}/{total_motor} ({unid_rate:.1f}%)")
    return "\n".join(lines)


def run_evaluation(
    video_paths: Sequence[str],
    arrows: List[ArrowPolyline],
    gt_rows: Sequence[Dict[str, object]],
    max_frames: Optional[int] = None,
    time_tol_sec: float = 3.0,
    model_path: str = "yolo11s.pt",
) -> str:
    """Run `TrafficDetectorTracker` on `video_paths` and return formatted evaluation report."""
    from core.detector_tracker import TrafficDetectorTracker

    all_events: List[VehicleCountEvent] = []
    with tempfile.TemporaryDirectory(prefix="ktri_eval_crops_") as tmp_crops:
        tracker = TrafficDetectorTracker(
            model_path=model_path,
            device="auto",
            frame_stride=1,
            turbo_mode=True,
        )
        for vpath in video_paths:
            end_f = (max_frames - 1) if (max_frames is not None and max_frames > 0) else None
            evs = tracker.process_video(
                video_path=vpath,
                arrows=arrows,
                crops_dir=tmp_crops,
                clock_reader=ClockOCRReader(gpu=False),
                start_frame=0 if end_f is not None else None,
                end_frame=end_f,
                warmup_frames=0,
            )
            all_events.extend(evs)
    return evaluate_predictions(all_events, gt_rows, time_tol_sec=time_tol_sec)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate KTRI 12-direction & 6-class accuracy.")
    parser.add_argument(
        "--video-dir",
        type=str,
        default=r"C:\Users\Phong rickeypen\Downloads\20\test video",
        help="Thu muc chua video test (.mp4/.avi) hoac duong dan 1 file video cu the.",
    )
    parser.add_argument(
        "--gt-csv",
        type=str,
        default=str(PROJECT_ROOT / "debug" / "ground_truth_sample.csv"),
        help="File CSV ground truth (cot: video,time_exit_s,direction_true,class_true).",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="",
        help="File preset JSON chua 12 mui ten (mac dinh tu tim trong presets/ hoac session_state.json).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=450,
        help="Gioi han so frame moi video (<=0 de chay toan bo video).",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=1,
        help="Gioi han so video trong thu muc (<=0 de chay tat ca).",
    )
    parser.add_argument(
        "--time-tol",
        type=float,
        default=3.0,
        help="Sai so thoi gian (giay) khi khop voi ground truth.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11s.pt",
        help="Model YOLO dung de danh gia.",
    )
    parser.add_argument(
        "--report-out",
        type=str,
        default=str(PROJECT_ROOT / "debug" / "baseline_report.txt"),
        help="Duong dan file text luu bao cao.",
    )
    args = parser.parse_args()

    gt_path = Path(args.gt_csv)
    if not gt_path.exists():
        write_sample_gt_csv(gt_path)
    gt_rows = load_ground_truth_csv(gt_path)
    if not gt_rows:
        write_sample_gt_csv(PROJECT_ROOT / "debug" / "ground_truth_sample.csv")

    vdir = Path(args.video_dir)
    if vdir.is_file():
        video_paths = [str(vdir)]
    else:
        video_paths = sorted(
            glob.glob(str(vdir / "*.mp4")) + glob.glob(str(vdir / "*.avi"))
        )
        if args.max_videos > 0:
            video_paths = video_paths[: args.max_videos]

    if not video_paths:
        print(f"ERROR: Khong tim thay video nao trong: {args.video_dir}", file=sys.stderr)
        return 1

    preset_p = Path(args.preset) if args.preset.strip() else None
    arrows = load_calibrated_arrows(preset_p)
    max_f = args.max_frames if args.max_frames > 0 else None

    report = run_evaluation(
        video_paths=video_paths,
        arrows=arrows,
        gt_rows=gt_rows,
        max_frames=max_f,
        time_tol_sec=float(args.time_tol),
        model_path=args.model,
    )

    out_path = Path(args.report_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"\n[SAVED] {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
