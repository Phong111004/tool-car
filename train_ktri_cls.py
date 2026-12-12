r"""Fine-tune a dedicated 6-Class KTRI Vehicle Classifier (`models/ktri_6class.pt`).

Usage:
    .\.venv\Scripts\python.exe train_ktri_cls.py --data dataset_ktri --epochs 35

Expects labeled vehicle crops exported from KTRI Traffic Counter AI in:
    dataset_ktri/
      F/  (Passenger Car / SUV / Starex)
      D/  (Small Bus ~16-29 seats)
      S/  (Large Bus / Coach)
      R/  (Small 2-axle Truck: Porter / Bongo)
      E/  (Medium 2-axle Square-Cab Truck: Mighty)
      W/  (Heavy 3+ axle Truck / Dump / Semi)

Automatically creates an 85/15 stratified train/val split, fine-tunes `yolo11n-cls.pt`
with FP16 AMP (optimized for RTX 3050 4GB VRAM), and saves the best weights to
`models/ktri_6class.pt`.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
from pathlib import Path
from typing import List

from core.models import VEHICLE_CLASSES


def prepare_train_val_split(
    source_dir: Path,
    split_dir: Path,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> int:
    """Create a stratified train/val split directory compatible with Ultralytics classify."""
    rng = random.Random(seed)
    if split_dir.exists():
        shutil.rmtree(split_dir)

    total_images = 0
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for cls_code in VEHICLE_CLASSES:
        src_cls = source_dir / cls_code
        train_cls = split_dir / "train" / cls_code
        val_cls = split_dir / "val" / cls_code
        train_cls.mkdir(parents=True, exist_ok=True)
        val_cls.mkdir(parents=True, exist_ok=True)

        if not src_cls.is_dir():
            continue
        files: List[Path] = sorted(
            p for p in src_cls.iterdir() if p.is_file() and p.suffix.lower() in exts
        )
        if not files:
            continue
        rng.shuffle(files)
        n_val = max(1, int(round(len(files) * val_ratio))) if len(files) >= 4 else 0
        val_files = files[:n_val]
        train_files = files[n_val:] if n_val > 0 else files

        for p in train_files:
            shutil.copy2(p, train_cls / p.name)
        for p in val_files:
            shutil.copy2(p, val_cls / p.name)
        # If very few samples, duplicate 1 into val so Ultralytics validation never crashes
        if not val_files and train_files:
            shutil.copy2(train_files[0], val_cls / train_files[0].name)
        total_images += len(files)

    return total_images


def train_ktri_classifier(
    data_dir: str = "dataset_ktri",
    base_model: str = "yolo11n-cls.pt",
    output_weights: str = os.path.join("models", "ktri_6class.pt"),
    epochs: int = 35,
    imgsz: int = 224,
    batch: int = 32,
) -> Path:
    import torch
    from ultralytics import YOLO

    src = Path(data_dir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục dữ liệu '{src}'. Hãy dùng nút 'Xuất ảnh huấn luyện (dataset_ktri/)' trước."
        )

    split_dir = src.parent / f".{src.name}_split"
    total = prepare_train_val_split(src, split_dir)
    if total < 6:
        raise RuntimeError(
            f"Cần ít nhất 6 ảnh cắt trong '{src}' để huấn luyện (hiện có {total} ảnh)."
        )

    device: str | int = "cuda:0" if torch.cuda.is_available() else "cpu"
    base_resolved = base_model
    if not os.path.isfile(base_resolved):
        from core.session_manager import get_app_dir, get_resource_path

        for cand in (get_app_dir() / base_model, get_resource_path(base_model)):
            if cand.is_file():
                base_resolved = str(cand)
                break

    print(f"[KTRI-CLS] Found {total} crops in {src}. Training {base_resolved} on device={device}...")
    model = YOLO(base_resolved)
    results = model.train(
        data=str(split_dir),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        amp=bool(torch.cuda.is_available()),
        workers=0 if getattr(sys, "frozen", False) else 2,
        project=str(src.parent / "runs" / "ktri_cls"),
        name="train",
        exist_ok=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.is_file():
        best_pt = Path(results.save_dir) / "weights" / "last.pt"
    if not best_pt.is_file():
        raise RuntimeError("Không tìm thấy file weights/best.pt sau khi huấn luyện.")

    out_path = Path(output_weights).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, out_path)
    print(f"[KTRI-CLS] Saved fine-tuned 6-class KTRI model -> {out_path}")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune KTRI 6-class vehicle classifier (F,D,S,R,E,W)")
    parser.add_argument("--data", default="dataset_ktri", help="Path to dataset_ktri/{F,D,S,R,E,W}")
    parser.add_argument("--model", default="yolo11n-cls.pt", help="Base Ultralytics cls model")
    parser.add_argument("--out", default=os.path.join("models", "ktri_6class.pt"), help="Output .pt path")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    try:
        train_ktri_classifier(
            data_dir=args.data,
            base_model=args.model,
            output_weights=args.out,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
        )
        return 0
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
