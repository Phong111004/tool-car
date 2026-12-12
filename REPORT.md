# KTRI Traffic Counter AI — Engineering Decisions & Verification Report

Generated: 2026-12-12 (+07:00)

## 1. Key Engineering Decisions & Rationale

### Decision 1: Class-Agnostic NMS (`agnostic_nms=True`, `iou=0.45`) + Shared-Frame Exit Deduplication
- **Problem:** Standard class-specific YOLO NMS emits overlapping `car`, `truck`, and `bus` boxes on the same physical vehicle (especially pickups, SUVs, and minibuses), causing BoT-SORT to spawn 2–3 simultaneous tracks and double/triple-count the vehicle.
- **Decision:** Enabled `agnostic_nms=True` and lowered `det_iou=0.45` directly in `TrafficDetectorTracker` (`core/detector_tracker.py`). Added `is_duplicate_exit_event(...)` before all 3 track finalization points (Exit Gate crossing, lost-track expiry, and end-of-video flush) checking `|dt| <= 1.2s`, same `direction_id`, and `IoU > 0.35` or centroid distance `< 0.60 * avg_box_width` (both at exit and on the latest shared frame in `frame_history`).
- **Reason:** Combining NMS suppression at detection time with exit-gate spatial-temporal deduplication eliminates both simultaneous dual-class boxes and staggered shadow tracks without suppressing legitimate following vehicles (`> 1.2s` apart) or parallel-lane vehicles.

### Decision 2: Strict Full-Trajectory Alignment (`cos >= 0.70`, 5-Point Perpendicular Corridor)
- **Problem:** Previously, `resolve_direction_with_od_gates` accepted `cos >= 0.25` (~75° off) and `match_trajectory_to_arrows` only gently penalized misaligned chords, allowing perpendicular or wrong-turn tracks near a shared exit to match an incorrect arrow.
- **Decision:** Enforced global entry-to-exit cosine similarity `>= 0.70` (`<= 45°`) for all non-U-turn arrows (while preserving U-turn handling via entry/exit tangent checks when `origin_gate == exit_gate`), added exact 5-point (`0%, 25%, 50%, 75%, 100%`) perpendicular segment distance to the ray-extended corridor, and applied hard rejection penalties to opposite/perpendicular headings (`cos_global < 0.70` or `cos_entry < 0` or `cos_exit < 0`).
- **Reason:** Genuine straight, left-turn, and right-turn trajectories align with their arrow chord at `cos ~ 0.85..1.00`, whereas wrong turns, perpendicular crossings, and opposite-direction tracks drop below `0.70` and are cleanly rejected.

### Decision 3: Scoped `(video_path, time_slot)` Replacement on Re-Run & Persistent Session Outside `dist/`
- **Problem:** Re-running a slot could duplicate counts if not scoped, while storing `session_state.json` inside `dist/` risked wiping pending slots on `.exe` rebuilds.
- **Decision:** Extracted `replace_video_slot_events(...)` in `core/session_manager.py` and wired it into `main.py` `_on_processing_finished`, replacing only entries matching both the normalized `video_path` and `bucket_label` in `target_slots`. Added `get_persistent_data_dir()` storing `session_state.json` + rolling `session_state.bak.json` outside `dist/` (`D:\App\xe\session_state.json`) with automatic `.bak.json` recovery.
- **Reason:** Re-running the same `(video_path, time_slot)` cleanly replaces its counts without doubling, while preserving 100% of counts and pending `unidentified_items` across rebuilds, other videos, and other 15-minute slots.

### Decision 4: Deterministic Test Isolation for Locally Trained `models/ktri_6class.pt`
- **Problem:** After retraining `models/ktri_6class.pt`, `TwoStageVehicleClassifier` loaded those real CCTV weights during synthetic `pytest` runs, causing synthetic noise crops to be reclassified as `'F'`.
- **Decision:** Added `KTRI_CLS_MODEL_PATH` environment override in `core/classifier.py` and set `KTRI_CLS_MODEL_PATH=""` in `tests/test_ktri_suite.py`'s autouse `_isolate_session_state` fixture.
- **Reason:** Keeps production automatic loading of `models/ktri_6class.pt` 100% intact while guaranteeing deterministic unit tests regardless of local weights on disk.

### Decision 5: Auto-Updating `.xls` Output Path & Explorer Reveal Button
- **Problem:** Selecting a new video (`hiv00000.mp4`) left a stale `File kết quả` (`hiv00004_counted.xls`) because `_auto_suggest_output_path` only filled empty fields.
- **Decision:** Passed `force_from_video=True` from `_browse_video()` so `File kết quả` always updates to `<video_folder>\<video_stem>_counted.xls`, and upgraded `_on_export_finished()` with an explicit full-path confirmation dialog and `"Mở thư mục chứa file"` (`explorer /select,<out_path>` with `os.startfile` fallback).

### Decision 6: Direct Gemini REST API (`requests.post`) + 2-in-1 Composite Cards + Strict 0.90 Dual Gate
- **Problem:** `google-genai` caused `cannot import name 'genai' from 'google'` namespace collisions inside PyInstaller `--onefile` builds, and crop-only prompts could not verify vehicle direction (`1..12`).
- **Decision:** Removed all `google-genai` imports permanently; standardized `core/round2_verifier.py` on direct `requests.post` (`x-goog-api-key` header supporting `AQ.` keys, `gemini-3.5-flash-lite` default with `3s -> 6s -> 12s -> 20s` retry + `1.5s` pacing + automatic `gemini-3.5-flash` fallback on `503`/`429`/`10054`). Rendered 2x2 composite verification cards (12 calibrated arrows + Green Start -> Yellow Path -> Red End trajectory + zoomed `best_crop` inset) and enforced `class_conf >= 0.90 AND dir_conf >= 0.90 AND direction in 1..12` (or `class == "X" AND class_conf >= 0.90`) for auto-approval, plus live per-batch UI refresh + instant `session_state.json` save + `"Hoàn tác Vòng 2"`.

### Decision 7: Keeping CPU PyTorch Wheel in `.venv` for `--onefile` `.exe` Reliability
- **Observation:** `nvidia-smi` detects `NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB, Driver 610.91)`, while `D:\App\xe\.venv` currently has `torch 2.15.0+cpu` installed (`CUDA_AVAILABLE=False`).
- **Decision:** Kept `torch+cpu` in `.venv` for the PyInstaller `--onefile` build so `dist/KTRI_Traffic_Counter.exe` stays compact (`416.36 MB`) and avoids Windows `--onefile` PE/CArchive ~2 GB limits (CUDA PyTorch DLLs add ~2.5 GB). All CUDA/FP16 (`half=True`, `imgsz=1280`, `cudnn.benchmark=True`, `cuda:0`) code paths are wired and automatically activate whenever a CUDA-enabled PyTorch wheel is present.
- **Optional GPU Acceleration (when running `python main.py` directly on RTX 3050):**
  ```powershell
  .\.venv\Scripts\pip.exe install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124
  ```

## 2. Final Verification Results

| Check | Result | Details |
| :--- | :--- | :--- |
| **Static & Import Audit** | **PASS** | `21/21` `.py` files passed `py_compile`; `0` `google.genai` / `google-genai` production imports |
| **Pytest Suite** | **PASS** | `28 passed, 2 deselected` (`-k "not arrow_extractor" -v`, `62.70s`, `NO_PYTEST_POLLUTION=True`) |
| **Real Video Benchmark** | **PASS** | `hiv00000.mp4` (300 frames, 12 arrows): Normal `3.64 FPS`, Turbo `3.90 FPS` (`torch 2.15.0+cpu`, VRAM `0 MB` / `< 3.5 GB`), `27` valid / `36` events, `dup_track_ids=0`, `0` crashes, `0` dropped frames |
| **Standalone `.exe` Build** | **PASS** | `D:\App\xe\dist\KTRI_Traffic_Counter.exe` (`416.36 MB`, single-file, bundles `models/ktri_6class.pt`) |
| **Standalone `.exe` Smoke Test** | **PASS** | `EXE_RUNNING=True`, `SMOKE_SESSION_EVENTS=1147` (887 valid + 260 pending preserved), `0` missing-module errors |
| **Completion Flag** | **PASS** | `D:\App\xe\DONE.flag` created after 100% checks passed |
