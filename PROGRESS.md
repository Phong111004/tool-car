# KTRI Traffic Counter AI — Execution Progress

Last updated: 2026-12-12 03:26 (+07:00)

## Phase 1: Technical Specification & Implementation
- [x] **1.1 Detection Deduplication (`core/detector_tracker.py`)**: Enforced `agnostic_nms=True`, `iou=0.45`, `conf=0.20`, `half=True`, `imgsz=1280` on CUDA + COCO class `6` (`train`) mapped to bus (`D`/`S`).
- [x] **1.2 Tracking Continuity & Anti-Double-Counting (`core/detector_tracker.py`, `core/ktri_botsort.yaml`, `core/session_manager.py`)**: BoT-SORT `with_reid: True`, `track_buffer: 90`, `0.35/0.10/0.35`, `<2.5s` Track Stitching, `1.2s` Spatial-Temporal Exit Deduplication (`IoU > 0.35` or `< 0.6 * w`), and `replace_video_slot_events(...)` re-run deduplication.
- [x] **1.3 Strict OD Gate + Full-Trajectory Vector Direction Mapping (`core/detector_tracker.py`)**: Locked `origin_gate -> exit_gate`, entry-to-exit cosine similarity `>= 0.70` (`<= 45°`), 5-point (`0%, 25%, 50%, 75%, 100%`) perpendicular corridor distance, and opposite/perpendicular heading rejection.
- [x] **1.4 6-Class Classification & `best_crop` Guards (`core/classifier.py`, `core/detector_tracker.py`)**: Blended Stage-2 `models/ktri_6class.pt` with Stage-1 perspective-normalized geometry priors + sharpness/confidence weighted voting; strict `best_crop` class/IoU/area-jump guards.
- [x] **1.5 Performance & FPS Optimization (`core/detector_tracker.py`, `core/ocr_clock.py`)**: Threaded frame producer `queue.Queue(maxsize=64)`, ~1s OCR throttling with monotonic interpolation + cache reset, decoupled preview repaints (~12 FPS Normal, ~2.5 FPS Turbo).
- [x] **1.6 Persistent Session Outside `dist/` + Rolling Backup (`core/session_manager.py`, `main.py`)**: Persistent `session_state.json` + rolling `session_state.bak.json` outside `dist/`, immediate startup hydration, auto-updating `<video_folder>\<video_stem>_counted.xls`, and Explorer reveal button.
- [x] **1.7 Round-2 Direct REST API + 2x2 Composite Cards + 0.90 Dual-Gate + Undo (`core/round2_verifier.py`, `ui/review_dialog.py`)**: Zero `google.genai` imports, `requests.post` with `3s->6s->12s->20s` retry + `1.5s` pacing + `gemini-3.5-flash` fallback on `503`, 2-in-1 `2x2` composite verification cards (12 arrows + Green->Yellow->Red trajectory + zoomed crop), strict `class_conf >= 0.90 AND dir_conf >= 0.90` gate, live per-batch green `[✓ ĐÃ DUYỆT]` UI + instant save, and dedicated `"Hoàn tác Vòng 2"` button.

## Phase 2: Automated Verification & Stress-Test Loop
- [x] **2.1 Static & Import Audit**: `21/21` `.py` files passed `py_compile`; zero `google.genai` / `google-genai` production references.
- [x] **2.2 Full Pytest Suite**: `28 passed, 2 deselected` (`NO_PYTEST_POLLUTION=True`).
- [x] **2.3 Real Video Benchmark (`hiv00000.mp4`, 300 frames, 12 arrows)**: Completed with `dup_track_ids=0`, 0 crashes, 27 valid / 36 events (`3.64 FPS` Normal, `3.90 FPS` Turbo on `torch 2.15.0+cpu`; GPU detected: RTX 3050 Laptop 4GB).
- [ ] **2.4 Standalone `.exe` Build (`build_exe.py`)**: Running.
- [ ] **2.5 Standalone `.exe` Smoke Test & `D:\App\xe\DONE.flag`**: Pending build completion.
