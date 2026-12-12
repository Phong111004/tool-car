"""Legacy .xls Excel COM Exporter with Strict KTRI Sheet & Macro Protection.

Copies the legacy .xls template using shutil.copyfile, opens it via
win32com.client (pywin32), writes counts strictly into the 4 direction sheets
(`8,4,12`, `11,7,3`, `2,10,6`, `5,1,9`), and saves without touching, activating,
modifying, or calling CalculateFull() on `result`, `임시`, or `U턴`.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set

from core.models import (
    BLOCK_START_COLUMNS,
    PROTECTED_SHEETS,
    SHEET_DIRECTION_MAP,
    SUBTOTAL_ROWS,
    TARGET_SHEETS,
    TIME_BUCKET_ROWS,
    VEHICLE_CLASSES,
    VehicleCountEvent,
    aggregate_counts,
)


@dataclass
class ExportReport:
    """Summary returned after exporting counts into the KTRI .xls workbook."""

    output_path: str
    sheets_written: List[str] = field(default_factory=list)
    cells_updated: int = 0
    total_events_written: int = 0
    outside_template_buckets: Dict[str, int] = field(default_factory=dict)


def read_template_vehicle_codes(template_path: str) -> tuple[str, ...]:
    """Read the 6 KTRI vehicle category codes directly from the `.xls` template header row.

    Inspects columns B..G (row 4, falling back to row 3) of the first target direction sheet
    (e.g. `8,4,12`). Returns canonical 6-code tuple (defaulting to `VEHICLE_CLASSES = F,D,S,R,E,W`).
    """
    if not template_path or not os.path.isfile(template_path):
        return VEHICLE_CLASSES

    import gc
    import pythoncom
    import win32com.client

    pythoncom.CoInitialize()
    excel = None
    wb = None
    ws = None
    try:
        excel = win32com.client.DispatchEx("Excel.Application")
        excel.Visible = False
        excel.DisplayAlerts = False
        wb = excel.Workbooks.Open(os.path.abspath(template_path), UpdateLinks=0, ReadOnly=True)
        existing = {wb.Worksheets(i + 1).Name for i in range(wb.Worksheets.Count)}
        sheet_name = next((s for s in ("8,4,12", "11,7,3", "2,10,6", "5,1,9") if s in existing), None)
        if sheet_name is None:
            return VEHICLE_CLASSES
        ws = wb.Worksheets(sheet_name)
        for header_row in (4, 3):
            codes: List[str] = []
            for offset in range(6):
                raw = ws.Cells(header_row, BLOCK_START_COLUMNS[0] + offset).Value
                if raw is None:
                    continue
                tok = str(raw).strip().upper()
                # Extract single-letter code if header is formatted like "F (승용)" or "F"
                if tok and tok[0].isalpha():
                    codes.append(tok[0])
            if len(codes) == 6 and len(set(codes)) == 6:
                return tuple(codes)
        return VEHICLE_CLASSES
    except Exception:
        return VEHICLE_CLASSES
    finally:
        if ws is not None:
            del ws
        if wb is not None:
            try:
                wb.Close(SaveChanges=False)
            except Exception:
                pass
            del wb
        gc.collect()
        if excel is not None:
            try:
                excel.Quit()
            except Exception:
                pass
            del excel
        gc.collect()
        pythoncom.CoUninitialize()


class ExcelCOMExporter:
    """Exports KTRI vehicle counts to legacy Excel 97-2003 `.xls` files via COM."""

    def export(
        self,
        template_path: str,
        output_path: str,
        events: List[VehicleCountEvent],
        observed_buckets: Optional[Iterable[str]] = None,
        zero_fill_unobserved: bool = False,
        preserve_existing_output: bool = True,
    ) -> ExportReport:
        """Copy `.xls` template (or update existing output) and write counts into the 4 target sheets."""
        if not os.path.isfile(template_path):
            raise FileNotFoundError(f"Không tìm thấy file mẫu .xls: {template_path}")

        abs_template = os.path.abspath(template_path)
        abs_output = os.path.abspath(output_path)
        if abs_template.lower() == abs_output.lower():
            raise ValueError(
                "File xuất ra không được trùng với file mẫu gốc (.xls). Vui lòng chọn đường dẫn mới."
            )

        out_dir = os.path.dirname(abs_output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        # Preserve existing counts in other time slots when exporting slot-by-slot to an existing .xls
        if not (preserve_existing_output and os.path.isfile(abs_output) and not zero_fill_unobserved):
            shutil.copyfile(abs_template, abs_output)

        counts_by_bucket = aggregate_counts(events)
        active_buckets: Set[str]
        if observed_buckets is not None:
            active_buckets = set(observed_buckets)
        else:
            active_buckets = set(counts_by_bucket.keys())

        outside_buckets: Dict[str, int] = {}
        for bucket, dir_map in counts_by_bucket.items():
            if bucket not in TIME_BUCKET_ROWS:
                outside_buckets[bucket] = sum(
                    sum(cls_counts.values()) for cls_counts in dir_map.values()
                )

        import gc
        import time
        import pythoncom
        import win32com.client

        pythoncom.CoInitialize()
        excel = None
        wb = None
        ws = None
        sheets_written: List[str] = []
        cells_updated = 0
        total_written = 0

        try:
            excel = win32com.client.DispatchEx("Excel.Application")
            excel.Visible = False
            excel.DisplayAlerts = False
            excel.ScreenUpdating = False

            wb = excel.Workbooks.Open(abs_output, UpdateLinks=0, ReadOnly=False)
            existing_names = {wb.Worksheets(i + 1).Name for i in range(wb.Worksheets.Count)}

            missing = sorted(TARGET_SHEETS - existing_names)
            if missing:
                raise RuntimeError(
                    f"File .xls thiếu các sheet bắt buộc: {', '.join(missing)}"
                )

            # Strictly iterate ONLY over the 4 target direction sheets.
            # NEVER activate, recalculate, or touch 'result', '임시', or 'U턴'.
            for sheet_name in ("8,4,12", "11,7,3", "2,10,6", "5,1,9"):
                assert sheet_name in TARGET_SHEETS
                assert sheet_name not in PROTECTED_SHEETS

                ws = wb.Worksheets(sheet_name)
                direction_triplet = SHEET_DIRECTION_MAP[sheet_name]

                for bucket_label, row_idx in TIME_BUCKET_ROWS.items():
                    if row_idx in SUBTOTAL_ROWS:
                        raise AssertionError(f"Subtotal row {row_idx} must never be overwritten")
                    if not zero_fill_unobserved and active_buckets and bucket_label not in active_buckets:
                        continue

                    bucket_data = counts_by_bucket.get(bucket_label, {})
                    for block_idx, direction_id in enumerate(direction_triplet):
                        start_col = BLOCK_START_COLUMNS[block_idx]
                        dir_counts = bucket_data.get(direction_id, {})
                        for cls_offset, cls_code in enumerate(VEHICLE_CLASSES):
                            val = int(dir_counts.get(cls_code, 0))
                            ws.Cells(row_idx, start_col + cls_offset).Value = val
                            cells_updated += 1
                            total_written += val

                del ws
                ws = None
                sheets_written.append(sheet_name)

            # Save directly in original .xls format without calling CalculateFull()
            wb.Save()

            return ExportReport(
                output_path=abs_output,
                sheets_written=sheets_written,
                cells_updated=cells_updated,
                total_events_written=total_written,
                outside_template_buckets=outside_buckets,
            )
        finally:
            if ws is not None:
                del ws
            if wb is not None:
                try:
                    wb.Close(SaveChanges=False)
                except Exception:
                    pass
                del wb
            gc.collect()
            time.sleep(0.1)
            if excel is not None:
                try:
                    excel.Quit()
                except Exception:
                    pass
                del excel
            gc.collect()
            pythoncom.CoUninitialize()
