#!/usr/bin/env python
"""
Export experiment results to Excel workbook.

Usage:
  cd chem-collab
  python scripts/export_tables.py
"""
import json, sys, io
from pathlib import Path
from typing import Any

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

try:
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False


def _safe(d, *k, default=None):
    for kk in k:
        if isinstance(d, dict): d = d.get(kk, default)
        else: return default
    return d


def export(data_path=None, output_path=None):
    if not HAS_OPENPYXL:
        print("openpyxl not installed. Run: pip install openpyxl")
        return

    if data_path is None:
        data_path = _PROJECT_ROOT / "outputs" / "all_results.json"
    else:
        data_path = Path(data_path)
    if not data_path.exists():
        print(f"Data file not found: {data_path}")
        return

    if output_path is None:
        output_path = _PROJECT_ROOT / "outputs" / "experiment_tables.xlsx"

    data = json.loads(data_path.read_text(encoding="utf-8"))
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Ablation Results"

    header_font = Font(name="Arial", bold=True, color="FFFFFF", size=10)
    header_fill = PatternFill(start_color="4477AA", end_color="4477AA", fill_type="solid")
    thin_border = Border(left=Side(style='thin'), right=Side(style='thin'), top=Side(style='thin'), bottom=Side(style='thin'))
    data_font = Font(name="Arial", size=10)

    # Write header
    modes = list(data.keys())
    ws.cell(row=1, column=1, value="Metric").font = header_font
    ws.cell(row=1, column=1).fill = header_fill
    for j, mode in enumerate(modes):
        cell = ws.cell(row=1, column=j+2, value=mode)
        cell.font = header_font; cell.fill = header_fill

    # Write rows
    metrics = [
        ("Samples", lambda d: str(d.get("n_samples",""))),
        ("SMILES Accuracy", lambda d: _safe(d,"smiles_accuracy")),
        ("Numeric Coverage", lambda d: _safe(d,"numeric_coverage")),
        ("Hallucination Rate", lambda d: _safe(d,"numeric_hallucination_rate","overall_rate")),
        ("Disambig Success", lambda d: _safe(d,"disambiguation_success_rate","success_rate")),
        ("Rollback Rate", lambda d: _safe(d,"rollback_stats","rollback_rate")),
        ("Orig Calib Error", lambda d: _safe(d,"uncertainty_calibration_error","original_calibration_error")),
        ("Corr Calib Error", lambda d: _safe(d,"uncertainty_calibration_error","corrected_calibration_error")),
    ]

    for i, (name, fn) in enumerate(metrics):
        row = i + 2
        ws.cell(row=row, column=1, value=name).font = data_font
        for j, mode in enumerate(modes):
            val = fn(data[mode])
            cell = ws.cell(row=row, column=j+2)
            if isinstance(val, (int, float)):
                cell.value = round(float(val), 6)
            else:
                cell.value = str(val) if val is not None else "N/A"
            cell.font = data_font
            cell.border = thin_border

    # Per-property MAE
    start_row = len(metrics) + 4
    ws.cell(row=start_row, column=1, value="--- Per-Property MAE ---").font = Font(name="Arial", bold=True, size=10)
    props = set()
    for mode in modes:
        pm = data[mode].get("property_metrics",{})
        props.update(pm.keys())
    props = sorted(props)

    for i, prop in enumerate(props):
        row = start_row + 1 + i
        ws.cell(row=row, column=1, value=prop).font = data_font
        for j, mode in enumerate(modes):
            val = _safe(data[mode], "property_metrics", prop, "mae")
            cell = ws.cell(row=row, column=j+2)
            cell.value = round(float(val), 6) if val is not None else "N/A"
            cell.font = data_font
            cell.border = thin_border

    wb.save(str(output_path))
    print(f"Exported to {output_path}")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=None)
    p.add_argument("--output", default=None)
    args = p.parse_args()
    export(args.data, args.output)
