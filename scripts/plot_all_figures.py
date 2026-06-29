#!/usr/bin/env python
"""
Publication-quality figure generation for all experiments.
Reads outputs/ ablation results and generates PNG+PDF figures.

Usage:
  cd chem-collab
  python scripts/plot_all_figures.py
"""
from __future__ import annotations

import json, sys, io, warnings
from pathlib import Path
from typing import Any

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Font setup
_available = {f.name for f in fm.fontManager.ttflist}
_cjk = [f for f in ["Microsoft YaHei","SimHei","Noto Sans CJK SC","WenQuanYi Micro Hei"] if f in _available]
_greek = [f for f in ["DejaVu Sans","Liberation Sans","Arial"] if f in _available]
plt.rcParams["font.sans-serif"] = _greek + _cjk + ["sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

OUT = _PROJECT_ROOT / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
COLORS = ["#4477AA","#EE6677","#228833","#CCBB44","#66CCEE","#AA3377"]
MODE_ORDER = ["baseline_v1","no_state_machine","no_adaptive","no_bidirectional","no_ds_fusion","full_model"]
MODE_LABELS = ["Baseline","-FSM","-AdaptRoute","-BiCorrect","-DSFusion","Full"]

def _safe(d, *k, default=None):
    for kk in k:
        if isinstance(d, dict): d = d.get(kk, default)
        else: return default
    return d

def save(fig, name):
    for fmt in ["png","pdf"]:
        fig.savefig(OUT / f"{name}.{fmt}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {OUT / name}.png/pdf")

def load_ablation_data():
    p = _PROJECT_ROOT / "outputs" / "all_results.json"
    if p.exists(): return json.loads(p.read_text(encoding="utf-8"))
    # Try old path
    p2 = _PROJECT_ROOT.parent / "code" / "artifacts" / "ablation_final" / "all_results.json"
    if p2.exists(): return json.loads(p2.read_text(encoding="utf-8"))
    return {}

# ═══════════════════════════════════════════════
# Fig 1: Ablation MAE Comparison
# ═══════════════════════════════════════════════
def fig_ablation_mae(data):
    if not data: return
    props = ["mu","alpha","gap","cv"]
    labels = ["mu (D)","alpha (a0^3)","Gap (Ha)","Cv (cal/molK)"]
    fig, ax = plt.subplots(figsize=(12,5))
    x = np.arange(len(props)); w = 0.12
    for i, mk in enumerate(MODE_ORDER):
        pm = _safe(data, mk, "property_metrics")
        if pm is None: continue
        vals = [_safe(pm, p, "mae") or 0 for p in props]
        ax.bar(x+i*w, vals, w, color=COLORS[i], label=MODE_LABELS[i], edgecolor="white", linewidth=0.5)
    ax.set_xticks(x+w*2.5)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("MAE", fontsize=11)
    ax.set_title("Ablation Study: Per-Property MAE", fontsize=13, fontweight="bold")
    ax.legend(fontsize=8, ncol=6, framealpha=0.9)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    fig.tight_layout()
    save(fig, "fig_ablation_mae")

# ═══════════════════════════════════════════════
# Fig 2: Governance Metrics
# ═══════════════════════════════════════════════
def fig_governance(data):
    if not data: return
    fig, axes = plt.subplots(2,2,figsize=(12,9))
    # (a) Hallucination rate
    ax = axes[0,0]
    vals = [_safe(data, mk, "numeric_hallucination_rate", "overall_rate") or 0 for mk in MODE_ORDER]
    ax.bar(MODE_LABELS, [v*100 for v in vals], color=COLORS, edgecolor="white", linewidth=0.8)
    ax.set_ylabel("Hallucination Rate (%)", fontsize=10)
    ax.set_title("(a) Numeric Hallucination", fontsize=11, fontweight="bold")
    ax.tick_params(axis='x', rotation=15)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # (b) Disambiguation success
    ax = axes[0,1]
    vals = [_safe(data, mk, "disambiguation_success_rate", "success_rate") or 0 for mk in MODE_ORDER]
    ax.bar(MODE_LABELS, [v*100 for v in vals], color=COLORS, edgecolor="white", linewidth=0.8)
    ax.set_ylabel("Success Rate (%)", fontsize=10)
    ax.set_title("(b) Disambiguation Success", fontsize=11, fontweight="bold")
    ax.tick_params(axis='x', rotation=15)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # (c) Rollback rate
    ax = axes[1,0]
    vals = [_safe(data, mk, "rollback_stats", "rollback_rate") or 0 for mk in MODE_ORDER]
    ax.bar(MODE_LABELS, [v*100 for v in vals], color=COLORS, edgecolor="white", linewidth=0.8)
    ax.set_ylabel("Rollback Rate (%)", fontsize=10)
    ax.set_title("(c) FSM Rollback Rate", fontsize=11, fontweight="bold")
    ax.tick_params(axis='x', rotation=15)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # (d) Calibration error
    ax = axes[1,1]
    x = np.arange(len(MODE_ORDER)); w = 0.35
    orig = [_safe(data, mk, "uncertainty_calibration_error", "original_calibration_error") or 0 for mk in MODE_ORDER]
    corr = [_safe(data, mk, "uncertainty_calibration_error", "corrected_calibration_error") for mk in MODE_ORDER]
    corr = [c if c is not None else o for c, o in zip(corr, orig)]
    ax.bar(x-w/2, orig, w, color="#CCCCCC", edgecolor="white", label="Original")
    ax.bar(x+w/2, corr, w, color=COLORS[0], edgecolor="white", label="Corrected")
    ax.set_xticks(x); ax.set_xticklabels(MODE_LABELS, rotation=15)
    ax.set_ylabel("Calibration Error", fontsize=10)
    ax.set_title("(d) Uncertainty Calibration", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    fig.suptitle("Ablation Study: Governance Metrics", fontsize=13, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_governance_metrics")

# ═══════════════════════════════════════════════
# Fig 3: Routing Distribution
# ═══════════════════════════════════════════════
def fig_routing(data):
    if not data: return
    fig, ax = plt.subplots(figsize=(10,5))
    routes = ["pro_enhanced","validate_or_fallback","knowledge_only"]
    route_colors = [COLORS[0],"#CCBB44",COLORS[1]]
    x = np.arange(len(MODE_ORDER)); w = 0.25
    for i, route in enumerate(routes):
        vals = []
        for mk in MODE_ORDER:
            cov = _safe(data, mk, "coverage_by_route") or {}
            n = _safe(data, mk, "n_samples") or 1
            vals.append(cov.get(route,0)/n*100)
        ax.bar(x+i*w, vals, w, color=route_colors[i], label=route.replace("_"," ").title(), edgecolor="white", linewidth=0.5)
    ax.set_xticks(x+w)
    ax.set_xticklabels(MODE_LABELS, fontsize=10)
    ax.set_ylabel("Proportion (%)", fontsize=11)
    ax.set_title("Routing Distribution by Mode", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, framealpha=0.9)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    fig.tight_layout()
    save(fig, "fig_routing_distribution")

# ═══════════════════════════════════════════════
# Fig 4: Supplement Figures (S1-S5 from existing data)
# ═══════════════════════════════════════════════
def fig_supplement_overview():
    """Generate supplement overview figure if supplement data exists."""
    # Import from the existing plot_supplement_figures
    import importlib.util
    old_plot = _PROJECT_ROOT.parent / "code" / "plot_supplement_figures.py"
    if old_plot.exists():
        spec = importlib.util.spec_from_file_location("plot_supplement", old_plot)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        print("  Supplement figures generated via plot_supplement_figures.py")

# ═══════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════
def main():
    print("Generating figures...")
    data = load_ablation_data()
    if data:
        print(f"Loaded ablation data ({len(data)} modes)")
        fig_ablation_mae(data)
        fig_governance(data)
        fig_routing(data)
    else:
        print("WARNING: No ablation data found. Run 'python experiments/run_ablation.py' first.")

    # Try supplement figures
    fig_supplement_overview()

    print(f"\nAll figures saved to {OUT}/")

if __name__ == "__main__":
    main()
