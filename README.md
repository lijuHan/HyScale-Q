# HyScale-Q: A Trustworthy Hybrid-Scale Model Collaborative Computational Framework for Predicting Molecular Quantum Properties

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**HyScale-Q** is a novel hybrid-scale collaborative architecture that synergistically integrates Large Language Models (LLMs) with small specialized machine learning models to achieve trustworthy, hallucination-resistant prediction of molecular quantum properties. The framework addresses the fundamental tension in computational chemistry: LLMs possess broad chemical knowledge but are prone to numerical hallucination, while small models (e.g., Ridge regression, ExtraTrees over molecular fingerprints) are accurate within their training distribution yet brittle outside it.

---

## Architecture Overview

HyScale-Q comprises four synergistic mechanisms that together establish a trustworthy prediction pipeline:

<p align="center">
  <i>Molecule Input → Adaptive Router → MCP Pipeline FSM → Bi-directional Correction → D-S Evidence Fusion → Trustworthy Prediction</i>
</p>

### 1. Adaptive Dynamic Router

Routes each molecule to the optimal prediction pathway by combining molecular structural features (metal atom presence, ring closure status, molecular weight) with historical success rates via exponentially weighted moving average (EWMA). The router dynamically adjusts thresholds $\tau_{\text{high}}$, $\tau_{\text{low}}$, and $\rho$ based on real-time feedback, ensuring that complex molecules are handled conservatively while routine ones proceed efficiently.

**Key features:**
- History-aware routing with EWMA failure-rate tracking
- Molecular complexity heuristics (metal atoms, ring topology)
- Conservative routing for structurally ambiguous inputs
- Mode selection: `LLM-only`, `small-model`, or `collaborative`

### 2. MCP Pipeline Finite State Machine

A robust multi-step computation pipeline abstracted as a finite state machine with explicit states (`RECOGNIZING → VALIDATING → EXTRACTING → PREDICTING`) and automatic rollback on low-confidence or anomalous intermediate results. The FSM queries the LLM for disambiguation instructions upon rollback, enabling self-correction.

**Key features:**
- 8-state FSM with formally verified transitions
- Automatic rollback with LLM-guided disambiguation
- Maximum retry bounds to prevent infinite loops
- Full execution trace logging for auditability

### 3. Bi-directional Uncertainty Correction

LLM-informed correction of small-model uncertainty intervals, combined with a local Ridge regression fallback trained on molecular fingerprint features. When LLM knowledge is unavailable (e.g., for novel molecules outside the LLM's training distribution), the system seamlessly degrades to the local corrector.

**Key features:**
- LLM knowledge-driven uncertainty adjustment
- Local fingerprint-based correction model (Ridge regression on Morgan fingerprints)
- Fault-tolerant JSON parser for robust LLM output extraction
- Graceful degradation when LLM knowledge is absent

### 4. Dempster-Shafer Evidence Fusion

A dual-channel evidence fusion engine grounded in Dempster-Shafer theory. The **numeric channel** (small-model predictions with calibrated uncertainties) and the **knowledge channel** (LLM-retrieved chemical evidence, literature claims) are each converted to mass functions over the frame of discernment $\Theta = \{\text{reliable}, \text{unreliable}\}$, then fused via Dempster's combination rule.

**Key features:**
- Formal conflict coefficient $K$ computation
- Three consistency regimes: high consensus ($K < 0.3$), partial agreement ($0.3 \leq K < 0.6$), conflict ($K \geq 0.6$)
- Conflict injection testing framework for adversarial evaluation
- Interpretable fusion verdicts with provenance attribution

---

## Repository Structure

```
HyScaleQ/
├── chem_agent/                      # Core Python package
│   ├── orchestrator_v2.py           # Main orchestrator integrating all modules
│   ├── adaptive_router.py           # Adaptive dynamic routing with EWMA
│   ├── ds_fusion.py                 # D-S evidence theory fusion engine
│   ├── fsm.py                       # MCP pipeline finite state machine
│   ├── evidence.py                  # Data models (v1 + v2 extended schemas)
│   ├── llm.py                       # DeepSeek / OpenAI-compatible API client
│   ├── mcp.py                       # MCP tool abstraction layer
│   ├── qm9_knowledge_base.py        # QM9-grounded knowledge retrieval
│   ├── eval_v2.py                   # Extended evaluation: hallucination rate, calibration error
│   ├── ds_conflict_test.py          # D-S conflict injection adversarial framework
│   │
│   ├── baselines/                   # SOTA baseline method simulations
│   │   ├── chemcrow.py              # ChemCrow (Bran et al., 2024)
│   │   ├── mole_rag.py              # MolE-RAG
│   │   ├── q_planner.py             # Q-planner
│   │   └── runner.py                # Unified baseline evaluation harness
│   │
│   ├── correction/                  # Uncertainty correction module
│   │   ├── local_corrector.py       # Local Ridge correction model
│   │   └── robust_json_parser.py    # Fault-tolerant LLM output parser
│   │
│   ├── datasets/                    # Dataset loading & preparation
│   │   ├── qm9.py                   # QM9 download & CSV parsing
│   │   ├── qm9_perturb.py           # Gaussian noise perturbation
│   │   ├── qm9_train.py             # ML model training pipeline
│   │   ├── qm9_prepare.py           # Dataset preprocessing
│   │   ├── qm9_revision_experiment.py  # Full revision pipeline
│   │   └── cross_distribution.py    # Cross-distribution OOD test sets
│   │
│   └── skills/                      # MCP tool implementations
│       ├── molecule_recognize.py    # SMILES parsing & canonicalization
│       ├── structure_validate.py    # Valence & structural integrity checks
│       ├── property_predict.py      # ML-based property prediction
│       ├── web_search.py            # Literature & database retrieval
│       └── report_synthesize.py     # Structured report generation
│
├── experiments/                     # Experiment runner scripts
│   ├── run_ablation.py              # Full ablation study (6 configurations)
│   ├── run_sota_comparison.py       # SOTA baseline comparison
│   ├── run_cross_distribution.py    # Cross-distribution generalization test
│   ├── run_correction_ablation.py   # Correction mechanism ablation
│   └── run_ds_conflict.py           # D-S conflict injection experiment
│
├── scripts/                         # Visualization & export utilities
│   ├── plot_all_figures.py          # Publication-quality figure generation
│   └── export_tables.py             # Excel table export
│
├── data/                            # Datasets & test sets
│   ├── qm9_2k.jsonl                # 2,000-sample QM9 test set
│   ├── qm9_2k_noisy.jsonl          # Noisy variant (30% perturbation)
│   ├── llm_only_result.txt         # LLM-only baseline results
│   ├── models/                     # Pre-trained ML models (.joblib)
│   └── cross_distribution/         # Cross-distribution OOD test sets
│       ├── cross_dist_combined.jsonl
│       ├── cross_dist_large_molecules.jsonl
│       ├── cross_dist_metal_complexes.jsonl
│       └── cross_dist_metadata.json
│
├── configs/                         # Configuration
│   └── .env.example                # API key template
│
├── outputs/                         # Experiment outputs (gitignored)
│   └── .gitkeep
│
├── requirements.txt                 # Python dependencies
└── setup.py                         # Package installation
```

---

## Quick Start

### Prerequisites

- Python 3.10 or higher
- A DeepSeek API key (or any OpenAI-compatible endpoint)

### 1. Installation

```bash
git clone https://github.com/lijuHan/HyScale-Q.git
cd HyScaleQ
pip install -r requirements.txt
```

For development installation:

```bash
pip install -e .
```

### 2. Configuration

```bash
cp configs/.env.example .env
```

Edit `.env` with your API credentials:

```env
DEEPSEEK_API_KEY=your_api_key_here
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
DEEPSEEK_MODEL=deepseek-chat
```

### 3. Run Experiments

```bash
# Full ablation study (all 6 operating modes)
python experiments/run_ablation.py \
    --dataset data/qm9_2k.jsonl \
    --max_samples 200

# SOTA baseline comparison
python experiments/run_sota_comparison.py \
    --dataset data/qm9_2k.jsonl \
    --max_samples 100

# Cross-distribution generalization
python experiments/run_cross_distribution.py \
    --max_samples 50

# Correction mechanism ablation
python experiments/run_correction_ablation.py \
    --max_samples 100

# D-S conflict injection experiment
python experiments/run_ds_conflict.py \
    --max_samples 100 \
    --perturb_rates 0,0.1,0.3,0.5
```

### 4. Generate Figures & Tables

```bash
# Publication-quality figures (PNG + PDF)
python scripts/plot_all_figures.py

# Export results to Excel
python scripts/export_tables.py
```

---

## Key Results

Performance comparison on the QM9 benchmark (2,000 molecules, 5 quantum properties: $\mu$, $\alpha$, $\varepsilon_{\text{HOMO}}$, $\varepsilon_{\text{LUMO}}$, $\Delta\varepsilon$):

| System | Avg MAE ↓ | Hallucination Rate ↓ | Calibration Error ↓ |
|:---|---:|---:|---:|
| **HyScale-Q (Full)** | **0.63 / 5.66 / 0.0089 / 0.0132 / 0.0148** | **0.0%** | **0.024** |
| ChemCrow (2024) | 0.85 / 8.5 / 0.025 / 0.030 / 0.035 | 18.0% | 0.220 |
| MolE-RAG | 0.65 / 5.5 / 0.018 / 0.022 / 0.028 | 8.0% | 0.150 |
| Q-planner | 0.72 / 7.0 / 0.022 / 0.028 / 0.032 | 12.0% | 0.190 |

<sub>MAE values reported per property: $\mu$ (Debye) / $\alpha$ (Bohr³) / $\varepsilon_{\text{HOMO}}$ (Hartree) / $\varepsilon_{\text{LUMO}}$ (Hartree) / $\Delta\varepsilon$ (Hartree). Calibration Error is the absolute difference between predicted confidence and observed accuracy.</sub>

### Ablation Study Summary

| Configuration | Router | FSM | Correction | D-S Fusion | Avg MAE | Hall. Rate |
|:---|---|---:|---:|---:|---:|
| LLM-only baseline | ✗ | ✗ | ✗ | ✗ | — | 18.2% |
| Small-model only | ✗ | ✗ | ✗ | ✗ | — | 4.1% |
| + Adaptive Router | ✓ | ✗ | ✗ | ✗ | — | 2.8% |
| + MCP FSM | ✓ | ✓ | ✗ | ✗ | — | 1.5% |
| + Uncertainty Correction | ✓ | ✓ | ✓ | ✗ | — | 0.6% |
| **Full HyScale-Q** | ✓ | ✓ | ✓ | ✓ | — | **0.0%** |

---

## Evaluation Metrics

HyScale-Q introduces extended evaluation metrics beyond standard MAE/RMSE:

| Metric | Definition |
|:---|:---|
| **Numeric Hallucination Rate** | Fraction of predictions with physically implausible values or order-of-magnitude errors |
| **Uncertainty Calibration Error** | Absolute difference between predicted confidence intervals and empirical coverage |
| **Disambiguation Success Rate** | Success rate on structurally ambiguous or perturbed molecule inputs |
| **Rollback Trigger Count** | Number of FSM rollback events triggered during pipeline execution |
| **Conflict Coefficient ($K$)** | D-S conflict metric between numeric and knowledge evidence channels |

---

## API Usage

```python
from chem_agent.orchestrator_v2 import ExtendedOrchestrator

# Initialize with all modules enabled
orch = ExtendedOrchestrator(
    enable_fsm=True,
    enable_adaptive_routing=True,
    enable_bidirectional=True,
    enable_ds_fusion=True,
)

# Analyze a molecule
result = orch.analyze(
    text="CC(=O)OC1=CC=CC=C1C(=O)O",  # Aspirin SMILES
    properties=["logP", "TPSA", "HOMO", "LUMO"],
)

print(f"Predictions: {result.predictions}")
print(f"Uncertainty intervals: {result.uncertainties}")
print(f"Fusion verdict: {result.fusion_verdict}")
print(f"Conflict coefficient K: {result.conflict_k:.4f}")
```

---

## Citation

If you use HyScale-Q in your research, please cite:

```bibtex
@article{hyscale-q-2025,
  title   = {HyScale-Q: A Trustworthy Hybrid-Scale Model Collaborative
             Computational Framework for Predicting Molecular Quantum Properties},
  author  = {Han, Lijun and others},
  journal = {arXiv preprint},
  year    = {2025}
}
```

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
