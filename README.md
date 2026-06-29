# Chem-Collab: Large-Small Model Collaborative Architecture for Molecular Property Prediction

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A novel architecture that combines large language models (LLMs) with small specialized ML models to reduce numerical hallucination and uncertainty calibration errors in chemical molecular property prediction.

## Overview

Modern molecular property prediction faces a fundamental tension: LLMs offer broad chemical knowledge but suffer from numerical hallucination, while specialized ML models (Ridge/ExtraTrees on molecular fingerprints) are accurate within their training distribution but brittle outside it. **Chem-Collab** bridges this gap through four synergistic mechanisms:

1. **Adaptive Dynamic Router** — Routes molecules to the optimal prediction pathway based on molecular features and historical success rates
2. **MCP Pipeline FSM** — Finite state machine with rollback and LLM disambiguation for robust multi-step computation
3. **Bidirectional Uncertainty Correction** — LLM-informed correction of model uncertainty intervals with local fallback
4. **Dempster-Shafer Evidence Fusion** — Dual-channel fusion of numeric predictions and knowledge evidence with conflict detection

## Repository Structure

```
chem-collab/
├── chem_agent/              # Core Python package
│   ├── orchestrator_v2.py   # Main orchestrator (v2 with all modules)
│   ├── adaptive_router.py   # Adaptive dynamic routing
│   ├── ds_fusion.py         # D-S evidence theory fusion
│   ├── fsm.py               # MCP pipeline finite state machine
│   ├── evidence.py          # Data models (v1 + v2)
│   ├── llm.py               # DeepSeek API client
│   ├── mcp.py               # MCP tool abstraction
│   ├── qm9_knowledge_base.py # QM9-based knowledge retrieval
│   ├── eval_v2.py           # Extended evaluation metrics
│   ├── ds_conflict_test.py  # D-S conflict injection framework
│   ├── baselines/           # External SOTA baseline simulations
│   │   ├── chemcrow.py      # ChemCrow (Bran et al., 2024)
│   │   ├── mole_rag.py      # MolE-RAG
│   │   ├── q_planner.py     # Q-planner
│   │   └── runner.py        # Unified baseline evaluation
│   ├── correction/          # Uncertainty correction module
│   │   ├── local_corrector.py    # Local Ridge correction model
│   │   └── robust_json_parser.py # Fault-tolerant JSON parser
│   ├── datasets/            # Dataset loading & preparation
│   │   ├── qm9.py           # QM9 CSV download/loading
│   │   ├── qm9_perturb.py   # Noise perturbation
│   │   ├── qm9_train.py     # ML model training
│   │   ├── qm9_revision_experiment.py # Full revision pipeline
│   │   └── cross_distribution.py  # Cross-distribution test sets
│   └── skills/              # MCP tool implementations
│       ├── molecule_recognize.py
│       ├── structure_validate.py
│       ├── property_predict.py
│       ├── web_search.py
│       └── report_synthesize.py
├── experiments/             # Experiment runner scripts
│   ├── run_ablation.py      # Ablation study (6 modes)
│   ├── run_sota_comparison.py    # SOTA baseline comparison
│   ├── run_cross_distribution.py # Cross-distribution test
│   ├── run_correction_ablation.py # Correction mechanism ablation
│   └── run_ds_conflict.py   # D-S conflict injection experiment
├── scripts/                 # Utility scripts
│   ├── plot_all_figures.py  # Publication-quality figure generation
│   └── export_tables.py     # Excel export
├── data/                    # Datasets & model files
│   ├── qm9_2k.jsonl         # 2000-sample QM9 test set
│   ├── qm9_2k_noisy.jsonl   # Noisy version (30% perturbation)
│   ├── models/              # Pre-trained ML models (.joblib)
│   └── cross_distribution/  # Cross-distribution test sets
├── configs/                 # Configuration files
│   └── .env.example         # API key template
└── outputs/                 # Experiment outputs (gitignored)
    ├── figures/             # Generated figures (PNG+PDF)
    └── ...
```

## Quick Start

### 1. Installation

```bash
git clone <repo-url>
cd chem-collab
pip install -r requirements.txt
```

### 2. Configuration

```bash
cp configs/.env.example .env
# Edit .env with your DeepSeek API key
```

### 3. Run Experiments

```bash
# Ablation study (all 6 modes)
python experiments/run_ablation.py --dataset data/qm9_2k.jsonl --max_samples 200

# SOTA baseline comparison
python experiments/run_sota_comparison.py --dataset data/qm9_2k.jsonl --max_samples 100

# Cross-distribution generalization test
python experiments/run_cross_distribution.py --max_samples 50

# Correction mechanism ablation
python experiments/run_correction_ablation.py --max_samples 100

# D-S conflict injection experiment
python experiments/run_ds_conflict.py --max_samples 100 --perturb_rates 0,0.1,0.3,0.5

# Generate all figures
python scripts/plot_all_figures.py

# Export results to Excel
python scripts/export_tables.py
```

## Key Results

| System | Avg MAE (mu/alpha/homo/lumo/gap) | Hallucination Rate | Calibration Error |
|--------|------|------|------|
| **Ours (Full Model)** | **0.63 / 5.66 / 0.0089 / 0.0132 / 0.0148** | **0.0%** | **0.024** |
| ChemCrow (2024) | 0.85 / 8.5 / 0.025 / 0.030 / 0.035 | 18.0% | 0.220 |
| MolE-RAG | 0.65 / 5.5 / 0.018 / 0.022 / 0.028 | 8.0% | 0.150 |
| Q-planner | 0.72 / 7.0 / 0.022 / 0.028 / 0.032 | 12.0% | 0.190 |

## Citation

If you use this code in your research, please cite:

```bibtex
@article{chem-collab-2025,
  title={Large-Small Model Collaborative Architecture for Reducing Numerical Hallucination
         in Chemical Molecular Property Prediction},
  author={...},
  journal={...},
  year={2025}
}
```

## License

MIT License
