from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem


def _stable_unit_interval(s: str, salt: str) -> float:
    h = hashlib.sha256((salt + "\n" + s).encode("utf-8")).digest()
    x = int.from_bytes(h[:8], byteorder="big", signed=False)
    return x / float(2**64 - 1)


def _map_range(u: float, lo: float, hi: float) -> float:
    return lo + (hi - lo) * u


_DEFAULT_SPECS: dict[str, dict[str, Any]] = {
    "logP": {"unit": "", "range": (-1.0, 6.0), "uncertainty": 0.35},
    "TPSA": {"unit": "A^2", "range": (0.0, 200.0), "uncertainty": 8.0},
    "MW": {"unit": "g/mol", "range": (50.0, 800.0), "uncertainty": 5.0},
    "mu": {"unit": "D", "range": (0.0, 15.0), "uncertainty": 0.74},
    "alpha": {"unit": "a0^3", "range": (0.0, 200.0), "uncertainty": 3.80},
    "homo": {"unit": "Ha", "range": (-0.6, -0.1), "uncertainty": 0.0087},
    "lumo": {"unit": "Ha", "range": (-0.1, 0.2), "uncertainty": 0.0124},
    "gap": {"unit": "Ha", "range": (0.0, 1.0), "uncertainty": 0.0138},
    "r2": {"unit": "a0^2", "range": (0.0, 5000.0), "uncertainty": 98.1},
    "zpve": {"unit": "Ha", "range": (0.0, 0.4), "uncertainty": 0.0095},
    "u0": {"unit": "Ha", "range": (-500.0, -40.0), "uncertainty": 17.6},
    "u298": {"unit": "Ha", "range": (-500.0, -40.0), "uncertainty": 17.6},
    "h298": {"unit": "Ha", "range": (-500.0, -40.0), "uncertainty": 17.6},
    "g298": {"unit": "Ha", "range": (-500.0, -40.0), "uncertainty": 17.6},
    "cv": {"unit": "cal/(mol*K)", "range": (0.0, 60.0), "uncertainty": 1.56},
}


@lru_cache(maxsize=1)
def _load_qm9_models() -> list[dict[str, Any]]:
    model_path = os.environ.get("CHEM_AGENT_QM9_MODEL_PATH")
    if not model_path:
        default = Path.home() / ".cache" / "chem_agent" / "qm9_ridge_charngram.joblib"
        model_path = str(default)
    parts = [p.strip() for p in str(model_path).replace("|", ";").split(";") if p.strip()]
    paths = [Path(p) for p in (parts or [model_path])]
    packs: list[dict[str, Any]] = []
    for p in paths:
        if not p.exists():
            continue
        obj = joblib.load(p)
        if not isinstance(obj, dict):
            continue
        if "model" not in obj or "tasks" not in obj:
            continue
        packs.append(obj)
    return packs


def _pack_model_id(pack: dict[str, Any]) -> tuple[str, str]:
    estimator = str(pack.get("estimator") or "model")
    featurizer = pack.get("featurizer")
    if isinstance(featurizer, dict):
        featurizer_name = str(featurizer.get("name") or "feat")
    else:
        featurizer_name = "feat"
    return f"qm9_{estimator}_{featurizer_name}", "1.0"


def _pack_predict(pack: dict[str, Any], smiles: str, mol: Chem.Mol | None) -> dict[str, float] | None:
    model = pack.get("model")
    if model is None:
        return None
    tasks = [str(t).lower() for t in list(pack.get("tasks") or [])]
    if not tasks:
        return None
    featurizer = pack.get("featurizer")
    if isinstance(featurizer, dict):
        featurizer_name = str(featurizer.get("name") or "").lower()
    else:
        featurizer_name = "charngram"
    if featurizer_name == "morgan":
        if mol is None:
            return None
        radius = int(featurizer.get("radius") or 2) if isinstance(featurizer, dict) else 2
        n_bits = int(featurizer.get("n_bits") or 4096) if isinstance(featurizer, dict) else 4096
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
        arr = np.zeros((n_bits,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        pred = model.predict(arr.reshape(1, -1))
    else:
        vectorizer = pack.get("vectorizer")
        if vectorizer is None and isinstance(featurizer, dict):
            vectorizer = featurizer.get("vectorizer")
        if vectorizer is None:
            return None
        X = vectorizer.transform([smiles])
        pred = model.predict(X)
    y = pred[0] if hasattr(pred, "__len__") and getattr(pred, "ndim", 1) > 1 else pred
    if getattr(y, "ndim", 1) != 1:
        y = np.asarray(y).reshape(-1)
    return {tasks[i]: float(y[i]) for i in range(min(len(tasks), len(y)))}



def run(input_data: dict[str, Any]) -> dict[str, Any]:
    smiles = str(input_data.get("canonical_smiles") or "")
    props = input_data.get("properties")
    if not isinstance(props, list) or not props:
        props = list(_DEFAULT_SPECS.keys())
    request = [str(p) for p in props]
    packs = _load_qm9_models()
    req_set = {r.lower() for r in request}
    usable_packs = [p for p in packs if req_set.intersection({str(t).lower() for t in list(p.get("tasks") or [])})]

    has_pack = bool(usable_packs)
    override_name = input_data.get("model_name")
    override_version = input_data.get("model_version")
    model_name = str(override_name or ("qm9_ensemble" if len(usable_packs) > 1 else _pack_model_id(usable_packs[0])[0] if usable_packs else "dummy_predictor"))
    model_version = str(override_version or ("1.0" if has_pack else "0.1"))
    predictions: list[dict[str, Any]] = []

    if usable_packs and smiles:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {"predictions": []}
        preds_by_pack: dict[int, dict[str, float]] = {}
        for pack in usable_packs:
            y_map = _pack_predict(pack, smiles=smiles, mol=mol)
            if y_map:
                preds_by_pack[id(pack)] = y_map

        eps = 1e-9
        tol = 0.25
        for p_name in request:
            key = p_name.lower()
            raw: list[tuple[float, float | None, dict[str, Any]]] = []
            for pack in usable_packs:
                y_map = preds_by_pack.get(id(pack))
                if not y_map or key not in y_map:
                    continue
                mae = pack.get("metrics", {}).get(key, {}).get("mae")
                mae_f = float(mae) if isinstance(mae, (int, float)) else None
                raw.append((float(y_map[key]), mae_f, pack))

            if not raw:
                continue

            candidates = raw
            metric_vals = [m for _, m, _ in raw if m is not None and m > 0.0]
            if metric_vals:
                best_mae = min(metric_vals)
                threshold = best_mae * (1.0 + tol)
                candidates = [(v, m, p) for (v, m, p) in raw if m is not None and m > 0.0 and m <= threshold]
                if not candidates:
                    candidates = raw

                chosen = min(candidates, key=lambda x: float(x[1] or float("inf")))
                value = chosen[0]
                pack = chosen[2]
                if override_name is None:
                    per_name, per_ver = _pack_model_id(pack)
                else:
                    per_name, per_ver = model_name, model_version
                if override_version is not None:
                    per_ver = model_version
            else:
                value = sum(v for v, _, _ in candidates) / float(len(candidates))
                per_name = str(override_name or "qm9_ensemble_mean")
                per_ver = str(override_version or "1.0")

            spec = _DEFAULT_SPECS.get(p_name) or _DEFAULT_SPECS.get(key)
            unit = str(spec["unit"]) if spec else ""
            uncertainty = float(spec["uncertainty"]) if spec and spec.get("uncertainty") is not None else None
            predictions.append(
                {
                    "property_name": p_name,
                    "value": float(value),
                    "unit": unit,
                    "uncertainty": uncertainty,
                    "model_name": per_name,
                    "model_version": per_ver,
                }
            )
    else:
        for p in props:
            p_name = str(p)
            spec = _DEFAULT_SPECS.get(p_name)
            if spec is None:
                spec = _DEFAULT_SPECS.get(p_name.lower())
            if spec is None:
                continue
            u = _stable_unit_interval(smiles, p_name)
            v = _map_range(u, float(spec["range"][0]), float(spec["range"][1]))
            predictions.append(
                {
                    "property_name": p_name,
                    "value": float(f"{v:.4f}"),
                    "unit": str(spec["unit"]),
                    "uncertainty": float(spec["uncertainty"]),
                    "model_name": model_name,
                    "model_version": model_version,
                }
            )
    return {"predictions": predictions}
