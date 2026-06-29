from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import Ridge
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import ExtraTreesRegressor

from .qm9 import _default_cache_dir, download_qm9_csv, iter_qm9_rows


@dataclass(frozen=True)
class TrainConfig:
    tasks: list[str]
    test_size: float
    seed: int
    max_rows: int | None
    featurizer: str
    estimator: str
    n_bits: int
    radius: int
    n_estimators: int


def _resolve_out_path(p: str | None, default_name: str) -> Path:
    if p:
        return Path(p)
    cache = _default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    return cache / default_name


def _write_jsonl(path: Path, smiles: list[str], y: np.ndarray, tasks: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for smi, row in zip(smiles, y, strict=False):
            props = {t: float(v) for t, v in zip(tasks, row, strict=False)}
            rec: dict[str, Any] = {
                "text": f"请给出该分子SMILES: {smi} 的性质预测：{','.join(tasks)}。",
                "expected_smiles": smi,
                "expected_route": "pro_enhanced",
                "properties": props,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _morgan_features(smiles: list[str], radius: int, n_bits: int) -> np.ndarray:
    X = np.zeros((len(smiles), n_bits), dtype=np.uint8)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
        DataStructs.ConvertToNumpyArray(fp, X[i])
    return X


def train_qm9_regressor(csv_path: Path, cfg: TrainConfig) -> dict[str, Any]:
    rows_iter = iter_qm9_rows(csv_path, tasks=cfg.tasks)
    smiles: list[str] = []
    ys: list[list[float]] = []
    for r in rows_iter:
        smiles.append(r.smiles)
        ys.append([float(r.targets[t]) for t in cfg.tasks if t in r.targets])
        if cfg.max_rows is not None and len(smiles) >= cfg.max_rows:
            break

    if not smiles:
        raise RuntimeError("QM9 数据为空或 tasks 不匹配。")

    y = np.asarray(ys, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != len(cfg.tasks):
        raise RuntimeError("QM9 标签维度异常，可能 CSV 列名不匹配。")

    rng = random.Random(cfg.seed)
    idx = list(range(len(smiles)))
    rng.shuffle(idx)
    test_n = int(round(len(idx) * cfg.test_size))
    test_idx = idx[:test_n]
    train_idx = idx[test_n:]

    x_train = [smiles[i] for i in train_idx]
    x_test = [smiles[i] for i in test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]

    featurizer_meta: dict[str, Any] = {"name": cfg.featurizer}
    if cfg.featurizer == "morgan":
        featurizer_meta.update({"radius": int(cfg.radius), "n_bits": int(cfg.n_bits)})
        X_train = _morgan_features(x_train, radius=int(cfg.radius), n_bits=int(cfg.n_bits))
        X_test = _morgan_features(x_test, radius=int(cfg.radius), n_bits=int(cfg.n_bits))
    else:
        vectorizer = HashingVectorizer(
            analyzer="char",
            ngram_range=(2, 4),
            n_features=2**18,
            alternate_sign=False,
            norm=None,
        )
        featurizer_meta.update({"vectorizer": vectorizer})
        X_train = vectorizer.transform(x_train)
        X_test = vectorizer.transform(x_test)

    if cfg.estimator == "extratrees":
        model = ExtraTreesRegressor(
            n_estimators=int(cfg.n_estimators),
            random_state=int(cfg.seed),
            n_jobs=-1,
            max_features="sqrt",
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    elif cfg.estimator in ("ridgecv", "ridge_cv"):
        model = RidgeCV(alphas=(1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0))
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    else:
        model = Ridge(
            alpha=1.0,
            random_state=int(cfg.seed),
            solver="sag",
            max_iter=5000,
            tol=1e-3,
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    mae = np.mean(np.abs(y_pred - y_test), axis=0)
    rmse = np.sqrt(np.mean((y_pred - y_test) ** 2, axis=0))

    metrics = {t: {"mae": float(mae[i]), "rmse": float(rmse[i])} for i, t in enumerate(cfg.tasks)}
    return {
        "model": model,
        "tasks": cfg.tasks,
        "metrics": metrics,
        "featurizer": featurizer_meta,
        "estimator": cfg.estimator,
        "train_smiles": x_train,
        "test_smiles": x_test,
        "y_train": y_train,
        "y_test": y_test,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--model_out", type=str, default=None)
    parser.add_argument("--test_jsonl_out", type=str, default=None)
    parser.add_argument("--train_jsonl_out", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--max_rows", type=int, default=None)
    parser.add_argument("--featurizer", type=str, default="charngram")
    parser.add_argument("--estimator", type=str, default="ridge")
    parser.add_argument("--n_bits", type=int, default=4096)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--n_estimators", type=int, default=600)
    parser.add_argument("--compress", type=int, default=3)
    parser.add_argument(
        "--tasks",
        type=str,
        default="mu,alpha,homo,lumo,gap,r2,zpve,cv,u0,u298,h298,g298",
    )
    args = parser.parse_args(argv)

    tasks = [t.strip() for t in str(args.tasks).split(",") if t.strip()]
    csv_path = download_qm9_csv(args.cache_dir)

    cfg = TrainConfig(
        tasks=tasks,
        test_size=float(args.test_size),
        seed=int(args.seed),
        max_rows=(int(args.max_rows) if args.max_rows else None),
        featurizer=str(args.featurizer).strip().lower(),
        estimator=str(args.estimator).strip().lower(),
        n_bits=int(args.n_bits),
        radius=int(args.radius),
        n_estimators=int(args.n_estimators),
    )

    pack = train_qm9_regressor(Path(csv_path), cfg)
    default_name = (
        f"qm9_{cfg.estimator}_{cfg.featurizer}_r{cfg.radius}_b{cfg.n_bits}.joblib"
        if cfg.featurizer == "morgan"
        else f"qm9_{cfg.estimator}_{cfg.featurizer}.joblib"
    )
    model_out = _resolve_out_path(args.model_out, default_name)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "tasks": pack["tasks"],
            "model": pack["model"],
            "metrics": pack["metrics"],
            "featurizer": pack["featurizer"],
            "estimator": pack["estimator"],
        },
        model_out,
        compress=int(args.compress),
    )

    test_out = _resolve_out_path(args.test_jsonl_out, "qm9_test.jsonl")
    train_out = _resolve_out_path(args.train_jsonl_out, "qm9_train.jsonl")
    _write_jsonl(test_out, pack["test_smiles"], pack["y_test"], tasks)
    _write_jsonl(train_out, pack["train_smiles"], pack["y_train"], tasks)

    print(json.dumps({"model_out": str(model_out), "test_jsonl": str(test_out), "metrics": pack["metrics"]}, ensure_ascii=False, indent=2))
    if args.model_out is None:
        os.environ["CHEM_AGENT_QM9_MODEL_PATH"] = str(model_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
