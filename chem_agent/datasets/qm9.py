from __future__ import annotations

import csv
import json
import os
import random
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


QM9_CSV_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/qm9.csv"


@dataclass(frozen=True)
class QM9Row:
    smiles: str
    targets: dict[str, float]


def _default_cache_dir() -> Path:
    base = os.environ.get("CHEM_AGENT_CACHE_DIR")
    if base:
        return Path(base)
    return Path.home() / ".cache" / "chem_agent"


def download_qm9_csv(cache_dir: str | Path | None = None) -> Path:
    cache = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / "qm9.csv"
    if out.exists() and out.stat().st_size > 0:
        return out
    tmp = cache / "qm9.csv.part"
    with urllib.request.urlopen(QM9_CSV_URL, timeout=120) as resp:
        data = resp.read()
    tmp.write_bytes(data)
    tmp.replace(out)
    return out


def iter_qm9_rows(csv_path: str | Path, tasks: Iterable[str]) -> Iterable[QM9Row]:
    task_set = {t.strip() for t in tasks if t.strip()}
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            smiles = str(row.get("smiles") or row.get("SMILES") or "")
            if not smiles:
                continue
            targets: dict[str, float] = {}
            for t in task_set:
                v = row.get(t)
                if v is None:
                    v = row.get(t.lower())
                if v is None:
                    v = row.get(t.upper())
                if v is None:
                    continue
                try:
                    targets[t] = float(v)
                except ValueError:
                    continue
            if not targets:
                continue
            yield QM9Row(smiles=smiles, targets=targets)


def sample_rows(rows: Iterable[QM9Row], n: int, seed: int) -> list[QM9Row]:
    rng = random.Random(seed)
    reservoir: list[QM9Row] = []
    for i, r in enumerate(rows):
        if i < n:
            reservoir.append(r)
        else:
            j = rng.randint(0, i)
            if j < n:
                reservoir[j] = r
    return reservoir


def write_jsonl(
    out_path: str | Path,
    rows: Iterable[QM9Row],
    request_properties: list[str],
) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            text = f"请给出该分子SMILES: {r.smiles} 的性质预测：{','.join(request_properties)}。"
            rec: dict[str, Any] = {
                "text": text,
                "expected_smiles": r.smiles,
                "expected_route": "pro_enhanced",
                "properties": {k: r.targets[k] for k in request_properties if k in r.targets},
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

