"""
QM9 真实知识库 (Real Knowledge Base)

基于 QM9 数据集的 133,885 个分子构建化学知识检索系统。
对查询分子计算 Morgan 指纹，在 QM9 中检索结构最相似的 k 个邻居分子，
返回基于邻居属性统计的化学知识声明。

用途：替换 web_search.py 中的桩实现，为 D-S 证据融合提供真实的知识通道输入。
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

from .datasets.qm9 import download_qm9_csv, iter_qm9_rows


# ── 属性中文描述 ──
_PROPERTY_INFO: dict[str, dict[str, str]] = {
    "mu":    {"name": "偶极矩",        "unit": "D",        "desc": "分子整体偶极矩,反映电荷分布的不对称性"},
    "alpha": {"name": "各向同性极化率",  "unit": "a0^3",     "desc": "分子对外加电场的响应能力"},
    "homo":  {"name": "HOMO能量",       "unit": "Ha",       "desc": "最高占据分子轨道能量,反映给电子能力"},
    "lumo":  {"name": "LUMO能量",       "unit": "Ha",       "desc": "最低未占分子轨道能量,反映得电子能力"},
    "gap":   {"name": "HOMO-LUMO能隙",  "unit": "Ha",       "desc": "HOMO与LUMO的能量差,反映化学稳定性"},
    "r2":    {"name": "电子空间分布",    "unit": "a0^2",     "desc": "电子密度的均方半径,反映分子大小"},
    "zpve":  {"name": "零点振动能",      "unit": "Ha",       "desc": "分子在0K时的振动基态能量"},
    "cv":    {"name": "热容(Cv)",       "unit": "cal/(mol·K)","desc": "定容热容,反映分子内自由度"},
    "u0":    {"name": "内能(U0)",       "unit": "Ha",       "desc": "0K时的分子内能"},
    "u298":  {"name": "内能(U298)",     "unit": "Ha",       "desc": "298.15K时的分子内能"},
    "h298":  {"name": "焓(H298)",       "unit": "Ha",       "desc": "298.15K时的分子焓"},
    "g298":  {"name": "自由能(G298)",   "unit": "Ha",       "desc": "298.15K时的分子吉布斯自由能"},
}


class QM9KnowledgeBase:
    """基于 QM9 真实数据的化学知识检索系统。

    对查询分子计算 Morgan 指纹，通过 Tanimoto 相似度检索 k 个最近邻，
    返回基于邻居属性分布的知识声明。
    """

    def __init__(
        self,
        cache_dir: str | None = None,
        n_neighbors: int = 20,
        similarity_threshold: float = 0.3,
        fp_radius: int = 2,
        fp_nbits: int = 2048,
        max_load: int = 50000,
    ):
        self.n_neighbors = n_neighbors
        self.similarity_threshold = similarity_threshold
        self.fp_radius = fp_radius
        self.fp_nbits = fp_nbits
        self.max_load = max_load
        self._cache_dir = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "chem_agent"
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self._cache_dir / f"qm9_kb_index_r{fp_radius}_b{fp_nbits}_n{max_load}.pkl"

        self._fingerprints: list[DataStructs.ExplicitBitVect] | None = None
        self._properties: dict[str, list[float]] | None = None
        self._smiles_list: list[str] | None = None
        self._mol_weights: list[float] | None = None
        self._formulas: list[str] | None = None
        self._loaded = False

    # ── 指纹计算 ──
    def _compute_fingerprint(self, smi: str) -> DataStructs.ExplicitBitVect | None:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        return AllChem.GetMorganFingerprintAsBitVect(
            mol, radius=self.fp_radius, nBits=self.fp_nbits)

    # ── 构建/加载索引 ──
    def _build_index(self):
        print(f"[KB] Building QM9 knowledge base index (max_load={self.max_load})...")
        csv_path = download_qm9_csv(str(self._cache_dir))
        tasks = list(_PROPERTY_INFO.keys())

        rows = list(iter_qm9_rows(csv_path, tasks=tasks))
        if len(rows) > self.max_load:
            rng = random.Random(42)
            rows = rng.sample(rows, self.max_load)

        self._smiles_list = []
        self._fingerprints = []
        self._mol_weights = []
        self._formulas = []
        self._properties = {t: [] for t in tasks}

        for i, r in enumerate(rows):
            fp = self._compute_fingerprint(r.smiles)
            if fp is None:
                continue
            self._smiles_list.append(r.smiles)
            self._fingerprints.append(fp)
            mol = Chem.MolFromSmiles(r.smiles)
            self._mol_weights.append(Descriptors.MolWt(mol) if mol else 0.0)
            self._formulas.append(rdMolDescriptors.CalcMolFormula(mol) if mol else "")
            for t in tasks:
                self._properties[t].append(float(r.targets.get(t, 0.0)))
            if (i+1) % 10000 == 0:
                print(f"[KB]   ... {i+1}/{len(rows)} molecules indexed")

        # Save to disk
        with open(self._index_path, "wb") as f:
            pickle.dump({
                "smiles": self._smiles_list,
                "fingerprints": self._fingerprints,
                "properties": self._properties,
                "mol_weights": self._mol_weights,
                "formulas": self._formulas,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[KB] Index saved: {self._index_path} ({len(self._smiles_list)} molecules)")
        self._loaded = True

    def ensure_loaded(self):
        if self._loaded:
            return
        if self._index_path.exists():
            print(f"[KB] Loading cached index from {self._index_path}...")
            with open(self._index_path, "rb") as f:
                data = pickle.load(f)
            self._smiles_list = data["smiles"]
            self._fingerprints = data["fingerprints"]
            self._properties = data["properties"]
            self._mol_weights = data.get("mol_weights", [0.0]*len(self._smiles_list))
            self._formulas = data.get("formulas", [""]*len(self._smiles_list))
            self._loaded = True
            print(f"[KB] Loaded {len(self._smiles_list)} molecules")
        else:
            self._build_index()

    # ── 分子描述符 ──
    def _compute_mol_descriptors(self, smi: str) -> dict[str, Any] | None:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        return {
            "formula": rdMolDescriptors.CalcMolFormula(mol),
            "mw": round(Descriptors.MolWt(mol), 2),
            "num_atoms": mol.GetNumAtoms(),
            "num_heavy_atoms": mol.GetNumHeavyAtoms(),
            "num_rings": rdMolDescriptors.CalcNumRings(mol),
            "num_rotatable_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
            "num_hbd": rdMolDescriptors.CalcNumHBD(mol),
            "num_hba": rdMolDescriptors.CalcNumHBA(mol),
            "num_aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
            "fraction_csp3": rdMolDescriptors.CalcFractionCSP3(mol),
            "tpsa": rdMolDescriptors.CalcTPSA(mol),
        }

    def _analyze_functional_groups(self, smi: str) -> list[str]:
        """检测常见官能团。"""
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return []
        groups = []
        patterns = {
            "氰基(-C≡N)": "[C]#[N]",
            "羰基(C=O)": "[C]=[O]",
            "羟基(-OH)": "[O;H1]",
            "氨基(-NH2)": "[N;H2]",
            "醚键(C-O-C)": "[O;D2]",
            "酯基(-COO-)": "[C](=O)[O]",
            "酰胺(-CONH-)": "[C](=O)[N]",
            "芳香环": "a1aaaa1",
            "羧基(-COOH)": "[C](=O)[O;H1]",
            "硝基(-NO2)": "[N](=O)=O",
            "烯烃(C=C)": "[C]=[C]",
            "炔烃(C≡C)": "[C]#[C]",
        }
        for name, smarts in patterns.items():
            pat = Chem.MolFromSmarts(smarts)
            if pat and mol.HasSubstructMatch(pat):
                groups.append(name)
        return groups

    # ── 知识检索 ──
    def search(self, smiles: str, properties: list[str] | None = None) -> list[dict[str, Any]]:
        """检索与查询分子结构相似的 QM9 分子的属性知识。

        Returns:
            list of knowledge claims, each with claim, source, reliability, and evidence.
        """
        self.ensure_loaded()
        if properties is None:
            properties = list(_PROPERTY_INFO.keys())

        query_fp = self._compute_fingerprint(smiles)
        if query_fp is None:
            return [{"claim": f"无法解析SMILES: {smiles}", "source_url": None,
                     "published_date": None, "reliability": 0.0}]

        # Bulk Tanimoto similarity
        similarities = DataStructs.BulkTanimotoSimilarity(query_fp, self._fingerprints)
        # Top-k neighbors
        neighbor_indices = np.argsort(similarities)[::-1][:self.n_neighbors]
        neighbor_sims = [similarities[i] for i in neighbor_indices]

        # Filter by similarity threshold
        valid = [(i, s) for i, s in zip(neighbor_indices, neighbor_sims) if s >= self.similarity_threshold]
        if not valid:
            return [{"claim": f"在QM9知识库中未找到与{smiles}结构相似的分子(Tanimoto<{self.similarity_threshold})",
                     "source_url": "QM9_via_KB", "published_date": "2014",
                     "reliability": 0.3}]

        avg_sim = np.mean([s for _, s in valid])
        reliability = min(0.95, avg_sim * 1.1)

        # Build claims per property
        results: list[dict[str, Any]] = []
        for prop in properties:
            if prop not in self._properties:
                continue
            neighbor_vals = [self._properties[prop][i] for i, _ in valid]
            arr = np.array(neighbor_vals)
            p25, p50, p75 = np.percentile(arr, [25, 50, 75])
            mean_val = np.mean(arr)
            std_val = np.std(arr)

            info = _PROPERTY_INFO.get(prop, {"name": prop, "unit": "", "desc": ""})
            claim = (
                f"基于QM9中{len(valid)}个结构相似分子(平均Tanimoto相似度{avg_sim:.3f}), "
                f"{info['name']}({prop})的典型范围为[{p25:.4f}, {p75:.4f}] {info['unit']}, "
                f"中位数{p50:.4f}, 均值{mean_val:.4f}, 标准差{std_val:.4f}"
            )
            results.append({
                "claim": claim,
                "source_url": "QM9_knowledge_base",
                "published_date": "2014",
                "reliability": round(reliability, 4),
                "evidence": {
                    "n_neighbors": len(valid),
                    "avg_similarity": round(avg_sim, 4),
                    "p25": round(float(p25), 6),
                    "p50": round(float(p50), 6),
                    "p75": round(float(p75), 6),
                    "mean": round(float(mean_val), 6),
                    "std": round(float(std_val), 6),
                },
            })

        # Add molecular info claim
        descriptors = self._compute_mol_descriptors(smiles)
        func_groups = self._analyze_functional_groups(smiles)
        if descriptors:
            desc_claim = (
                f"分子描述符: 分子式{descriptors['formula']}, 分子量{descriptors['mw']:.2f}, "
                f"重原子数{descriptors['num_heavy_atoms']}, 环数{descriptors['num_rings']}, "
                f"可旋转键{descriptors['num_rotatable_bonds']}, "
                f"芳香环数{descriptors['num_aromatic_rings']}, "
                f"sp3碳比例{descriptors['fraction_csp3']:.2f}, TPSA={descriptors['tpsa']:.1f}"
            )
            if func_groups:
                desc_claim += f"。检测到的官能团: {', '.join(func_groups)}"
            results.append({
                "claim": desc_claim,
                "source_url": "RDKit_descriptors",
                "published_date": None,
                "reliability": 0.95,
            })

        return results


# ── 全局单例 ──
_kb_instance: QM9KnowledgeBase | None = None


def get_knowledge_base() -> QM9KnowledgeBase:
    global _kb_instance
    if _kb_instance is None:
        _kb_instance = QM9KnowledgeBase(max_load=30000)
        _kb_instance.ensure_loaded()
    return _kb_instance


def search_knowledge(smiles: str, properties: list[str] | None = None) -> list[dict[str, Any]]:
    return get_knowledge_base().search(smiles, properties)
