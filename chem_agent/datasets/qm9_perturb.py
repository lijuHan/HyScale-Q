"""
QM9 数据扰动脚本 —— 为测试集中的部分样本生成"复杂噪声文本"。

用途：
  1. 加载干净的 QM9 JSONL 测试集。
  2. 对指定比例（默认 30%）的样本注入噪声干扰。
  3. 输出一个包含 clean/perturbed 标签的噪声测试集，用于评测消歧能力和鲁棒性。

噪声类型（可配置）：
  - trivial_name:    在 SMILES 前插入非标准俗名/商品名
  - reagent_noise:   在 SMILES 周围插入化学试剂干扰词汇
  - bracket_drop:    删除部分括号，制造不完整结构描述
  - prefix_suffix:   在原文前后追加无关化学描述
  - mixed:           随机组合以上两种以上

用法：
  python -m chem_agent.datasets.qm9_perturb \
      --input data/qm9_2k.jsonl \
      --output data/qm9_2k_noisy.jsonl \
      --ratio 0.3 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# 噪声模板库
# ---------------------------------------------------------------------------

_TRIVIAL_NAMES: list[str] = [
    "阿司匹林",
    "布洛芬",
    "对乙酰氨基酚",
    "咖啡因",
    "尼古丁",
    "青蒿素",
    "紫杉醇",
    "多巴胺",
    "肾上腺素",
    "褪黑素",
    "维生素C",
    "四氢大麻酚",
    "二甲双胍",
    "奥美拉唑",
    "氨氯地平",
]

_REAGENT_NOISE: list[str] = [
    "溶于DMSO-d6中测定",
    "含有约5%的乙酸乙酯残留",
    "TLC显示Rf=0.45（石油醚:乙酸乙酯=3:1）",
    "HPLC纯度>98%，保留时间3.2min",
    "经硅胶柱层析纯化（200-300目）",
    "以CDCl3为溶剂，TMS为内标",
    "样品经真空干燥24h后使用",
    "MS (ESI) m/z: [M+H]+ 计算值 342.17",
    "旋光度[α]D20 = +15.3° (c 1.0, CHCl3)",
    "IR (KBr) νmax: 3420, 1725, 1600 cm⁻¹",
    "mp 156-158°C（未校正）",
    "在氩气保护下回流反应12h",
    "使用Pd/C (10% w/w) 催化氢化",
    "经Na₂SO₄干燥，减压浓缩",
    "通过制备型HPLC分离得到目标产物",
]

_INCOMPLETE_STRUCTURE: list[str] = [
    "该化合物具有...（此处结构描述不完整）...的母核结构",
    "含有未知取代基R₁的苯并杂环体系",
    "可能为顺式或反式构型，立体化学尚未确定",
    "分子中存在一个未解析的手性中心",
    "桥环体系的相对构型待确认",
    "可能存在酮-烯醇互变异构",
    "该结构为初步推测，NMR归属尚不完整",
    "X射线单晶衍射数据解析中，结构待最终确认",
]

_IRRELEVANT_PREFIXES: list[str] = [
    "根据上次实验记录，以下化合物的",
    "在合成路径B的第三步中间体中检测到",
    "客户样品编号CS-2024-0891：",
    "从天然产物提取物中分离得到的组分F3：",
    "高通量筛选命中化合物：",
    "虚拟筛选排名前50的分子：",
    "基于片段的药物设计（FBDD）优化得到的先导物：",
]

_IRRELEVANT_SUFFIXES: list[str] = [
    "该化合物已提交至化合物管理库，编号CPD-7842。",
    "初步生物活性测试显示对靶点有一定的抑制作用（IC₅₀待复测）。",
    "请注意该批次样品在室温下可能缓慢分解。",
    "建议在-20°C氮气保护下长期保存。",
    "该分子已被纳入后续SAR研究计划。",
    "相关合成路线参见实验室记录本#2024-037。",
]


# ---------------------------------------------------------------------------
# 噪声生成函数
# ---------------------------------------------------------------------------

def _extract_smiles_from_text(text: str) -> str | None:
    """从已有文本中提取 SMILES 字符串。"""
    # 寻找 "SMILES:" 或 "SMILES：" 后的内容
    import re
    m = re.search(r"SMILES[：:]\s*(\S+)", text)
    if m:
        return m.group(1)
    return None


def _apply_trivial_name(text: str, smiles: str | None) -> str:
    """在 SMILES 前插入非标准俗名。"""
    name = random.choice(_TRIVIAL_NAMES)
    if smiles and smiles in text:
        return text.replace(smiles, f'{name}（{smiles}）', 1)
    return f'化合物"{name}"的SMILES可能为{text}'


def _apply_reagent_noise(text: str, _smiles: str | None = None) -> str:
    """在文本中混入试剂干扰描述。"""
    noise = random.choice(_REAGENT_NOISE)
    pos = random.choice(["prefix", "suffix", "inline"])
    if pos == "prefix":
        return f"{noise}。{text}"
    elif pos == "suffix":
        return f"{text} {noise}。"
    else:
        # 在中间插入
        mid = len(text) // 2
        return f"{text[:mid]}（{noise}）{text[mid:]}"


def _apply_bracket_drop(text: str, smiles: str | None) -> str:
    """随机删除 SMILES 中的一个括号，制造不完整结构。"""
    if not smiles:
        return text + " " + random.choice(_INCOMPLETE_STRUCTURE)

    # 找到括号位置
    bracket_positions = [i for i, ch in enumerate(smiles) if ch in "()[]"]
    if len(bracket_positions) >= 2:
        # 删除一个开括号
        drop = random.choice([p for p in bracket_positions if smiles[p] in "(["])
        perturbed = smiles[:drop] + smiles[drop + 1 :]
        return text.replace(smiles, perturbed, 1)

    # 没有括号可删，添加不完整结构描述
    return text + " " + random.choice(_INCOMPLETE_STRUCTURE)


def _apply_prefix_suffix_noise(text: str, _smiles: str | None = None) -> str:
    """在原文前后追加无关化学描述。"""
    prefix = random.choice(_IRRELEVANT_PREFIXES)
    suffix = random.choice(_IRRELEVANT_SUFFIXES)
    return f"{prefix} {text} {suffix}"


def _apply_mixed_noise(text: str, smiles: str | None) -> str:
    """随机组合两种以上噪声类型。"""
    noise_funcs = [
        lambda t, s: _apply_trivial_name(t, s),
        lambda t, s: _apply_reagent_noise(t),
        lambda t, s: _apply_bracket_drop(t, s),
        lambda t, s: _apply_prefix_suffix_noise(t),
    ]
    # 随机选 2-3 种噪声组合
    n = random.randint(2, 3)
    chosen = random.sample(noise_funcs, n)
    result = text
    for fn in chosen:
        result = fn(result, smiles)
    return result


# ---------------------------------------------------------------------------
# 主导出函数
# ---------------------------------------------------------------------------

_NOISE_TYPES = {
    "trivial_name": _apply_trivial_name,
    "reagent_noise": _apply_reagent_noise,
    "bracket_drop": _apply_bracket_drop,
    "prefix_suffix": _apply_prefix_suffix_noise,
    "mixed": _apply_mixed_noise,
}


def perturb_dataset(
    items: list[dict[str, Any]],
    ratio: float = 0.3,
    noise_types: list[str] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    对数据集进行噪声扰动。

    Args:
        items: 原始 JSONL 数据，每项含 text, expected_smiles, expected_route, properties。
        ratio: 被扰动的样本比例。
        noise_types: 启用的噪声类型列表；默认使用全部类型。
        seed: 随机种子。

    Returns:
        扰动后的 items 列表，每项新增 is_perturbed, perturbation_type, original_text 字段。
    """
    rng = random.Random(seed)
    if noise_types is None:
        noise_types = list(_NOISE_TYPES.keys())

    valid_types = [t for t in noise_types if t in _NOISE_TYPES]
    if not valid_types:
        raise ValueError(f"无效的噪声类型：{noise_types}。有效值：{list(_NOISE_TYPES.keys())}")

    n_perturb = max(1, int(len(items) * ratio))
    perturb_indices = set(rng.sample(range(len(items)), n_perturb))

    result: list[dict[str, Any]] = []
    for i, item in enumerate(items):
        new_item = dict(item)
        if i in perturb_indices:
            original_text = str(item.get("text", ""))
            smiles = _extract_smiles_from_text(original_text) or str(
                item.get("expected_smiles", "")
            )
            ptype = rng.choice(valid_types)
            noise_fn = _NOISE_TYPES[ptype]
            perturbed_text = noise_fn(original_text, smiles or None)

            new_item["original_text"] = original_text
            new_item["text"] = perturbed_text
            new_item["is_perturbed"] = True
            new_item["perturbation_type"] = ptype
        else:
            new_item["is_perturbed"] = False
            new_item["perturbation_type"] = None
            new_item["original_text"] = new_item.get("text", "")
        result.append(new_item)
    return result


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        items.append(json.loads(line))
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QM9 数据扰动工具")
    parser.add_argument("--input", type=str, required=True, help="输入 JSONL 路径")
    parser.add_argument("--output", type=str, required=True, help="输出 JSONL 路径")
    parser.add_argument("--ratio", type=float, default=0.3, help="扰动比例 (默认 0.3)")
    parser.add_argument("--noise_types", type=str, default=None,
                        help="逗号分隔的噪声类型 (trivial_name,reagent_noise,bracket_drop,prefix_suffix,mixed)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args(argv)

    in_path = Path(args.input)
    if not in_path.exists():
        raise SystemExit(f"输入文件不存在: {in_path}")

    items = _load_jsonl(in_path)
    print(f"加载 {len(items)} 条样本")

    noise_types = None
    if args.noise_types:
        noise_types = [t.strip() for t in args.noise_types.split(",") if t.strip()]

    perturbed = perturb_dataset(items, ratio=args.ratio, noise_types=noise_types, seed=args.seed)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for item in perturbed:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    n_perturbed = sum(1 for it in perturbed if it.get("is_perturbed"))
    print(f"扰动完成：{n_perturbed}/{len(perturbed)} ({n_perturbed/len(perturbed)*100:.1f}%) 样本已添加噪声")
    print(f"输出文件：{out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
