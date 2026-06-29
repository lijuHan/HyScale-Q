from __future__ import annotations

import re
from typing import Any


_SMILES_RE = re.compile(r"(?P<smi>[A-Za-z0-9@\[\]\(\)=#$%+\-\\/\.]{3,})")
_ALPHA_WORD_RE = re.compile(r"\b(?P<w>[A-Za-z][A-Za-z0-9\-]{3,})\b")


def _looks_like_smiles(token: str) -> bool:
    if len(token) < 3:
        return False
    if any(ch.isspace() for ch in token):
        return False
    has_atom = bool(re.search(r"[BCNOPSFIKlbrcnops]", token))
    has_smiles_mark = bool(re.search(r"[\[\]\(\)=@#\\/]", token))
    has_digit = any(ch.isdigit() for ch in token)
    if has_atom and (has_smiles_mark or has_digit):
        return True
    if re.fullmatch(r"[BCNOSPFIbcnospi]{3,}", token) and any(ch.isupper() for ch in token):
        return True
    return False


def run(input_data: dict[str, Any]) -> dict[str, Any]:
    text = str(input_data.get("text") or "")
    entities: list[dict[str, Any]] = []

    candidates = [m.group("smi") for m in _SMILES_RE.finditer(text)]
    # 先过滤出候选 SMILES，再按长度排序取前 3
    smi_candidates = [c for c in candidates if _looks_like_smiles(c)]
    smi_candidates = sorted(smi_candidates, key=len, reverse=True)

    for cand in smi_candidates[:3]:
        entities.append(
            {
                "raw_text": cand,
                "canonical_smiles": cand,
                "confidence": 0.9,
                "ambiguity_flags": [],
            }
        )

    if not entities:
        words = [m.group("w") for m in _ALPHA_WORD_RE.finditer(text)]
        if words:
            entities.append(
                {
                    "raw_text": words[0],
                    "canonical_smiles": None,
                    "confidence": 0.55,
                    "ambiguity_flags": ["name_only"],
                }
            )

    global_confidence = max((e["confidence"] for e in entities), default=0.0)
    return {"entities": entities, "global_confidence": global_confidence}
