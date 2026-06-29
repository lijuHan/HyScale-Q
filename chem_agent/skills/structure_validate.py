from __future__ import annotations

import re
from typing import Any


_VALID_CHARS_RE = re.compile(r"^[A-Za-z0-9@\[\]\(\)=#$%+\-\\/\.]+$")
_BRACKET_ATOM_RE = re.compile(r"\[([A-Za-z]{1,3})[^\]]*\]")
_METAL_SET = {
    "Fe",
    "Cu",
    "Zn",
    "Ni",
    "Co",
    "Mn",
    "Cr",
    "Ag",
    "Au",
    "Pt",
    "Pd",
    "Hg",
    "Al",
    "Sn",
    "Pb",
    "Mg",
    "Ca",
    "Na",
    "K",
    "Li",
}


def _paren_balanced(s: str) -> bool:
    depth = 0
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _bracket_balanced(s: str) -> bool:
    depth = 0
    for ch in s:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _risk_flags_for_smiles(smiles: str) -> list[str]:
    flags: list[str] = []
    if not _VALID_CHARS_RE.match(smiles):
        flags.append("invalid_chars")
    if not _paren_balanced(smiles):
        flags.append("unbalanced_parentheses")
    if not _bracket_balanced(smiles):
        flags.append("unbalanced_brackets")
    if "." in smiles:
        flags.append("possible_mixture")
    if "*" in smiles:
        flags.append("possible_polymer")
    digit_counts: dict[str, int] = {}
    for ch in smiles:
        if ch.isdigit():
            digit_counts[ch] = digit_counts.get(ch, 0) + 1
    if any((c % 2) == 1 for c in digit_counts.values()):
        flags.append("unbalanced_ring_closure")

    metals: set[str] = set()
    for m in _BRACKET_ATOM_RE.finditer(smiles):
        atom = m.group(1)
        atom_norm = atom[:1].upper() + atom[1:].lower()
        if atom_norm in _METAL_SET:
            metals.add(atom_norm)
    if metals:
        flags.append("contains_metal")
    return flags


def run(input_data: dict[str, Any]) -> dict[str, Any]:
    entities = list(input_data.get("entities") or [])
    out_entities: list[dict[str, Any]] = []

    for ent in entities:
        raw = str(ent.get("raw_text") or "")
        smiles = ent.get("canonical_smiles")
        flags = list(ent.get("ambiguity_flags") or [])

        if isinstance(smiles, str) and smiles:
            flags.extend(_risk_flags_for_smiles(smiles))
            if any(f in flags for f in ("invalid_chars", "unbalanced_parentheses", "unbalanced_brackets")):
                ent_conf = float(ent.get("confidence") or 0.0)
                ent_conf = min(ent_conf, 0.75)
            else:
                ent_conf = float(ent.get("confidence") or 0.0)
        else:
            ent_conf = float(ent.get("confidence") or 0.0)

        out_entities.append(
            {
                "raw_text": raw,
                "canonical_smiles": smiles,
                "confidence": ent_conf,
                "ambiguity_flags": sorted(set(flags)),
            }
        )

    return {"entities": out_entities}
