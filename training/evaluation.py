import json
from pathlib import Path

from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem import QED


def evaluate_generated_smiles(
    generated_smiles: list[str],
    train_smiles: list[str],
    metrics_path: Path,
    valid_smiles_path: Path,
) -> dict[str, float | int]:
    RDLogger.DisableLog("rdApp.error")

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    valid_smiles_path.parent.mkdir(parents=True, exist_ok=True)

    total_generated = len(generated_smiles)
    valid_smiles: list[str] = []
    valid_mols = []
    for smile in generated_smiles:
        mol = Chem.MolFromSmiles(smile)
        if mol is not None:
            valid_smiles.append(smile)
            valid_mols.append(mol)

    unique_valid_smiles = []
    unique_mols = []
    seen = set()
    for s, m in zip(valid_smiles, valid_mols):
        if s not in seen:
            seen.add(s)
            unique_valid_smiles.append(s)
            unique_mols.append(m)

    train_set = set(train_smiles)
    novel_unique_smiles = [s for s in unique_valid_smiles if s not in train_set]

    valid_count = len(valid_smiles)
    unique_valid_count = len(unique_valid_smiles)
    novel_unique_count = len(novel_unique_smiles)

    validity = valid_count / total_generated if total_generated else 0.0
    uniqueness = unique_valid_count / valid_count if valid_count else 0.0
    novelty = novel_unique_count / unique_valid_count if unique_valid_count else 0.0

    avg_qed = 0.0
    avg_logp = 0.0
    avg_mw = 0.0
    if unique_mols:
        avg_qed = sum(QED.qed(m) for m in unique_mols) / len(unique_mols)
        avg_logp = sum(Descriptors.MolLogP(m) for m in unique_mols) / len(unique_mols)
        avg_mw = sum(Descriptors.MolWt(m) for m in unique_mols) / len(unique_mols)

    summary: dict[str, float | int] = {
        "total_generated": total_generated,
        "valid_count": valid_count,
        "unique_valid_count": unique_valid_count,
        "novel_unique_count": novel_unique_count,
        "validity": round(validity, 6),
        "uniqueness": round(uniqueness, 6),
        "novelty": round(novelty, 6),
        "avg_qed": round(avg_qed, 4),
        "avg_logp": round(avg_logp, 4),
        "avg_mw": round(avg_mw, 4),
    }

    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    valid_smiles_path.write_text("\n".join(unique_valid_smiles), encoding="utf-8")
    return summary
