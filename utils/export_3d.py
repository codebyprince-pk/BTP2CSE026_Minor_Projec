from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert generated SMILES into 3D molecules and export to SDF."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/runs/samples/generated_smiles.txt"),
        help="Path to generated SMILES txt file (one SMILES per line).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/runs/samples/generated_3d.sdf"),
        help="Path to output SDF file.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("outputs/runs/metrics/3d_export_summary.json"),
        help="Path to export summary JSON.",
    )
    parser.add_argument(
        "--max-molecules",
        type=int,
        default=200,
        help="Maximum number of valid molecules to export.",
    )
    return parser.parse_args()


def load_smiles(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        if "smiles" not in df.columns:
            raise ValueError(f"CSV file must contain a 'smiles' column: {path}")
        return [str(s).strip() for s in df["smiles"].tolist() if str(s).strip()]
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line]


def build_3d_mol(smiles: str) -> Chem.Mol | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    status = AllChem.EmbedMolecule(mol, params)
    if status != 0:
        return None

    AllChem.UFFOptimizeMolecule(mol, maxIters=300)
    mol.SetProp("_Name", smiles)
    return mol


def get_3d_mol_block(smiles: str) -> str | None:
    mol = build_3d_mol(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToMolBlock(mol)
    except Exception:
        return None


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)

    smiles_list = load_smiles(args.input)
    total = len(smiles_list)

    unique_smiles = list(dict.fromkeys(smiles_list))
    writer = Chem.SDWriter(str(args.output))

    valid_count = 0
    exported_count = 0
    embed_failed = 0

    for smiles in unique_smiles:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        valid_count += 1

        mol_3d = build_3d_mol(smiles)
        if mol_3d is None:
            embed_failed += 1
            continue

        writer.write(mol_3d)
        exported_count += 1
        if exported_count >= args.max_molecules:
            break

    writer.close()

    summary = {
        "input_file": str(args.input),
        "output_sdf": str(args.output),
        "total_input_smiles": total,
        "unique_input_smiles": len(unique_smiles),
        "valid_smiles": valid_count,
        "embedded_3d": exported_count,
        "embedding_failures": embed_failed,
        "max_molecules": args.max_molecules,
    }
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
