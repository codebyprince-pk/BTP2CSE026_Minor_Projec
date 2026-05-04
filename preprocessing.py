from pathlib import Path

import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parent
RAW_CSV = ROOT / "data" / "raw" / "smiles_train.csv"
PROCESSED_CSV = ROOT / "data" / "processed" / "smiles_train_clean.csv"

df = pd.read_csv(RAW_CSV)
print("Original samples:", len(df))


def is_valid(smile: str) -> bool:
    return Chem.MolFromSmiles(smile) is not None


df = df[df["smiles"].apply(is_valid)]
print("Valid samples:", len(df))
df.to_csv(PROCESSED_CSV, index=False)
