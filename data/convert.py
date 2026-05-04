from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
VAL_TXT = ROOT / "data" / "processed" / "smiles_dataset_val.txt"
VAL_CSV = ROOT / "data" / "raw" / "smiles_val.csv"

with open(VAL_TXT, "r", encoding="utf-8") as f:
    smiles = f.read().splitlines()

df = pd.DataFrame(smiles, columns=["smiles"])
df.to_csv(VAL_CSV, index=False)

print(df.head())
