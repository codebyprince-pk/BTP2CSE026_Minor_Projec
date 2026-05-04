## THIS IS MY MINI PROJECT FOR ACADEMIC.

# De Novo Drug Design via DDPM

This project focuses on de novo drug design using denoising diffusion probabilistic models (DDPM) on SMILES-based molecular data.

## Project Structure

```
configs/
data/
  raw/
  processed/
models/
training/
utils/
outputs/
  runs/
    checkpoints/
    logs/
    samples/
    metrics/
main.py
preprocessing.py
requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Data Preparation

1. Put the training CSV in `data/raw/smiles_train.csv`.
2. Clean invalid SMILES:

```bash
python preprocessing.py
```

This writes `data/processed/smiles_train_clean.csv`.

3. Convert validation TXT to CSV:

```bash
python data/convert.py
```

This reads `data/processed/smiles_dataset_val.txt` and writes `data/raw/smiles_val.csv`.

## Train Baseline DDPM

Run the first training baseline:

```bash
python main.py --epochs 2 --batch-size 32 --max-samples 10000 --sample-count 20
```

Artifacts produced:

- `outputs/runs/checkpoints/latest.weights.h5`
- `outputs/runs/metrics/train_metrics.json`
- `outputs/runs/metrics/generation_metrics.json`
- `outputs/runs/metrics/sampling_summary.json`
- `outputs/runs/samples/generated_smiles.txt`
- `outputs/runs/samples/generated_smiles_valid.txt`
- `outputs/runs/vocab.json`

`generation_metrics.json` includes:

- `validity`: valid generated / total generated
- `uniqueness`: unique valid / valid generated
- `novelty`: unique valid not in train set / unique valid

## Current Pipeline Notes

- Training canonicalizes valid SMILES before tokenization.
- Over-length molecules are filtered instead of being truncated into broken training targets.
- The tokenizer uses chemistry-aware SMILES tokens such as bracket atoms and multi-character elements.
- DDPM sampling now keeps drawing raw candidates and writes the valid unique molecules it recovers to `generated_smiles_valid.txt`.

## OUTPUT:- 
# Some Valid 3-D Generated  Molecules:- 
![alt text](<Screenshot 2026-05-04 141303.png>) ![alt text](<Screenshot 2026-05-04 141404.png>) ![alt text](<Screenshot 2026-05-04 141534.png>)