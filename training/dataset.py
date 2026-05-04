from pathlib import Path

import pandas as pd
import tensorflow as tf
from rdkit import Chem

from utils.tokenizer import SmilesTokenizer


def canonicalize_smiles(smile: str) -> str | None:
    mol = Chem.MolFromSmiles(smile)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def load_smiles(csv_path: Path, limit: int | None = None, canonicalize: bool = True) -> list[str]:
    df = pd.read_csv(csv_path)
    raw_smiles = [str(s).strip() for s in df["smiles"].tolist() if str(s).strip()]
    if canonicalize:
        smiles = [canon for s in raw_smiles if (canon := canonicalize_smiles(s)) is not None]
    else:
        smiles = raw_smiles
    if limit is not None:
        smiles = smiles[:limit]
    return smiles


def build_tokenizer(train_smiles: list[str]) -> SmilesTokenizer:
    return SmilesTokenizer.build(train_smiles)


def filter_smiles_by_length(
    smiles_list: list[str],
    tokenizer: SmilesTokenizer,
    max_len: int,
) -> tuple[list[str], int]:
    filtered = [smile for smile in smiles_list if tokenizer.fits_max_len(smile, max_len=max_len)]
    dropped = len(smiles_list) - len(filtered)
    return filtered, dropped


def encode_smiles(smiles_list: list[str], tokenizer: SmilesTokenizer, max_len: int) -> tf.Tensor:
    encoded = [tokenizer.encode(s, max_len=max_len) for s in smiles_list]
    return tf.convert_to_tensor(encoded, dtype=tf.int32)


def make_dataset(token_tensor: tf.Tensor, batch_size: int, shuffle: bool = True) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices(token_tensor)
    if shuffle:
        ds = ds.shuffle(min(10000, int(token_tensor.shape[0])), reshuffle_each_iteration=True)
    ds = ds.batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
    return ds
