import argparse
import random

import numpy as np
import tensorflow as tf

from configs.default_config import TrainConfig
from training.dataset import (
    build_tokenizer,
    encode_smiles,
    filter_smiles_by_length,
    load_smiles,
    make_dataset,
)
from training.evaluation import evaluate_generated_smiles
from training.trainer import DiffusionTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a SMILES DDPM baseline model.")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs override.")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size override.")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit training samples.")
    parser.add_argument("--max-len", type=int, default=None, help="Sequence length limit.")
    parser.add_argument("--sample-count", type=int, default=None, help="How many molecules to sample after training.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def main() -> None:
    args = parse_args()
    cfg = TrainConfig()
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.max_samples is not None:
        cfg.max_samples = args.max_samples
    if args.max_len is not None:
        cfg.max_len = args.max_len
    if args.sample_count is not None:
        cfg.sample_count = args.sample_count

    set_seed(cfg.seed)

    print("Loading training data...")
    train_smiles = load_smiles(cfg.train_csv, limit=cfg.max_samples)
    if not train_smiles:
        raise ValueError(f"No training samples found in {cfg.train_csv}")
    print(f"Loaded {len(train_smiles)} training samples.")

    tokenizer = build_tokenizer(train_smiles)
    tokenizer.save(cfg.vocab_path)
    print(f"Vocab size: {tokenizer.vocab_size}")

    if cfg.filter_long_sequences:
        train_smiles, dropped_count = filter_smiles_by_length(train_smiles, tokenizer, max_len=cfg.max_len)
        if not train_smiles:
            raise ValueError(
                f"All training samples exceed max_len={cfg.max_len}. Increase max_len and try again."
            )
        if dropped_count:
            print(f"Dropped {dropped_count} over-length molecules to avoid truncation artifacts.")

    train_tokens = encode_smiles(train_smiles, tokenizer, max_len=cfg.max_len)
    train_ds = make_dataset(train_tokens, batch_size=cfg.batch_size, shuffle=True)

    trainer = DiffusionTrainer(cfg, tokenizer)
    trainer.train(train_ds)

    samples = trainer.sample(num_samples=cfg.sample_count)
    raw_samples = trainer.last_raw_samples or samples
    raw_sample_path = trainer.save_samples(raw_samples, filename="generated_smiles.txt")
    valid_sample_path = trainer.save_samples(samples, filename="generated_smiles_valid.txt")
    summary_path = trainer.save_sampling_summary()
    print(f"Saved {len(raw_samples)} raw generated samples to: {raw_sample_path}")
    print(f"Saved {len(samples)} valid candidate samples to: {valid_sample_path}")
    print(f"Saved sampling summary to: {summary_path}")

    eval_summary = evaluate_generated_smiles(
        generated_smiles=raw_samples,
        train_smiles=train_smiles,
        metrics_path=cfg.metrics_dir / "generation_metrics.json",
        valid_smiles_path=cfg.sample_dir / "generated_smiles_valid_metrics.txt",
    )
    print("Generation metrics:")
    for key, value in eval_summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
