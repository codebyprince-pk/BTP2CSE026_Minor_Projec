from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainConfig:
    project_root: Path = Path(__file__).resolve().parent.parent
    train_csv: Path = project_root / "data" / "processed" / "smiles_train_clean.csv"
    val_csv: Path = project_root / "data" / "raw" / "smiles_val.csv"
    output_dir: Path = project_root / "outputs" / "runs"
    checkpoint_dir: Path = output_dir / "checkpoints"
    sample_dir: Path = output_dir / "samples"
    metrics_dir: Path = output_dir / "metrics"
    vocab_path: Path = output_dir / "vocab.json"

    max_len: int = 160
    max_samples: int | None = 50000
    batch_size: int = 64
    epochs: int = 5
    learning_rate: float = 2e-4

    diffusion_steps: int = 100
    beta_start: float = 1e-4
    beta_end: float = 2e-2

    d_model: int = 128
    ff_dim: int = 256
    num_heads: int = 4
    num_layers: int = 3
    dropout: float = 0.1

    sample_count: int = 16
    sample_batch_size: int = 64
    sample_attempts: int = 12
    sample_temperature: float = 0.9
    filter_long_sequences: bool = True
    seed: int = 42
