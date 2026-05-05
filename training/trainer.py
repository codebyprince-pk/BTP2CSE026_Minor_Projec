import json
from pathlib import Path

import tensorflow as tf
from rdkit import Chem
from rdkit import RDLogger

from configs.default_config import TrainConfig
from models.diffusion_denoiser import DiffusionDenoiser
from utils.tokenizer import SmilesTokenizer


class DiffusionTrainer:
    def __init__(self, config: TrainConfig, tokenizer: SmilesTokenizer) -> None:
        RDLogger.DisableLog("rdApp.error")
        self.cfg = config
        self.tokenizer = tokenizer
        self.vocab_size = tokenizer.vocab_size
        self.seq_len = config.max_len
        self.last_raw_samples: list[str] = []
        self.last_sampling_summary: dict[str, int | float] = {}

        self.model = DiffusionDenoiser(
            seq_len=self.seq_len,
            vocab_size=self.vocab_size,
            d_model=config.d_model,
            ff_dim=config.ff_dim,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            dropout=config.dropout,
        )
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=config.learning_rate)

        self.betas = tf.linspace(config.beta_start, config.beta_end, config.diffusion_steps)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = tf.math.cumprod(self.alphas)

    def _q_sample(self, x0: tf.Tensor, t: tf.Tensor, noise: tf.Tensor) -> tf.Tensor:
        alpha_bar_t = tf.gather(self.alpha_bars, t)
        alpha_bar_t = alpha_bar_t[:, tf.newaxis, tf.newaxis]
        return tf.sqrt(alpha_bar_t) * x0 + tf.sqrt(1.0 - alpha_bar_t) * noise

    @tf.function
    def train_step(self, token_batch: tf.Tensor) -> tf.Tensor:
        x0 = tf.one_hot(token_batch, depth=self.vocab_size, dtype=tf.float32)
        bsz = tf.shape(token_batch)[0]
        t = tf.random.uniform([bsz], minval=0, maxval=self.cfg.diffusion_steps, dtype=tf.int32)
        noise = tf.random.normal(tf.shape(x0))
        x_t = self._q_sample(x0, t, noise)

        with tf.GradientTape() as tape:
            pred_noise = self.model(x_t, t, training=True)
            mask = tf.cast(tf.not_equal(token_batch, self.tokenizer.pad_id), tf.float32)
            mask = mask[:, :, tf.newaxis]
            sq_error = tf.square(noise - pred_noise)
            masked_error = tf.reduce_sum(sq_error * mask)
            normalizer = tf.maximum(tf.reduce_sum(mask) * tf.cast(self.vocab_size, tf.float32), 1.0)
            loss = masked_error / normalizer

        grads = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
        return loss

    def train(self, dataset: tf.data.Dataset) -> list[dict[str, float]]:
        metrics: list[dict[str, float]] = []
        self.cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.cfg.metrics_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, self.cfg.epochs + 1):
            loss_tracker = tf.keras.metrics.Mean()
            for step, batch in enumerate(dataset, start=1):
                loss = self.train_step(batch)
                loss_tracker.update_state(loss)
                if step % 50 == 0:
                    print(f"Epoch {epoch} Step {step} Loss {float(loss_tracker.result()):.4f}")

            epoch_loss = float(loss_tracker.result().numpy())
            print(f"Epoch {epoch} completed. Loss: {epoch_loss:.4f}")
            metrics.append({"epoch": epoch, "loss": epoch_loss})
            self._save_metrics(metrics)
            self.model.save_weights(str(self.cfg.checkpoint_dir / "latest.weights.h5"))

        return metrics

    def _save_metrics(self, metrics: list[dict[str, float]]) -> None:
        metrics_path = self.cfg.metrics_dir / "train_metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    @tf.function(reduce_retracing=True)
    def _denoise_step(self, x_t, t_batch, alpha_t, alpha_bar_t, beta_t, add_noise):
        """Single denoising step compiled as a TF graph for speed."""
        pred_noise = self.model(x_t, t_batch, training=False)
        coeff = beta_t / tf.sqrt(1.0 - alpha_bar_t)
        mean = (x_t - coeff * pred_noise) / tf.sqrt(alpha_t)
        if_noise = mean + tf.sqrt(beta_t) * tf.random.normal(tf.shape(x_t))
        return tf.cond(add_noise, lambda: if_noise, lambda: mean)

    def _reverse_diffusion(self, num_samples: int, sampling_steps: int = 20) -> tf.Tensor:
        """Accelerated reverse diffusion with step-skipping.
        
        Instead of running all `diffusion_steps` (e.g. 100), we use
        `sampling_steps` (default 20) evenly-spaced timesteps for ~5x speedup.
        """
        total_steps = self.cfg.diffusion_steps
        # Pick evenly-spaced timestep indices (always include step 0)
        if sampling_steps >= total_steps:
            timesteps = list(range(total_steps))
        else:
            step_size = total_steps / sampling_steps
            timesteps = sorted(set(
                int(round(i * step_size)) for i in range(sampling_steps)
            ))
            if 0 not in timesteps:
                timesteps = [0] + timesteps
            # Clamp to valid range
            timesteps = [min(t, total_steps - 1) for t in timesteps]

        x_t = tf.random.normal([num_samples, self.seq_len, self.vocab_size])

        for t in reversed(timesteps):
            t_batch = tf.fill([num_samples], t)
            alpha_t = tf.cast(self.alphas[t], tf.float32)
            alpha_bar_t = tf.cast(self.alpha_bars[t], tf.float32)
            beta_t = tf.cast(self.betas[t], tf.float32)
            add_noise = tf.constant(t > 0)

            x_t = self._denoise_step(x_t, t_batch, alpha_t, alpha_bar_t, beta_t, add_noise)

        return x_t

    def _decode_batch(self, x_t: tf.Tensor) -> list[str]:
        logits = x_t / self.cfg.sample_temperature
        flat_logits = tf.reshape(logits, [-1, self.vocab_size])
        sampled_ids = tf.random.categorical(flat_logits, num_samples=1)
        token_ids = tf.reshape(sampled_ids, [tf.shape(x_t)[0], self.seq_len]).numpy().tolist()
        smiles = [self.tokenizer.decode(row) for row in token_ids]
        return [smile for smile in smiles if smile]

    @staticmethod
    def _canonicalize_if_valid(smile: str) -> str | None:
        mol = Chem.MolFromSmiles(smile)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True)

    def sample(self, num_samples: int) -> list[str]:
        self.cfg.sample_dir.mkdir(parents=True, exist_ok=True)
        raw_candidates: list[str] = []
        valid_smiles: list[str] = []
        seen: set[str] = set()

        for attempt in range(1, self.cfg.sample_attempts + 1):
            batch_size = max(self.cfg.sample_batch_size, num_samples)
            decoded_smiles = self._decode_batch(self._reverse_diffusion(batch_size))
            raw_candidates.extend(decoded_smiles)

            for smile in decoded_smiles:
                canonical = self._canonicalize_if_valid(smile)
                if canonical is None or canonical in seen:
                    continue
                seen.add(canonical)
                valid_smiles.append(canonical)
                if len(valid_smiles) >= num_samples:
                    break

            if len(valid_smiles) >= num_samples:
                self.last_sampling_summary = {
                    "attempts_used": attempt,
                    "raw_candidates": len(raw_candidates),
                    "valid_unique": len(valid_smiles),
                }
                break
        else:
            self.last_sampling_summary = {
                "attempts_used": self.cfg.sample_attempts,
                "raw_candidates": len(raw_candidates),
                "valid_unique": len(valid_smiles),
            }

        self.last_raw_samples = raw_candidates
        return valid_smiles[:num_samples]

    def save_samples(self, smiles: list[str], filename: str = "generated_smiles.txt") -> Path:
        sample_path = self.cfg.sample_dir / filename
        sample_path.write_text("\n".join(smiles), encoding="utf-8")
        return sample_path

    def save_sampling_summary(self) -> Path:
        summary_path = self.cfg.metrics_dir / "sampling_summary.json"
        summary_path.write_text(json.dumps(self.last_sampling_summary, indent=2), encoding="utf-8")
        return summary_path
