import tensorflow as tf
from keras import layers


class TransformerBlock(layers.Layer):
    def __init__(self, d_model: int, num_heads: int, ff_dim: int, dropout: float) -> None:
        super().__init__()
        self.attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model)
        self.ffn = tf.keras.Sequential(
            [
                layers.Dense(ff_dim, activation="gelu"),
                layers.Dropout(dropout),
                layers.Dense(d_model),
            ]
        )
        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
        self.drop1 = layers.Dropout(dropout)
        self.drop2 = layers.Dropout(dropout)

    def call(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
        attn_out = self.attn(x, x, training=training)
        x = self.norm1(x + self.drop1(attn_out, training=training))
        ffn_out = self.ffn(x, training=training)
        x = self.norm2(x + self.drop2(ffn_out, training=training))
        return x


class DiffusionDenoiser(tf.keras.Model):
    def __init__(
        self,
        seq_len: int,
        vocab_size: int,
        d_model: int,
        ff_dim: int,
        num_heads: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.input_proj = layers.Dense(d_model)
        self.pos_emb = layers.Embedding(input_dim=seq_len, output_dim=d_model)
        self.time_mlp = tf.keras.Sequential(
            [
                layers.Dense(d_model, activation="gelu"),
                layers.Dense(d_model),
            ]
        )
        self.blocks = [TransformerBlock(d_model, num_heads, ff_dim, dropout) for _ in range(num_layers)]
        self.norm = layers.LayerNormalization()
        self.out_proj = layers.Dense(vocab_size)

    def call(self, x_t: tf.Tensor, t: tf.Tensor, training: bool = False) -> tf.Tensor:
        bsz = tf.shape(x_t)[0]
        positions = tf.range(self.seq_len)[tf.newaxis, :]

        x = self.input_proj(x_t)
        x = x + self.pos_emb(positions)

        t = tf.cast(tf.reshape(t, [bsz, 1]), tf.float32)
        t_embed = self.time_mlp(t)[:, tf.newaxis, :]
        x = x + t_embed

        for block in self.blocks:
            x = block(x, training=training)

        x = self.norm(x)
        return self.out_proj(x)
