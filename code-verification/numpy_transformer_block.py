"""纯NumPy实现Transformer块 — 无需PyTorch.

用于验证 04-transformer-full/ 中的推导。
"""

import numpy as np


class TransformerBlock:
    """单个Transformer块（Pre-Norm风格）.

    x = x + MultiHead(LayerNorm(x))
    x = x + FFN(LayerNorm(x))
    """

    def __init__(self, d_model, n_heads, d_ff, dropout=0.0):
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.d_ff = d_ff

        # QKV投影矩阵
        self.W_Q = np.random.randn(n_heads, d_model, self.d_k) * 0.02
        self.W_K = np.random.randn(n_heads, d_model, self.d_k) * 0.02
        self.W_V = np.random.randn(n_heads, d_model, self.d_k) * 0.02
        self.W_O = np.random.randn(n_heads * self.d_k, d_model) * 0.02

        # FFN权重 (2层)
        self.W_1 = np.random.randn(d_model, d_ff) * 0.02
        self.W_2 = np.random.randn(d_ff, d_model) * 0.02

        # LayerNorm参数 (pre-norm x2)
        self.ln1_gamma = np.ones(d_model)
        self.ln1_beta = np.zeros(d_model)
        self.ln2_gamma = np.ones(d_model)
        self.ln2_beta = np.zeros(d_model)

    def forward(self, x):
        """前向传播.

        Args:
            x: shape (batch, seq_len, d_model)

        Returns:
            out: shape (batch, seq_len, d_model)
        """
        # --- Sub-layer 1: Multi-Head Self-Attention ---
        residual = x
        x_norm = self._layer_norm(x, self.ln1_gamma, self.ln1_beta)
        x_attn = self._multi_head_attention(x_norm, x_norm, x_norm)
        x = residual + x_attn

        # --- Sub-layer 2: Feed-Forward ---
        residual = x
        x_norm = self._layer_norm(x, self.ln2_gamma, self.ln2_beta)
        x_ffn = self._ffn(x_norm)
        x = residual + x_ffn

        return x

    def _layer_norm(self, x, gamma, beta, eps=1e-5):
        mu = x.mean(axis=-1, keepdims=True)
        sigma2 = x.var(axis=-1, keepdims=True)
        return gamma * (x - mu) / np.sqrt(sigma2 + eps) + beta

    def _multi_head_attention(self, Q, K, V):
        batch, n = Q.shape[:2]
        heads = []
        for i in range(self.n_heads):
            Q_i = Q @ self.W_Q[i]
            K_i = K @ self.W_K[i]
            V_i = V @ self.W_V[i]
            # Scaled dot-product attention
            scores = Q_i @ K_i.transpose(0, 2, 1) / np.sqrt(self.d_k)
            scores_max = scores.max(axis=-1, keepdims=True)
            attn = np.exp(scores - scores_max)
            attn = attn / attn.sum(axis=-1, keepdims=True)
            heads.append(attn @ V_i)
        concat = np.concatenate(heads, axis=-1)
        return concat @ self.W_O

    def _ffn(self, x):
        # GELU激活的2层FFN
        hidden = x @ self.W_1
        hidden = self._gelu(hidden)
        return hidden @ self.W_2

    @staticmethod
    def _gelu(x):
        """GELU激活函数: x * Φ(x)"""
        return x * 0.5 * (1.0 + np.tanh(
            np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)
        ))


if __name__ == "__main__":
    np.random.seed(42)
    block = TransformerBlock(d_model=16, n_heads=4, d_ff=64)
    x = np.random.randn(2, 10, 16)
    out = block.forward(x)
    assert out.shape == (2, 10, 16), f"Shape mismatch: {out.shape}"
    print(f"✓ TransformerBlock forward pass: {out.shape}")
    print(f"  Output stats: mean={out.mean():.4f}, std={out.std():.4f}")
