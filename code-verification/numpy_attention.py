"""纯NumPy实现自注意力机制 — 验证推导结果.

本文件用于验证 03-attention-mechanism/ 中的公式推导。
每一步都标注对应的公式编号，方便对照。

用法:
    python numpy_attention.py
    python -m pytest test_derivations.py
"""

import numpy as np


def scaled_dot_product_attention(Q, K, V, mask=None):
    """Scaled Dot-Product Attention.

    Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

    Args:
        Q: Query matrix, shape (batch, n_q, d_k)
        K: Key matrix,   shape (batch, n_kv, d_k)
        V: Value matrix, shape (batch, n_kv, d_v)
        mask: Optional mask, shape (n_q, n_kv), True=掩蔽

    Returns:
        output: shape (batch, n_q, d_v)
        attn_weights: shape (batch, n_q, n_kv)
    """
    d_k = Q.shape[-1]
    # 公式: scores = Q @ K^T / sqrt(d_k)
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(d_k)

    if mask is not None:
        scores = np.where(mask, -1e9, scores)

    # 公式: attn_weights = softmax(scores)  (在最后一维上)
    scores_max = scores.max(axis=-1, keepdims=True)
    scores_exp = np.exp(scores - scores_max)  # 数值稳定性
    attn_weights = scores_exp / scores_exp.sum(axis=-1, keepdims=True)

    # 公式: output = attn_weights @ V
    output = attn_weights @ V

    return output, attn_weights


def multi_head_attention(Q, K, V, W_Q, W_K, W_V, W_O, h):
    """Multi-Head Attention.

    多头 = 在各子空间独立计算注意力，然后拼接投影.

    Args:
        Q, K, V: 输入, shape (batch, n, d_model)
        W_Q, W_K, W_V: 投影矩阵, shape (h, d_model, d_k)
        W_O: 输出投影, shape (h * d_v, d_model)
        h: 头数

    Returns:
        output: shape (batch, n, d_model)
    """
    batch, n, d_model = Q.shape
    d_k = W_Q.shape[-1]
    d_v = W_V.shape[-1]

    heads = []
    for i in range(h):
        Q_i = Q @ W_Q[i]  # (batch, n, d_k)
        K_i = K @ W_K[i]
        V_i = V @ W_V[i]
        head_out, _ = scaled_dot_product_attention(Q_i, K_i, V_i)
        heads.append(head_out)

    # 公式: MultiHead = Concat(head_1, ..., head_h) @ W^O
    concat = np.concatenate(heads, axis=-1)  # (batch, n, h*d_v)
    output = concat @ W_O  # (batch, n, d_model)

    return output


def layer_norm(x, gamma, beta, eps=1e-5):
    """Layer Normalization.

    LN(x) = gamma * (x - mu) / sqrt(sigma^2 + eps) + beta

    其中 mu = mean(x), sigma^2 = var(x), 均在最后一维上计算.
    """
    mu = x.mean(axis=-1, keepdims=True)
    sigma2 = x.var(axis=-1, keepdims=True)
    x_norm = (x - mu) / np.sqrt(sigma2 + eps)
    return gamma * x_norm + beta


# ====== 快速验证 (非正式测试) ======
if __name__ == "__main__":
    np.random.seed(42)

    # --- Scaled Dot-Product Attention ---
    batch, n_q, n_kv, d_k, d_v = 2, 4, 5, 8, 8
    Q = np.random.randn(batch, n_q, d_k)
    K = np.random.randn(batch, n_kv, d_k)
    V = np.random.randn(batch, n_kv, d_v)
    out, attn = scaled_dot_product_attention(Q, K, V)

    # 验证: 输出形状正确
    assert out.shape == (batch, n_q, d_v), f"Expected {(batch, n_q, d_v)}, got {out.shape}"
    # 验证: 注意力权重和为1
    assert np.allclose(attn.sum(axis=-1), 1.0), "Attention weights must sum to 1"
    print("✓ Scaled Dot-Product Attention passed")

    # --- Multi-Head Attention ---
    d_model, h = 16, 4
    d_k_per_head = d_model // h
    Q = np.random.randn(batch, 10, d_model)
    K = np.random.randn(batch, 10, d_model)
    V = np.random.randn(batch, 10, d_model)
    W_Q = np.random.randn(h, d_model, d_k_per_head)
    W_K = np.random.randn(h, d_model, d_k_per_head)
    W_V = np.random.randn(h, d_model, d_k_per_head)
    W_O = np.random.randn(h * d_k_per_head, d_model)
    out = multi_head_attention(Q, K, V, W_Q, W_K, W_V, W_O, h)
    assert out.shape == (batch, 10, d_model)
    print("✓ Multi-Head Attention passed")

    # --- Layer Normalization ---
    x = np.random.randn(3, 5, 16)
    gamma = np.ones(16)
    beta = np.zeros(16)
    out = layer_norm(x, gamma, beta)
    # 验证: 每个样本最后一维均值≈0, 方差≈1
    assert np.allclose(out.mean(axis=-1), 0, atol=1e-6)
    assert np.allclose(out.var(axis=-1), 1, atol=1e-5)
    print("✓ Layer Normalization passed")

    print("\n所有验证通过 — 手推公式与NumPy实现一致")
