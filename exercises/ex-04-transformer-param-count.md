# 习题 04: Transformer 参数量完整计算

## 目标

手算 GPT-2 Small 的参数量（124M），逐模块验证。

## GPT-2 Small 配置

| 参数 | 值 |
|------|-----|
| $d_{model}$ | 768 |
| $h$ (头数) | 12 |
| $d_k = d_{model}/h$ | 64 |
| $d_{ff}$ | 3072 |
| $n_{layers}$ | 12 |
| $V$ (词表) | 50257 |
| $n_{ctx}$ (上下文) | 1024 |

## 计算任务

### 1. Token Embedding

$$W_{TE} \in \mathbb{R}^{V \times d_{model}}$$
参数量: __________________

### 2. Position Embedding

$$W_{PE} \in \mathbb{R}^{n_{ctx} \times d_{model}}$$
参数量: __________________

### 3. Single Transformer Block

每块包含：

**Multi-Head Attention**:
- $W_Q, W_K, W_V$: 各 $d_{model} \times d_k$ $\times h$ 或等价于 $d_{model} \times d_{model}$
- $W_O$: $d_{model} \times d_{model}$
- 可选 bias

**FFN**:
- $W_1$: $d_{model} \times d_{ff}$
- $W_2$: $d_{ff} \times d_{model}$

**LayerNorm**: 2个，各 $2 \times d_{model}$ 参数 ($\gamma, \beta$)

每个 Block 参数量: __________________

### 4. Final LayerNorm

$$2 \times d_{model}$$ 参数

### 5. LM Head (如果没有 tie weights)

$$W_{LM} \in \mathbb{R}^{d_{model} \times V}$$

### 总计

| 模块 | 参数量 |
|------|--------|
| Token Embedding | |
| Position Embedding | |
| 12 × Transformer Block | |
| Final LayerNorm | |
| LM Head | |
| **Total** | **124M** |

## 验证

用 PyTorch 构造模型并对比 `sum(p.numel() for p in model.parameters())`。
