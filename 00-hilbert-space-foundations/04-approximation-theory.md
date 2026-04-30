# 通用逼近定理

## 1. 直觉理解

为什么神经网络（特别是 Transformer 的 FFN）能逼近任何连续函数？经典答案是**通用逼近定理**（Universal Approximation Theorem）。

我们用 Hilbert 空间的视角来理解它：**任何紧算子都可以用有限秩算子一致逼近**。而神经网络的每一层恰好是一个有限秩非线性映射——单隐层 FFN 相当于用 $m$ 个基函数的线性组合逼近目标函数。

## 2. 经典定理 vs Hilbert 空间表述

### 经典形式 (Cybenko, 1989)

> **定理**: 设 $\sigma$ 为连续 S 形函数（如 sigmoid）。形式为 $F(x) = \sum_{i=1}^{N} v_i \sigma(w_i^T x + b_i)$ 的函数在 $C(I_n)$ 中稠密。

### Hilbert 空间形式 (Barron, 1993)

> **定理**: 设 $f$ 的 Fourier 变换满足 $\int \|\omega\| |\hat{f}(\omega)| d\omega \le C$（Barron 条件），则存在单隐层网络以 $O(C^2/m)$ 的速率逼近 $f$，其中 $m$ 为隐层宽度。

**关键突破**: Barron 的结果说的是**逼近速率与输入维度无关**，只取决于函数的 Fourier 衰减速度（Barron 常数 $C$）。这意味着只要函数足够平滑（频域衰减快），即使输入维度很高（如 $d_{model}=768$），用少量神经元也能逼近。

## 3. 与 Transformer FFN 的联系

Transformer 的 FFN 是**两层**的：
$$FFN(\mathbf{x}) = \mathbf{W}_2 \cdot \sigma(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$$

- 第一层: $\mathbf{W}_1 \in \mathbb{R}^{d_{ff} \times d_{model}}$ 将 $d_{model}$ 维输入映射到 $d_{ff}$ 维隐空间
- SwiGLU 变体: $FFN(\mathbf{x}) = (\mathbf{W}_1\mathbf{x} \odot \text{SiLU}(\mathbf{W}_{gate}\mathbf{x}))\mathbf{W}_2$

从 Hilbert 空间角度看：
- $\mathbf{W}_1$ 的每一行是 Hilbert 空间中的一个基函数
- $d_{ff}$ 是有限秩逼近的秩
- GPT-2 中 $d_{ff} = 4 \times d_{model} = 3072$，意味着每层用 3072 个基函数逼近残差

## 4. 数值验证

```python
import numpy as np
import matplotlib.pyplot as plt

# 用有限个ReLU神经元逼近 sin(x) 在 [0, 2π] 上
x = np.linspace(0, 2*np.pi, 1000)
y_true = np.sin(x)

for m in [4, 8, 16, 32]:
    # 随机初始化m个神经元
    np.random.seed(42)
    w = np.random.randn(m) * 2
    b = np.random.randn(m) * 3
    # 用最小二乘求解最优v
    activations = np.maximum(0, x[:, None] * w + b)
    v = np.linalg.lstsq(activations, y_true, rcond=None)[0]
    y_pred = activations @ v
    err = np.max(np.abs(y_true - y_pred))
    print(f"m={m:3d}: max error = {err:.4f}")

# 输出示例: m=32 时误差约为 0.01 — 以 1/m 的速率收敛
```

## 5. 与后续章节的桥梁

- **→ FFN的通用逼近性质** (`04-transformer-full/feedforward-universal.md`): SwiGLU 的逼近论分析
- **→ 宽度 vs 深度** (`07-hilbert-unified-view/why-deep-and-wide.md`): Barron 空间的深度/宽度权衡

## 参考文献

1. Cybenko, *Approximation by superpositions of a sigmoidal function* (1989)
2. Barron, *Universal approximation bounds for superpositions of a sigmoidal function* (1993)
3. Pinkus, *Approximation theory of the MLP model in neural networks* (1999)
