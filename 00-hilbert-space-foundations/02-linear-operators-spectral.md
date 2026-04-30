# 线性算子与谱理论

## 1. 直觉理解

在 $\mathbb{R}^n$ 中，矩阵 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 是一种**线性算子**：输入向量 $\mathbf{x}$，输出 $\mathbf{W}\mathbf{x}$。但 Hilbert 空间视角要求我们把"矩阵"推广为无穷维空间上的"线性算子"。

这对大模型有三层意义：

1. **注意力矩阵是有限秩算子**: Attention 的 $softmax(QK^T/\sqrt{d_k})$ 是 $\mathbb{R}^n$ 上的随机矩阵（每行和为1），其谱分解揭示了哪些 token 对之间的关联是"主成分"
2. **SVD = 谱定理的有限维特例**: 词嵌入矩阵 $\mathbf{E} \in \mathbb{R}^{V \times d}$ 的 SVD 分解 $\mathbf{E} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^T$ 告诉我们哪些语义方向携带最多信息
3. **多头注意力 = 谱截断**: 每个头关注矩阵的不同谱成分，$h$ 个头 = 用前 $h$ 个主成分逼近完整注意力

## 2. 形式化定义

> **定义 (线性算子)**: 设 $\mathcal{H}_1, \mathcal{H}_2$ 为 Hilbert 空间。映射 $T: \mathcal{H}_1 \to \mathcal{H}_2$ 是线性算子，如果 $T(\alpha x + \beta y) = \alpha T(x) + \beta T(y)$。

> **定义 (算子范数)**: $\|T\| = \sup_{\|x\|=1} \|T(x)\|$

> **定理 (有限维谱定理)**: $\mathbb{R}^{n \times n}$ 中的对称矩阵 $\mathbf{A}$ 可对角化：$\mathbf{A} = \mathbf{Q}\mathbf{\Lambda}\mathbf{Q}^T$，其中 $\mathbf{Q}$ 的列是标准正交特征向量，$\mathbf{\Lambda}$ 是实特征值对角矩阵。

## 3. 谱分解与 Attention 的联系

### 3.1 注意力矩阵的谱结构

注意力权重矩阵 $\mathbf{A} = softmax(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}})$ 是一个 $n \times n$ **随机矩阵**（行和为1）。

- Perron-Frobenius 定理: $\mathbf{A}$ 的最大特征值 $\lambda_1 = 1$，对应特征向量 $\mathbf{1} = (1,1,...,1)^T$
- 其余特征值 $|\lambda_i| \le 1$ 控制注意力对其他模式的敏感性

```python
import numpy as np

# 注意力矩阵的谱分解
QK = np.random.randn(5, 5) / np.sqrt(8)  # 模拟 QK^T/√d_k
A = np.exp(QK) / np.exp(QK).sum(axis=1, keepdims=True)  # softmax各行
eigvals = np.linalg.eigvals(A)
print(f"特征值: {np.sort(np.abs(eigvals))[::-1][:3]}")  # 最大≈1
```

### 3.2 SVD 与嵌入表示

```python
# 词嵌入矩阵的 SVD
E = np.random.randn(50000, 768)  # V=50000词汇, d=768维
U, S, Vt = np.linalg.svd(E, full_matrices=False)
# 前k个奇异值捕获的方差
explained_var = np.cumsum(S**2) / np.sum(S**2)
print(f"前32维捕获方差: {explained_var[31]:.2%}")
```

## 4. 与后续章节的桥梁

- **→ RKHS**: 对称正定核算子 $K$ 的谱分解 $\to$ Mercer 定理
- **→ 多头注意力**: 每个头在不同子空间上做谱截断

## 参考文献

1. Kreyszig, Chapter 4 (紧算子与谱理论)
2. Meyer, *Matrix Analysis and Applied Linear Algebra*
