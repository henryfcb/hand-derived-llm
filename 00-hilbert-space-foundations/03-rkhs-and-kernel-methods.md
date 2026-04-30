# 再生核希尔伯特空间 (RKHS)

## 1. 直觉理解

假设有一个特征映射 $\Phi: \mathcal{X} \to \mathcal{H}$，它将输入数据（如 token ID）映射到 Hilbert 空间中的向量。那么**核函数** $k(x, y) = \langle \Phi(x), \Phi(y) \rangle_{\mathcal{H}}$ 计算两个映射后的向量的内积。

RKHS 的关键性质——**再生性**——意味着：对任意函数 $f \in \mathcal{H}$，函数值可以用内积表示：
$$f(x) = \langle f, k(x, \cdot) \rangle_{\mathcal{H}}$$

这等价于说"在 Hilbert 空间中的点积值可以通过核函数再生出来"。

**对大模型的直接含义**：
- **自注意力的 $QK^T$ 是核计算**：$k(\mathbf{q}_i, \mathbf{k}_j) = \langle \mathbf{W}_Q\mathbf{x}_i, \mathbf{W}_K\mathbf{x}_j \rangle$ 定义了一个（渐近）正定核
- **Softmax 后的注意力 = 核光滑**：$\sum_j \frac{k(\mathbf{q}_i, \mathbf{k}_j)}{\sum_l k(\mathbf{q}_i, \mathbf{k}_l)} \mathbf{v}_j$ 是 Nadaraya-Watson 核回归的离散版本

## 2. 形式化定义

> **定义 (RKHS)**: 设 $\mathcal{X}$ 为非空集合。Hilbert 空间 $\mathcal{H}$ 由函数 $f: \mathcal{X} \to \mathbb{R}$ 组成，称为 **再生核 Hilbert 空间** (RKHS)，如果存在函数 $k: \mathcal{X} \times \mathcal{X} \to \mathbb{R}$（称为 **再生核**）满足：
> 1. $\forall x \in \mathcal{X}: k(x, \cdot) \in \mathcal{H}$
> 2. **再生性**: $\forall f \in \mathcal{H}, \forall x \in \mathcal{X}: f(x) = \langle f, k(x, \cdot) \rangle_{\mathcal{H}}$

## 3. RKHS 与 Attention 的深层对应

| RKHS 概念 | Attention 对应 | 数学等价 |
|-----------|---------------|---------|
| 特征映射 $\Phi(x)$ | $\mathbf{W}_K\mathbf{x}$ (Key的投影) | 输入到 Hilbert 空间的等距嵌入 |
| 核 $k(x,y)$ | $\langle \mathbf{W}_Q\mathbf{x}, \mathbf{W}_K\mathbf{y} \rangle$ | 内积核（可能非对称） |
| 核矩阵 $\mathbf{K}_{ij}$ | $\mathbf{Q}\mathbf{K}^T / \sqrt{d_k}$ | Gram 矩阵的缩放形式 |
| 核回归 $\hat{f}(x)$ | $\sum_j \alpha_j \mathbf{v}_j$ | 对 V 的加权平均 |

## 4. 核心洞察：注意力 = 条件期望的核估计

将 $(\mathbf{k}_j, \mathbf{v}_j)$ 视为训练数据的 (特征, 标签) 对，则：
$$Attention(\mathbf{q}, \{(\mathbf{k}_j, \mathbf{v}_j)\}) = \sum_{j=1}^n \frac{\exp(\langle \mathbf{q}, \mathbf{k}_j \rangle / \sqrt{d_k})}{\sum_l \exp(\langle \mathbf{q}, \mathbf{k}_l \rangle / \sqrt{d_k})} \cdot \mathbf{v}_j$$

这恰好是 **Nadaraya-Watson 核回归估计器**：用核权重对"标签"做加权平均。

## 参考文献

1. Berlinet & Thomas-Agnan, *Reproducing Kernel Hilbert Spaces in Probability and Statistics*
2. Wright & Gonzalez, *Attention is a kernel regression problem* (2021 workshop paper)
