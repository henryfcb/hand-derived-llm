# 习题 05: Hilbert 核函数构造

## 目标

构造一个显式的 RKHS 核函数，并在其上实现"手算版"的核回归注意力，验证"注意力 = 核回归"的等价性。

## 前置

- `00-hilbert-space-foundations/03-rkhs-and-kernel-methods.md`
- 习题 01（Softmax 梯度）

## 推导任务

### 步骤 1: 构造高斯核

取 $\mathcal{X} = \mathbb{R}^d$，构造高斯核（RBF核）：

$$k(\mathbf{x}, \mathbf{y}) = \exp(-\gamma \|\mathbf{x} - \mathbf{y}\|^2)$$

证明 $k$ 是正定核。

提示：利用 $\exp(-\gamma\|\mathbf{x}-\mathbf{y}\|^2) = \exp(-\gamma\|\mathbf{x}\|^2)\exp(-\gamma\|\mathbf{y}\|^2)\exp(2\gamma\langle\mathbf{x},\mathbf{y}\rangle)$，然后将 $\exp(2\gamma\langle\mathbf{x},\mathbf{y}\rangle)$ 用 Taylor 展开转化为内积的无穷维特征映射。

### 步骤 2: RKHS 的 Dense 性

证明由高斯核生成的 RKHS 在 $C(\mathbb{R}^d)$ 中是稠密的（在紧集上一致收敛意义下）。

### 步骤 3: 构造核回归注意力

给定数据对 $\{(\mathbf{k}_j, \mathbf{v}_j)\}_{j=1}^n$，定义核回归估计器：

$$\hat{f}(\mathbf{q}) = \sum_{j=1}^n \frac{k(\mathbf{q}, \mathbf{k}_j)}{\sum_{l=1}^n k(\mathbf{q}, \mathbf{k}_l)} \mathbf{v}_j$$

将此与 Scaled Dot-Product Attention 对比：
$$Attention(\mathbf{q}, K, V) = \sum_{j=1}^n \frac{\exp(\langle \mathbf{q}, \mathbf{k}_j \rangle / \sqrt{d_k})}{\sum_{l=1}^n \exp(\langle \mathbf{q}, \mathbf{k}_l \rangle / \sqrt{d_k})} \mathbf{v}_j$$

### 步骤 4: 找出等价条件

在什么条件下，上面的核回归与 Scaled Dot-Product Attention **完全一致**？

答案：$\|\mathbf{k}_j\|_2$ 为常数且 $k(\mathbf{q}, \mathbf{k}) = \exp(\langle \mathbf{q}, \mathbf{k} \rangle / \sqrt{d_k})$ 时。

## 代码验证

用 Python 对一维回归问题实现两种注意力（核回归 vs 点积注意力），对比输出。
