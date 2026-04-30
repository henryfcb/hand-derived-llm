# 数学符号表与术语对照

## 通用数学符号

| 符号 | 含义 | 示例 |
|------|------|------|
| $\mathbb{R}$ | 实数集 | $x \in \mathbb{R}^d$ |
| $\mathbb{R}^{m \times n}$ | $m \times n$ 实矩阵空间 | $\mathbf{W} \in \mathbb{R}^{d \times d_k}$ |
| $\langle \cdot, \cdot \rangle$ | 内积 | $\langle \mathbf{u}, \mathbf{v} \rangle = \sum_i u_i v_i$ |
| $\|\cdot\|$ | 范数（默认 $L^2$） | $\|\mathbf{x}\| = \sqrt{\langle \mathbf{x}, \mathbf{x} \rangle}$ |
| $\odot$ | 逐元素乘积 (Hadamard积) | $\mathbf{a} \odot \mathbf{b}$ |
| $\otimes$ | 张量积 / 外积 | $\mathbf{u} \otimes \mathbf{v} = \mathbf{u}\mathbf{v}^T$ |
| $\sigma(\cdot)$ | Softmax 函数 | $\sigma(\mathbf{z})_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$ |

## 线性代数

| 符号 | 含义 |
|------|------|
| $\mathbf{W}^T$ | 转置 |
| $\mathbf{W}^{-1}$ | 逆矩阵 |
| $\text{tr}(\mathbf{W})$ | 迹 |
| $\det(\mathbf{W})$ | 行列式 |
| $\lambda_i(\mathbf{W})$ | 第 $i$ 个特征值 |
| $\sigma_i(\mathbf{W})$ | 第 $i$ 个奇异值 |
| $\mathbf{W} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^T$ | SVD分解 |

## Transformer 专用

| 符号 | 含义 | 维度 |
|------|------|------|
| $d_{model}$ | 模型隐藏维度 | 如 768 (GPT-2 small) |
| $d_k$ | Query/Key 维度 | $d_{model} / h$ |
| $d_v$ | Value 维度 | $d_{model} / h$ |
| $h$ | 注意力头数 | 如 12 (GPT-2 small) |
| $n$ | 序列长度 | 可变 |
| $\mathbf{Q}$ | Query 矩阵 | $\mathbb{R}^{n \times d_k}$ |
| $\mathbf{K}$ | Key 矩阵 | $\mathbb{R}^{n \times d_k}$ |
| $\mathbf{V}$ | Value 矩阵 | $\mathbb{R}^{n \times d_v}$ |
| $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V$ | Q/K/V 投影矩阵 | $\mathbb{R}^{d_{model} \times d_k}$ |
| $\mathbf{W}_O$ | 输出投影 | $\mathbb{R}^{h d_v \times d_{model}}$ |

## 希尔伯特空间视角专用

| 符号 | 含义 |
|------|------|
| $\mathcal{H}$ | Hilbert 空间 (完备内积空间) |
| $\mathcal{H}_{RKHS}$ | 再生核 Hilbert 空间 |
| $k(\cdot, \cdot)$ | 核函数：$k(x,y) = \langle \Phi(x), \Phi(y) \rangle_{\mathcal{H}}$ |
| $\Phi$ | 特征映射 $\Phi: \mathcal{X} \to \mathcal{H}$ |
| $T$ | 线性算子 |
| $T^*$ | 伴随算子 |
| $\sigma(T)$ | 算子 $T$ 的谱 |
| $K(x,y)$ | 积分核算子 (Fredholm) |

## 优化与信息几何

| 符号 | 含义 |
|------|------|
| $\mathcal{L}$ | 损失函数 |
| $\nabla_{\theta} \mathcal{L}$ | 参数梯度 |
| $\eta$ | 学习率 |
| $\mathbf{g}_t$ | 第 $t$ 步梯度 |
| $D_{KL}(P\|Q)$ | KL 散度 |
| $\mathbf{F}$ | Fisher 信息矩阵 |
| $\mathbf{G}_{ij}$ | Fisher 信息度规 (黎曼度规) |

## 希腊字母简写约定

| 字母 | 在本项目中通常表示 |
|------|------------------|
| $\theta$ | 模型参数 |
| $\mu, \sigma$ | 均值和标准差 (LayerNorm) |
| $\gamma, \beta$ | 缩放和偏移 (LayerNorm仿射参数) |
| $\epsilon$ | 数值稳定性常数 |
| $\alpha$ | 学习率 (优化) / LoRA 缩放因子 |
| $\tau$ | Temperature (采样) |
