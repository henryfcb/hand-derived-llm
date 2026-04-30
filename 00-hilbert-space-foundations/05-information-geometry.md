# 信息几何与 KL 散度

## 1. 直觉理解

大模型的训练目标——最小化交叉熵损失——表面是优化问题，本质是**信息几何**问题：我们在统计流形（概率分布构成的空间）上寻找"最佳分布"，而 Fisher 信息矩阵是这个流形上的黎曼度规。

**一句话理解**: 训练大模型 = 在概率分布构成的弯曲空间上，沿 Fisher 信息度规做自然梯度下降。

## 2. 形式化定义

### 2.1 统计流形

> **定义**: 统计流形 $\mathcal{S} = \{p_\theta(x) : \theta \in \Theta\}$ 是由参数 $\theta$ 索引的概率分布族。在"充分正则"的条件下，$\mathcal{S}$ 是一个 Riemann 流形，其上的 Riemann 度规由 Fisher 信息矩阵给出：
> $$\mathbf{G}(\theta)_{ij} = \mathbb{E}_{x \sim p_\theta}\left[\frac{\partial \log p_\theta(x)}{\partial \theta_i} \cdot \frac{\partial \log p_\theta(x)}{\partial \theta_j}\right]$$

### 2.2 KL 散度

> **定义**: $D_{KL}(P \| Q) = \mathbb{E}_{x \sim P}\left[\log \frac{P(x)}{Q(x)}\right]$
> 性质：$D_{KL}(P \| Q) \ge 0$，$D_{KL}(P \| Q) = 0 \iff P=Q$ a.e.

**关键**: KL 散度不对称：$D_{KL}(P \| Q) \neq D_{KL}(Q \| P)$。大模型训练用的是 $D_{KL}(P_{data} \| P_{model})$（"正向KL"），这意味着模型倾向于**覆盖**真实分布的所有模式（避免遗漏高频词），但代价是可能生成一些数据中没有的内容（高 recall，低 precision）。

### 2.3 Fisher 信息矩阵 = KL 散度的 Hessian

泰勒展开 KL 散度到二阶：
$$D_{KL}(p_\theta \| p_{\theta + d\theta}) \approx \frac{1}{2} d\theta^T \mathbf{G}(\theta) d\theta$$

这意味着 Fisher 矩阵是 KL 散度在参数空间中的**局部弯曲度量**。

## 3. 与大模型的联系

### 3.1 交叉熵 = KL散度 + 常数

$$H(P_{data}, P_{model}) = H(P_{data}) + D_{KL}(P_{data} \| P_{model})$$

数据分布的熵 $H(P_{data})$ 是常数，所以**最小化交叉熵 = 最小化 KL 散度**。

### 3.2 自然梯度下降

普通梯度下降：$\theta_{t+1} = \theta_t - \eta \nabla_\theta \mathcal{L}$——这假设参数空间是平坦的。

自然梯度下降：$\theta_{t+1} = \theta_t - \eta \mathbf{G}(\theta)^{-1} \nabla_\theta \mathcal{L}$——考虑了分布空间的真实曲率。

**为什么 Adam/AdamW 效果好？** 它们的对角预处理矩阵 $\text{diag}(\sqrt{v_t})$ 可以视为 Fisher 矩阵对角近似的平方根——本质上是自然梯度的廉价近似。

### 3.3 Softmax 输出 = 概率单纯形上的点

大模型的输出经 Softmax 后是一个 $V$ 维概率向量（$V$ = 词表大小），位于 $V-1$ 维概率单纯形 $\Delta^{V-1}$ 上：
$$\Delta^{V-1} = \{\mathbf{p} \in \mathbb{R}^V : p_i \ge 0, \sum_i p_i = 1\}$$

这个单纯形的信息几何由 Fisher 度规给出：
$$\mathbf{G}(\mathbf{p})_{ij} = \frac{\delta_{ij}}{p_i} + \frac{1}{p_V} \quad (\text{对于最后一项})$$

## 4. 数值验证

```python
import numpy as np

# Fisher信息矩阵在Softmax流形上的计算
def fisher_softmax(logits):
    """给定logits，计算Categorical分布族的Fisher信息矩阵"""
    p = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
    n = len(p)
    G = np.diag(1.0 / p) + 1.0 / (1 - p.sum() + 1e-12)  # 近似
    return G

z = np.array([2.0, 1.0, 0.5, 0.3])
p = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
G = fisher_softmax(z)
print(f"概率分布: {p}")
print(f"Fisher度规的对角元 (主曲率): {np.diag(G)[:4]}")
```

## 5. 与后续章节的桥梁

- **→ 交叉熵的反向传播** (`exercises/ex-03-cross-entropy-backward.md`): 梯度 = $p_{pred} - p_{true}$ 的信息几何解释
- **→ 文本生成** (`07-hilbert-unified-view/generation-as-sampling.md`): 沿信息度规采样的几何含义
- **→ RLHF/DPO** (`06-advanced-topics/rlhf-dpo-alignment.md`): 偏好对齐本质上是约束统计流形上的分布偏移

## 参考文献

1. Amari, *Information Geometry and Its Applications* (2016)
2. Martens, *New Insights and Perspectives on the Natural Gradient Method* (2020)
