# 习题 03: Cross-Entropy 损失的反向传播

## 目标

推导分类交叉熵损失对 logits 的梯度，并理解为什么结果如此简洁。

## 前置

- 习题 01（Softmax 梯度）
- 最大似然估计

## 推导任务

### 步骤 1: 损失函数定义

设 $\mathbf{z} \in \mathbb{R}^V$ 为 logits（词表大小 $V$），$\mathbf{y}$ 为 one-hot 标签（真实 token），$\mathbf{p} = softmax(\mathbf{z})$ 为预测概率。

$$\mathcal{L}(\mathbf{z}, \mathbf{y}) = -\sum_{k=1}^{V} y_k \log p_k$$

由于 $\mathbf{y}$ 是 one-hot，设正确类别为 $c$，则 $\mathcal{L} = -\log p_c$。

### 步骤 2: 推导梯度

推导 $\frac{\partial \mathcal{L}}{\partial \mathbf{z}}$。

提示：使用链式法则：
$$\frac{\partial \mathcal{L}}{\partial z_j} = \sum_{k=1}^{V} \frac{\partial \mathcal{L}}{\partial p_k} \cdot \frac{\partial p_k}{\partial z_j}$$

### 步骤 3: 令人惊讶的简洁结果

你应该得到：
$$\frac{\partial \mathcal{L}}{\partial \mathbf{z}} = \mathbf{p} - \mathbf{y}$$

即**梯度 = 预测概率 - 真实标签**。

### 步骤 4: 信息几何解释

为什么梯度 $\mathbf{p} - \mathbf{y}$ 如此简洁？因为 Softmax + Cross-Entropy 的组合恰好将梯度化简——这是指数族分布 + 最大似然的特有性质。在信息几何中，这意味着我们在用 Fisher 度规**自然梯度**的等距坐标系下做优化。

## 数值验证

对随机 logits 和标签，用 `numerical_gradient` 验证解析梯度。
