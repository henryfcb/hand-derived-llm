# 习题 02: Attention QKV 完整推导

## 目标

从零开始，完整推导 Scaled Dot-Product Attention 的前向传播和反向传播。

## 前置

- 习题 01（Softmax 梯度）
- 矩阵链式法则

## 推导任务

### 步骤 1: 前向传播

设 $\mathbf{X} \in \mathbb{R}^{n \times d}$，$\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V \in \mathbb{R}^{d \times d_k}$

1. $\mathbf{Q} = \mathbf{X}\mathbf{W}_Q$, $\mathbf{K} = \mathbf{X}\mathbf{W}_K$, $\mathbf{V} = \mathbf{X}\mathbf{W}_V$
2. $\mathbf{S} = \mathbf{Q}\mathbf{K}^T / \sqrt{d_k}$  (得分矩阵, $n \times n$)
3. $\mathbf{A} = softmax(\mathbf{S})$ (逐行 softmax, $n \times n$)
4. $\mathbf{O} = \mathbf{A}\mathbf{V}$ (输出, $n \times d_k$)

### 步骤 2: 反向传播（重点）

设损失 $\mathcal{L}$ 对 $\mathbf{O}$ 的梯度为 $\frac{\partial \mathcal{L}}{\partial \mathbf{O}}$，推导：

1. $\frac{\partial \mathcal{L}}{\partial \mathbf{V}}$
2. $\frac{\partial \mathcal{L}}{\partial \mathbf{A}}$
3. $\frac{\partial \mathcal{L}}{\partial \mathbf{S}}$ (使用习题01的 Softmax Jacobian)
4. $\frac{\partial \mathcal{L}}{\partial \mathbf{Q}}, \frac{\partial \mathcal{L}}{\partial \mathbf{K}}$
5. $\frac{\partial \mathcal{L}}{\partial \mathbf{W}_Q}, \frac{\partial \mathcal{L}}{\partial \mathbf{W}_K}, \frac{\partial \mathcal{L}}{\partial \mathbf{W}_V}$

### 步骤 3: 维度检查

验证每一步的矩阵维度是否一致。

## 数值验证

用 `code-verification/test_derivations.py` 的 `verify_gradient` 函数验证每个梯度。

## 提示：$\frac{\partial \mathcal{L}}{\partial \mathbf{S}}$ 的推导

$$\frac{\partial \mathcal{L}}{\partial s_{ij}} = \sum_{k} \frac{\partial \mathcal{L}}{\partial a_{ik}} \cdot \frac{\partial a_{ik}}{\partial s_{ij}}$$

其中 $\frac{\partial a_{ik}}{\partial s_{ij}} = a_{ik}(\delta_{kj} - a_{ij})$ (来自习题01)。
