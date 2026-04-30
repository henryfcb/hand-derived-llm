# 习题 01: Softmax 函数的梯度完整推导

## 目标

手推 Softmax 函数的 Jacobian 矩阵，并用 NumPy 数值验证。

## 前置

- 多变量微积分的链式法则
- Softmax 定义：$\sigma(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^{n} e^{z_j}}$

## 推导任务

### 步骤 1: 分情况推导

设 $\mathbf{s} = \sigma(\mathbf{z})$，求 $\frac{\partial s_i}{\partial z_j}$，注意区分 $i=j$ 和 $i \neq j$ 两种情况。

提示：使用商的求导法则。

### 步骤 2: 写成矩阵形式

用 Kronecker delta $\delta_{ij}$ 将两种情况统一：
$$\frac{\partial s_i}{\partial z_j} = s_i(\delta_{ij} - s_j)$$

验证：当 $i=j$ 时得到 $\frac{\partial s_i}{\partial z_i} = s_i(1 - s_i)$，当 $i \neq j$ 时得到 $\frac{\partial s_i}{\partial z_j} = -s_i s_j$。

### 步骤 3: 数值验证

用中心差分法验证你的解析导数：
$$\frac{\partial s_i}{\partial z_j} \approx \frac{s_i(\mathbf{z} + h\mathbf{e}_j) - s_i(\mathbf{z} - h\mathbf{e}_j)}{2h}$$

取 $h = 10^{-6}$，$\mathbf{z} = [2, 1, 0, -1]$，验证 Jacobian 矩阵的每一行。

## 参考答案

<details>
<summary>点击展开推导过程</summary>

### 推导：情况 $i = j$

$$\frac{\partial s_i}{\partial z_i} = \frac{\partial}{\partial z_i}\left(\frac{e^{z_i}}{\sum_k e^{z_k}}\right)$$

使用商法则 $\frac{d}{dx}\frac{u}{v} = \frac{u'v - uv'}{v^2}$：

$$= \frac{e^{z_i} \cdot \sum_k e^{z_k} - e^{z_i} \cdot e^{z_i}}{(\sum_k e^{z_k})^2}$$

$$= \frac{e^{z_i}}{\sum_k e^{z_k}} \cdot \frac{\sum_k e^{z_k}}{\sum_k e^{z_k}} - \frac{e^{z_i}}{\sum_k e^{z_k}} \cdot \frac{e^{z_i}}{\sum_k e^{z_k}}$$

$$= s_i \cdot 1 - s_i \cdot s_i = s_i(1 - s_i)$$

### 推导：情况 $i \neq j$

$$\frac{\partial s_i}{\partial z_j} = \frac{\partial}{\partial z_j}\left(\frac{e^{z_i}}{\sum_k e^{z_k}}\right)$$

$e^{z_i}$ 不依赖于 $z_j$，只分母含 $z_j$：

$$= e^{z_i} \cdot \left(-\frac{e^{z_j}}{(\sum_k e^{z_k})^2}\right)$$

$$= -\frac{e^{z_i}}{\sum_k e^{z_k}} \cdot \frac{e^{z_j}}{\sum_k e^{z_k}} = -s_i s_j$$

</details>

## 希尔伯特空间视角

Softmax 的 Jacobian $\mathbf{J}_{ij} = s_i(\delta_{ij} - s_j)$ 具有对称结构：
$$\mathbf{J} = \text{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^T$$

注意到 $\mathbf{J}$ 的零空间包含全1向量（$\mathbf{J}\mathbf{1} = 0$），因为概率分布的和恒为1。这意味着 **Softmax 将 $\mathbb{R}^n$ 投影到了 $(n-1)$ 维的概率单纯形上**——一个嵌入 $\mathbb{R}^n$ 中的 Riemann 流形。在这个流形上，Fisher 信息度规恰好由 $\mathbf{J}$ 给出。
