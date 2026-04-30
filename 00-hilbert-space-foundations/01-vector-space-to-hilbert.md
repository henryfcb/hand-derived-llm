# 从向量空间到希尔伯特空间

## 1. 直觉理解

数学中最自然的空间是 $\mathbb{R}^n$——我们熟悉的三维空间推广到 $n$ 维。但深度学习中的"空间"远比 $\mathbb{R}^n$ 丰富：词嵌入空间不是简单的 $\mathbb{R}^{768}$，它带有**内积结构**——两个词的语义相似度就是它们嵌入向量的余弦相似度，即单位球面上的内积；注意力机制的 $QK^T$ 本质上是在做核函数计算 $k(\mathbf{q}_i, \mathbf{k}_j) = \langle \mathbf{W}_Q\mathbf{x}_i, \mathbf{W}_K\mathbf{x}_j \rangle$；Softmax 将内积映射为概率分布——从"相似度打分"到"加权投票"。这些结构能否统一描述？能——**希尔伯特空间**（完备的内积空间）就是答案。本节目标：从 $\mathbb{R}^n$ 出发，一步步加上"内积""度量""完备性"等结构，最终到达希尔伯特空间。

## 2. 形式化定义

### 2.1 向量空间 (Vector Space)

> **定义 1（向量空间）**：集合 $V$ 是一个 **实向量空间**，如果定义了加法 $+ : V \times V \to V$ 和标量乘法 $\cdot : \mathbb{R} \times V \to V$，满足以下 8 条公理：
> 1. 加法交换律：$u + v = v + u$
> 2. 加法结合律：$(u + v) + w = u + (v + w)$
> 3. 零元存在：$\exists \mathbf{0} \in V,\; \forall v \in V: v + \mathbf{0} = v$
> 4. 负元存在：$\forall v \in V,\; \exists (-v) \in V:\; v + (-v) = \mathbf{0}$
> 5. 数乘对加法的分配律：$\alpha(u + v) = \alpha u + \alpha v$
> 6. 数乘对标量加法的分配律：$(\alpha + \beta)v = \alpha v + \beta v$
> 7. 数乘结合律：$\alpha(\beta v) = (\alpha\beta)v$
> 8. 单位元：$1 \cdot v = v$

**关键**：$\mathbb{R}^n$ 是有限维向量空间的典范，但向量空间不限于 $\mathbb{R}^n$。函数空间 $C[0,1]$（$[0,1]$ 上的连续函数全体）也是向量空间——你可以把两个函数相加，也可以对函数做标量乘法。向量空间只保证了"线性组合封闭"，还没有"长度"和"角度"的概念。

**在大模型中的实例——参数空间是向量空间**：GPT-2 Small 的全部参数 $\boldsymbol{\theta} \in \mathbb{R}^{124\times 10^6}$ 构成一个巨大的向量空间。梯度下降的每一步更新 $\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \nabla_\theta \mathcal{L}$ 正是这个空间中的向量加法和标量乘法——梯度 $\nabla_\theta \mathcal{L}$ 是一个方向向量，学习率 $\eta$ 是标量，新参数 = 旧参数 + (标量 × 方向)。反向传播的本质就是在这个参数向量空间中寻找最优点的过程。

```python
# 向量空间的基本运算（NumPy 验证）
import numpy as np

u, v = np.array([1, 2, 3]), np.array([4, 5, 6])
w = u + v          # [5, 7, 9] — 封闭性 ✓
alpha = 3.0
w = alpha * u      # [3, 6, 9] — 封闭性 ✓
```

### 2.2 内积空间 (Inner Product Space)

> **定义 2（内积）**：在向量空间 $V$ 上定义 **内积** $\langle \cdot, \cdot \rangle : V \times V \to \mathbb{R}$，满足：
> 1. **对称性**：$\langle u, v \rangle = \langle v, u \rangle$
> 2. **第一变量线性性**：$\langle \alpha u + \beta w, v \rangle = \alpha\langle u, v \rangle + \beta\langle w, v \rangle$
> 3. **正定性**：$\langle v, v \rangle \ge 0$，且 $\langle v, v \rangle = 0 \iff v = \mathbf{0}$

有了内积，就可以定义**长度**和**角度**：

> **定义 2b（内积诱导范数）**：
> $$\|v\| := \sqrt{\langle v, v \rangle}$$

> **定义 2c（范数诱导度量）**：
> $$d(u, v) := \|u - v\|$$

有了长度和角度，就有余弦相似度：

$$\cos\theta = \frac{\langle u, v \rangle}{\|u\|\|v\|}, \quad (\|u\|, \|v\| \neq 0)$$

**与大模型的直接联系**：词嵌入空间中，$\cos(\mathbf{e}_{king} - \mathbf{e}_{man} + \mathbf{e}_{woman}, \mathbf{e}_{queen})$ 对应经典的词类比。这里的内积结构使"语义方向"变得可计算。

**更多架构实例——内积在大模型中无处不在**：

| 大模型组件 | 内积的具体形式 | 维度 |
|---|---|---|
| **Attention Score** | $\langle \mathbf{W}_Q\mathbf{x}_i,\, \mathbf{W}_K\mathbf{x}_j \rangle$ | $\mathbb{R}^{d_k}$ 中的内积 |
| **Gram 矩阵** $\mathbf{Q}\mathbf{K}^T$ | 所有 Query-Key 对的内积组成的矩阵 | $(n \times n)$，每项是一个内积 |
| **权重衰减 (L2 正则)** $\lambda\|\boldsymbol{\theta}\|^2$ | 参数向量自身的内积 $\langle \boldsymbol{\theta}, \boldsymbol{\theta} \rangle$ | 惩罚大范数参数 |
| **余弦相似度注意力** | $\frac{\langle \mathbf{q}, \mathbf{k} \rangle}{\|\mathbf{q}\|\|\mathbf{k}\|}$ | 单位球面上的内积（§3.1 保证分母有意义） |
| **FFN 的门控机制** (SwiGLU) | $\langle \mathbf{W}_1\mathbf{x},\; \mathbf{W}_{gate}\mathbf{x} \rangle_{elementwise}$ | 逐元素"内积"（Hadamard 积） |

```python
# 标准内积 = 语义相似度的基础
u = np.array([0.5, 0.8, 0.3])
v = np.array([0.4, 0.9, 0.2])
inner = np.dot(u, v)                              # 0.5*0.4 + 0.8*0.9 + 0.3*0.2 = 0.98
cosine_sim = inner / (np.linalg.norm(u) * np.linalg.norm(v))
# cosine_sim ≈ 0.998 — u和v夹角极小，语义相近
```

### 2.3 希尔伯特空间 (Hilbert Space)

内积空间还缺什么？**完备性**——Cauchy 序列必须收敛到空间内的点。$\mathbb{R}^n$ 是完备的（大家都默认假设），但函数空间 $C[0,1]$ 在内积 $\langle f,g \rangle = \int_0^1 f(x)g(x)\,\mathrm{d}x$ 下不完备。

> **定义 3a（Cauchy 序列）**：序列 $(x_n)_{n=1}^\infty \subset V$ 是 **Cauchy 序列**，如果：
> $$\forall \varepsilon > 0,\; \exists N \in \mathbb{N},\; \text{s.t. } \forall m,n \ge N:\; d(x_m, x_n) < \varepsilon$$
> 直观理解：序列的"尾部"各项互相之间可以任意接近。

> **定义 3b（Hilbert 空间）**：一个内积空间是 **Hilbert 空间**，如果它关于内积诱导的范数是 **完备** 的（所有 Cauchy 序列收敛到空间内一点）。

**为什么这对大模型重要？**
- 有限维内积空间自动完备 → $\mathbb{R}^d$ 中的嵌入向量天然生活在 Hilbert 空间
- 无穷维 Hilbert 空间是极限视角：当 $d \to \infty$ 时，有限维嵌入"趋近"于无穷维表示
- 再生核 Hilbert 空间（RKHS）是连接"有限维注意力"和"无穷维核方法"的桥梁

**架构视角——完备性保障了什么？**

在 GPT-2 的 $d_{model}=768$ 维嵌入空间中，任何有界的参数更新序列（如 Adam 优化器产生的 $\{\boldsymbol{\theta}_t\}_{t=0}^T$）都是 $\mathbb{R}^{124M}$ 中的序列。由完备性定理（§3.4），如果这个序列是 Cauchy 的（即相邻步的参数变化 $\|\boldsymbol{\theta}_{t+1} - \boldsymbol{\theta}_t\| \to 0$），它必然收敛到某个 $\boldsymbol{\theta}^* \in \mathbb{R}^{124M}$。这就是训练收敛的数学基础——优化算法产生的参数序列不会"跑到空间外面去"。

## 3. 逐步推导

本节从内积的三条公理出发，逐步推导出 Cauchy-Schwarz 不等式、三角不等式、完备性和正交投影定理。每一步都标注逻辑依据。

---

### 3.1 引理：Cauchy-Schwarz 不等式的完整证明

**目标**：证明对任意 $u, v \in V$，有 $|\langle u, v \rangle| \le \|u\|\|v\|$。

**出发点**：仅使用内积的三条公理（对称性、线性性、正定性）。

**核心技巧**：构造关于实参数 $t$ 的非负二次函数。

**Step 1** — 构造辅助函数并利用双线性展开：

取任意 $u, v \in V$，考虑

$$p(t) = \langle u + tv,\; u + tv \rangle$$

由正定性公理（公理 3），$p(t) \ge 0$ 对所有 $t \in \mathbb{R}$ 成立。

将 $p(t)$ 按 $t$ 的幂展开。利用第一变量线性性（公理 2）：

$$\begin{aligned}
p(t) &= \langle u,\; u+tv\rangle + t\langle v,\; u+tv\rangle \\
&= \langle u,u\rangle + t\langle u,v\rangle + t\langle v,u\rangle + t^2\langle v,v\rangle
\end{aligned}$$

再应用对称性（公理 1）：$\langle v,u\rangle = \langle u,v\rangle$，得

$$p(t) = \|u\|^2 + 2t\langle u,v\rangle + t^2\|v\|^2 \tag{3.1.1}$$

**Step 2** — 利用判别式条件：

$p(t) \ge 0$ 对所有实数 $t$ 成立 ⇒ 关于 $t$ 的二次多项式至多有一个实根（或无实根）⇒ 判别式 $\Delta \le 0$。

计算判别式：

$$\Delta = \bigl(2\langle u,v\rangle\bigr)^2 - 4\|u\|^2\|v\|^2 \le 0$$

**Step 3** — 整理得 Cauchy-Schwarz 不等式：

$$4\langle u,v\rangle^2 \le 4\|u\|^2\|v\|^2 \;\Longrightarrow\; |\langle u,v\rangle| \le \|u\|\|v\| \tag{3.1.2}$$

**等号成立条件**：当 $v \neq \mathbf{0}$ 时，$|\langle u,v\rangle| = \|u\|\|v\|$ 当且仅当 $u = \lambda v$ 对某个 $\lambda \in \mathbb{R}$。（由 $\Delta = 0$ 时二次方程有重根推出：存在 $t_0$ 使 $p(t_0) = 0$，即 $\|u + t_0 v\|^2 = 0$，由正定性得 $u + t_0 v = \mathbf{0}$。）

**物理意义**：两个向量的内积（投影长度）永远不可能超过它们各自长度的乘积。当且仅当两向量共线时等号成立——这是"相似度的理论上界"。在大模型中，这保证了余弦相似度始终落在 $[-1, 1]$ 区间内，使得 softmax 归一化后的注意力权重始终是良定义的概率分布。

**架构体现——梯度裁剪的数学基础**：

训练大模型时常用的**梯度裁剪**（Gradient Clipping）操作——当 $\|\nabla_\theta \mathcal{L}\| > c$ 时将梯度缩放到 $\|\nabla_\theta \mathcal{L}\| = c$——其合理性直接来自 Cauchy-Schwarz 不等式：

参数更新量 $\Delta\boldsymbol{\theta} = -\eta \nabla_\theta \mathcal{L}$ 的"大小"（即可能改变模型行为的程度）受 $\|\nabla_\theta \mathcal{L}\|$ 控制。CS 告诉我们，梯度在任意方向上的分量（即沿某个参数子空间的"有效步长"）都不会超过梯度范数本身。裁剪梯度范数等价于限制了**所有方向上的最大同步更新幅度**，这是防止训练爆炸的数学上最干净的方式。

具体地，设 $\mathbf{u} = \nabla_\theta \mathcal{L}$，$\mathbf{v}$ 为任意单位方向向量，则：
$$|\langle \mathbf{u}, \mathbf{v} \rangle| \le \|\mathbf{u}\| \cdot \underbrace{\|\mathbf{v}\|}_{=1} = \|\mathbf{u}\|$$
裁剪 $\|\mathbf{u}\| \le c$ 即保证所有方向的更新分量都不超过 $c$。

---

### 3.2 推论：三角不等式

**目标**：证明 $\|u+v\| \le \|u\| + \|v\|$。

**出发点**：Cauchy-Schwarz 不等式 (3.1.2) + 范数定义 $\|x\| = \sqrt{\langle x,x\rangle}$。

**Step 1** — 展开 $\|u+v\|^2$：

$$\begin{aligned}
\|u+v\|^2 &= \langle u+v,\; u+v\rangle \\
&= \langle u,u\rangle + \langle u,v\rangle + \langle v,u\rangle + \langle v,v\rangle \qquad \text{（双线性展开）} \\
&= \|u\|^2 + 2\langle u,v\rangle + \|v\|^2 \qquad \text{（对称性）} \tag{3.2.1}
\end{aligned}$$

**Step 2** — 应用 Cauchy-Schwarz 放缩中间项：

$$\begin{aligned}
\|u+v\|^2 &= \|u\|^2 + 2\langle u,v\rangle + \|v\|^2 \\
&\le \|u\|^2 + 2|\langle u,v\rangle| + \|v\|^2 \qquad \text{（去掉符号不影响：右边非负）} \\
&\le \|u\|^2 + 2\|u\|\|v\| + \|v\|^2 \qquad \text{（Cauchy-Schwarz (3.1.2)）} \\
&= \bigl(\|u\| + \|v\|\bigr)^2 \tag{3.2.2}
\end{aligned}$$

**Step 3** — 两边开平方根（两边均非负，保序）：

$$\|u+v\| \le \|u\| + \|v\| \tag{3.2.3}$$

**物理意义**：Hilbert 空间中"三角形两边之和大于第三边"。在词嵌入空间中，这意味着从词 A 到词 B 的"语义距离"不会超过经过词 C 的折线距离——这是注意力机制中多跳推理距离衰减的数学基础。

**架构体现——残差连接与范数控制**：

Transformer 中每一层的核心操作是：
$$\mathbf{x}_{\ell+1} = \mathbf{x}_\ell + \mathrm{SubLayer}(\mathbf{x}_\ell)$$

由三角不等式：
$$\|\mathbf{x}_{\ell+1}\| = \|\mathbf{x}_\ell + \mathrm{SubLayer}(\mathbf{x}_\ell)\| \le \|\mathbf{x}_\ell\| + \|\mathrm{SubLayer}(\mathbf{x}_\ell)\|$$

这意味着残差连接保证了**输出范数被输入范数和子层输出范数之和所控制**。如果子层（Attention 或 FFN）的输出有界（通过 LayerNorm 保证 $\|\mathrm{LN}(\mathbf{x})\| \approx \sqrt{d}$），则深层网络的激活值不会指数爆炸。这就是为什么 Transformer 可以堆叠 96 层（GPT-3 175B 用了 96 层）而训练稳定的数学原因之一——三角不等式 + LayerNorm 的范数约束构成了一个"范数安全网"。

---

### 3.3 度量空间结构与 Cauchy 序列

**出发点**：内积诱导范数 $\|x\| = \sqrt{\langle x,x\rangle}$，范数诱导度量 $d(x,y) = \|x-y\|$（定义 2c）。

**Step 1** — 验证 $d$ 满足度量三公理：

| 公理 | 验证 | 依据 |
|------|------|------|
| 正定性 | $d(x,y) = \|x-y\| \ge 0$，等号当且仅当 $x=y$ | 内积正定性 |
| 对称性 | $d(x,y) = \|x-y\| = \|-(y-x)\| = \|y-x\| = d(y,x)$ | 范数的正齐次性 |
| 三角不等式 | $d(x,z) = \|x-z\| = \|x-y+y-z\| \le \|x-y\|+\|y-z\| = d(x,y)+d(y,z)$ | (3.2.3) |

因此 $(V, d)$ 是一个**度量空间**——我们可以谈论"收敛"和"距离"了。

**Step 2** — Cauchy 序列 vs 收敛序列的关键区分：

- **收敛**：$\exists x^* \in V$ 使得 $d(x_n, x^*) \to 0$（要求极限点**在空间内**）
- **Cauchy**：序列内部各项互相越来越近（**不涉及极限点是否在空间内**）
- 在完备空间中二者等价；在不完备空间中，Cauchy 不保证收敛

**Step 3** — 具体例子：$\mathbb{R}^2$ 中的 Cauchy 序列

构造序列（详见 §4 例 2 的完整数值表）：

$$\mathbf{x}_n = \left(1 + \frac{1}{2^n},\; 2 - \frac{1}{3^n}\right), \quad n = 1, 2, 3, \ldots$$

随着 $n$ 增大，$\mathbf{x}_n$ 的两项分别趋近于 $1$ 和 $2$。对任意 $\varepsilon > 0$，只要 $n$ 足够大，$\|\mathbf{x}_n - \mathbf{x}_m\|$ 就可以小于 $\varepsilon$。极限点 $\mathbf{x}^* = (1, 2) \in \mathbb{R}^2$——在空间内部，所以这个序列不仅 Cauchy，而且**收敛**。

**物理意义**：Cauchy 序列捕捉的是"序列自身趋于稳定"这一性质，与外部参照点无关。完备性保证这种"自身稳定"必然意味着"有地方可落"。

---

### 3.4 完备性论证

#### 定理：有限维内积空间自动完备

**证明思路**（给出关键步骤链，不跳过推理环节）：

**Step A — 归约到 $\mathbb{R}^n$**：

任何 $n$ 维实内积空间都**等距同构**于标准欧氏空间 $(\mathbb{R}^n, \langle \cdot,\cdot \rangle_{std})$。取标准正交基 $\{e_1, \ldots, e_n\}$（由 Gram-Schmidt 过程构造），定义映射：

$$\phi: V \to \mathbb{R}^n, \quad \phi\Bigl(\sum_{i=1}^n a_i e_i\Bigr) = (a_1, \ldots, a_n)$$

可验证 $\phi$ 保内积：$\langle u, v\rangle_V = \langle \phi(u), \phi(v)\rangle_{std}$。因此只需证明 $\mathbb{R}^n$ 完备即可。

**Step B — $\mathbb{R}^n$ 中 Cauchy 序列必有界**：

设 $(x^{(k)})_{k=1}^\infty$ 是 $\mathbb{R}^n$ 中的 Cauchy 序列。取 $\varepsilon = 1$，由 Cauchy 定义，$\exists N$ 使 $k, l \ge N$ 时 $\|x^{(k)} - x^{(l)}\| < 1$。特别地，对所有 $k \ge N$：

$$\|x^{(k)}\| \le \|x^{(N)}\| + \|x^{(k)} - x^{(N)}\| < \|x^{(N)}\| + 1$$

前 $N-1$ 项取最大范数，即得全局界 $M = \max\{\|x^{(1)}\|, \ldots, \|x^{(N-1)}\|, \|x^{(N)}\|+1\}$。

**Step C — Bolzano-Weierstrass 定理**：

$\mathbb{R}^n$ 中有界序列必有收敛子序列。这是 $\mathbb{R}^n$ 的基本性质（可通过逐分量应用 $\mathbb{R}$ 的 Bolzano-Weierstrass + 对角线法证明）。故存在子序列 $(x^{(k_j)})$ 和极限点 $x^* \in \mathbb{R}^n$ 使得 $x^{(k_j)} \to x^*$。

**Step D — Cauchy + 子序列收敛 ⇒ 全序列收敛**：

对任意 $\varepsilon > 0$：
- 由子序列收敛，$\exists J$ 使 $j \ge J$ 时 $\|x^{(k_j)} - x^*\| < \varepsilon/2$
- 由 Cauchy 性质，$\exists N$ 使 $m, n \ge N$ 时 $\|x^{(m)} - x^{(n)}\| < \varepsilon/2$

令 $K = k_J$（第 $J$ 个子序列项的下标）。则对任意 $k \ge K$：

$$\|x^{(k)} - x^*\| \le \underbrace{\|x^{(k)} - x^{(K)}\|}_{<\varepsilon/2} + \underbrace{\|x^{(K)} - x^*\|}_{<\varepsilon/2} < \varepsilon$$

故 $x^{(k)} \to x^*$，$\mathbb{R}^n$ 完备。∎

#### 反例：$C[0,1]$ 在 $L^2$ 内积下不完备

构造连续函数序列 $(f_n)$ 逼近一个**不连续**的阶梯函数：

$$f_n(x) = \begin{cases}
\;\;1, & x \in [0,\; \frac12 - \frac1n] \\[4pt]
\;n(x-\frac12)+1, & x \in [\frac12-\frac1n,\; \frac12+\frac1n] \\[4pt]
-1, & x \in [\frac12+\frac1n,\; 1]
\end{cases}$$

每个 $f_n$ 都是连续的（在 $x = \frac12 \pm \frac1n$ 处线性过渡），所以 $f_n \in C[0,1]$。但在 $L^2$ 内积下：

$$\|f_n - f_m\|_{L^2}^2 = \int_0^1 |f_n(x) - f_m(x)|^2 \mathrm{d}x \to 0 \quad (n,m \to \infty)$$

即 $(f_n)$ 是 Cauchy 的。然而它的"极限"是符号函数 $\text{sgn}(x-\frac12)$（在 $x=\frac12$ 处跳跃），**不在 $C[0,1]$ 中**。因此 $C[0,1]$ 在此内积下不完备。

**物理意义**：有限维嵌入空间（如 $\mathbb{R}^{768}$）天然是安全的——不用担心"极限跑出空间"，所有操作都在良定义的空间内完成。但在无穷维函数空间中做核方法或积分变换时，必须显式处理完备化问题（这也是 RKHS 理论存在的意义之一）。

---

### 3.5 正交投影定理的推导思路

**目标**：设 $\mathcal{H}$ 是 Hilbert 空间，$M \subset \mathcal{H}$ 是**闭子空间**，$x \in \mathcal{H}$。证明存在唯一的 $m_0 \in M$ 使得 $\|x - m_0\| = \inf_{m \in M} \|x - m\|$。

**步骤 A — 距离的下确界存在**：

$d = \inf_{m \in M} \|x - m\| \ge 0$（范数非负，下确界在扩展实数轴上总存在）。由下确界定义，存在**极小化序列** $(m_n) \subset M$ 使得 $\|x - m_n\| \to d$。

**步骤 B — 极小化序列是 Cauchy 的**（关键技巧：平行四边形恒等式）：

Hilbert 空间满足**平行四边形恒等式**（可直接从内积定义验证）：

$$\|u+v\|^2 + \|u-v\|^2 = 2\bigl(\|u\|^2 + \|v\|^2\bigr) \tag{3.5.1}$$

将其应用于 $u = x - m_n$ 和 $v = x - m_p$：

$$\|(x-m_n)+(x-m_p)\|^2 + \|(x-m_n)-(x-m_p)\|^2 = 2\bigl(\|x-m_n\|^2 + \|x-m_p\|^2\bigr)$$

注意到 $(m_n + m_p)/2 \in M$（$M$ 是子空间，对凸组合封闭），所以：

$$\left\|x - \frac{m_n+m_p}{2}\right\| \ge d \quad \text{（下确界的定义）}$$

而左边正是 $\frac{1}{2}\|(x-m_n)+(x-m_p)\|$。代入整理可得 $\|m_n - m_p\| \to 0$（当 $n,p \to \infty$），即 $(m_n)$ 是 Cauchy 的。

**步骤 C — 极限属于 $M$**：

$(m_n)$ 是 Cauchy 的，$\mathcal{H}$ 完备（Hilbert 空间的定义），故 $m_n \to m_0$ 对某个 $m_0 \in \mathcal{H}$。又 $M$ 是**闭**的（包含所有极限点），所以 $m_0 \in M$。

**步骤 D — 正交性刻画**：

$m_0$ 是极小化元 **当且仅当** $(x - m_0) \perp M$，即对所有 $m \in M$：

$$\langle x - m_0,\; m \rangle = 0 \tag{3.5.2}$$

*证明概要*：任取 $m \in M$ 和 $\alpha \in \mathbb{R}$，考虑函数 $f(\alpha) = \|x - (m_0 + \alpha m)\|^2$。在 $\alpha = 0$ 处取最小值，导数为零：

$$\left.\frac{\mathrm{d}}{\mathrm{d}\alpha}f(\alpha)\right|_{\alpha=0} = -2\langle x - m_0,\; m \rangle = 0$$

即得正交条件 (3.5.2)。

**步骤 E — 唯一性**：

假设 $m_0'$ 也是极小化元。由正交性，$(x-m_0) \perp M$ 且 $(x-m_0') \perp M$。相减得 $(m_0' - m_0) \perp M$。但 $m_0' - m_0 \in M$（子空间性质），所以：

$$\langle m_0' - m_0,\; m_0' - m_0 \rangle = 0 \;\Longrightarrow\; m_0' = m_0$$

**物理意义**：Hilbert 空间中的最佳逼近问题总有唯一解，且解的特征是"误差垂直于解空间"——这就是初等几何中"垂线最短"在无穷维空间的推广。具体到大模型：

- **Layer Normalization** 将激活向量投影到"均值 0、方差 1"的仿射子空间
- **Attention 中的加权求和** $\sum_i \alpha_i \mathbf{v}_i$ 是在 Value 向量的张成空间上做投影
- **词嵌入降维** $(768 \to 2)$ 是到低维子空间的投影

#### Transformer 组件的正交投影分解

将投影定理逐组件应用到 Transformer 架构中：

**（a）Layer Normalization = 仿射子空间上的投影**

给定 $\mathbf{x} = (x_1, \ldots, x_d)^T$，LayerNorm 分两步：
1. **中心化**：$\tilde{\mathbf{x}} = \mathbf{x} - \bar{x}\mathbf{1}$，其中 $\bar{x} = \frac{1}{d}\sum_i x_i$
   - 这正是将 $\mathbf{x}$ **正交投影**到超平面 $H_0 = \{\mathbf{v} : \sum_i v_i = 0\}$（均值零超平面）上
   - 投影方向是 $\mathbf{1} = (1,1,\ldots,1)^T$，系数 $\bar{x} = \frac{\langle \mathbf{x}, \mathbf{1} \rangle}{\langle \mathbf{1}, \mathbf{1} \rangle} = \frac{\sum_i x_i}{d}$
   - 残差 $\mathbf{r} = \mathbf{x} - \bar{x}\mathbf{1}$ 满足 $\langle \mathbf{r}, \mathbf{1} \rangle = 0$ ✓（正交性验证）
2. **缩放**：$\hat{\mathbf{x}} = \gamma \odot \frac{\tilde{\mathbf{x}}}{\sigma} + \beta$，其中 $\sigma^2 = \frac{1}{d}\sum_i \tilde{x}_i^2$

**（b）Self-Attention 输出 = Value 子空间上的投影**

$$\mathrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathbf{A}\mathbf{V}, \quad \mathbf{A} = \mathrm{softmax}\Bigl(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\Bigr)$$

对第 $i$ 个位置的输出：$\mathbf{o}_i = \sum_{j=1}^{n} \alpha_{ij} \mathbf{v}_j$。这正是将一个"虚拟 Query 向量"（由注意力权重 $\boldsymbol{\alpha}_i = (\alpha_{i1}, \ldots, \alpha_{in})$ 定义）**投影到 Value 矩阵 $\mathbf{V}$ 的行空间**上。注意力权重 $\alpha_{ij}$ 就是投影系数（Fourier 系数的离散类比），而 $\mathbf{o}_i$ 是在该子空间中的最佳逼近。

**（c）多头注意力 = 直和分解**

$h$ 个注意力头各自在不同的 $d_k$ 维子空间 $H_1, \ldots, H_h \subset \mathbb{R}^{d_{model}}$ 上独立做投影，然后拼接：
$$\mathrm{MultiHead}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = [\mathrm{head}_1; \ldots; \mathrm{head}_h]\mathbf{W}^O$$

从 Hilbert 空间视角看，这等价于在**直和空间** $H_1 \oplus H_2 \oplus \cdots \oplus H_h$ 上做投影（当各头子空间正交时）。每个头"负责"捕捉一种特定的相似度模式（语法、语义、位置等），而 $\mathbf{W}^O$ 负责将这些子空间的信息重新组合。

## 4. 数值验证

以下用具体的"笔算风格"小例子验证 §3 中的每条关键结论。

---

### 例 1：$\mathbb{R}^3$ 中验证 Cauchy-Schwarz 不等式

**选取向量**：$\mathbf{u} = (1,\, 2,\, 2)^T$，$\mathbf{v} = (2,\, -1,\, 1)^T$

**逐步手算**：

| 步骤 | 计算过程 | 结果 |
|------|----------|------|
| 内积 $\langle \mathbf{u}, \mathbf{v} \rangle$ | $1 \times 2 + 2 \times (-1) + 2 \times 1 = 2 - 2 + 2$ | **2** |
| $\|\mathbf{u}\|^2 = \langle \mathbf{u}, \mathbf{u} \rangle$ | $1^2 + 2^2 + 2^2 = 1 + 4 + 4$ | **9** |
| $\|\mathbf{u}\|$ | $\sqrt{9}$ | **3** |
| $\|\mathbf{v}\|^2 = \langle \mathbf{v}, \mathbf{v} \rangle$ | $2^2 + (-1)^2 + 1^2 = 4 + 1 + 1$ | **6** |
| $\|\mathbf{v}\|$ | $\sqrt{6}$ | **$\approx 2.4495$** |
| 右端 $\|\mathbf{u}\| \cdot \|\mathbf{v}\|$ | $3 \times \sqrt{6}$ | **$\approx 7.3485$** |
| 左端 $|\langle \mathbf{u}, \mathbf{v} \rangle|$ | $|2|$ | **2** |

**验证**：$2 \le 7.3485$ —— Cauchy-Schwarz 成立 ✓。此处严格不等号，说明 $\mathbf{u}$ 与 $\mathbf{v}$ **不共线**。

**计算夹角**：

$$\cos\theta = \frac{\langle \mathbf{u}, \mathbf{v} \rangle}{\|\mathbf{u}\|\|\mathbf{v}\|} = \frac{2}{3\sqrt{6}} = \frac{2}{7.3485} \approx 0.2722$$

$$\theta = \arccos(0.2722) \approx 74.2°$$

---

### 例 2：$\mathbb{R}^2$ 中的 Cauchy 序列收敛过程

**构造序列**：

$$\mathbf{x}_n = \left(1 + \frac{1}{2^n},\; 2 - \frac{1}{3^n}\right), \quad n = 1, 2, 3, \ldots$$

**列出前 5 项的具体值**：

| $n$ | 第一分量 $1 + 2^{-n}$ | 第二分量 $2 - 3^{-n}$ | $\mathbf{x}_n$（近似） |
|-----|------------------------|------------------------|------------------------|
| 1 | $1.500000$ | $1.666667$ | $(1.500,\; 1.667)$ |
| 2 | $1.250000$ | $1.888889$ | $(1.250,\; 1.889)$ |
| 3 | $1.125000$ | $1.962963$ | $(1.125,\; 1.963)$ |
| 4 | $1.062500$ | $1.987654$ | $(1.063,\; 1.988)$ |
| 5 | $1.031250$ | $1.995885$ | $(1.031,\; 1.996)$ |

**验证 Cauchy 性质**（取 $n=4$, $m=5$）：

$$\begin{aligned}
\|\mathbf{x}_5 - \mathbf{x}_4\| &= \sqrt{(1.03125 - 1.06250)^2 + (1.995885 - 1.987654)^2} \\
&= \sqrt{(-0.03125)^2 + (0.008231)^2} \\
&= \sqrt{0.000977 + 0.000068} \\
&\approx \sqrt{0.001045} \approx 0.0323
\end{aligned}$$

随着 $n, m$ 增大，此值趋于 $0$。**极限点**为 $\mathbf{x}^* = (1,\, 2) \in \mathbb{R}^2$ —— 在空间内部，故序列收敛 ✓。

---

### 例 3：正交投影到直线

**设定**：将 $\mathbf{x} = (1,\, 1,\, 1)^T$ 投影到过原点、方向为 $\mathbf{v} = (1,\, 2,\, 2)^T$ 的直线上。

**公式**（由 §3.5 正交投影定理，一维子空间情形）：

$$\mathrm{proj}_{\mathbf{v}}(\mathbf{x}) = \frac{\langle \mathbf{x}, \mathbf{v} \rangle}{\langle \mathbf{v}, \mathbf{v} \rangle}\, \mathbf{v}$$

**逐步手算**：

| 步骤 | 计算过程 | 结果 |
|------|----------|------|
| $\langle \mathbf{x}, \mathbf{v} \rangle$ | $1 \times 1 + 1 \times 2 + 1 \times 2$ | **5** |
| $\langle \mathbf{v}, \mathbf{v} \rangle$ | $1^2 + 2^2 + 2^2 = 9$ | **9** |
| 投影系数 $\alpha = \frac{\langle \mathbf{x},\mathbf{v} \rangle}{\langle \mathbf{v},\mathbf{v} \rangle}$ | $5/9$ | **$\approx 0.5556$** |
| 投影点 $\mathrm{proj}_{\mathbf{v}}(\mathbf{x}) = \alpha \mathbf{v}$ | $\frac{5}{9}(1, 2, 2)$ | **$(\frac59,\, \frac{10}{9},\, \frac{10}{9})$** |
| 残差 $\mathbf{r} = \mathbf{x} - \mathrm{proj}$ | $(1-\frac59,\; 1-\frac{10}{9},\; 1-\frac{10}{9})$ | **$(\frac49,\, -\frac19,\, -\frac19)$** |

**验证正交性**（残差应垂直于投影方向）：

$$\langle \mathbf{r}, \mathbf{v} \rangle = \frac{4}{9} \times 1 + \left(-\frac{1}{9}\right) \times 2 + \left(-\frac{1}{9}\right) \times 2 = \frac{4}{9} - \frac{2}{9} - \frac{2}{9} = 0 \quad \checkmark$$

残差确实与投影方向正交——这正是"垂线最短"的代数表达。

## 5. 希尔伯特空间联系

本节用泛函分析的统一语言重述前面所有结果，建立概念层级。

### 5.1 四层抽象塔

```
层次 1: 向量空间 (Vector Space)
  └─ 只有加法和数乘；没有"长度"概念
  └─ 例：多项式空间 P_n[x]

层次 2: 赋范线性空间 (Normed Vector Space)
  └─ 加上了范数 ||·||（满足三角不等式、正齐次、正定性）
  └─ 可以谈论"距离"和"收敛"
  └─ 例：(C[0,1], ||·||_∞) 一致收敛范数

层次 3: 内积空间 / Pre-Hilbert 空间
  └─ 加上了内积 <·,·>，范数由内积诱导
  └─ 可以谈论"角度""正交""投影"
  └─ 例：C[0,1] 带 L² 内积（不完备！）

层次 4: 希尔伯特空间 (Hilbert Space) ★ 我们在这里
  └─ 内积空间 + 完备性
  └─ Cauchy 序列必收敛；投影定理、Riesz 表示定理成立
  └─ 例：ℝ^n, L²([0,1]), RKHS
```

每一层都是对下一层的**严格强化**：Hilbert ⊂ 内积空间 ⊂ 赋范空间 ⊂ 向量空间。

### 5.2 术语对照表

| 初等线性代数语言 | 泛函分析语言 | 本节位置 |
|---|---|---|
| 向量的长度 | 范数 $\|x\| = \sqrt{\langle x,x\rangle}$ | 定义 2b |
| 两点间距离 | 度量 $d(x,y) = \|x-y\|$ | 定义 2c |
| 夹角的余弦 | $\dfrac{\langle u,v\rangle}{\|u\|\|v\|}$ | 定义 2 后 |
| 垂直（垂直） | 正交 $u \perp v \iff \langle u,v\rangle = 0$ | (3.5.2) |
| 点到直线的最近点 | 闭子空间上的正交投影 | 定理 3.5 |
| "坐标" | 关于标准正交基的 Fourier 系数 | （预告 → §1.2） |
| 转置矩阵 $A^T$ | 伴随算子 $T^*$ | （预告 → §1.2） |

### 5.3 统一大模型视角

将前面的数学结构映射到深度学习的具体组件：

**1. 嵌入空间 = 有限维 Hilbert 空间**

词嵌入 $\mathbf{e} \in \mathbb{R}^{d_{model}}$ 生活在有限维 Hilbert 空间 $(\mathbb{R}^{d_{model}}, \langle \cdot,\cdot \rangle_{std})$ 中。由 §3.4 的完备性定理，有限维自动完备——我们不需要担心极限行为，所有操作（矩阵乘法、非线性激活、归一化）都在良定义的空间内完成。这是使用 $\mathbb{R}^d$ 做 embedding 而不需要额外"完备化"操作的数学保障。

**2. 注意力机制 = 核方法在 Hilbert 空间中的离散实现**

给定 Query $\mathbf{q}$，Attention score 可以理解为两步操作：
1. 先做**线性泛函** $\mathbf{k} \mapsto \langle \mathbf{q}, \mathbf{k} \rangle$——Riesz 表示定理（§3.5 后的推论）保证任何连续线性泛函都具有这种形式
2. 再做 Softmax 非线性归一化，将内积分数映射为概率分布

整个 Attention 操作是一个**非线性紧算子**，其谱结构将在 §1.2 中详细分析。

**3. 为什么需要无穷维视角**

虽然实际计算在有限维中进行，但理解 Transformer 的表达能力需要无穷维工具：
- **RKHS 理论**（§1.3）告诉我们注意力核对应的无穷维特征空间是什么样子
- **通用逼近定理**（§1.4）告诉我们 FFN 能逼近哪些函数类、逼近速率如何
- **信息几何**（§1.5）告诉我们训练动态在概率分布流形上的几何含义

---

#### 5.3.1 反向传播的 Hilbert 空间视角

反向传播（Backpropagation）是训练神经网络的核心算法。用 Hilbert 空间的语言重新表述，它的结构变得异常清晰。

**前向传播 = 算子复合**

一个 $L$ 层 Transformer 的前向传播可以写为算子的复合：

$$\mathcal{L}_\theta(\mathbf{x}) = f_L \circ f_{L-1} \circ \cdots \circ f_1(\mathbf{x})$$

其中每一层 $f_\ell$ 是从 Hilbert 空间 $\mathcal{H}_\ell$ 到 $\mathcal{H}_{\ell+1}$ 的映射（通常是仿射变换 + 非线性激活）。以单层为例：

$$f_\ell(\mathbf{h}) = \mathbf{h} + \mathrm{Attn}\bigl(\mathrm{LN}(\mathbf{h})\bigr) + \mathrm{FFN}\bigl(\mathrm{LN}(\mathbf{h})\bigr)$$

**梯度 = 伴随算子的复合（链式法则的抽象形式）**

损失函数 $\mathcal{J}(\theta) = \mathcal{L}\bigl(\mathcal{L}_\theta(\mathbf{x}),\; \mathbf{y}\bigr)$ 对第 $\ell$ 层输出 $\mathbf{h}_\ell$ 的梯度为：

$$\frac{\partial \mathcal{J}}{\partial \mathbf{h}_\ell} = \underbrace{\left(D f_L\right)^T}_{\text{第 }L\text{ 层伴随}} \circ \cdots \circ \underbrace{\left(D f_{\ell+1}\right)^T}_{\text{第 }\ell+1\text{ 层伴随}} \cdot \underbrace{\frac{\partial \mathcal{L}}{\partial \mathbf{o}}}_{\text{输出层梯度}}$$

其中 $(Df)^T$ 是 Jacobi 矩阵的转置——在线性代数中这恰好是**伴随算子** $f^*$ 在标准正交基下的矩阵表示。因此：

> **反向传播 = 从输出层开始，逐层左乘各层的伴随算子**

这个视角解释了几个关键事实：

| 现象 | Hilbert 空间解释 |
|---|---|
| 梯度消失 | 伴随算子的范数 $\|(Df)^T\| < 1$ 连续相乘 → 指数衰减 |
| 梯度爆炸 | 伴随算子的范数 $\|(Df)^T\| > 1$ 连续相乘 → 指数增长 |
| 残差连接缓解消失 | 残差块的伴随包含恒等项：$(I + Df)^T = I + (Df)^T$，保证梯度至少不衰减 |
| **为什么是"反向"** | 前向：$\mathbf{h}_{\ell+1} = f_\ell(\mathbf{h}_\ell)$；反向：$\mathbf{g}_\ell = (Df_\ell)^T \mathbf{g}_{\ell+1}$ ——伴随算子把梯度"传回去" |

**具体例子：Softmax + Cross-Entropy 的梯度**

设最终输出 logits 为 $\mathbf{z} \in \mathbb{R}^V$，经过 softmax 得到概率 $\mathbf{p} = \sigma(\mathbf{z})$，交叉熵损失 $\mathcal{J} = -\langle \mathbf{y}, \log \mathbf{p} \rangle$（其中 $\mathbf{y}$ 是 one-hot 标签）。则（详细推导见 `exercises/ex-03-cross-entropy-backward.md`）：

$$\frac{\partial \mathcal{J}}{\partial \mathbf{z}} = \mathbf{p} - \mathbf{y}$$

即**梯度 = 预测概率 − 真实标签**。这个简洁结果的 Hilbert 空间含义是：在概率单纯形 $\Delta^{V-1}$（带有 Fisher 信息度规的 Riemann 流形）上，最速下降方向恰好是从当前预测指向真实标签的向量。

---

#### 5.3.2 完整 Transformer 块的 Hilbert 空间分解

将 GPT-2 的一个 Transformer 块完整地拆解为 Hilbert 空间中的操作序列：

```
输入: h ∈ ℝ^(n × d_model)        ← 有限维 Hilbert 空间 ℝ^(n·d_model)
  │
  ├─ [LayerNorm] h̃ = LN(h)       ← 投影到 {μ=0, σ²=1} 仿射子空间
  │   └─ 正交条件: ⟨h̃ - proj(h), 1⟩ = 0
  │
  ├─ [Multi-Head Self-Attention]
  │   ├─ Q = h̃ W_Q, K = h̃ W_K, V = h̃ W_V    ← 线性算子 (矩阵乘法)
  │   ├─ Scores = QK^T / √d_k                 ← Gram 矩阵 (内积集合)
  │   ├─ A = softmax(Scores)                   ← 非线性: ℝ^(n×n) → Δ^(n-1)_row
  │   └─ O_attn = A · V                        ← Value 子空间上的加权投影
  │
  ├─ [残差] h' = h + O_attn      ← 向量加法 (Hilbert 空间公理 1)
  │   └─ 三角不等式: ‖h'‖ ≤ ‖h‖ + ‖O_attn‖
  │
  ├─ [LayerNorm] h'' = LN(h')     ← 再次投影
  │
  ├─ [FFN]
  │   ├─ hidden = h'' W₁         ← 线性: ℝ^d → ℝ^(4d)
  │   ├─ activated = GELU(hidden)← 逐元素非线性
  │   └─ O_ffn = activated W₂     ← 线性: ℝ^(4d) → ℝ^d
  │       └─ 由通用逼近定理(§1.4): W₂·GELU(W₁·) 可逼近任意连续函数
  │
  └─ [残差] h_out = h' + O_ffn   ← 最终输出

输出: h_out ∈ ℝ^(n × d_model)    ← 同一 Hilbert 空间
```

**关键观察**：
1. 整个块是一个映射 $T: \mathbb{R}^{n \times d} \to \mathbb{R}^{n \times d}$ ——Hilbert 空间到自身的（非线性）算子
2. 每一步要么是**线性算子**（矩阵乘法），要么是**投影**（LayerNorm），要么是**子空间逼近**（Attention 输出）
3. 残差连接确保 $T$ 可以写成 $T = I + \Delta$，其中 $\|\Delta\|$ 受控——这与 §3.2 三角不等式的范数控制直接相关

---

#### 5.3.3 从本节公式到代码：参数量与维度追踪

以 GPT-2 Small 为例，用本节的维度标注语言逐模块追踪张量形状：

| 组件 | 操作 | Hilbert 空间 | 维度 |
|---|---|---|---|
| Token Embedding | $\mathbf{E} \in \mathbb{R}^{V \times d}$ | $\mathbb{R}^{50257 \times 768}$ | 参数量 $50257 \times 768 = 38.6M$ |
| Position Embedding | $\mathbf{P} \in \mathbb{R}^{n_{ctx} \times d}$ | $\mathbb{R}^{1024 \times 768}$ | 参数量 $1024 \times 768 = 0.79M$ |
| $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V$ | 每个 $\in \mathbb{R}^{d \times d}$ | $\mathbb{R}^{768 \times 768}$ | $3 \times 768^2 = 1.77M$/层 |
| $\mathbf{W}^O \in \mathbb{R}^{d \times d}$ | 输出投影 | $\mathbb{R}^{768 \times 768}$ | $768^2 = 0.59M$/层 |
| FFN $\mathbf{W}_1, \mathbf{W}_2$ | $\mathbb{R}^{d \times 4d} \to \mathbb{R}^{4d \times d}$ | $\mathbb{R}^{768 \times 3072}$ | $2 \times 768 \times 3072 = 4.72M$/层 |
| LM Head $\mathbf{W}_{lm}$ | $\mathbb{R}^{d \times V}$ | $\mathbb{R}^{768 \times 50257}$ | $38.6M$（可 tie weights） |

完整参数量计算见 `exercises/ex-04-transformer-param-count.md`。

## 6. 代码验证

完整验证代码见 [`code-verification/test_hilbert_basics.py`](../code-verification/test_hilbert_basics.py)，包含以下测试：

| # | 测试函数 | 验证内容 | 对应章节 |
|---|----------|----------|----------|
| 1 | `test_inner_product_axioms` | 对称性、线性性、正定性 | §2.2 |
| 2 | `test_cauchy_schwarz` | $|\langle u,v\rangle| \le \|u\|\|v\|$ 对随机向量 | §3.1 |
| 3 | `test_triangle_inequality` | $\|u+v\| \le \|u\|+\|v\|$ | §3.2 |
| 4 | `test_cauchy_sequence` | 例 2 序列的 Cauchy 性质 + 收敛到 (1,2) | §3.3–§4 例 2 |
| 5 | `test_orthogonal_projection` | 例 3 投影 + 残差正交性 | §3.5–§4 例 3 |
| 6 | `test_riesz_finite_dim` | Riesz 表示：线性泛函 ↔ 内积形式 | §3.5 |
| 7 | `test_parallelogram_law` | 平行四边形恒等式 (3.5.1) | §3.5 Step B |

运行方式：

```bash
python code-verification/test_hilbert_basics.py
```

预期输出：全部 7 项测试通过，最大浮点误差 < $10^{-14}$。

---

## 参考文献

1. Kreyszig, *Introductory Functional Analysis with Applications*, Chapter 2–3
2. Deisenroth et al., *Mathematics for Machine Learning*, Chapter 3（内积空间）
3. Lax, *Functional Analysis*, Chapter 3（Cauchy-Schwarz 与投影定理的完整处理）
