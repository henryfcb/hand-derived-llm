# 关键论文索引

每篇论文标注**必读程度**和**推导要点**。

---

## 核心架构论文

### Attention Is All You Need
- **作者**: Vaswani et al., 2017
- **必读程度**: ★★★★★ (逐行精读)
- **推导要点**:
  - Scaled Dot-Product Attention 公式 $Attention(Q,K,V) = softmax(\frac{QK^T}{\sqrt{d_k}})V$
  - Multi-Head: $MultiHead(Q,K,V) = Concat(head_1,...,head_h)W^O$
  - Positional Encoding: $PE_{(pos,2i)} = sin(pos/10000^{2i/d_{model}})$
  - 为什么除以 $\sqrt{d_k}$（防梯度消失）
  - 参数量与计算复杂度分析
- **与Hilbert空间联系**: Multi-Head = 子空间直和分解的雏形

### Language Models are Few-Shot Learners (GPT-3)
- **作者**: Brown et al., 2020
- **必读程度**: ★★★★
- **推导要点**: 缩放定律的实证支撑、In-Context Learning 的定义

### Training Compute-Optimal Large Language Models (Chinchilla)
- **作者**: Hoffmann et al., 2022
- **必读程度**: ★★★★
- **推导要点**: 缩放定律幂律推导、最优模型规模/数据量配比

---

## 微调与对齐

### LoRA: Low-Rank Adaptation of Large Language Models
- **作者**: Hu et al., 2021
- **必读程度**: ★★★★
- **推导要点**: $W = W_0 + BA$ 的低秩矩阵分解、梯度分析、$\alpha/r$ 缩放
- **与Hilbert空间联系**: 低秩更新 = 紧算子的有限秩逼近

### Direct Preference Optimization (DPO)
- **作者**: Rafailov et al., 2023
- **必读程度**: ★★★★
- **推导要点**: 从 RLHF 的 PPO 目标函数推导出 DPO 的封闭形式损失

---

## 理论基础

### Neural Tangent Kernel (NTK)
- **作者**: Jacot et al., 2018
- **必读程度**: ★★★
- **推导要点**: 无限宽网络的核极限、与 RKHS 的精确对应

### An Elementary Introduction to Information Geometry
- **作者**: Nielsen, 2020
- **必读程度**: ★★★
- **推导要点**: Fisher信息矩阵、统计流形、自然梯度下降

---

## 采样与生成

### Denoising Diffusion Probabilistic Models
- **作者**: Ho et al., 2020
- **必读程度**: ★★★
- **推导要点**: 扩散正向/反向过程、变分下界推导

---

## 阅读策略

1. **Attention Is All You Need** — 在推导 `03-attention-mechanism/` 时同步逐段精读
2. **GPT-3 / Chinchilla** — 在推导 `05-gpt-from-scratch/scaling-laws.md` 时阅读
3. **LoRA** — 在推导 `06-advanced-topics/lora-low-rank.md` 时阅读
4. 其余论文按需要查阅，不要求精读
