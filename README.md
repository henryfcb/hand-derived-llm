# 手推大模型（hand-derived-llm）

**从数学第一性原理出发，逐公式手推，达到能独立复现 GPT-2 级别模型的理解深度。**

## 为什么有这个项目

主流 AI 学习路径教你"用"大模型——调 API、配 LoRA、搭 Agent。这个项目反其道而行：**每一条公式都亲手推导，每一个算子都用 NumPy 验证**。

如果你满足于当"调包侠"，这个项目不适合你。

## 核心方法：希尔伯特空间视角

传统教材把 Transformer 拆成"QKV 注意力 + FFN + LayerNorm + 残差"四个独立零件来讲。本项目从一个更高的数学框架出发，把四者统一解释：

| Transformer 组件 | 希尔伯特空间对应 |
|------------------|-----------------|
| Self-Attention | 再生核希尔伯特空间 (RKHS) 上的积分变换 |
| Multi-Head | Hilbert 空间直和分解 H = H₁ ⊕ H₂ ⊕ ... ⊕ Hₕ |
| Layer Normalization | 单位球面投影 + 仿射变换 |
| Residual Connection | 微分方程 Euler 步 → Banach 不动点迭代 |
| Feed-Forward | 紧算子的有限秩逼近（通用逼近定理） |
| Cross-Entropy Loss | Fisher 信息流形上的 KL 散度极小化 |

这个视角让许多"经验规律"有了数学必然性——比如**为什么残差连接能让 100 层网络收敛**，从微分方程角度看只是步长够小的 Euler 法必然收敛到真解。

## 项目结构

```
00-hilbert-space-foundations/   ← 你的独特入口
01-math-prerequisites/          ← 线性代数、概率、优化
02-neural-network-basics/       ← 感知机 → 多层网络 → 反向传播
03-attention-mechanism/         ← 注意力机制完整推导（重点）
04-transformer-full/            ← Transformer 块组装
05-gpt-from-scratch/            ← GPT-2 完整复现
06-advanced-topics/             ← LoRA、量化、RLHF、扩散模型
07-hilbert-unified-view/        ← 统一收束：用泛函分析重述一切
exercises/                      ← 手推习题
code-verification/              ← NumPy/PyTorch 验证代码
references/                     ← 论文、仓库、书籍索引
```

## 使用方式

1. 按 `ROADMAP.md` 的顺序推进，每章包含逐公式推导
2. 每个推导完成后，到 `code-verification/` 用数值梯度验证解析梯度
3. 遇到推导困难时，让 Claude 协助但不要让它代劳——**推导过程比结果重要 10 倍**
4. 最终目标：在 `code-verification/torch_minigpt.py` 训练出一个能生成连贯文本的微型 GPT

## 前置要求

- 大学本科线性代数（矩阵乘法、特征值、SVD）
- 微积分（偏导数、链式法则、梯度）
- 基础概率论（条件概率、贝叶斯、最大似然）
- Python + NumPy 基础
- **不需要**：泛函分析预备知识（00 章从零开始引入）

## 学习原则

1. **没有"显然"**——每条公式都写出推导步骤
2. **手推后再写代码**——不要用 PyTorch 的 autograd 逃避链式法则
3. **数值验证一切**——`numerical_gradient ≈ analytical_gradient` 容差 < 1e-6
4. **理解比速度重要**——宁可花一周搞透 Attention，不要三天囫囵吞完整个 Transformer
