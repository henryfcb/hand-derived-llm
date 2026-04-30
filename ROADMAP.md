# 学习路线图（6个月 · 每周2-3次推导）

> 每个模块完成后在 `[ ]` 中打 `[x]`

---

## Phase 1: 数学地基 + 希尔伯特入口（第1-4周）

| # | 模块 | 文件 | 预计时间 | 状态 |
|---|------|------|----------|------|
| 1.1 | 从向量空间到希尔伯特空间 | `00-hilbert-space-foundations/01-vector-space-to-hilbert.md` | 3h | [ ] |
| 1.2 | 线性算子与谱理论 | `00-hilbert-space-foundations/02-linear-operators-spectral.md` | 3h | [ ] |
| 1.3 | 再生核希尔伯特空间 (RKHS) | `00-hilbert-space-foundations/03-rkhs-and-kernel-methods.md` | 4h | [ ] |
| 1.4 | 通用逼近定理 | `00-hilbert-space-foundations/04-approximation-theory.md` | 3h | [ ] |
| 1.5 | 信息几何与KL散度 | `00-hilbert-space-foundations/05-information-geometry.md` | 3h | [ ] |
| 1.6 | 线性代数强化 | `01-math-prerequisites/linear-algebra.md` | 4h | [ ] |
| 1.7 | 概率与统计 | `01-math-prerequisites/probability-statistics.md` | 3h | [ ] |
| 1.8 | 链式法则与梯度 | `01-math-prerequisites/calculus-chain-rule.md` | 2h | [ ] |
| 1.9 | 优化理论 | `01-math-prerequisites/optimization-theory.md` | 3h | [ ] |

## Phase 2: 神经网络基础（第5-8周）

| # | 模块 | 文件 | 预计时间 | 状态 |
|---|------|------|----------|------|
| 2.1 | 感知机前向传播 | `02-neural-network-basics/perceptron-forward.md` | 2h | [ ] |
| 2.2 | 反向传播完整推导 | `02-neural-network-basics/backpropagation-full.md` | 6h | [ ] |
| 2.3 | 神经网络 ↔ Hilbert空间逼近 | `02-neural-network-basics/from-nn-to-hilbert.md` | 4h | [ ] |

## Phase 3: 注意力机制深入（第9-12周）

| # | 模块 | 文件 | 预计时间 | 状态 |
|---|------|------|----------|------|
| 3.1 | Scaled Dot-Product Attention 完整推导 | `03-attention-mechanism/scaled-dot-product-full.md` | 6h | [ ] |
| 3.2 | 多头注意力与直和分解 | `03-attention-mechanism/multi-head-decomposition.md` | 4h | [ ] |
| 3.3 | 注意力 = RKHS上的积分变换 | `03-attention-mechanism/attention-as-integral.md` | 5h | [ ] |
| 3.4 | 位置编码：正弦 → RoPE | `03-attention-mechanism/positional-encoding.md` | 4h | [ ] |

## Phase 4: 完整Transformer + GPT实战（第13-18周）

| # | 模块 | 文件 | 预计时间 | 状态 |
|---|------|------|----------|------|
| 4.1 | LayerNorm的微分几何 | `04-transformer-full/layer-norm-geometry.md` | 3h | [ ] |
| 4.2 | FFN的通用逼近性质 | `04-transformer-full/feedforward-universal.md` | 3h | [ ] |
| 4.3 | 残差连接 = 神经常微分方程 | `04-transformer-full/residual-as-flow.md` | 4h | [ ] |
| 4.4 | 完整Transformer块组装 | `04-transformer-full/transformer-block-assemble.md` | 4h | [ ] |
| 5.1 | 自回归语言模型目标 | `05-gpt-from-scratch/autoregressive-objective.md` | 3h | [ ] |
| 5.2 | BPE分词器数学 | `05-gpt-from-scratch/bpe-tokenizer-math.md` | 3h | [ ] |
| 5.3 | 完整训练循环 | `05-gpt-from-scratch/training-loop-full.md` | 6h | [ ] |
| 5.4 | 缩放定律 | `05-gpt-from-scratch/scaling-laws.md` | 3h | [ ] |
| 5.5 | 推理采样策略 | `05-gpt-from-scratch/inference-sampling.md` | 2h | [ ] |

## Phase 5: 进阶专题 + 统一收束（第19-24周）

| # | 模块 | 文件 | 预计时间 | 状态 |
|---|------|------|----------|------|
| 6.1 | LoRA低秩分解 | `06-advanced-topics/lora-low-rank.md` | 4h | [ ] |
| 6.2 | 模型量化数学 | `06-advanced-topics/quantization-math.md` | 3h | [ ] |
| 6.3 | RLHF vs DPO | `06-advanced-topics/rlhf-dpo-alignment.md` | 5h | [ ] |
| 6.4 | 混合专家模型 | `06-advanced-topics/mixture-of-experts.md` | 3h | [ ] |
| 6.5 | 扩散模型 = SDE | `06-advanced-topics/diffusion-as-sde.md` | 4h | [ ] |
| 7.1 | Transformer = 非线性紧算子族 | `07-hilbert-unified-view/transformer-as-operator.md` | 5h | [ ] |
| 7.2 | 词嵌入 = 等距嵌入 | `07-hilbert-unified-view/embedding-as-isometry.md` | 3h | [ ] |
| 7.3 | 文本生成 = 信息度规采样 | `07-hilbert-unified-view/generation-as-sampling.md` | 3h | [ ] |
| 7.4 | 深度 vs 宽度：谱偏差与Barron空间 | `07-hilbert-unified-view/why-deep-and-wide.md` | 4h | [ ] |

---

## 习题进度

| 习题 | 文件 | 状态 |
|------|------|------|
| Softmax梯度推导 | `exercises/ex-01-softmax-gradient.md` | [ ] |
| Attention QKV完整推导 | `exercises/ex-02-attention-qkv-derivation.md` | [ ] |
| Cross-Entropy反向传播 | `exercises/ex-03-cross-entropy-backward.md` | [ ] |
| Transformer参数量计算 | `exercises/ex-04-transformer-param-count.md` | [ ] |
| Hilbert核函数构造 | `exercises/ex-05-hilbert-kernel-construction.md` | [ ] |

## 代码验证进度

| 模块 | 文件 | 状态 |
|------|------|------|
| NumPy自注意力 | `code-verification/numpy_attention.py` | [ ] |
| NumPy Transformer块 | `code-verification/numpy_transformer_block.py` | [ ] |
| PyTorch微型GPT | `code-verification/torch_minigpt.py` | [ ] |
| 数值梯度验证框架 | `code-verification/test_derivations.py` | [ ] |

---

## 当前进度

**当前位置**: Phase 1 — 希尔伯特空间基础
**下一个模块**: 1.1 — 从向量空间到希尔伯特空间
