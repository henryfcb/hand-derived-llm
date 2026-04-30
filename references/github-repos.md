# 关键 GitHub 仓库

每个仓库标注**用途**和**如何与本项目配合**。

---

## 核心实现参考

### rasbt/LLMs-from-scratch
- **链接**: <https://github.com/rasbt/LLMs-from-scratch>
- **作者**: Sebastian Raschka
- **用途**: "从零构建大语言模型"一书的配套代码，最完整的教学级实现
- **配合方式**: 每推导完一个模块后，对照此处代码验证理解
- **关键文件**:
  - `ch03/01_main-chapter-code/ch03.ipynb` — 自注意力实现
  - `ch04/01_main-chapter-code/ch04.ipynb` — GPT模型实现

### karpathy/nanoGPT
- **链接**: <https://github.com/karpathy/nanoGPT>
- **作者**: Andrej Karpathy
- **用途**: 最简洁的 GPT-2 训练/推理实现（~300行核心代码）
- **配合方式**: 本项目 `code-verification/torch_minigpt.py` 对标此仓库
- **关键文件**: `model.py`, `train.py`

### karpathy/micrograd
- **链接**: <https://github.com/karpathy/micrograd>
- **作者**: Andrej Karpathy
- **用途**: 纯 Python 自动求导引擎（~150行），展示反向传播本质
- **配合方式**: 配合 `02-neural-network-basics/backpropagation-full.md` 使用

---

## 从零实现系列

### fangpin/llm-from-scratch
- **链接**: <https://github.com/fangpin/llm-from-scratch>
- **用途**: 纯 PyTorch 手写所有组件（含 RoPE、SwiGLU、RMSNorm）和 BPE Tokenizer
- **配合方式**: 参考其测试套件 `tests/` 验证推导正确性

### jaymody/picoGPT
- **链接**: <https://github.com/jaymody/picoGPT>
- **用途**: 极简 GPT-2 推理（约 120 行 NumPy）
- **配合方式**: 对比理解 GPT-2 推理的最小必要代码

---

## 可视化与理解

### Transformers for Absolute Dummies
- **链接**: <https://github.com/rimomcosta/Transformers-for-absolute-dummies>
- **用途**: 用小维度手工计算拆解每个公式
- **配合方式**: 学习其"做一个6维的小例子"的教学风格

### The Annotated Transformer (Harvard NLP)
- **链接**: <https://nlp.seas.harvard.edu/annotated-transformer/>
- **用途**: "Attention Is All You Need"的逐行注释实现
- **配合方式**: 推导注意力机制时的参考标准

---

## 使用原则

1. **先推导，后看代码** — 不要偷看"标准答案"
2. **nanoGPT 是最终验证基准** — 当 `torch_minigpt.py` 能复现其 loss 曲线时，Phase 4 才算完成
3. **遇到争议以原论文为准** — GitHub 实现可能有微妙偏差
