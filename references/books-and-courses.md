# 书籍与课程推荐

按学习阶段排列，标注必读程度。

---

## 数学基础

### Mathematics for Machine Learning
- **作者**: Deisenroth, Faisal, Ong
- **必读程度**: ★★★★★
- **在线**: <https://mml-book.com> (免费PDF)
- **精读**: Part I (线性代数) + Part II (概率统计) + Part III (优化)

### Introductory Functional Analysis with Applications
- **作者**: Erwin Kreyszig
- **必读程度**: ★★★★
- **精读**: Chapter 3 (内积空间与Hilbert空间), Chapter 4 (紧算子与谱理论)
- **注意**: 本项目00章从零引入，不需要先修泛函分析

### 《人工智能大模型数学基础》(2026)
- **必读程度**: ★★★★
- **用途**: 最新中文教材，专为大模型写的数学书，覆盖线性代数到 DeepSeek 案例

### 深度学习 (花书)
- **作者**: Goodfellow, Bengio, Courville
- **必读程度**: ★★★
- **精读**: 第2-4章 (线性代数/概率/数值计算), 第6章 (前馈网络), 第8章 (优化)

---

## Transformer 与 LLM

### Build a Large Language Model (From Scratch)
- **作者**: Sebastian Raschka
- **必读程度**: ★★★★★
- **出版**: Manning, 2024
- **配套代码**: `rasbt/LLMs-from-scratch`
- **用途**: 本项目 Phase 3-5 的主要参考

### The Geometry of Intelligence
- **作者**: Singh & Raman, IIT Roorkee
- **出版**: Springer, 2025
- **必读程度**: ★★★★
- **用途**: 从数学结构的视角系统分析 Transformer，与本项目的 Hilbert 空间视角互补

---

## 视频课程

### Neural Networks: Zero to Hero (Karpathy)
- **平台**: YouTube
- **必看程度**: ★★★★★
- **精看**: "Let's build GPT: from scratch, in code, spelled out" (4小时)
- **配合**: 推导完 05 章后回看

### Become an AI Researcher (freeCodeCamp, 2025)
- **必看程度**: ★★★
- **用途**: 快速浏览，作为各模块的补充

---

## 扩展阅读（可选，增加深度）

### Information Geometry and Its Applications
- **作者**: Shun-ichi Amari
- **用途**: 理解"训练 = 统计流形上的梯度下降"

### Gaussian Processes for Machine Learning
- **作者**: Rasmussen & Williams
- **用途**: 理解 RKHS 与核方法的对应，建立"注意力 = 核回归"的直觉
