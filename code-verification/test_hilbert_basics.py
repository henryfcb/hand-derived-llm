"""test_hilbert_basics.py — 模块 1.1 的代码验证.

覆盖 01-vector-space-to-hilbert.md 中的全部关键断言:
  1. 内积公理验证
  2. Cauchy-Schwarz 不等式数值验证
  3. 三角不等式数值验证
  4. Cauchy 序列收敛验证 (例 2)
  5. 正交投影定理数值验证 (例 3)
  6. Riesz 表示定理的有限维体现
  7. 平行四边形恒等式

运行: python code-verification/test_hilbert_basics.py
"""

import numpy as np

ATOL = 1e-14  # 浮点容差


# ====== 工具函数 ======

def verify(name, condition, detail=""):
    """打印验证结果."""
    if condition:
        print(f"  ✓ {name}")
    else:
        print(f"  ✗ {name}  {detail}")
    return condition


# ====== Test 1: 内积公理 ======

def test_inner_product_axioms():
    """验证内积的三条公理: 对称性、线性性、正定性."""
    print("\n[Test 1] 内积公理")

    np.random.seed(42)
    u = np.random.randn(50)
    v = np.random.randn(50)
    w = np.random.randn(50)
    alpha, beta = 1.7, -2.3

    ok = True
    ok &= verify("对称性 |<u,v> - <v,u>|",
                 abs(float(u @ v - v @ u)) < ATOL,
                 f"diff={abs(u@v - v@u):.2e}")
    ok &= verify("线性性 <αu+βw, v>",
                 abs(float((alpha * u + beta * w) @ v -
                           (alpha * (u @ v) + beta * (w @ v)))) < ATOL)
    ok &= verify("正定性 <x,x> >= 0",
                 float(x := np.random.randn(30) @ x) >= -ATOL)
    # 零向量
    z = np.zeros(10)
    ok &= verify("正定性 <0,0> == 0",
                 abs(float(z @ z)) < ATOL)

    return ok


# ====== Test 2: Cauchy-Schwarz 不等式 ======

def test_cauchy_schwarz():
    """验证 |<u,v>| <= ||u|| ||v|| 对随机向量成立."""
    print("\n[Test 2] Cauchy-Schwarz 不等式")

    np.random.seed(123)
    ok = True

    # 一般随机向量 (100对，维度 2~500)
    for _ in range(100):
        d = np.random.randint(2, 501)
        u = np.random.randn(d)
        v = np.random.randn(d)
        lhs = abs(float(u @ v))
        rhs = float(np.linalg.norm(u) * np.linalg.norm(v))
        if lhs > rhs + ATOL:
            ok = False
            verify(f"CS 失败 dim={d}", False, f"|<u,v>|={lhs:.6e} > {rhs:.6e}")

    # 边缘测试: 共线向量应近似取等号
    a = np.random.randn(20)
    lam = 3.7
    b = lam * a
    lhs = abs(float(a @ b))
    rhs = float(np.linalg.norm(a) * np.linalg.norm(b))
    ok &= verify("共线向量近似取等号",
                 abs(lhs - rhs) / max(rhs, 1e-15) < 1e-12,
                 f"相对误差={abs(lhs-rhs)/max(rhs,1e-15):.2e}")

    if ok:
        verify("全部 100+ 对随机向量通过 CS", True)

    return ok


# ====== Test 3: 三角不等式 ======

def test_triangle_inequality():
    """验证 ||u+v|| <= ||u|| + ||v||."""
    print("\n[Test 3] 三角不等式")

    np.random.seed(456)
    ok = True

    for _ in range(100):
        d = np.random.randint(2, 201)
        u = np.random.randn(d)
        v = np.random.randn(d)
        lhs = float(np.linalg.norm(u + v))
        rhs = float(np.linalg.norm(u) + np.linalg.norm(v))
        if lhs > rhs + ATOL:
            ok = False
            break

    # 推广版本: ||u+v+w|| <= ||u||+||v||+||w||
    for _ in range(50):
        d = np.random.randint(2, 101)
        u, v, w = np.random.randn(d), np.random.randn(d), np.random.randn(d)
        lhs = float(np.linalg.norm(u + v + w))
        rhs = float(np.linalg.norm(u) + np.linalg.norm(v) + np.linalg.norm(w))
        if lhs > rhs + ATOL:
            ok = False
            break

    ok &= verify("三角不等式 (二元/三元)", ok)
    return ok


# ====== Test 4: Cauchy 序列收敛 (例 2) ======

def test_cauchy_sequence():
    """验证例 2 中序列 x_n = (1+1/2^n, 2-1/3^n) 的 Cauchy 性质与收敛."""
    print("\n[Test 4] Cauchy 序列 (例 2)")

    def x_n(n):
        return np.array([1.0 + 1.0 / 2**n, 2.0 - 1.0 / 3**n])

    ok = True

    # 验证 Cauchy 性质: 对大的 n,m, ||x_n - x_m|| 很小
    for eps, N_base in [(1e-6, 15), (1e-10, 25)]:
        max_dist = 0.0
        for n in range(N_base, N_base + 10):
            for m in range(N_base, N_base + 10):
                dist = np.linalg.norm(x_n(n) - x_m(m))
                max_dist = max(max_dist, dist)
        ok &= verify(f"Cauchy (eps={eps:.0e}): max_dist={max_dist:.2e}",
                     max_dist < eps,
                     f"需要 < {eps}")

    # 验证极限确实是 (1, 2)
    limit = np.array([1.0, 2.0])
    for n in [20, 30, 40]:
        dist_to_limit = np.linalg.norm(x_n(n) - limit)
        ok &= verify(f"n={n}: ||x_n - (1,2)|| = {dist_to_limit:.2e}",
                     dist_to_limit < 1e-10)

    return ok


# ====== Test 5: 正交投影 (例 3) ======

def test_orthogonal_projection():
    """验证例 3: 投影残差与方向向量正交 + 高维推广."""
    print("\n[Test 5] 正交投影定理 (例 3)")

    ok = True

    # 例 3 的精确数据
    x = np.array([1.0, 1.0, 1.0])
    v = np.array([1.0, 2.0, 2.0])

    alpha = float(x @ v) / float(v @ v)   # 5/9
    proj = alpha * v                       # (5/9, 10/9, 10/9)
    r = x - proj                           # 残差

    # 验证残差与 v 正交
    orthogonality = abs(float(r @ v))
    ok &= verify(f"残差·方向 = {orthogonality:.2e} (应≈0)",
                 orthogonality < ATOL)

    # 验证投影点确实在直线上 (proj 是 v 的标量倍数)
    ratio = proj / v  # 应全相等 = alpha
    ok &= verify("投影点在直线上 (各分量比例一致)",
                 np.allclose(ratio, ratio[0], atol=ATOL))

    # 高维推广: 随机子空间上的投影
    np.random.seed(789)
    d = 50
    x_hi = np.random.randn(d)
    # 构造 k 维子空间的正交基 (用 QR 分解)
    k = 10
    basis_raw = np.random.randn(d, k)
    Q, _ = np.linalg.qr(basis_raw)  # Q 列标准正交

    # 投影到子空间: proj = Q @ Q^T @ x
    proj_hi = Q @ (Q.T @ x_hi)
    r_hi = x_hi - proj_hi

    # 残差应与基的每一列都正交
    residual_inner = r_hi @ Q
    max_orth_err = np.max(np.abs(residual_inner))
    ok &= verify(f"高维投影 (d={d},k={k}): 最大正交误差 = {max_orth_err:.2e}",
                 max_orth_err < ATOL)

    return ok


# ====== Test 6: Riesz 表示 (有限维) ======

def test_riesz_finite_dim():
    """Riesz 表示定理的有限维数值演示:
    任何线性泛函 f(x)=c^T x 都可写为 f(x)=<x,y> 其中 y=c.
    """
    print("\n[Test 6] Riesz 表示定理 (有限维)")

    np.random.seed(321)
    ok = True

    for d in [10, 50, 100]:
        # 定义线性泛函: f(x) = c^T x
        c = np.random.randn(d)
        y = c  # Riesz 表示向量就是 c 本身（标准内积下）

        # 随机测试点
        for _ in range(20):
            x = np.random.randn(d)
            f_val = float(c @ x)           # 泛函值
            inner_val = float(x @ y)       # 内积值
            if abs(f_val - inner_val) > ATOL:
                ok = False
                break

        ok &= verify(f"d={d}: f(x)=c^Tx = <x,c> 在 20 个随机点上成立", ok)

    # 反向: 给定 y, 构造泛函 f(x)=<x,y>, 验证线性性
    d = 30
    y = np.random.randn(d)
    x1, x2 = np.random.randn(d), np.random.randn(d)
    a, b = 1.5, -2.7
    lhs = float((a * x1 + b * x2) @ y)
    rhs = a * float(x1 @ y) + b * float(x2 @ y)
    ok &= verify("Riesz 泛函的线性性", abs(lhs - rhs) < ATOL,
                 f"diff={abs(lhs-rhs):.2e}")

    return ok


# ====== Test 7: 平行四边形恒等式 ======

def test_parallelogram_law():
    """验证 Hilbert 空间的特征性质: ||u+v||^2 + ||u-v||^2 = 2(||u||^2+||v||^2)."""
    print("\n[Test 7] 平行四边形恒等式 (3.5.1)")

    np.random.seed(654)
    ok = True
    max_err = 0.0

    for _ in range(200):
        d = np.random.randint(2, 101)
        u = np.random.randn(d)
        v = np.random.randn(d)

        lhs = float(np.linalg.norm(u + v)**2 + np.linalg.norm(u - v)**2)
        rhs = 2.0 * (float(np.linalg.norm(u)**2) + float(np.linalg.norm(v)**2))
        err = abs(lhs - rhs)
        max_err = max(max_err, err)

        if err > ATOL:
            ok = False

    ok &= verify(f"200 对随机向量: 最大误差 = {max_err:.2e}", ok)
    return ok


# ====== 主入口 ======

if __name__ == "__main__":
    print("=" * 60)
    print("模块 1.1 代码验证 — 从向量空间到希尔伯特空间")
    print("=" * 60)

    results = []
    results.append(test_inner_product_axioms())
    results.append(test_cauchy_schwarz())
    results.append(test_triangle_inequality())
    results.append(test_cauchy_sequence())
    results.append(test_orthogonal_projection())
    results.append(test_riesz_finite_dim())
    results.append(test_parallelogram_law())

    print("\n" + "=" * 60)
    passed = sum(results)
    total = len(results)
    if all(results):
        print(f"全部 {total}/7 项测试通过 ✓")
    else:
        print(f"通过 {passed}/{total} 项，{total-passed} 项失败 ✗")
    print("=" * 60)
