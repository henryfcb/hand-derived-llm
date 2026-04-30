"""数值梯度验证框架.

用中心差分法验证解析梯度的正确性。

核心公式:
    f'(x) ≈ [f(x+h) - f(x-h)] / (2h),  误差 O(h²)

对多变量函数，逐维做差分。
"""

import numpy as np


def numerical_gradient(f, x, h=1e-6):
    """计算标量函数 f: ℝⁿ → ℝ 在 x 处的数值梯度.

    Args:
        f: 标量函数, 输入 (n,) 数组输出标量
        x: 输入点, shape (n,)
        h: 差分步长

    Returns:
        grad: 数值梯度, shape (n,)
    """
    grad = np.zeros_like(x, dtype=np.float64)
    for i in range(len(x)):
        x_plus = x.copy().astype(np.float64)
        x_minus = x.copy().astype(np.float64)
        x_plus[i] += h
        x_minus[i] -= h
        grad[i] = (f(x_plus) - f(x_minus)) / (2 * h)
    return grad


def numerical_jacobian(f, x, h=1e-6):
    """计算向量函数 f: ℝⁿ → ℝᵐ 在 x 处的数值 Jacobian.

    Args:
        f: 向量函数, 输入 (n,) 数组输出 (m,) 数组
        x: 输入点, shape (n,)
        h: 差分步长

    Returns:
        J: 数值 Jacobian, shape (m, n)
    """
    x = x.astype(np.float64)
    fx = f(x)
    m, n = len(fx), len(x)
    J = np.zeros((m, n), dtype=np.float64)

    for j in range(n):
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus[j] += h
        x_minus[j] -= h
        J[:, j] = (f(x_plus) - f(x_minus)) / (2 * h)

    return J


def verify_gradient(name, analytical_grad, numerical_grad, atol=1e-6):
    """验证解析梯度与数值梯度是否一致."""
    error = np.abs(analytical_grad - numerical_grad).max()
    if error < atol:
        print(f"✓ {name}: 梯度验证通过 (max error = {error:.2e})")
        return True
    else:
        print(f"✗ {name}: 梯度验证失败 (max error = {error:.2e} > {atol})")
        print(f"  解析梯度: {analytical_grad}")
        print(f"  数值梯度: {numerical_grad}")
        return False


# ====== 示例：验证 Softmax 的 Jacobian ======
def softmax(z):
    """softmax: ℝⁿ → ℝⁿ"""
    z_max = z.max()
    exp_z = np.exp(z - z_max)
    return exp_z / exp_z.sum()


def softmax_jacobian_analytical(z):
    """解析 Softmax Jacobian: J_ij = s_i(δ_ij - s_j)"""
    s = softmax(z)
    J = -np.outer(s, s)  # -s_i * s_j for all i,j
    np.fill_diagonal(J, s * (1 - s))  # s_i(1-s_i) for i=j
    return J


if __name__ == "__main__":
    np.random.seed(42)

    # 测试 Softmax Jacobian
    z = np.array([2.0, 1.0, 0.0, -1.0])
    J_analytical = softmax_jacobian_analytical(z)
    J_numerical = numerical_jacobian(softmax, z)
    verify_gradient("Softmax Jacobian", J_analytical, J_numerical)
