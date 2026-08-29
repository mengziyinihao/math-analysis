"""
L1 数学→代码词典：极限 = 误差预算游戏
每个函数 = 一个数学概念/操作；docstring 写它表达的数学和用法。
整跑本文件：输出即"数学→代码对照表"。文件末尾有挑战 TODO（自己补）。

数学骨架
  数列 a_n -> a   ⇔ ∀ε>0 ∃N, n≥N ⇒ |a_n-a| < ε
  函数 f(x)->L    ⇔ ∀ε>0 ∃δ>0, 0<|x-x0|<δ ⇒ |f(x)-L| < ε
  预算游戏：挑战者出 ε，函数方出 N(或 δ) 接住；收敛 = 永远接得住
"""
import numpy as np

# ---------- 1. 数列极限 ----------

def N_for_reciprocal(eps):
    """数学: 1/n -> 0 的预算兑现. 挑战者出 eps, 函数方出 N = floor(1/eps)+1.
    严格不等号: 1/n < eps ⇔ n > 1/eps, 所以 N 取 1/eps 的下一个整数.
    用法: N_for_reciprocal(0.1) -> 11  (n>=11 时 1/n < 0.1)"""
    return int(1.0 / eps) + 1

def verify_sequence(terms, a, eps):
    """数学: 检查 |a_n - a| < eps 是否对"足够大的 n"成立 (数值采样, 支持性证据).
    返回: (首个达标的 n, 从它之后是否一直达标).
    注意: 数值只能支持/证伪, 不能证明 ∀ 声明——证明要靠推理."""
    hit = None
    for n, val in enumerate(terms):
        if abs(val - a) < eps:
            hit = n
            break
    tail_ok = hit is not None and all(abs(v - a) < eps for v in terms[hit:])
    return hit, tail_ok

def head_does_not_matter(seq_fn, n_drop):
    """数学: 收敛由尾巴决定——前面有限项随便改, 极限不变.
    用法: seq_fn(k) 是第 k 项; 把前 n_drop 项换成乱跳的大数, 再交给 verify_sequence."""
    junk = [999.0 if k % 2 == 0 else -500.0 for k in range(n_drop)]
    return junk + [seq_fn(k) for k in range(n_drop, n_drop + 200)]

# ---------- 2. 函数极限 ----------

def delta_for_square(eps):
    """数学: x^2 -> 4 (x->2) 的预算核算: |x^2-4| = |x-2||x+2|, 局部 |x+2|<5 ⇒ δ=ε/5.
    用法: delta_for_square(0.1) -> 0.02"""
    return eps / 5.0

def sample_function_limit(f, x0, L, eps, delta, n=2001):
    """数学: 数值验证定义 0<|x-x0|<δ ⇒ |f(x)-L|<ε (窗口内均匀采样).
    返回 (是否全部达标, 最大偏差).
    教学点: 采样只能证伪(找到反例), 不能证明——但反例一旦找到, 定理就死了."""
    xs = np.linspace(x0 - delta, x0 + delta, n)
    xs = xs[np.abs(xs - x0) > 1e-12]          # 0<|x-x0|: 排除点本身
    devs = np.abs(f(xs) - L)
    return bool(np.all(devs < eps)), float(devs.max())

def sgn(x):
    """数学: 符号函数 sgn(x) = -1/0/+1 (L1 例 3, 左右极限叛变)."""
    return np.where(x < 0, -1.0, np.where(x > 0, 1.0, 0.0))

# ---------- 3. 0.999... = 1 ----------

def partial_sum_0999(n):
    """数学: 0.999... 的部分和 S_n = 1 - 10^-n (几何级数求和)."""
    return 1.0 - 10.0 ** (-n)

def n_to_make_gap_small(eps):
    """数学: 让 1 - S_n < eps 所需 n = floor(log10(1/eps)) + 1 (判案: 差距压进任意预算).
    严格不等号: 10^-n < eps ⇔ n > log10(1/eps)."""
    return int(np.log10(1.0 / eps)) + 1

# ========== 运行：输出即对照表 ==========
if __name__ == "__main__":
    print("== 1. 数列极限 ==")
    for eps in [0.1, 1e-4]:
        print(f"  eps={eps}: N = {N_for_reciprocal(eps)}  (n>=N 时 1/n<eps)")
    n0, ok = verify_sequence([1.0 / k for k in range(1, 500)], 0.0, 0.01)
    print(f"  1/n vs 0, eps=0.01: 首个达标 n={n0}, 尾部全达标={ok}")

    messy = head_does_not_matter(lambda k: 1.0 / (k + 1), n_drop=50)
    n0, ok = verify_sequence(messy, 0.0, 0.01)
    print(f"  前50项乱跳后: 首个达标 n={n0}, 尾部全达标={ok}  (有限项免疫)")

    print("== 2. 函数极限 ==")
    for eps in [0.1, 0.01]:
        print(f"  eps={eps}: delta = {delta_for_square(eps):.4f}")
    ok, dev = sample_function_limit(lambda x: x ** 2, 2.0, 4.0, 0.1, delta_for_square(0.1))
    print(f"  数值验证 x^2->4 (eps=0.1, delta=0.02): 全达标={ok}, 最大偏差={dev:.2e}")
    ok, dev = sample_function_limit(sgn, 0.0, 0.0, 0.5, 1.0)
    print(f"  数值验证 sgn 在 0 (L=0, eps=0.5): 全达标={ok}, 最大偏差={dev:.2f}  -> 证伪!")

    print("== 3. 0.999... = 1 ==")
    print(f"  S_4 = {partial_sum_0999(4):.4f}, S_10 = {partial_sum_0999(10):.10f}")
    for eps in [0.1, 1e-6]:
        print(f"  eps={eps}: 取 n={n_to_make_gap_small(eps)} 即可 1-S_n < eps")

# ========== 挑战 TODO（自己补，PyCharm 打开本文件） ==========
# C1: 写 brute_force_no_delta(f, x0, L, eps, delta_grid):
#     对 delta_grid 里每个 delta 调 sample_function_limit,
#     全部失败 -> 打印 "找不到 delta" (数值证伪"极限不存在").
#
# C2: 写 b_n(n): 返回 (1+1/n)^(n^2), 打印 n=1..8 的值,
#     观察它如何爆炸 (迷惑题 Q1 的数值证据).
#
# C3: 写 verify_with_distance(terms, a, eps, d):
#     把 |a-b| 换成参数化距离 d(a,b) 再验证 (度量空间伏笔: 换距离, 骨架不动).
